"""`sim_vis_3d.sw4.case` reads SW4 input files with SW4's defaults."""

from collections.abc import Callable
from pathlib import Path

import analytic
import fake_sw4
import pytest

from sim_vis_3d.store.api import Quantity
from sim_vis_3d.sw4.case import (
    PrefilterSpec,
    SourceKind,
    SsiOutputSpec,
    parse_sw4_input,
    read_case,
)

GRID = (
    "grid proj=tmerc ellps=GRS80 lon_p=173.0 lat_p=0.0 scale=0.9996"
    " x=20000 y=10000 z=5000 h=100 az=30 lon=172 lat=-43.5"
)
"""A grid command for hand-written inputs."""


def _input(
    tmp_path: Path, *lines: str, grid: str = GRID, time: str = "time t=10"
) -> Path:
    """Write an SW4 input of these command lines after a grid and time."""
    path = tmp_path / "case.in"
    path.write_text("\n".join([grid, time, *lines, ""]))
    return path


def test_fake_case(fake_case: fake_sw4.FakeCase) -> None:
    """The fake rupture case reads back as written."""
    case = read_case(fake_case.input_path)
    assert case.input_path == fake_case.input_path
    assert case.output_dir == fake_case.output_dir
    assert case.h_m == analytic.H_M
    assert case.extent_m == analytic.DOMAIN_M
    assert case.t_end_s == analytic.T_END_S
    assert case.georef.azimuth_deg == analytic.AZIMUTH_DEG
    assert (case.georef.lon, case.georef.lat) == analytic.LON_LAT
    assert case.ssi == (
        SsiOutputSpec(
            file="vol",
            dump_interval=analytic.DUMP_INTERVAL,
            buffer_interval=10,
            window_m=(6000.0, 13800.0, 6000.0, 13000.0, 3800.0),
            compression={},
            precision=4,
        ),
    )
    assert case.prefilter == PrefilterSpec(
        fc1_hz=None, fc2_hz=0.558235, order=4, passes=2, kind="lowpass"
    )
    assert case.source_kind is SourceKind.RUPTURE
    assert case.ssi_quantity() is Quantity.VELOCITY
    assert case.rupture_file == fake_case.input_path.parent / "inputs/rupture_sw4.h5"
    assert not case.has_topography
    assert [r["file"] for r in case.receivers] == list(fake_sw4.RECEIVER_NODES)
    assert case.ssi_spec_for(fake_case.ssi_path) is case.ssi[0]


@pytest.mark.parametrize(
    ("source", "kind", "quantity"),
    [
        ("point_step", SourceKind.POINT_STEP, Quantity.DISPLACEMENT),
        ("point_pulse", SourceKind.POINT_PULSE, Quantity.VELOCITY),
    ],
)
def test_point_sources(
    make_fake_case: Callable[..., fake_sw4.FakeCase],
    source: str,
    kind: SourceKind,
    quantity: Quantity,
) -> None:
    """A point source's time function decides the quantity (DESIGN.md §5.1)."""
    case = read_case(make_fake_case(source=source).input_path)
    assert case.source_kind is kind
    assert case.ssi_quantity() is quantity
    assert case.prefilter is None
    assert case.rupture_file is None


def test_topography_and_compression(
    make_fake_case: Callable[..., fake_sw4.FakeCase],
) -> None:
    """A topography command and ZFP options are reported."""
    case = read_case(make_fake_case(zfp="reversible", topography=True).input_path)
    assert case.has_topography
    assert case.ssi[0].compression == {"zfp-reversible": "1"}
    assert case.ssi[0].effective_buffer_interval == 10


@pytest.mark.parametrize(
    ("time_function", "kind"),
    [
        ("type=GaussianInt", SourceKind.POINT_STEP),
        ("type=Erf", SourceKind.POINT_STEP),
        ("type=Brune", SourceKind.POINT_STEP),
        ("type=Liu", SourceKind.POINT_STEP),
        ("type=Gaussian", SourceKind.POINT_PULSE),
        ("type=Dirac", SourceKind.POINT_PULSE),
        ("type=C6SmoothBump", SourceKind.POINT_PULSE),
        ("type=Ricker", SourceKind.UNKNOWN),
        ("", SourceKind.UNKNOWN),  # RickerInt, SW4's default: zero area
        ("type=SmoothWave", SourceKind.UNKNOWN),
        ("dfile=stf.txt", SourceKind.UNKNOWN),
    ],
)
def test_time_function_kinds(
    tmp_path: Path, time_function: str, kind: SourceKind
) -> None:
    """Steps mean displacement, unit-area pulses velocity, the rest unknown."""
    case = read_case(_input(tmp_path, f"source x=1 y=1 z=1 m0=1 {time_function}"))
    assert case.source_kind is kind
    assert (
        case.ssi_quantity()
        is {
            SourceKind.POINT_STEP: Quantity.DISPLACEMENT,
            SourceKind.POINT_PULSE: Quantity.VELOCITY,
            SourceKind.UNKNOWN: None,
        }[kind]
    )


def test_mixed_or_missing_sources_are_unknown(tmp_path: Path) -> None:
    """A rupture plus a point source, or no source at all, is unknown."""
    mixed = _input(
        tmp_path, "rupture file=r.srf", "source x=1 y=1 z=1 type=GaussianInt"
    )
    assert read_case(mixed).source_kind is SourceKind.UNKNOWN
    assert read_case(_input(tmp_path)).source_kind is SourceKind.UNKNOWN
    srf = read_case(_input(tmp_path, "rupture file=r.srf"))
    assert srf.source_kind is SourceKind.RUPTURE
    assert srf.rupture_file == tmp_path / "r.srf"


def test_sw4_defaults(tmp_path: Path) -> None:
    """Omitted options take SW4's defaults, and the box is clamped."""
    path = _input(
        tmp_path,
        "essioutput",
        "ssioutput file=z xmin=-5 xmax=1e9 depth=99999 zfp-accuracy=1e-3",
        "prefilter fc2=2.0",
        "sac x=1 y=2 z=0 file=old",
    )
    case = read_case(path)
    plain, zfp = case.ssi
    assert plain == SsiOutputSpec(
        file="ssioutput",
        dump_interval=1,
        buffer_interval=None,
        window_m=(0.0, 20000.0, 0.0, 10000.0, 0.0),
        compression={},
        precision=8,
    )
    assert plain.effective_buffer_interval == 1
    assert zfp.window_m == (0.0, 20000.0, 0.0, 10000.0, 5000.0)
    assert zfp.effective_buffer_interval == 100
    assert case.prefilter == PrefilterSpec(0.1, 2.0, 2, 2, "bandpass")
    assert case.receivers == ({"x": "1", "y": "2", "z": "0", "file": "old"},)
    assert case.output_dir == tmp_path


def test_last_prefilter_wins_and_type_is_checked(tmp_path: Path) -> None:
    """SW4 applies prefilter lines in order; an unknown type is an error."""
    path = _input(tmp_path, "prefilter fc2=2.0", "prefilter fc1=0.2 fc2=3 order=3")
    assert read_case(path).prefilter == PrefilterSpec(0.2, 3.0, 3, 2, "bandpass")
    with pytest.raises(ValueError, match="lowpass or bandpass"):
        read_case(_input(tmp_path, "prefilter type=highpass"))


def test_grid_from_node_counts(tmp_path: Path) -> None:
    """A grid may give node counts instead of h or extents."""
    grid = "grid proj=tmerc lon=172 lat=-43 x=20000 nx=101 ny=51 nz=26"
    case = read_case(_input(tmp_path, grid=grid))
    assert case.h_m == 200.0
    assert case.extent_m == (20000.0, 10000.0, 5000.0)
    assert case.georef.azimuth_deg == 0.0


@pytest.mark.parametrize(
    ("grid", "time", "message"),
    [
        (None, "time t=1", "no grid command"),
        ("grid proj=tmerc lon=1 lat=1 x=1 y=1 z=1", "time t=1", "neither h"),
        ("grid proj=tmerc lon=1 lat=1 h=1 x=1 z=1", "time t=1", "neither y"),
        (GRID, "time steps=100", "t="),
        ("grid h=100 x=1 y=1 z=1", "time t=1", "proj, lon and lat"),
    ],
)
def test_bad_inputs(tmp_path: Path, grid: str | None, time: str, message: str) -> None:
    """Inputs that do not say where and how long the run is are refused."""
    path = tmp_path / "bad.in"
    path.write_text("\n".join(line for line in (grid, time) if line))
    with pytest.raises(ValueError, match=message):
        read_case(path)


def test_ssi_spec_for_unknown_file(fake_case: fake_sw4.FakeCase) -> None:
    """Asking for a file no ssioutput command wrote is an error naming the files."""
    case = read_case(fake_case.input_path)
    with pytest.raises(ValueError, match="vol.ssi"):
        case.ssi_spec_for(Path("other.ssi"))


def test_parse_sw4_input_comments(tmp_path: Path) -> None:
    """Comments and blank lines are skipped; repeated commands are kept in order."""
    path = tmp_path / "x.in"
    path.write_text("# header\n\nrec a=1 # trailing\nrec a=2 b='x y'\n")
    assert parse_sw4_input(path) == {"rec": [{"a": "1"}, {"a": "2", "b": "x y"}]}


def test_real_case(real_case: Path) -> None:
    """The real input: DESIGN.md §21's WP3 acceptance values."""
    case = read_case(real_case)
    assert [spec.dump_interval for spec in case.ssi] == [4, 4, 4]
    assert [spec.file for spec in case.ssi] == [
        "vol_ref",
        "vol_zfp_acc1e-4",
        "vol_zfp_acc1e-3",
    ]
    assert case.ssi[1].compression == {"zfp-accuracy": "1e-4"}
    assert case.ssi[0].window_m == (6000.0, 38000.0, 6000.0, 38000.0, 14000.0)
    assert case.georef.azimuth_deg == pytest.approx(359.7657, abs=1e-4)
    assert case.prefilter == PrefilterSpec(None, 0.558235, 4, 2, "lowpass")
    assert case.source_kind is SourceKind.RUPTURE
    assert case.ssi_quantity() is Quantity.VELOCITY
    assert case.h_m == 200.0
    assert case.extent_m == (44000.0, 44000.0, 20000.0)
    assert case.t_end_s == 25.0
    assert not case.has_topography
    assert case.output_dir == real_case.parent / "output"
    assert case.rupture_file == real_case.parent / "inputs/rupture/rupture_sw4.h5"
    assert len(case.receivers) == 9

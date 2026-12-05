"""SW4 input files: the grid, time, ``ssioutput`` commands, prefilter and source.

Commands are read as SW4's ``parseInputFile.C`` does, with its defaults
(``ssioutput``: ``file=ssioutput``, ``precision=8``, every step without
``dumpInterval``; ``prefilter``: bandpass 0.1-1 Hz, order 2, 2 passes, last
line wins; ``source``: ``type=RickerInt``). A relative ``fileio path=`` is
relative to the input file's directory.

The solution's meaning depends on the source. A rupture drives subfaults with
slip rate, so SW4's "displacement" is velocity. A point source with a step-like
time function gives displacement, a non-zero-area pulse gives velocity, and a
zero-area function (``Ricker``, the default ``RickerInt``, ...) or ``dfile=``
gives no inferable quantity.
"""

import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from sim_vis_3d.geometry import Sw4Georef
from sim_vis_3d.store.api import Quantity

SSI_COMMANDS = ("ssioutput", "essioutput")
"""Command names SW4 accepts for 3D wavefield (``.ssi``) output."""


RUPTURE_COMMANDS = ("rupturehdf5", "rupture")
"""Command names of SW4's rupture sources."""

COMPRESSION_KEYS = (
    "zfp-rate",
    "zfp-precision",
    "zfp-accuracy",
    "zfp-reversible",
    "zlib",
    "szip",
    "sz",
)
"""``ssioutput`` options that turn on compression."""

STEP_TIME_FUNCTIONS = frozenset(
    {"GaussianInt", "Erf", "Ramp", "Brune", "BruneSmoothed", "Liu"}
)
"""Point-source time functions that tend to a constant: the solution is displacement."""

PULSE_TIME_FUNCTIONS = frozenset(
    {"Gaussian", "Triangle", "DBrune", "VerySmoothBump", "C6SmoothBump", "Dirac"}
)
"""Point-source time functions that are non-zero-area pulses: the solution is velocity."""

DEFAULT_TIME_FUNCTION = "RickerInt"
"""SW4's time function when a ``source`` command gives no ``type``."""


class SourceKind(StrEnum):
    """What drives an SW4 run, as far as the meaning of its solution goes."""

    RUPTURE = "rupture"
    """A rupture (slip-rate) source: the solution is velocity."""
    POINT_STEP = "point_step"
    """Point sources with step-like time functions: displacement."""
    POINT_PULSE = "point_pulse"
    """Point sources with unit-area pulse time functions: velocity."""
    UNKNOWN = "unknown"
    """No source, mixed kinds, or time functions of unknown meaning."""


@dataclass(frozen=True)
class SsiOutputSpec:
    """One ``ssioutput`` command."""

    file: str
    """The ``file=`` prefix; SW4 writes ``<fileio path>/<file>.ssi``."""
    dump_interval: int
    """Solver steps between frames (1 when ``dumpInterval`` is not given)."""
    compression: Mapping[str, str]
    """Compression options as written (e.g. ``{"zfp-accuracy": "1e-4"}``)."""
    precision: int = 8
    """Bytes per value: 4 (float32) or 8 (float64, SW4's default)."""


@dataclass(frozen=True)
class PrefilterSpec:
    """SW4's ``prefilter`` command: a Butterworth filter on source time functions."""

    fc1_hz: float | None
    """Low corner frequency (Hz) of a bandpass; None for a lowpass."""
    fc2_hz: float
    order: int
    """Number of poles of the analog prototype."""
    passes: int
    """1 (causal) or 2 (forwards then backwards: zero phase)."""
    kind: str
    """``"lowpass"`` or ``"bandpass"``."""


@dataclass(frozen=True)
class Sw4Case:
    """What an SW4 input file says about its wavefield output."""

    input_path: Path
    output_dir: Path
    """SW4's output directory (``fileio path=``, relative to the input file)."""
    georef: Sw4Georef
    h_m: float
    t_end_s: float
    ssi: tuple[SsiOutputSpec, ...]
    """The ``ssioutput`` commands, in file order."""
    prefilter: PrefilterSpec | None
    source_kind: SourceKind

    def ssi_spec_for(self, ssi_path: Path) -> SsiOutputSpec:
        """Find the ``ssioutput`` command whose ``file=`` prefix names an ``.ssi`` file.

        Raises
        ------
        ValueError
            If no command, or more than one, wrote a file of that name.
        """
        name = Path(ssi_path).name
        matches = [spec for spec in self.ssi if f"{Path(spec.file).name}.ssi" == name]
        if len(matches) != 1:
            written = ", ".join(f"{spec.file}.ssi" for spec in self.ssi) or "none"
            raise ValueError(
                f"{self.input_path} has {len(matches)} ssioutput commands writing"
                f" {name}; it writes: {written}."
            )
        return matches[0]

    def ssi_quantity(self) -> Quantity | None:
        """Return the physical quantity of SW4's solution, or None if unknown."""
        match self.source_kind:
            case SourceKind.RUPTURE | SourceKind.POINT_PULSE:
                return Quantity.VELOCITY
            case SourceKind.POINT_STEP:
                return Quantity.DISPLACEMENT
            case _:
                return None


def _ordered_commands(path: Path) -> list[tuple[str, dict[str, str]]]:
    commands = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, *parameters = shlex.split(line)
        commands.append(
            (name, dict(parameter.split("=", 1) for parameter in parameters))
        )
    return commands


def _grid_spacing(grid: Mapping[str, str], path: Path) -> float:
    if "h" in grid:
        return float(grid["h"])
    if "x" in grid and "nx" in grid:
        return float(grid["x"]) / (int(grid["nx"]) - 1)
    raise ValueError(f"{path}: the grid command sets neither h nor x and nx.")


def _ssi_spec(options: Mapping[str, str]) -> SsiOutputSpec:
    dump = int(options.get("dumpInterval", 1))
    return SsiOutputSpec(
        file=options.get("file", "ssioutput"),
        dump_interval=dump if dump > 0 else 1,
        compression={key: options[key] for key in COMPRESSION_KEYS if key in options},
        precision=int(options.get("precision", 8)),
    )


def _prefilter(options: Mapping[str, str]) -> PrefilterSpec:
    kind = options.get("type", "bandpass")
    if kind not in ("lowpass", "bandpass"):
        raise ValueError(f"SW4 prefilter type must be lowpass or bandpass, not {kind}.")
    return PrefilterSpec(
        fc1_hz=float(options.get("fc1", 0.1)) if kind == "bandpass" else None,
        fc2_hz=float(options.get("fc2", 1.0)),
        order=int(options.get("order", 2)),
        passes=int(options.get("passes", 2)),
        kind=kind,
    )


def _point_source_kind(options: Mapping[str, str]) -> SourceKind:
    if "dfile" in options:
        return SourceKind.UNKNOWN
    function = options.get("type", DEFAULT_TIME_FUNCTION)
    if function in STEP_TIME_FUNCTIONS:
        return SourceKind.POINT_STEP
    if function in PULSE_TIME_FUNCTIONS:
        return SourceKind.POINT_PULSE
    return SourceKind.UNKNOWN


def _source_kind(ordered: Sequence[tuple[str, dict[str, str]]]) -> SourceKind:
    """Return the kind shared by every source of the run, or UNKNOWN."""
    kinds = {SourceKind.RUPTURE for name, _ in ordered if name in RUPTURE_COMMANDS}
    kinds |= {_point_source_kind(p) for name, p in ordered if name == "source"}
    return kinds.pop() if len(kinds) == 1 else SourceKind.UNKNOWN


def read_case(path: Path) -> Sw4Case:
    """Read what an SW4 input file says about its wavefield output.

    Raises
    ------
    ValueError
        If the input has no ``grid`` command, a grid without a map origin, or
        no ``time t=`` (a duration given only as ``steps=`` needs the solver
        time step, which the input does not hold).
    """
    path = Path(path)
    ordered = _ordered_commands(path)
    commands: dict[str, list[dict[str, str]]] = {}
    for name, parameters in ordered:
        commands.setdefault(name, []).append(parameters)
    if "grid" not in commands:
        raise ValueError(f"{path} has no grid command.")
    grid = commands["grid"][0]
    h = _grid_spacing(grid, path)
    time = commands.get("time", [{}])[0]
    if "t" not in time:
        raise ValueError(f"{path}: the time command must give the duration as t=.")
    directory = path.parent
    fileio = commands.get("fileio", [{}])[0]
    prefilters = commands.get("prefilter", [])
    return Sw4Case(
        input_path=path,
        output_dir=directory / fileio.get("path", "."),
        georef=Sw4Georef.from_grid_command(grid),
        h_m=h,
        t_end_s=float(time["t"]),
        ssi=tuple(_ssi_spec(p) for name, p in ordered if name in SSI_COMMANDS),
        prefilter=_prefilter(prefilters[-1]) if prefilters else None,
        source_kind=_source_kind(ordered),
    )

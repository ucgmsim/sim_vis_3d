"""SW4 input files: the grid, time, ``ssioutput`` commands, prefilter and source.

The parser `parse_sw4_input` is vendored from ``shake_movie.sw4_images``
(ucgmsim/shake_movie). `read_case` interprets the commands the way SW4's
``parseInputFile.C`` does, with SW4's defaults:

- ``ssioutput`` (alias ``essioutput``): ``file=ssioutput``, ``precision=8``,
  ``bufferInterval=1`` (100 when compressing), the box ``xmin=0``,
  ``xmax``/``ymax`` = the domain, ``ymin=0``, and ``depth=0``. Without
  ``dumpInterval`` SW4 writes every step.
- ``prefilter``: ``type=bandpass``, ``fc1=0.1``, ``fc2=1.0``, ``order=2``,
  ``passes=2``. The last ``prefilter`` line wins.
- ``source``: ``type=RickerInt`` when no type is given.

Relative paths (``fileio path=``, rupture files) are taken relative to the
input file's directory, which is where SW4 is normally run from.

What SW4's solution means depends on its source (DESIGN.md §5.1). A rupture
(``rupture`` or ``rupturehdf5``) drives each subfault with its normalised
slip rate, so the solution SW4 calls displacement is ground velocity. A point
``source`` is classified by its time function g (``time_functions.C``):

- g tends to a constant (a step: ``GaussianInt``/``Erf``, ``Ramp``,
  ``Brune``, ``BruneSmoothed``, ``Liu``): the solution is displacement;
- g is a pulse with non-zero area (the derivative of a step: ``Gaussian``,
  ``Triangle``, ``DBrune``, ``VerySmoothBump``, ``C6SmoothBump``,
  ``Dirac``): the solution is velocity;
- g has zero area (``Ricker``, ``RickerInt``, the default, ``SmoothWave``,
  ``Sawtooth``, ``GaussianWindow``) or is a user file (``dfile=``): the
  solution is a higher derivative, or unknown, so no quantity is inferred.
"""

import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from sim_vis_3d.geometry import Sw4Georef
from sim_vis_3d.store.api import Quantity

SSI_COMMANDS = ("ssioutput", "essioutput")
"""Command names SW4 accepts for 3D wavefield (``.ssi``) output."""

RECEIVER_COMMANDS = ("rec", "sac")
"""Command names SW4 accepts for text and SAC receivers (``sac`` is WPP's)."""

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
"""Point-source time functions that tend to a constant: the solution is
displacement."""

PULSE_TIME_FUNCTIONS = frozenset(
    {"Gaussian", "Triangle", "DBrune", "VerySmoothBump", "C6SmoothBump", "Dirac"}
)
"""Point-source time functions that are pulses of non-zero area: the solution
is velocity."""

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
    buffer_interval: int | None
    """``bufferInterval`` as written, or None if not given (see
    `effective_buffer_interval`)."""
    window_m: tuple[float, float, float, float, float]
    """The requested box ``(xmin, xmax, ymin, ymax, depth)`` (m), with SW4's
    defaults and clamping to the domain."""
    compression: Mapping[str, str]
    """Compression options as written (e.g. ``{"zfp-accuracy": "1e-4"}``);
    empty if uncompressed."""
    precision: int = 8
    """Bytes per value: 4 (float32) or 8 (float64, SW4's default)."""

    @property
    def effective_buffer_interval(self) -> int:
        """The number of frames SW4 buffers per write.

        Returns
        -------
        int
            ``bufferInterval``, default 1, which SW4 replaces by 100 when
            compressing (``parseInputFile.C``). With compression it is the time
            edge of the ``.ssi`` chunks.
        """
        value = 1 if self.buffer_interval is None else self.buffer_interval
        if self.compression and value == 1:
            return 100
        return value


@dataclass(frozen=True)
class PrefilterSpec:
    """SW4's ``prefilter`` command: a Butterworth filter on source time functions."""

    fc1_hz: float | None
    """Low corner frequency (Hz) of a bandpass; None for a lowpass."""
    fc2_hz: float
    """High corner frequency (Hz)."""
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
    """The SW4 input file."""
    output_dir: Path
    """SW4's output directory (``fileio path=``, relative to the input file)."""
    georef: Sw4Georef
    """Where the grid sits on the Earth, from the ``grid`` command."""
    h_m: float
    """Grid spacing of the ``grid`` command (m)."""
    extent_m: tuple[float, float, float]
    """Domain extent along SW4 x, y, z (m)."""
    t_end_s: float
    """Simulated duration (s), from ``time t=``."""
    ssi: tuple[SsiOutputSpec, ...]
    """The ``ssioutput`` commands, in file order."""
    prefilter: PrefilterSpec | None
    """The source prefilter, or None if there is none."""
    source_kind: SourceKind
    """What drives the run (see the module docstring)."""
    rupture_file: Path | None
    """The first rupture source's file, or None."""
    has_topography: bool
    """Whether the input has a ``topography`` command (a curvilinear top grid)."""
    receivers: tuple[Mapping[str, str], ...] = field(default=())
    """The parameters of every ``rec``/``sac`` command, in file order."""

    def ssi_spec_for(self, ssi_path: Path) -> SsiOutputSpec:
        """Find the ``ssioutput`` command that wrote an ``.ssi`` file.

        Parameters
        ----------
        ssi_path : Path
            The ``.ssi`` file.

        Returns
        -------
        SsiOutputSpec
            The command whose ``file=`` prefix names the file.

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
        """Return the physical quantity of the solution SW4 writes (DESIGN.md §5.1).

        Returns
        -------
        Quantity or None
            Velocity for a rupture or pulse-like point sources, displacement
            for step-like point sources, None if unknown.
        """
        match self.source_kind:
            case SourceKind.RUPTURE | SourceKind.POINT_PULSE:
                return Quantity.VELOCITY
            case SourceKind.POINT_STEP:
                return Quantity.DISPLACEMENT
            case _:
                return None


def _ordered_commands(path: Path) -> list[tuple[str, dict[str, str]]]:
    """Every command of an SW4 input, in file order, with its parameters."""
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


def parse_sw4_input(path: Path) -> dict[str, list[dict[str, str]]]:
    """Read an SW4 input file into a map of command name to its occurrences.

    Vendored from ``shake_movie.sw4_images.parse_sw4_input``
    (ucgmsim/shake_movie).

    Parameters
    ----------
    path : Path
        The SW4 input file.

    Returns
    -------
    dict[str, list[dict[str, str]]]
        Each command's parameters, in file order, keyed by command name.
    """
    commands: dict[str, list[dict[str, str]]] = {}
    for name, parameters in _ordered_commands(path):
        commands.setdefault(name, []).append(parameters)
    return commands


def _occurrences(
    commands: Sequence[tuple[str, dict[str, str]]], names: Sequence[str]
) -> list[dict[str, str]]:
    """Every occurrence of any of these command names (aliases), in file order."""
    return [parameters for name, parameters in commands if name in names]


def _grid_spacing_and_extent(
    grid: Mapping[str, str], path: Path
) -> tuple[float, tuple[float, float, float]]:
    """The ``grid`` command's spacing and extent, from h or from n and the extent."""
    if "h" in grid:
        h = float(grid["h"])
    elif "x" in grid and "nx" in grid:
        h = float(grid["x"]) / (int(grid["nx"]) - 1)
    else:
        raise ValueError(f"{path}: the grid command sets neither h nor x and nx.")
    extent = []
    for axis in "xyz":
        if axis in grid:
            extent.append(float(grid[axis]))
        elif f"n{axis}" in grid:
            extent.append((int(grid[f"n{axis}"]) - 1) * h)
        else:
            raise ValueError(
                f"{path}: the grid command sets neither {axis} nor n{axis}."
            )
    return h, (extent[0], extent[1], extent[2])


def _ssi_spec(options: Mapping[str, str], extent: Sequence[float]) -> SsiOutputSpec:
    """An ``ssioutput`` command with SW4's defaults and clamping applied."""

    def clamped(key: str, default: float, top: float) -> float:
        """A box coordinate, clamped to [0, top] as SW4 does."""
        return min(max(float(options.get(key, default)), 0.0), top)

    x_max, y_max, z_max = extent
    dump = int(options.get("dumpInterval", 1))
    buffer = int(options["bufferInterval"]) if "bufferInterval" in options else None
    return SsiOutputSpec(
        file=options.get("file", "ssioutput"),
        dump_interval=dump if dump > 0 else 1,
        buffer_interval=buffer,
        window_m=(
            clamped("xmin", 0.0, x_max),
            clamped("xmax", x_max, x_max),
            clamped("ymin", 0.0, y_max),
            clamped("ymax", y_max, y_max),
            clamped("depth", 0.0, z_max),
        ),
        compression={key: options[key] for key in COMPRESSION_KEYS if key in options},
        precision=int(options.get("precision", 8)),
    )


def _prefilter(options: Mapping[str, str]) -> PrefilterSpec:
    """A ``prefilter`` command with SW4's defaults."""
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
    """Classify one point ``source`` command by its time function."""
    if "dfile" in options:
        return SourceKind.UNKNOWN
    function = options.get("type", DEFAULT_TIME_FUNCTION)
    if function in STEP_TIME_FUNCTIONS:
        return SourceKind.POINT_STEP
    if function in PULSE_TIME_FUNCTIONS:
        return SourceKind.POINT_PULSE
    return SourceKind.UNKNOWN


def _source_kind(ordered: Sequence[tuple[str, dict[str, str]]]) -> SourceKind:
    """The kind shared by every source of the run, or UNKNOWN."""
    kinds = {SourceKind.RUPTURE for _ in _occurrences(ordered, RUPTURE_COMMANDS)}
    kinds |= {
        _point_source_kind(options) for options in _occurrences(ordered, ("source",))
    }
    if len(kinds) == 1:
        return kinds.pop()
    return SourceKind.UNKNOWN


def read_case(path: Path) -> Sw4Case:
    """Read what an SW4 input file says about its wavefield output.

    Parameters
    ----------
    path : Path
        The SW4 input file.

    Returns
    -------
    Sw4Case
        The case.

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
    h, extent = _grid_spacing_and_extent(grid, path)
    time = commands.get("time", [{}])[0]
    if "t" not in time:
        raise ValueError(f"{path}: the time command must give the duration as t=.")
    directory = path.parent
    fileio = commands.get("fileio", [{}])[0]
    ruptures = _occurrences(ordered, RUPTURE_COMMANDS)
    prefilters = commands.get("prefilter", [])
    return Sw4Case(
        input_path=path,
        output_dir=directory / fileio.get("path", "."),
        georef=Sw4Georef.from_grid_command(grid),
        h_m=h,
        extent_m=extent,
        t_end_s=float(time["t"]),
        ssi=tuple(
            _ssi_spec(options, extent)
            for options in _occurrences(ordered, SSI_COMMANDS)
        ),
        prefilter=_prefilter(prefilters[-1]) if prefilters else None,
        source_kind=_source_kind(ordered),
        rupture_file=directory / ruptures[0]["file"]
        if ruptures and "file" in ruptures[0]
        else None,
        has_topography="topography" in commands,
        receivers=tuple(_occurrences(ordered, RECEIVER_COMMANDS)),
    )

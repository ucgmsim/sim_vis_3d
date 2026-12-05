"""Analytic fields for the fake SW4 case (DESIGN.md §20).

Everything here is a closed-form function of SW4 coordinates (x, y, z in m,
z down) and SW4 time (s), so tests can compare any reader, at any node, with
the exact value. The constants describe the fake case `fake_sw4` writes: every
dimension of the volume is distinct and the grid azimuth is not 0, so a
transposed or mirrored axis cannot pass unnoticed.

Two wavefields are offered:

- `velocity`: a decaying, tapered plane wave. SW4 writes this kind of field
  when it is driven by a slip-rate rupture (DESIGN.md §5.1): it dies out by
  the end of the record, and its time integral `displacement` keeps a static
  offset, which is the pattern check V1 accepts as velocity.
- `step_displacement`: a smooth step that keeps its final offset. SW4 writes
  this kind of field for a point source with a step-like time function, and V1
  must refuse it when it is declared as velocity.

The material (`vs`, `vp`, `rho`) varies along all three axes.
"""

import numpy as np
import numpy.typing as npt
from scipy import special

NT = 60
"""Number of frames in the fake `.ssi`."""
NI = 40
"""Nodes along SW4 x in the fake `.ssi`."""
NJ = 36
"""Nodes along SW4 y in the fake `.ssi`."""
NK = 20
"""Nodes along SW4 z (down) in the fake `.ssi`."""
H_M = 200.0
"""Grid spacing (m)."""
ORIGIN_M = (6000.0, 6000.0, 0.0)
"""SW4 (x, y, z) of `.ssi` node (0, 0, 0) (m)."""
AZIMUTH_DEG = 30.0
"""Grid azimuth: bearing of SW4's x axis, clockwise from north (degrees)."""
LON_LAT = (172.0, -43.5)
"""Longitude and latitude of SW4 (x, y) = (0, 0), the grid command's origin."""
SOLVER_DT_S = 0.025
"""SW4's time step (s)."""
DUMP_INTERVAL = 4
"""Solver steps between `.ssi` frames."""
FRAME_DT_S = DUMP_INTERVAL * SOLVER_DT_S
"""Time between frames (s)."""
T_END_S = NT * FRAME_DT_S
"""Simulated duration (s); the last frame is at this time."""
N_STEPS = round(T_END_S / SOLVER_DT_S)
"""Number of solver steps."""
DOMAIN_M = (20000.0, 20000.0, 10000.0)
"""Extent of SW4's whole domain along x, y, z (m)."""

AMPLITUDE_M_S = (0.01, 0.005, 0.0025)
"""Plane-wave amplitude of the x, y, z components (m/s)."""
FREQUENCY_HZ = 0.3
"""Plane-wave frequency (Hz)."""
SPEED_M_S = 2000.0
"""Plane-wave phase speed (m/s)."""
DECAY_M = 4000.0
"""e-folding depth of the amplitude (m)."""
PROPAGATION_DEG = 40.0
"""Propagation direction, from SW4's x axis towards its y axis (degrees)."""

STEP_DELAY_S = 1.0
"""Time at which the step of `step_displacement` passes `ORIGIN_M` (s)."""
STEP_SPEED_M_S = 6000.0
"""Speed at which the step of `step_displacement` sweeps the volume (m/s), fast
enough that it has passed every node well before the last frame."""
STEP_WIDTH_S = 0.5
"""Rise time scale of the step of `step_displacement` (s)."""

REFINEMENT_Z_M = 4000.0
"""Depth of the mesh-refinement interface in two-patch volimages (m)."""


def frame_times() -> npt.NDArray[np.float64]:
    """Return the time of every `.ssi` frame.

    Returns
    -------
    np.ndarray
        ``(NT,)`` times (s): frame n is at (n + 1) x dump interval x dt.
    """
    return (np.arange(NT, dtype=np.float64) + 1) * (DUMP_INTERVAL * SOLVER_DT_S)


def node_xyz(
    i: npt.ArrayLike, j: npt.ArrayLike, k: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the SW4 coordinates of `.ssi` nodes on a flat grid.

    Parameters
    ----------
    i, j, k : array-like
        Node indices along SW4 x, y and z.

    Returns
    -------
    x, y, z : np.ndarray
        SW4 coordinates (m).
    """
    x0, y0, z0 = ORIGIN_M
    return (
        x0 + H_M * np.asarray(i, dtype=np.float64),
        y0 + H_M * np.asarray(j, dtype=np.float64),
        z0 + H_M * np.asarray(k, dtype=np.float64),
    )


def _delay(x: npt.ArrayLike, y: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Plane-wave travel time from SW4 (0, 0) to (x, y) (s)."""
    phi = np.radians(PROPAGATION_DEG)
    return (
        np.asarray(x, dtype=np.float64) * np.cos(phi)
        + np.asarray(y, dtype=np.float64) * np.sin(phi)
    ) / SPEED_M_S


def _depth_factor(z: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Amplitude decay with depth."""
    return np.exp(-np.asarray(z, dtype=np.float64) / DECAY_M)


def taper(t: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Return the cosine taper that ends the plane wave.

    Parameters
    ----------
    t : array-like
        Time (s).

    Returns
    -------
    np.ndarray
        ``(1 + cos(pi t / T_END_S)) / 2``: 1 at t = 0, 0 at the last frame.
    """
    return 0.5 * (1.0 + np.cos(np.pi * np.asarray(t, dtype=np.float64) / T_END_S))


def velocity(
    t: npt.ArrayLike, x: npt.ArrayLike, y: npt.ArrayLike, z: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Evaluate the plane-wave velocity field.

    v_c = A_c sin(2 pi f (t - (x cos phi + y sin phi) / c)) exp(-z / L) w(t).

    Parameters
    ----------
    t, x, y, z : array-like
        Time (s) and SW4 coordinates (m), broadcast together.

    Returns
    -------
    np.ndarray
        ``(..., 3)`` velocity in SW4 components x, y, z (z down) (m/s).
    """
    t, x, y, z = np.broadcast_arrays(*(np.asarray(a, np.float64) for a in (t, x, y, z)))
    phase = 2 * np.pi * FREQUENCY_HZ * (t - _delay(x, y))
    shape = np.sin(phase) * _depth_factor(z) * taper(t)
    return shape[..., np.newaxis] * np.asarray(AMPLITUDE_M_S)


def _antiderivative(
    t: npt.NDArray[np.float64], delay: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """An antiderivative in t of sin(omega (t - delay)) (1 + cos(Omega t)) / 2."""
    omega = 2 * np.pi * FREQUENCY_HZ
    big = np.pi / T_END_S
    p = omega * delay
    return 0.5 * (
        -np.cos(omega * t - p) / omega
        - 0.5 * np.cos((omega + big) * t - p) / (omega + big)
        - 0.5 * np.cos((omega - big) * t - p) / (omega - big)
    )


def displacement(
    t: npt.ArrayLike, x: npt.ArrayLike, y: npt.ArrayLike, z: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Evaluate the exact time integral of `velocity` from t = 0.

    Parameters
    ----------
    t, x, y, z : array-like
        Time (s) and SW4 coordinates (m), broadcast together.

    Returns
    -------
    np.ndarray
        ``(..., 3)`` integral of `velocity` over [0, t] (m).
    """
    t, x, y, z = np.broadcast_arrays(*(np.asarray(a, np.float64) for a in (t, x, y, z)))
    delay = _delay(x, y)
    shape = (_antiderivative(t, delay) - _antiderivative(np.zeros_like(t), delay)) * (
        _depth_factor(z)
    )
    return shape[..., np.newaxis] * np.asarray(AMPLITUDE_M_S)


def step_displacement(
    t: npt.ArrayLike, x: npt.ArrayLike, y: npt.ArrayLike, z: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Evaluate a step-like displacement field that keeps a static offset.

    u_c = A_c' (1 + erf((t - t0 - delay) / tau)) / 2 exp(-z / L), with A' the
    plane-wave amplitudes read as metres, and the delay from `ORIGIN_M` along
    the plane wave's direction at `STEP_SPEED_M_S`.

    Parameters
    ----------
    t, x, y, z : array-like
        Time (s) and SW4 coordinates (m), broadcast together.

    Returns
    -------
    np.ndarray
        ``(..., 3)`` displacement in SW4 components (m).
    """
    t, x, y, z = np.broadcast_arrays(*(np.asarray(a, np.float64) for a in (t, x, y, z)))
    delay = (
        (_delay(x, y) - _delay(ORIGIN_M[0], ORIGIN_M[1])) * SPEED_M_S / STEP_SPEED_M_S
    )
    step = 0.5 * (1.0 + special.erf((t - STEP_DELAY_S - delay) / STEP_WIDTH_S))
    return (step * _depth_factor(z))[..., np.newaxis] * np.asarray(AMPLITUDE_M_S)


def vs(x: npt.ArrayLike, y: npt.ArrayLike, z: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Evaluate the S-wave speed.

    Parameters
    ----------
    x, y, z : array-like
        SW4 coordinates (m).

    Returns
    -------
    np.ndarray
        Vs (m/s), between about 450 and 3300.
    """
    x, y, z = (np.asarray(a, dtype=np.float64) for a in (x, y, z))
    return (
        600.0
        + 0.25 * z
        + 100.0 * np.sin(2 * np.pi * x / 7000.0)
        + 50.0 * np.cos(2 * np.pi * y / 9000.0)
    )


def vp(x: npt.ArrayLike, y: npt.ArrayLike, z: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Evaluate the P-wave speed.

    Parameters
    ----------
    x, y, z : array-like
        SW4 coordinates (m).

    Returns
    -------
    np.ndarray
        Vp (m/s).
    """
    return 1.9 * vs(x, y, z) + 300.0


def rho(
    x: npt.ArrayLike, y: npt.ArrayLike, z: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Evaluate the density.

    Parameters
    ----------
    x, y, z : array-like
        SW4 coordinates (m).

    Returns
    -------
    np.ndarray
        Density (kg/m^3).
    """
    return 1800.0 + 0.1 * vs(x, y, z)


def topography_z(x: npt.ArrayLike, y: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Evaluate the free surface of the topographic variant.

    Parameters
    ----------
    x, y : array-like
        SW4 coordinates (m).

    Returns
    -------
    np.ndarray
        SW4 z of the free surface (m, down, so negative above sea level): a
        Gaussian hill 300 m high centred at (10 km, 9 km).
    """
    x, y = (np.asarray(a, dtype=np.float64) for a in (x, y))
    return -300.0 * np.exp(-((x - 10000.0) ** 2 + (y - 9000.0) ** 2) / 3000.0**2)


def curvilinear_z(
    x: npt.ArrayLike, y: npt.ArrayLike, k: npt.ArrayLike, nk: int
) -> npt.NDArray[np.float64]:
    """Evaluate the z of a node of the curvilinear top grid.

    The grid is stretched linearly from the free surface (k = 0) to the
    refinement interface (k = nk - 1).

    Parameters
    ----------
    x, y : array-like
        SW4 coordinates (m).
    k : array-like
        Node index down the top grid, 0 at the surface.
    nk : int
        Number of nodes down the top grid.

    Returns
    -------
    np.ndarray
        SW4 z (m, down).
    """
    surface = topography_z(x, y)
    fraction = np.asarray(k, dtype=np.float64) / (nk - 1)
    return surface + fraction * (REFINEMENT_Z_M - surface)

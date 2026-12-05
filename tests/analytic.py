"""Closed-form fields of the fake SW4 case, in SW4 coordinates (m, z down) and time (s).

Every dimension is distinct and the azimuth is not 0, so a transposed or
mirrored axis cannot pass unnoticed.
"""

import functools

import numpy as np
import numpy.typing as npt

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


REFINEMENT_Z_M = 4000.0
"""Depth of the mesh-refinement interface in two-patch volimages (m)."""


def frame_times() -> npt.NDArray[np.float64]:
    """Return the time of every `.ssi` frame."""
    return (np.arange(NT, dtype=np.float64) + 1) * (DUMP_INTERVAL * SOLVER_DT_S)


def node_xyz(
    i: npt.ArrayLike, j: npt.ArrayLike, k: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the SW4 coordinates of `.ssi` nodes on a flat grid."""
    x0, y0, z0 = ORIGIN_M
    return (
        x0 + H_M * np.asarray(i, dtype=np.float64),
        y0 + H_M * np.asarray(j, dtype=np.float64),
        z0 + H_M * np.asarray(k, dtype=np.float64),
    )


def grid_xyz() -> tuple[
    npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]
]:
    """Return the (NI, NJ, NK) SW4 coordinates of every flat-grid node."""
    return node_xyz(*np.indices((NI, NJ, NK)))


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
    """Return the cosine taper that ends the plane wave."""
    return 0.5 * (1.0 + np.cos(np.pi * np.asarray(t, dtype=np.float64) / T_END_S))


def velocity(
    t: npt.ArrayLike, x: npt.ArrayLike, y: npt.ArrayLike, z: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Evaluate the plane-wave velocity field.

    v_c = A_c sin(2 pi f (t - (x cos phi + y sin phi) / c)) exp(-z / L) w(t).
    """
    t, x, y, z = np.broadcast_arrays(*(np.asarray(a, np.float64) for a in (t, x, y, z)))
    phase = 2 * np.pi * FREQUENCY_HZ * (t - _delay(x, y))
    shape = np.sin(phase) * _depth_factor(z) * taper(t)
    return shape[..., np.newaxis] * np.asarray(AMPLITUDE_M_S)


@functools.cache
def magnitude() -> npt.NDArray[np.float32]:
    """The fake ``.ssi``'s (NT, NI, NJ, NK) float32 magnitude, summed in the writer's order."""
    v = velocity(frame_times()[:, None, None, None], *grid_xyz()).astype(np.float32)
    squares = v[..., 0] * v[..., 0]
    squares += v[..., 1] * v[..., 1]
    squares += v[..., 2] * v[..., 2]
    out = np.sqrt(squares)
    out.flags.writeable = False
    return out


def vs(x: npt.ArrayLike, y: npt.ArrayLike, z: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Evaluate the S-wave speed."""
    x, y, z = (np.asarray(a, dtype=np.float64) for a in (x, y, z))
    return (
        600.0
        + 0.25 * z
        + 100.0 * np.sin(2 * np.pi * x / 7000.0)
        + 50.0 * np.cos(2 * np.pi * y / 9000.0)
    )


def vp(x: npt.ArrayLike, y: npt.ArrayLike, z: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Evaluate the P-wave speed."""
    return 1.9 * vs(x, y, z) + 300.0


def rho(
    x: npt.ArrayLike, y: npt.ArrayLike, z: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Evaluate the density."""
    return 1800.0 + 0.1 * vs(x, y, z)


def topography_z(x: npt.ArrayLike, y: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Evaluate the free surface of the topographic variant."""
    x, y = (np.asarray(a, dtype=np.float64) for a in (x, y))
    return -300.0 * np.exp(-((x - 10000.0) ** 2 + (y - 9000.0) ** 2) / 3000.0**2)


def curvilinear_z(
    x: npt.ArrayLike, y: npt.ArrayLike, k: npt.ArrayLike, nk: int
) -> npt.NDArray[np.float64]:
    """Evaluate the z of a node of the curvilinear top grid.

    The grid is stretched linearly from the free surface (k = 0) to the
    refinement interface (k = nk - 1).
    """
    surface = topography_z(x, y)
    fraction = np.asarray(k, dtype=np.float64) / (nk - 1)
    return surface + fraction * (REFINEMENT_Z_M - surface)

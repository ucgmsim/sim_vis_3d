"""SW4 USGS text receivers (``rec ... usgsformat=1``), for verification.

``TimeSeries::write_usgs_format`` writes ``#`` header lines, then one line
per recorded step: the time and three components. With SW4's default
``nsew=0`` the components are SW4's x, y and z (z down) and the header names
them ``X``, ``Y`` and ``Z``; with ``nsew=1`` they are east, north and up,
rotated by the local geographic north at the station, which cannot be undone
from the file. Only the x, y, z form is read here.

The column names say ``displacement`` or ``velocity`` after the receiver's
``variables=`` setting, but hold SW4's solution u or its time derivative, so
their physical meaning depends on the source (DESIGN.md §5.1): with a rupture
source a ``displacement`` receiver records velocity.
"""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

XYZ_COLUMNS = ("X", "Y", "Z")
"""First word of SW4's column names for x, y, z components."""


def read_usgs(path: Path) -> NDArray[np.float64]:
    """Read an SW4 USGS text receiver file in SW4's x, y, z components.

    Parameters
    ----------
    path : Path
        The receiver file.

    Returns
    -------
    NDArray[np.float64]
        ``(n, 4)``: time (s), then SW4 x (along the azimuth, about north), y
        (about east) and z (down) components.

    Raises
    ------
    ValueError
        If the file is not in x, y, z components (``nsew=1``) or does not hold
        four columns.
    """
    path = Path(path)
    columns: dict[int, str] = {}
    with path.open() as handle:
        for line in handle:
            if not line.startswith("#"):
                break
            text = line[1:].strip()
            if text.startswith("Column "):
                number, _, name = text[len("Column ") :].partition(":")
                columns[int(number)] = name.strip()
    names = [columns.get(n, "") for n in (2, 3, 4)]
    if len(columns) != 4 or [name.split(" ", 1)[0] for name in names] != list(
        XYZ_COLUMNS
    ):
        raise ValueError(
            f"{path} is not an SW4 receiver in x, y, z components (columns:"
            f" {list(columns.values())}). Write it with nsew=0, SW4's default."
        )
    data = np.loadtxt(path, comments="#", dtype=np.float64, ndmin=2)
    if data.shape[1] != 4:
        raise ValueError(f"{path} has {data.shape[1]} columns, not 4.")
    return data

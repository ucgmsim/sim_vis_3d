"""The scene store (``*.svs.h5``): its format, Python interface and writers.

- `sim_vis_3d.store.format`: dataset paths, attribute names, units, version.
- `sim_vis_3d.store.api`: the frozen dataclasses and `VolumeStore` protocol.
- ``store.viewstore``, ``store.ssi_store``, ``store.prepare``: implementations.
"""

from sim_vis_3d.store.api import (
    Component,
    Quantity,
    RuptureProducts,
    SegmentQuads,
    StoreMeta,
    VolumeStore,
)

__all__ = [
    "Component",
    "Quantity",
    "RuptureProducts",
    "SegmentQuads",
    "StoreMeta",
    "VolumeStore",
]

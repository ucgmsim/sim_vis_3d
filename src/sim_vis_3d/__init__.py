"""A 3D viewer for SW4 earthquake simulations: the Python store writer and reader.

``prepare`` writes a self-contained scene store (``*.svs.h5``, see
`sim_vis_3d.store.format`) that the separate Rust viewer reads.
"""

import importlib


def main() -> None:
    """Run the ``sim-vis-3d`` command line (imported lazily, to keep imports cheap)."""
    cli = importlib.import_module("sim_vis_3d.cli")
    cli.app()

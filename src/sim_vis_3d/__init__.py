"""A 3D viewer for SW4 earthquake simulations.

A one-off ``prepare`` step writes a self-contained scene store (``*.svs.h5``,
see `sim_vis_3d.store.format`). This package is the front-end-neutral core: it
writes and reads the store, and its geometry (`sim_vis_3d.geometry`) and
colour (`sim_vis_3d.colour`) formulas are the reference for viewers. The viewer
is a separate Rust application that reads the scene store.
"""

import importlib


def main() -> None:
    """Run the ``sim-vis-3d`` command line.

    The CLI module is imported only when the command runs, so importing the
    package stays cheap and does not pull in typer or rerun.
    """
    cli = importlib.import_module("sim_vis_3d.cli")
    cli.app()

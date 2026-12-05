"""Readers of SW4's input and output files (DESIGN.md §9).

- `sim_vis_3d.sw4.case`: the input file (grid, time, ``ssioutput``,
  prefilter, source kind, receivers).
- `sim_vis_3d.sw4.ssi`: ``ssioutput`` wavefield files (``*.ssi``).
- `sim_vis_3d.sw4.volimage`: volume images (``*.3Dimg``), for the material.
- `sim_vis_3d.sw4.receivers`: USGS text receivers, for verification.
- `sim_vis_3d.sw4.filter`: SW4's source prefilter, replicated.
"""

# ssioutput cost projection: production run 2013p543824 (1 Hz, topography)

Run: 11957 steps of dt = 0.0134259872 s, 160.535 s simulated; 384 ranks x 4 threads on 8 nodes; SW4 wall 14802 s = 4.11 h = 6316 core-h (32.9 node-h). Its own output (47,647 receivers + surface images) costs 182 s per rank (1.2 %).

## Grids (SW4 log)

| grid | h (m) | Nx x Ny x Nz | points | type | z (m) |
|---|---|---|---|---|---|
| g3 | 100 | 6521 x 3081 x 35 | 7.032e+08 | curvilinear | 0-3000 |
| g2 | 200 | 3261 x 1541 x 33 | 1.658e+08 | curvilinear | 3000-8550 |
| g1 | 200 | 3261 x 1541 x 83 | 4.171e+08 | Cartesian | 8550-24950 |
| g0 | 400 | 1631 x 771 x 104 | 1.308e+08 | Cartesian | 24950-66150 |

ssioutput covers g3 only. Interior (12 km sponge removed): 6281 x 2841 x 35 = 6.246e+08 points. dt does not divide 0.1 s: dumpInterval=7 gives 0.0940 s, 8 gives 0.1074 s (no extra compute); forcing exactly 0.1 s needs dt = 0.0125 s, i.e. +7.4 % time steps (~467 core-h), which is not worth it for a display product.

## Transient .ssi size (3 components, float32; + 'z coordinates' once, uncompressed)

| window | frames | raw float32 | zfp-accuracy 1e-3*PGV | zfp-accuracy 1e-2*PGV | zfp-accuracy 3e-2*PGV | zfp-accuracy 1e-1*PGV | zfp-precision 10 |
|---|---|---|---|---|---|---|---|
| g3 whole (incl. sponge), 0-3 km | dumpInterval=8 (0.1074 s): 1494 | 12.6 TB | 465 GB | 210 GB | 157 GB | 85 GB | 274 GB |
| g3 whole (incl. sponge), 0-3 km | dumpInterval=15 (0.201 s): 797 | 6.73 TB | 249 GB | 113 GB | 85.1 GB | 46.7 GB | 147 GB |
| g3 interior, 0-3 km (depth=3000) | dumpInterval=8 (0.1074 s): 1494 | 11.2 TB | 413 GB | 187 GB | 139 GB | 75.5 GB | 243 GB |
| g3 interior, 0-3 km (depth=3000) | dumpInterval=15 (0.201 s): 797 | 5.98 TB | 221 GB | 101 GB | 75.6 GB | 41.4 GB | 131 GB |
| g3 interior, 0-2 km (depth=2000) | dumpInterval=8 (0.1074 s): 1494 | 6.72 TB | 248 GB | 112 GB | 83.7 GB | 45.3 GB | 146 GB |
| g3 interior, 0-2 km (depth=2000) | dumpInterval=15 (0.201 s): 797 | 3.59 TB | 133 GB | 60.5 GB | 45.3 GB | 24.9 GB | 78.6 GB |
| g3 interior, 0-1 km (depth=1000) | dumpInterval=8 (0.1074 s): 1494 | 3.52 TB | 130 GB | 58.7 GB | 43.8 GB | 23.7 GB | 76.5 GB |
| g3 interior, 0-1 km (depth=1000) | dumpInterval=15 (0.201 s): 797 | 1.88 TB | 69.6 GB | 31.7 GB | 23.8 GB | 13 GB | 41.2 GB |

Ratios: raw float32 1.0, zfp-accuracy 1e-3*PGV 27.3, zfp-accuracy 1e-2*PGV 60.8, zfp-accuracy 3e-2*PGV 81.7, zfp-accuracy 1e-1*PGV 153.4, zfp-precision 10 46.5 (measured on the test case's velocity volume; tolerances relative to the volume's peak velocity).

## Added SW4 wall time and core-hours

Measured per-value cost of the `essi` timer (copy to buffer + ZFP encode + collective HDF5 write) on the test case (8 ranks, local NVMe), scaled to the values each production rank owns. The collective write to a parallel file system is not measured here; at these compressed sizes (tens to hundreds of MB per frame) it should be small, but check on the first production run.

| setting | test: us per value per rank | window | frames | added wall (s) | % of run | core-h |
|---|---|---|---|---|---|---|
| none | 0.000 | g3 interior, 0-3 km (depth=3000) | 1494 | 0 | 0.0 | 0 |
| none | 0.000 | g3 interior, 0-1 km (depth=1000) | 1494 | 0 | 0.0 | 0 |
| ref | 0.056 | g3 interior, 0-3 km (depth=3000) | 1494 | 411 | 2.8 | 175 |
| ref | 0.056 | g3 interior, 0-1 km (depth=1000) | 1494 | 129 | 0.9 | 55 |
| zfp | 0.093 | g3 interior, 0-3 km (depth=3000) | 1494 | 677 | 4.6 | 289 |
| zfp | 0.093 | g3 interior, 0-1 km (depth=1000) | 1494 | 213 | 1.4 | 91 |
| zfpchunk32 | 0.559 | g3 interior, 0-3 km (depth=3000) | 1494 | 4073 | 27.5 | 1738 |
| zfpchunk32 | 0.559 | g3 interior, 0-1 km (depth=1000) | 1494 | 1280 | 8.6 | 546 |
| zfpchunk16 | 0.194 | g3 interior, 0-3 km (depth=3000) | 1494 | 1415 | 9.6 | 604 |
| zfpchunk16 | 0.194 | g3 interior, 0-1 km (depth=1000) | 1494 | 445 | 3.0 | 190 |


# Geographic context tables

National tables that `sim_vis_3d.context` projects into a store's `/context`
group (`sim-vis-3d context STORE`, or `prepare --context`). Built by
`scripts/build_context_data.py`; `sources.json` carries the same source list
into every store so the viewer can show attribution. Total about 3.6 MB.

| File | Content | Source | Licence | Retrieved |
| --- | --- | --- | --- | --- |
| `places.csv` | 2101 places: name, OSM place class, lon, lat, population (-1 unknown); sorted by population, untagged places ranked by class | OpenStreetMap `place=city\|town\|village\|hamlet` nodes in NZ, Overpass API | ODbL 1.0, (c) OpenStreetMap contributors | 2026-12-05 |
| `stations.csv` | 582 stations: network, code, lon, lat, start date; networks NZ and IU, open on 2026-12-05 | GeoNet FDSN station service (`level=station&format=text`) | CC BY 4.0, GeoNet | 2026-12-05 |
| `lines_coast.npz` | 1878 coastline rings, simplified to 40 m (rings under 4 vertices after that dropped) | LINZ NZ Coastlines and Islands Polygons (Topo 1:150k), layer 1153, the `NZ.gmt` copy shake_movie caches | CC BY 3.0 NZ, LINZ | 2026-10-22 (cached copy) |
| `lines_lake.npz` | 808 lake rings (lakes of 0.25 km^2 or more), simplified to 20 m | LINZ NZ Lake Polygons (Topo 1:50k), layer 50293, via shake_movie's `nz_lakes.wkb.gz` | CC BY 4.0, LINZ | 2026-11-20 |
| `lines_river.npz` | 5122 rings of wide rivers (pieces of 0.1 km^2 or more), simplified to 30 m | LINZ NZ River Polygons (Topo 1:50k), layer 50328, via shake_movie's `nz_rivers.wkb.gz` | CC BY 4.0, LINZ | 2026-11-20 |
| `lines_road.npz` | 832 state-highway lines, simplified to 20 m | LINZ NZ Road Centrelines (Topo 1:50k), layer 50329, `hway_num` set, via shake_movie's `nz_highways.wkb.gz` | CC BY 4.0, LINZ | 2026-11-20 |
| `basins.geojson` | GeoJSON FeatureCollection in lon/lat (5 decimals), one feature per ring (`Polygon`; holes are rings of their own) with property `name`: 71 rings of the 46 basins of NZCVM model version 2.09, named without the version suffix (e.g. `Wanaka`, `Wakatipu`, `Canterbury`), simplified to 25 m | `ucgmsim/nzcvm_data` at e8171d6 (`regional/*/*_outline_WGS84.geojson`, picked through `nzcvm_registry.yaml` and `velocity_modelling/model_versions/2p09.yaml`) | MIT, ucgmsim/nzcvm_data | 2026-12-05 |

Line tables (`np.load(..., allow_pickle=False)`): `lonlat_e7` (P, 2) int32
degrees x 1e7; `offsets` (n + 1,) uint32; `closed` (n,) uint8; `name_utf8`
uint8 and `name_offsets` (n + 1,) uint32 (names empty). `basins.geojson`
carries its source, `nzcvm_data` commit and licence in its top-level
`properties`.

Notes:

- Natural Earth was not used: its populated places lack the small settlements
  (Makarora, Glenorchy) and its 10 m lakes are too coarse at 200 m.
- The LINZ Gazetteer would be the authoritative name source but has no
  population for label priority; OSM matches shake_movie's `nz_places.csv`
  (the same OSM extract, extended here to hamlets and untagged villages).
- Lake and river names are not in shake_movie's WKB copies, so those features
  are unnamed.
- The runs were built from NZCVM data; version 2.09 is assumed (the RCH README
  names the `TeAnau`, `Wakatipu`, `Wanaka` basins, all in 2.09).
- Basin outlines come only from `basins.geojson`; a store no NZCVM basin
  reaches gets none (`--no-basins` leaves them out everywhere).

Rebuild (downloads go to `.scratch/context-cache/raw/`, parsed as data only):

```sh
scripts/build_context_data.py --fetch \
    --shake-movie ~/src/shake_movie/shake_movie \
    --coast-gmt ~/.cache/shake_movie/NZ.gmt \
    --nzcvm-data ~/src/nzcvm_data \
    --model-version ~/src/velocity_modelling/velocity_modelling/model_versions/2p09.yaml
```

# External inputs used by `scripts/revision/`

Both files are copied verbatim (or as a subset) from the upstream model-training repository,
[Multi-Horizon-Urban-Growth-Prediction](https://github.com/rohanbalixz/Multi-Horizon-Urban-Growth-Prediction),
which trained the CNN, U-Net and ConvLSTM evaluated in this study.

| File | Source in upstream repo | What it is |
|---|---|---|
| `val_tile_indices.json` | `results/metrics/val_tile_indices.json` | The 821 CONUS tiles `[i, j]` (250 m grid, EPSG:5070, stride 64 px) in the held-out spatial blocks (`block_id % 5 == 0`, 1280-px blocks). Every other CONUS tile on the grid with 2015 built-up mean > 0.01 was a training tile. |
| `upstream_heldout_pertile_fom.json` | subset of `results/metrics/pertile_fom_statistics.json` | Per-tile FoM (t = 0.01) of the seed-42 CNN / U-Net / ConvLSTM on all 821 held-out tiles, in the order of `val_tile_indices.json`. |

They are used only to classify the 500 CONUS reference tiles as model-training vs held-out
and to report the source performance level on the full held-out set.

`conus_reference_tile_country.json` is derived here, not upstream: `scripts/revision/tile_country.py`
intersects each of the 500 CONUS reference tiles with Natural Earth 1:50m admin-0 boundaries (v5.1.2)
and records its share of land in the US, Canada and Mexico and the majority country.

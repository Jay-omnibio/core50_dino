# Shipped artifacts

These files are **included in the repo** so you can run inference without rebuilding prototypes.

## `prototypes/`

| File | Description |
|------|-------------|
| `dino_dino_small_s8_full.npz` | 50 object prototypes (DINO-small, full frame, session 8 train) |
| `dino_dino_small_cat10_s8_full.npz` | 10 category prototypes |

Matching `.json` sidecars list object/category names and build metadata.

## `sample/`

| File | Description |
|------|-------------|
| `s7_o10_dino_demo.mp4` | One full CORe50 object video with DINO labels @ 1 Hz |
| `frames_s7_o10/` | 8 PNG frames (session 7, object 10 = mobile_phone) for `predict_image.py` |
| `full_video_summary_s7_cat10.json` | Reference metrics from a 50-video category run |

## `category_cache/`

| File | Description |
|------|-------------|
| `s7_moondream_categories.jsonl` | Prior Stage-1 category preds for **cached cascade** subclass eval |

Used by `evaluate_subclass_only.py --category-source cached`. Categories came from Moondream in the parent project; this repo only runs DINO for Stage 2.

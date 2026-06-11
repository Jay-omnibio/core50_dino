# core50_dino

End-to-end **DINOv2 prototype matching** for [CORe50](https://vlomonaco.github.io/core50/): 10-way **category** + 5-way **subclass** (instance), no training required at inference time.

**Shipped in this repo:** pretrained prototype galleries, sample frames, one demo video, and category cache for cascade eval — clone and run.

---

## Quick start (no CORe50 download)

```bash
git clone <your-repo-url> core50_dino && cd core50_dino
bash scripts/setup.sh
bash scripts/verify.sh
```

Predict on bundled sample frames (object 10 = `mobile_phone`):

```bash
source .venv/bin/activate
python predict_image.py --vote
# or
bash scripts/run_demo_predict.sh
```

Watch the bundled demo video: `artifacts/sample/s7_o10_dino_demo.mp4`

---

## What’s in the box

```
core50_dino/
├── artifacts/
│   ├── prototypes/          # 50-object + 10-category .npz (USE THESE)
│   ├── sample/              # demo MP4 + 8 PNG frames
│   └── category_cache/      # Stage-1 categories for cascade eval
├── core50_dino/             # Python package
├── predict_image.py         # inference on any image/folder
├── evaluate_*.py            # CORe50 benchmark scripts
├── render_full_videos_dino.py
└── scripts/                 # setup, verify, batch runners
```

See `artifacts/README.md` for file details.

---

## Setup (full)

```bash
bash scripts/setup.sh
```

Creates `.venv`, installs deps, `pip install -e .`.

Optional `.env`:

```bash
CORE50_DATA_ROOT=/path/to/core50
```

Only needed for **full CORe50 eval** or rendering new videos. `predict_image.py` works without it.

**First run** downloads `facebook/dinov2-small` from Hugging Face (~90 MB).

---

## Commands

### 1. Single image / folder (no dataset)

```bash
python predict_image.py path/to/image.png
python predict_image.py path/to/folder/ --vote    # majority vote
python predict_image.py                            # default: bundled sample frames
```

### 2. Subclass eval on CORe50 clips

```bash
export CORE50_DATA_ROOT=/path/to/core50

# Oracle (ground-truth category) — measures subclass only
python evaluate_subclass_only.py \
  --category-source oracle \
  --methods proto,proto_vote \
  --vote-pattern wide \
  --test-session 7

# Realistic cascade (uses shipped category cache)
python evaluate_subclass_only.py \
  --category-source cached \
  --methods proto,proto_vote \
  --vote-pattern wide \
  --test-session 7
```

Quick smoke (5 clips):

```bash
python evaluate_subclass_only.py --category-source oracle --max-clips 5 --test-session 7
```

Batch runner:

```bash
bash scripts/run_eval_dino_only.sh
```

### 3. DINO 10-way category eval

```bash
python evaluate_dino_category.py --test-session 7 --vote-frames 3 --vote-pattern wide
```

### 4. Full-video render @ 1 Hz (5-frame vote)

Needs `CORE50_DATA_ROOT`.

```bash
# One object (reproduces demo-style video)
bash scripts/run_demo_one_video.sh

# 50 videos — category only
bash scripts/run_dino_full_videos.sh category

# 100 videos — hierarchical (cat → subclass)
bash scripts/run_dino_full_videos_hier.sh
```

Outputs: `outputs/full_videos_dino/` — `summary.json`, `per_second.csv`, MP4s.

### 5. Rebuild prototypes (optional)

If you have CORe50 train sessions and want fresh galleries:

```bash
export CORE50_DATA_ROOT=/path/to/core50
bash scripts/build_prototypes.sh
```

Writes to `outputs/prototypes/` (does not overwrite `artifacts/`).

---

## How it works

1. **Offline:** embed reference images with DINO-small → save prototype vectors (`.npz` in `artifacts/prototypes/`).
2. **Inference:** embed query frame → cosine nearest neighbor.
3. **Category first** (10-way), then **subclass** (5 objects in that category).
4. **Voting:** multiple frames → majority vote (clips or 1 Hz full video).

Docs: `docs/DINO_SUBCLASS_EXPLAINED.md`, `docs/DINO_VOTING_EXPERIMENTS.md`, `docs/PIPELINE_FLOWCHARTS.md`

---

## Reference accuracy

| Eval | Result |
|------|--------|
| Subclass oracle vote-3 wide (s7 clips) | 88.0% |
| Subclass oracle t16 vote-4 (all test sessions) | 90.0% |
| DINO category vote wide (s7 clips) | 92.9% |
| Full video hierarchical object (100 vids @ 1 Hz) | 90.1% |

Full write-up: `docs/SENIOR_RESULTS_SUMMARY.md`

---

## Requirements

- Python 3.10+
- CUDA GPU recommended (CPU works, slower)
- CORe50 dataset only for benchmark / video render scripts

---

## License

MIT — see `LICENSE`.

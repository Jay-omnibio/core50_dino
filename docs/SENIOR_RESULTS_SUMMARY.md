# CORe50 hierarchical classification — results summary (for review)

**Date:** 2026-06-10  
**Dataset:** CORe50 session 7 (main benchmark); sessions 3, 7, 10 where noted  
**Full numbers:** [`RESULTS_AND_DECISIONS.md`](RESULTS_AND_DECISIONS.md)

---

## What we built

```
Video / frame (128×128, full image, no bbox crop)
  → Stage 1: CATEGORY (10 classes)     Moondream ~92%  [production]
  → Stage 2: SUBCLASS (5 instances)  DINO prototypes ~82% end-to-end  [production]
```

**Alternative (all-DINO, fast):** DINO 10-way category + DINO 5-way subclass — tested on full videos.

---

## Headline numbers (benchmark clips)

| What | Method | Accuracy | Notes |
|------|--------|----------|-------|
| **End-to-end object** | Moondream cat + DINO subclass vote-3 | **82.2%** | 1850 clips, session 7, realistic |
| Category only | Moondream 10-way | **91.8%** | Stage 1 |
| Subclass only (category given) | DINO vote-3, no bbox | **88.0%** | Oracle upper bound, s7 |
| Subclass only (all sessions) | DINO t16 vote-4, oracle | **90.0%** | Best clip config, s3+s7+s10 |
| Category only | DINO 10-way vote | **92.9%** | Clip eval; optional fast Stage 1 |

**Why ~82% cascade but ~88–90% oracle subclass?** Wrong category (~8% of clips) forces wrong 5-way bucket. When category is correct, instance matching is ~89%.

---

## Full-video demo (DINO only, 1 prediction / second, 5-frame vote)

Each video = one object; label updated every **1 second**.

### Path 1 — DINO category (50 videos, session 7)

| Metric | Accuracy |
|--------|----------|
| Category @ 1 Hz | **95.8%** |

Merged: `outputs/full_videos_dino/s7_cat10_k100/all_dino_merged.mp4`

### Path 2 — DINO category + subclass (100 videos total)

| Batch | Videos | Object (subclass) | Category |
|-------|--------|-------------------|----------|
| Session 7 | 50 | **90.2%** | 95.8% |
| Sessions 3 + 10 | 50 | **90.0%** | 98.2% |
| **Combined** | 100 | **90.1%** | **97.0%** |

Merged videos:
- `outputs/full_videos_dino/s7_hier50_batchA/all_dino_merged_s7_50.mp4`
- `outputs/full_videos_dino/s3s10_hier50_batchB/all_dino_merged_s3s10_50.mp4`

---

## What we dropped

DINO bbox (~62%), MobileNet/YOLO50 heads, Moondream 2-query subclass (~19%), ensemble (no gain), temporal training (too slow).

---

## Production recommendation

| Stage | Choice |
|-------|--------|
| Category | **Moondream** (~92% clips) |
| Subclass | **DINO-small, no bbox, vote-3** (~82% end-to-end) |
| Optional | DINO 10-way for fast category; t16 vote-4 for best subclass if latency allows |

---

## Supporting docs

| Document | Purpose |
|----------|---------|
| [`PIPELINE_FLOWCHARTS.md`](PIPELINE_FLOWCHARTS.md) | **Mermaid flowcharts** (pipeline, eval, decisions) |
| [`RESULTS_AND_DECISIONS.md`](RESULTS_AND_DECISIONS.md) | **Master score table** (all models) |
| [`DINO_VOTING_EXPERIMENTS.md`](DINO_VOTING_EXPERIMENTS.md) | Frame-voting ablation (+1–2% steps) |
| [`DINO_SCORE_PLOT_ANALYSIS.md`](DINO_SCORE_PLOT_ANALYSIS.md) | Error analysis from score plots |
| [`DINO_SUBCLASS_EXPLAINED.md`](DINO_SUBCLASS_EXPLAINED.md) | How DINO subclass works (Q&A) |

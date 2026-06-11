# CORe50 hierarchical classification — results summary (for review)

**Date:** 2026-06-10  
**Dataset:** CORe50 session 7 (main benchmark); sessions 3, 7, 10 where noted  
**Full numbers:** [`RESULTS_AND_DECISIONS.md`](RESULTS_AND_DECISIONS.md)

---

## 1. Results — normal benchmark (clip eval)

Standard eval: **1850 mixed clips**, session 7, 8 frames per clip. This is the **realistic deployment** number.

| What | Method | Accuracy | Notes |
|------|--------|----------|-------|
| **End-to-end object** | Moondream cat + DINO subclass vote-3 | **82.2%** | **Production** |
| Category only | Moondream 10-way | **91.8%** | Stage 1 |
| Subclass only (category given) | DINO vote-3 wide, no bbox | **88.0%** | Oracle upper bound, s7 |
| Subclass only (all test sessions) | DINO t16 vote-4, oracle | **90.0%** | Best clip subclass config |
| Category only | DINO 10-way vote wide | **92.9%** | Optional fast Stage 1 |

**Why ~82% cascade but ~88–90% oracle subclass?** Wrong category (~8% of clips) forces wrong 5-way bucket. When category is correct, instance matching is ~89%.

### Error split (cascade, 1850 clips)

| Outcome | % |
|---------|---|
| Correct object | **82%** |
| Wrong subclass (category was right) | 10% |
| Wrong category | 8% |

### Production recommendation

| Stage | Choice |
|-------|--------|
| Category | **Moondream** (~92% clips) |
| Subclass | **DINO-small, no bbox, vote-3** (~82% end-to-end) |

### What we dropped

DINO bbox (~62%), MobileNet/YOLO50 heads, Moondream 2-query subclass (~19%), ensemble (no gain), temporal training (too slow).

---

## 2. Pipeline diagrams

Use these when explaining **how** the system works. Full set (8 diagrams): [`PIPELINE_FLOWCHARTS.md`](PIPELINE_FLOWCHARTS.md).

### 2a. Production pipeline (clip benchmark)

```mermaid
flowchart TD
    A["Input: 128×128 frame<br/>full image, no bbox"] --> B["Stage 1 — Category<br/>10 classes"]
    B --> C{"Moondream 10-way<br/>~91.8%"}
    C --> D["Predicted category"]
    D --> E["Stage 2 — Subclass<br/>5 instances in category"]
    E --> F["DINO-small → prototype gallery"]
    F --> G["Vote 3 frames wide 2,4,6"]
    G --> H["Final object label<br/>~82.2% end-to-end"]

    style C fill:#c8e6c9
    style H fill:#c8e6c9
```

### 2b. Evaluation paths (two ways we measure)

```mermaid
flowchart TD
    START["CORe50 eval"] --> P1["Clip benchmark<br/>1850 mixed clips"]
    START --> P2["Full-video demo<br/>1 Hz, 5-frame vote"]

    P1 --> P1A["Moondream → DINO cascade<br/>82.2%"]
    P1 --> P1B["Oracle subclass<br/>88–90%"]

    P2 --> P2A["DINO category @ 1s<br/>95.8%"]
    P2 --> P2B["DINO hierarchical @ 1s<br/>90.1% object"]

    style P1A fill:#c8e6c9
    style P2B fill:#c8e6c9
```

### 2c. Model decision tree (what we kept)

```mermaid
flowchart TD
    S1["Stage 1: category"] --> M1["Moondream ✓ PRODUCTION ~92%"]
    S1 --> M2["DINO 10-way vote ✓ optional ~93%"]

    M1 --> S2["Stage 2: subclass"]
    M2 --> S2

    S2 --> D1["DINO no-bbox vote-3 ✓ PRODUCTION ~82%"]
    S2 --> X1["DINO + bbox ✗ REMOVED"]
    S2 --> X2["Moondream 2-query ✗ REMOVED"]

    style M1 fill:#c8e6c9
    style D1 fill:#c8e6c9
    style X1 fill:#ffcdd2
    style X2 fill:#ffcdd2
```

---

## 3. Full-video @ 1 second — pipeline and results

Demo eval: one object per video, **one label update per second**, **5 frames voted** per second. Easier than mixed clips (object never changes).

### Results @ 1 Hz

| Path | What | Videos | Accuracy |
|------|------|--------|----------|
| **Path 1** | DINO category only | 50 (s7) | **95.8%** category |
| **Path 2a** | DINO cat → subclass | 50 (s7) | **90.2%** object, 95.8% cat |
| **Path 2b** | DINO cat → subclass | 50 (s3+s10) | **90.0%** object, 98.2% cat |
| **Path 2 combined** | DINO hierarchical | **100** | **90.1%** object, **97.0%** cat |

**Demo videos:**
- `outputs/full_videos_dino/s7_cat10_k100/all_dino_merged.mp4`
- `outputs/full_videos_dino/s7_hier50_batchA/all_dino_merged_s7_50.mp4`
- `outputs/full_videos_dino/s3s10_hier50_batchB/all_dino_merged_s3s10_50.mp4`

### 1-second pipeline (how each tick works)

For **every 1 second** of video we run the same steps. Same 5 frames used for both stages — not separate batches.

```mermaid
flowchart TD
    T0["Second N of video"] --> T1["Pick 5 frames in this 1-second window"]
    T1 --> T2["STAGE 1 — CATEGORY"]
    T2 --> T2a["Frame 1..5: DINO embed → nearest of 10 categories"]
    T2a --> T2b["Majority vote → category for this second"]
    T2b --> T3["STAGE 2 — SUBCLASS"]
    T3 --> T3a["Same 5 frames: embed → nearest of 5 objects<br/>search only inside voted category"]
    T3a --> T3b["Majority vote → object for this second"]
    T3b --> T4["Update overlay label + log row in per_second.csv"]
    T4 --> T5{"confident?<br/>sc ≥ 0.55 and m ≥ 0.04"}
    T5 -->|yes| T6["Show Pred: label OK"]
    T5 -->|no| T7["Show LOW + vote-frame thumbnails"]

    style T2b fill:#c8e6c9
    style T3b fill:#c8e6c9
```

**Text flow (one line per second):**

```
Video second N
  → sample 5 frames in window
  → [Category] embed ×5 → vote → pred_category
  → [Subclass] same 5 frames, gallery restricted to pred_category → vote → pred_object
  → display label; score as sc=… m=… on video
```

**Note:** 1 Hz full-video numbers (**~90%** object) are higher than clip cascade (**82%**) because each video shows one object throughout. Use **82.2%** as the honest production metric; use **90.1%** as the demo / per-second full-video metric.

---

## Supporting docs

| Document | Purpose |
|----------|---------|
| [`PIPELINE_FLOWCHARTS.md`](PIPELINE_FLOWCHARTS.md) | All 8 Mermaid diagrams |
| [`RESULTS_AND_DECISIONS.md`](RESULTS_AND_DECISIONS.md) | Master score table |
| [`DINO_VOTING_EXPERIMENTS.md`](DINO_VOTING_EXPERIMENTS.md) | Voting ablation |
| [`DINO_SUBCLASS_EXPLAINED.md`](DINO_SUBCLASS_EXPLAINED.md) | How DINO subclass works |

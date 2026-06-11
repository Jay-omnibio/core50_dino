# DINO voting experiments (2026-06-10)

**Scope:** DINO-small, **no bbox**, full 128×128 frame. **No Moondream** in these runs.

**Subclass eval:** ground-truth category (oracle) — measures **5-way instance** matching only.  
**Category eval:** DINO **10-way** prototypes (separate script).

**Gallery (50 objects):** `outputs/prototypes/dino_dino_small_s8_full.npz`  
**Gallery (10 categories):** `outputs/prototypes/dino_dino_small_cat10_s8_full.npz`

---

## What we changed (summary)

Each step tweaks **which frames** are embedded and how predictions are combined (**majority vote** on instance name). Gains are mostly **+0.1% to +1.5%** per step — not huge alone, but they stack when moving from 1 frame → spread votes → 16-frame clip.

| Change | Effect |
|--------|--------|
| Single middle frame → vote-3 consecutive (3,4,5) | +0.3% (small; frames very similar) |
| Consecutive → **wide** (2,4,6) | +0.8% (more temporal spacing on 8-frame clip) |
| More frames on 8-frame clip (5 spread, all 8) | +0.5–1.1% |
| **16-frame clip** + spread vote | **+1.5–2.5%** vs 8-frame vote-3 (biggest win) |
| 4 vs 5 vs 8 spread on 16-frame | **~same** (~90.4–90.6% on s7) → **4 spread** chosen (fewest frames) |

---

## Subclass (oracle) — session 7

**n_clips:** 1850 (8-frame) or 1800 (16-frame; 50 clips need full 16 frames)

| # | Run folder | Clip | Vote frames (indices) | Single | Vote | Δ vs prev vote |
|---|------------|------|------------------------|--------|------|----------------|
| 0 | `s7_dino_small_nobbox_oracle` | 8 | 3,4,5 consecutive | 87.68% | **88.00%** | baseline |
| 1 | `s7_oracle_vote3_wide_246` | 8 | 3 wide: **2,4,6** | 87.68% | **88.76%** | +0.76% |
| 2 | `s7_oracle_vote8_allframes` | 8 | all **0–7** | 87.68% | **88.86%** | +0.10% |
| 3 | `s7_oracle_vote5_spread` | 8 | 5 spread: **0,2,4,5,7** | 87.68% | **89.35%** | +0.49% |
| 4 | `s7_oracle_t16_vote8` | **16** | 8 spread: **0,2,4,6,9,11,13,15** | 86.39%* | **90.50%** | +1.15% vs #3 |
| 5 | `s7_oracle_t16_vote4` | **16** | 4 spread: **0,5,10,15** | 87.44%* | **90.44%** | ≈ same as #4 |
| 6 | `s7_oracle_t16_vote5` | **16** | 5 spread: **0,4,8,11,15** | 87.44%* | **90.61%** | +0.17% vs #5 |

\*Single on 16-frame uses middle of 16-frame clip (different from 8-frame middle) — compare **vote** columns.

**Best on s7 (oracle subclass):** t16 vote5 **90.61%**; **t16 vote4 90.44%** within 0.06% of vote8 → use **4 spread** (cheaper).

---

## Subclass (oracle) — all test sessions (3, 7, 10)

**Chosen config:** 16-frame clip, **4 spread** vote (0, 5, 10, 15)

| Scope | Single | Vote |
|-------|--------|------|
| **All (5400 clips)** | 87.22% | **90.02%** |
| Session 3 | 87.11% | 89.72% |
| Session 7 | 87.44% | **90.44%** |
| Session 10 | 87.11% | 89.89% |

**Saved at:** `outputs/eval_subclass_only/s3s7s10_oracle_t16_vote4/`

**Earlier baseline (8-frame, consecutive vote-3, all sessions):** 87.75% — see `s3s7s10_dino_nobbox_oracle_vote3/`

---

## DINO 10-way category (Stage 1 experiment)

**Script:** `evaluate_dino_category.py`  
**Not** the same as subclass — 10 category prototypes, nearest-neighbor on full frame.

| Method | Session 7 | Notes |
|--------|-----------|-------|
| Single middle frame | **91.78%** | 8-frame clip |
| Vote-3 wide (2,4,6) | **92.86%** | same as subclass wide pattern |

**Saved at:** `outputs/eval_dino_category/s7_cat10_vote3_wide/`

### vs Moondream (session 7, single frame)

| Model | Accuracy |
|-------|----------|
| Moondream (`cat10_s7_hf`) | 91.14% |
| Moondream (`accuracy_push_s7`) | 91.84% |
| **DINO 10-way single** | **91.78%** |
| **DINO 10-way vote** | **92.86%** |

DINO single ≈ Moondream; DINO + light vote **~+1%** over Moondream single. **Not adopted** for Stage 1 yet — Moondream still default; DINO 10-way is optional fast path.

---

## Commands (reproduce)

```bash
cd /home/jay/core50_moondream3 && source .venv/bin/activate

# Subclass oracle, wide vote on 8-frame
python evaluate_subclass_only.py --test-session 7 --category-source oracle \
  --vote-frames 3 --vote-pattern wide \
  --run-dir outputs/eval_subclass_only/s7_oracle_vote3_wide_246

# Subclass oracle, 16-frame 4 spread
python evaluate_subclass_only.py --test-session 0 --category-source oracle \
  --t-frames 16 --vote-frames 4 \
  --run-dir outputs/eval_subclass_only/s3s7s10_oracle_t16_vote4

# DINO 10-way category
python evaluate_dino_category.py --test-session 7 \
  --vote-frames 3 --vote-pattern wide \
  --run-dir outputs/eval_dino_category/s7_cat10_vote3_wide
```

---

## Decisions (subclass, oracle path)

1. **No bbox** — final.
2. **More temporal spread helps** more than 3 consecutive frames.
3. **16-frame + 4 spread** ≈ **16-frame + 8 spread** → prefer **4 spread** (fewer embeds).
4. Production cascade still uses **Moondream category + DINO vote-3 on 8-frame** (~82% end-to-end); oracle ~90% shows **headroom** if category is correct.

**Full-video results (1 Hz, 5 vote/sec):** [`RESULTS_AND_DECISIONS.md`](RESULTS_AND_DECISIONS.md) § Full-video — category **95.8%**, hierarchical object **90.1%** (100 videos).

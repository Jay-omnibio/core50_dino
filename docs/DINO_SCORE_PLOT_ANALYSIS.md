# DINO score plot analysis (session 7, no-bbox)

**Data:** `outputs/dino_score_export/s7_nobbox_cached/per_clip_scores.jsonl` (1850 clips)  
**Plots:** `outputs/dino_score_export/s7_nobbox_cached/plots/`  
**Cascade accuracy:** **81.9%** (single middle frame; vote-3 was **82.2%** in prior eval)

---

## 1. Overall result

| Outcome | Count | % |
|---------|-------|---|
| **Correct** (category + subclass) | 1515 | **81.9%** |
| Wrong category (subclass always wrong) | 151 | 8.2% |
| Correct category, wrong subclass | 184 | 9.9% |
| Wrong category **and** correct subclass | **0** | 0% |

Wrong category cannot yield correct subclass on CORe50 (object ids are unique per category). Plot **06** omits that impossible case.

**Error budget:** 335 failures = 151 (Stage 1) + 184 (Stage 2 only).

---

## 2. Plot-by-plot findings

### `01_winner_score_all_clips.png`

- **Green** cluster mostly **0.55–0.95** — model is confident when right.
- **Red** points spread **0.35–0.85** — many errors still have **high** winner score (confident but wrong).
- Implication: a single **score threshold** alone will not fix all errors; many mistakes are high-confidence.

### `06_errors_only_winner_score.png` (errors only)

- **Pink — wrong category (151):** winner scores often **moderate** (0.5–0.75). Stage 1 failure; Stage 2 score is within the **wrong** 5-way bucket.
- **Orange — correct category, wrong subclass (184):** scores often **higher** than pink group — DINO is confident but picks the wrong sibling instance.
- **Stage 2-only errors** (orange) are the main target for temporal fusion / better prototypes; **pink** needs better category (Moondream), not DINO.

### `03_gt_score_vs_winner.png`

- On **correct** clips, GT score ≈ winner score (near diagonal).
- On **wrong** clips, **GT score is often higher than winner** — the true object was in the 5-way set but **not chosen** (argmax picked another instance). This is classic **instance confusion within category**, not missing category.

### `04_margin_top1_top2.png`

- Correct clips: margin often **> 0.05** (clear winner).
- Wrong subclass with correct category: many have **small margin** (< 0.05) — close calls between similar instances; voting or temporal may help some of these.
- Some wrong clips still have **large margin** — confident wrong pick (hard instances).

### `05_wrong_examples_5bars.png`

- Typical failure: **gray/green GT bar** is high but **red chosen bar** is slightly higher or comparable — confusable instances (e.g. same category, different id).

### `02_heatmap_5way_scores.png`

- Green sidebar = correct rows; red = wrong.
- Most rows show one strong peak (rank-1) and weaker others — 5-way structure is working; errors are fine-grained.

---

## 3. Conclusions for the project

1. **81.9–82.2% cascade is real** on session 7 no-bbox DINO (re-export confirmed).
2. **~89% instance accuracy when category is correct** (1515+184=1699 correct cat; 1515/1699 ≈ 89.2%) — aligns with earlier estimate.
3. **~8% of failures are Moondream category** — fix Stage 1 to lift end-to-end ceiling.
4. **~10% are DINO instance errors** with right category — temporal 16f / vote / prototype tweaks target this bucket.
5. **Threshold on winner score** can reject some low-confidence errors but **cannot** remove high-confidence reds; need better features or temporal context, not only cutoff.
6. **No-bbox** remains the preferred DINO input for this dataset (consistent with My_code).

---

## 4. Recommended next steps (from plots)

| Priority | Action | Targets |
|----------|--------|---------|
| 1 | Finish **temporal 16-frame** eval | Orange bucket (184 wrong-sub) |
| 2 | Keep **vote-3** in live demo | Small gain, low cost |
| 3 | Optional: reject if margin < τ | Low-margin wrong-sub cases |
| 4 | Do **not** rely on winner-score threshold alone | High-score reds |
| 5 | Moondream LoRA | Only if DINO+temporal plateau |

---

## 5. Regenerate plots

```bash
cd /home/jay/core50_moondream3
source .venv/bin/activate
python visualize_dino_subclass_scores.py
```

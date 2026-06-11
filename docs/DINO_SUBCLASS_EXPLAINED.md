# DINO subclass matching — full explanation (for reports & Q&A)

> **All models — latest results + KEEP/REMOVED:** [`RESULTS_AND_DECISIONS.md`](RESULTS_AND_DECISIONS.md)

This document explains **Stage 2** of our CORe50 hierarchical classifier: how DINO works, what the accuracy numbers mean, and how to answer common questions from a manager or reviewer.

**Code:** `core50_moondream3/subclass_prototypes.py`, `embedding_backend.py`  
**Eval:** `evaluate_subclass_only.py`  
**Saved results:** `outputs/eval_subclass_only/s7_dino_*/summary.json`  
**Dropped alternatives:** `docs/SUBCLASS_SUITE_RESULTS.md`

---

## 1. Executive summary (30-second version)

We use a **two-stage** pipeline on CORe50:


| Stage            | Job                                        | Method                      | Session 7 accuracy                    |
| ---------------- | ------------------------------------------ | --------------------------- | ------------------------------------- |
| **1 — Category** | Which of **10** object types?              | Moondream 3 (zero-shot VLM) | **~92%**                              |
| **2 — Subclass** | Which of **5** instances inside that type? | **DINO prototype matching** | **~82%** end-to-end (no bbox, vote-3) |


**End-to-end:** Moondream says “cup” → DINO picks one of `cup1…cup5`.

**Best subclass setup today:** DINOv2-small + **full 128×128 frame** (no bbox crop) + **3-frame majority vote**.

**Why not one big model?** We tested trained CNNs, YOLO, and Moondream 2-query for subclass; **DINO prototypes won** on session 7 with much less training cost.

---

## 2. Accuracy numbers — what each % means (read this before presenting)

All numbers below are on **CORe50 session 7**, **1850 test clips**, unless noted.

### 2.1 The three metrics people confuse


| Name                                 | What it measures                                             | Our best number                                 | When to cite it                                   |
| ------------------------------------ | ------------------------------------------------------------ | ----------------------------------------------- | ------------------------------------------------- |
| **Category accuracy**                | Moondream 10-way class correct                               | **~91.8%**                                      | Stage 1 only                                      |
| **Cascade / end-to-end subclass**    | Correct **object id** (1 of 50) using **predicted** category | **~82.2%** (DINO no-bbox, vote-3)               | **Realistic demo** — what user sees in production |
| **5-way subclass (oracle category)** | Correct instance when category is **given as ground truth**  | **~66%** (bbox) / **~89%** (no-bbox, estimated) | Upper bound of Stage 2 only                       |


**Important:** The **82%** is **not** “only on clips where category was correct.” It is counted on **all clips**. Wrong category → DINO searches the wrong group of 5 → wrong object. So cascade accuracy **includes** Moondream’s mistakes.

**The ~89% figure:** If Moondream category is ~92% correct and cascade subclass is ~82%:

```
P(correct object) ≈ P(correct category) × P(correct instance | correct category)
82% ≈ 92% × X  →  X ≈ 89%
```

So you can say: **“When the category is right, DINO picks the right instance about ~89% of the time (no bbox, vote-3).”**

That is the **subclass model’s** strength. We have not run a separate `--category-source oracle` eval on no-bbox yet; 89% is a **consistent estimate** from cascade math. Bbox + oracle (measured) was **~66%** 5-way.

### 2.2 What we report to the boss


| Claim                   | Safe wording                                                                                                              |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Category                | “Moondream gets the 10-class category right about **92%** on held-out session 7.”                                         |
| Subclass (realistic)    | “Given that category, our DINO matcher gets the exact object instance right **82%** of the time end-to-end on session 7.” |
| Subclass (Stage 2 only) | “When category is correct, instance matching is about **~89%** (5-way within class, no bbox).”                            |
| Combined story          | “Roughly **82%** of the time both the type and the specific instance are correct together.”                               |


Do **not** say “82% on 5-way only” — that mixes definitions.

### 2.3 Vote-3 (small but free improvement)

- **Single middle frame:** 81.9% cascade (no bbox)  
- **Vote on 3 frames (T−1, T, T+1):** **82.2%** cascade

Voting adds ~0.3–0.9% with little extra cost (3 DINO embeds vs 1).

---

## 3. System architecture

### 3.1 High-level flow

```mermaid
flowchart TB
  IMG[128×128 frame or clip]
  IMG --> S1[Stage 1: Moondream]
  S1 --> CAT[Predicted category e.g. cup]
  CAT --> S2[Stage 2: DINO embed]
  IMG --> S2
  S2 --> MATCH[Compare to 5 prototypes in cup1..cup5]
  MATCH --> OUT[Final object e.g. cup3]
```



### 3.2 Why two stages?

CORe50 has **50 objects** = **10 categories × 5 instances** each.

- Stage 1 collapses the problem to **10 classes** (easier for a VLM).
- Stage 2 is only **5-way** inside the predicted category (faster, less ambiguity than 50-way at once).

We **do not** chain YOLO detect → crop → Moondream for accuracy. Stage 1 and Stage 2 are **independent specialists**.

### 3.3 What DINO is (and is not)


| DINO in our project                                           | Not this                            |
| ------------------------------------------------------------- | ----------------------------------- |
| **Frozen** `facebook/dinov2-small` as a **feature extractor** | A model we trained from scratch     |
| **Prototype gallery** (50 averaged vectors from train data)   | A 50-class softmax classifier       |
| **Nearest-neighbor** in embedding space                       | Moondream second query (~19% on s7) |


Conceptually: **“find the train-time object whose look is closest to this image.”**

---

## 4. How it works — build time vs run time

### 4.1 Build time (gallery, done once per config)

**Input:** CORe50 **train sessions** (1, 2, 4, 5, 6, 8, 9, 11) — not session 7.

**Steps:**

1. Enumerate clips (8 frames, stride 8).
2. Take **middle frame** (or multiple frames for vote at eval).
3. **Crop policy:**
  - **Bbox:** crop object box from CORe50 `bbox/`, expand 1.2×.
  - **No bbox:** use full 128×128 frame (our **better** setting).
4. Pass image through **DINOv2-small** → vector (CLS token, L2-normalized).
5. **Average** all train embeddings per object id → **one prototype per object** (50 total).

**Output file:** e.g. `outputs/prototypes/dino_dino_small_s8_full.npz`

**No gradient training** for the gallery — only forward passes and averaging.

### 4.2 Run time (each test clip)

1. **Category** from Moondream (cached in eval, or live in demo).
2. **Embed** query frame(s) with the **same** DINO and **same** crop policy as the gallery.
3. Look up only the **5 prototypes** for that category (e.g. all `cup`*).
4. Pick the prototype with **highest cosine similarity** (dot product on unit vectors).
5. **Optional vote-3:** repeat on frames 3, 4, 5 of the clip → majority vote.

**Speed:** After one DINO forward pass, matching 5 vectors is **microseconds**. Stage 2 is **not** the bottleneck; Moondream Stage 1 is (~1 s/clip on GPU).

### 4.3 Internal structure (for technical questions)

```
DINOv2-small (ViT-S/14, pretrained on web images)
  → 384-dim embedding per image (we use CLS token)
  → L2 normalize

PrototypeGallery [50 × 384]
  → predict_in_category(emb, "cup")
      → slice indices for cup1..cup5
      → scores = prototype_vectors @ embedding
      → argmax → cup3
```

**No separate weights per category** — one shared embedder, 50 stored prototypes, **search restricted to 5** at inference.

---

## 5. Why DINO works well here

1. **Pretrained vision features** — DINOv2 is strong on object appearance without CORe50 finetuning.
2. **Few-shot / gallery style** — train sessions provide examples of each instance; test session 7 is a **domain shift** (new room/lighting). Prototypes often generalize better than small CNNs we trained (MobileNet50 ~44–58%, YOLO50 ~21%).
3. **Matches label structure** — hierarchical 10→5 fits CORe50’s design.
4. **Fast Stage 2** — suitable for live demo at 1 Hz: Moondream once per second, DINO many times per second if needed.
5. **Full frame beats bbox on s7** — consistent with earlier **My_code** work: 128×128 frames are already object-centric; **bbox annotations can hurt** if boxes are tight, wrong, or crop out context.

---

## 6. What we tried and dropped (evidence on file)


| Method                        | Cascade / realistic | Why dropped               |
| ----------------------------- | ------------------- | ------------------------- |
| **DINO-small no bbox + vote** | **~82%**            | **Current best**          |
| DINO-small bbox + vote        | ~62%                | Worse than no bbox on s7  |
| DINO-base                     | ~61%                | No gain over small        |
| MobileNet 10×5 heads          | ~49%                | Below DINO                |
| MobileNet50 bbox              | ~44–58%             | Below DINO                |
| YOLO50-cls                    | ~21%                | Not viable                |
| Moondream 2-query subclass    | ~19%                | Not viable                |
| Ensemble (DINO + MobileNet)   | No gain             | Extra compute, no benefit |


Full tables: `docs/SUBCLASS_SUITE_RESULTS.md`

---

## 7. Limitations (be honest with the boss)

1. **Session 7 only** for the 82% headline — CORe50 test also has sessions 3 and 10; we have not fully reported all yet.
2. **Domain shift** — train sessions ≠ test session 7 (different room). Numbers are not “memorize the train set.”
3. **Category ceiling** — if Moondream is wrong (~8%), instance is almost always wrong in cascade.
4. **Hard classes** — some instances (e.g. certain `marker`*, `plug_adapter*`) stay weak in per-class breakdowns.
5. **Single dataset** — CORe50 128×128 stills; not yet validated on arbitrary robot MP4s (demo scripts exist separately).
6. **89% is estimated** for 5-way no-bbox — direct oracle eval on no-bbox can be run later to confirm.

---

## 8. Live / demo story

**Target UX:** one prediction update per second on video.


| Step     | Frequency                         | Model                          |
| -------- | --------------------------------- | ------------------------------ |
| Category | ~1 Hz                             | Moondream (full frame)         |
| Subclass | every category update (or faster) | DINO + vote-3 on last 3 frames |


Stage 2 is fast enough to run **inside** the 1 s window. Moondream sets the pace.

---

## 9. What’s next (not in this doc’s scope)

- **Temporal 16-frame** MobileNet (trained fusion) — compare to DINO.
- **MobileNet no-bbox** — low priority; DINO already ahead.
- **DINO method tweaks** — spaced-frame vote, multi-frame DINO embed average (no new big model).
- **Moondream LoRA** — last resort only if accuracy plateaus; **not faster**, still a VLM.

---

## 10. Boss Q&A — likely questions and answers

### “What is the overall accuracy?”

**Answer:** On session 7, **~82%** of test clips get the **correct specific object** (50-way) using Moondream for category and DINO for instance. Category alone is **~92%**. Both correct together ≈ **82%** cascade.

---

### “Is 82% only among the 5 subclasses when class is right?”

**Answer:** **No.** 82% is on **all** clips. It is stricter than 5-way-only. When class is right, instance accuracy is about **~89%** (estimated). If they want only Stage 2 performance, cite **~89%** (5-way, no bbox), not 82%.

---

### “Did we train DINO on CORe50?”

**Answer:** We did **not** finetune DINO. We use **frozen** pretrained DINOv2-small and build a **prototype gallery** by averaging embeddings from **train sessions**. That is standard few-shot / metric learning, not end-to-end training.

---

### “Why not use Moondream for subclass too?”

**Answer:** We tried **two Moondream queries** (category then instance). It got **~19%** on session 7 — far below DINO. Moondream stays for **category** where it wins (~92% vs ~69% for YOLO-cls).

---

### “Why not one 50-class model?”

**Answer:** We tried MobileNet50 and YOLO50 **50-way**. They lost to DINO on session 7. Hierarchy (10 then 5) matches the dataset and lets us use a strong VLM for the hard part (category) and a **fast matcher** for instances.

---

### “Is bbox helping?”

**Answer:** For DINO on session 7, **no** — **full frame is better** (~82% vs ~62% with bbox). Likely bbox quality or over-tight crops. This matches our older My_code experiments with bbox off.

---

### “How fast is it?”

**Answer:** Stage 2 (DINO + 5-way match) is **milliseconds** per frame on GPU. Stage 1 (Moondream) is **~1 second** per frame — that dominates live demo latency.

---

### “Will this work on our robot video?”

**Answer:** Validated on **CORe50 session 7** protocol (128×128, defined clips). Continuous MP4 demo uses the same models but needs separate demo validation (`stream_classify_video.py`, hierarchical stream TBD). Expect some gap on real-world video until tested.

---

### “What if we need 90%?”

**Answer:** **82% cascade** is already strong for zero-shot category + gallery subclass on a hard benchmark. **90% end-to-end** likely needs better category, better temporal fusion, and/or finetuning (e.g. LoRA or full My_code-style temporal training). We have a ordered experiment list; LoRA is last because it is **slow** and heavy.

---

### “How does this compare to My_code / PSNN?”

**Answer:** **My_code** trains **full temporal models** (16 frames, MobileNet/capsule/SNN) **end-to-end** on CORe50 — often **higher accuracy** but **fully supervised**, different protocol, more training. **This project** is **zero-shot category + lightweight Stage 2** for demo and comparison with Moondream. Complementary, not the same baseline.

---

### “What evidence can you show?”

**Answer:**

- `outputs/eval_subclass_only/s7_dino_small_nobbox/summary.json` — 82.2% cascade  
- `outputs/eval_hierarchical/accuracy_push_s7/summary.json` — ~91.8% category  
- `docs/SUBCLASS_SUITE_RESULTS.md` — all abandoned methods with numbers

---

## 11. One-slide wording (copy-paste)

> **Hierarchical CORe50 classifier (session 7):**  
> Moondream 3 predicts **10 categories (~92%)**.  
> DINOv2-small prototype matching picks **1 of 5 instances** within the predicted category.  
> **Best config:** full frame, 3-frame vote → **~82% correct object end-to-end**; **~89%** instance accuracy when category is already correct.  
> Stage 2 is **fast** (ms); no finetune of DINO; beats trained CNN/YOLO/Moondream-2-query on our tests.

---

## 12. File reference


| File                                             | Purpose                                    |
| ------------------------------------------------ | ------------------------------------------ |
| `subclass_prototypes.py`                         | Gallery build + `predict_in_category`      |
| `embedding_backend.py`                           | DINOv2-small loader                        |
| `evaluate_subclass_only.py`                      | Subclass eval without re-running Moondream |
| `run_eval_dino_only.sh`                          | Batch DINO comparisons                     |
| `outputs/prototypes/dino_dino_small_s8_full.npz` | Best gallery (no bbox)                     |

---

## 13. Gallery build — simple explanation (no real “training”)

### Is it text embeddings?

**No.** We do **not** embed text or labels. We embed **images** → numeric **feature vectors** (384 numbers per image for DINO-small). Labels (`cup3`, etc.) are only used to **group** which images belong to which object when averaging.

### Steps in plain language

```
1. Collect many train images per object (from CORe50 train sessions)
2. For each image → DINO → one vector (384-dim "fingerprint")
3. Average all fingerprints for cup1 → one prototype for cup1
4. Repeat for all 50 objects → "gallery" of 50 vectors
5. Save to a small file (.npz, ~70 KB)
```

At test time: embed the new image → compare fingerprint to the 5 prototypes in the predicted category → closest wins.

### How many images?

On our setup (train sessions 1,2,4,5,6,8,9,11, clip stride 8):

| Item | Count |
|------|-------|
| Train clips processed | **~14,798** |
| Objects | **50** |
| Images used per object (average) | **~296** middle frames |
| Stored after averaging | **50 vectors** (one per object) |

So we **look at** ~296 images per object, but the gallery only **stores 50 vectors** total (not 14k images).

### Is there training / finetuning?

| What | Happens? |
|------|----------|
| **DINO neural network weights** | **Frozen** — pretrained by Meta, we do not update them |
| **Gallery build** | Only **forward pass** + **average** — no backprop, no epochs |
| **Classifier head** | **None** for subclass |

So: **no finetuning, no training loop** in the usual deep-learning sense. Build time is **indexing** train images into prototypes.

### Industry names for this approach

Boss/reviewer may say:

| Term | Same idea |
|------|-----------|
| **Prototype matching** | One (or few) reference vectors per class |
| **Nearest-neighbor / k-NN** | Pick closest embedding (k=1 here) |
| **Few-shot / gallery-based recognition** | Learn from examples without full retrain |
| **Metric learning (inference-only)** | Compare distances in embedding space |
| **Exemplar / template matching** (classical CV term) | Store templates, match new image |
| **Retrieval-style classifier** | “Which stored prototype is most similar?” |

Not the same as: **fine-tuning**, **linear probe** (train a small head on frozen features — we skip that and use nearest prototype instead).

### Would finetuning or training help?

| Option | Might help? | Cost | Our view |
|--------|-------------|------|----------|
| **Finetune DINO on CORe50** | Maybe +few % on hard session | GPU hours, needs labels | Try only if 82% plateaus |
| **Train linear head on frozen DINO** | Similar to prototype, sometimes better | Medium | Prototype already strong; base DINO did not beat small |
| **Full CNN (MobileNet temporal)** | Possible | Train + maintain | Testing separately |
| **More gallery images / denser stride** | Small gain | Cheap (rebuild .npz) | Already use stride 8 |
| **Moondream LoRA** | Uncertain | Heavy, **slow** | Last resort |

**Right now:** finetuning is **not required** to ship the story (~82% cascade). It is an **optimization** if the boss demands higher numbers later.

### DINO-small — size and edge deployment

| Spec | Value |
|------|-------|
| Architecture | ViT-S/14 (Vision Transformer small) |
| **Parameters** | **~21–22 million** |
| **Embedding size** | **384** floats per image |
| **Gallery file** | **~70 KB** (50 × 384 vectors + metadata) |
| **Weights on disk (FP32)** | **~80–90 MB** for the DINO model |
| **Inference** | One forward pass per frame (~tens of ms on GPU; slower on CPU) |

**Edge / robot:**

| Device | Realistic? |
|--------|------------|
| **GPU (Jetson Orin, etc.)** | **Yes** — DINO-small is a common “small” vision backbone |
| **CPU only** | Possible but slower; may be OK at 1 Hz with vote-3 |
| **Tiny MCU** | **No** — 21M params is too big for microcontrollers |

**Compared to Moondream:** DINO-small is **much smaller and faster** than the VLM used for category. That is why Stage 2 uses DINO, not Moondream.

**Compared to MobileNetV3-small:** Similar edge class (~few M params); DINO is a ViT, slightly heavier than MobileNet but still deployable on edge GPU.



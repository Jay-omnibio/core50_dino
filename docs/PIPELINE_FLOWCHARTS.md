# CORe50 pipeline flowcharts

Visual overview of the hierarchical classifier, evaluation paths, and model decisions.

**Related:** [`SENIOR_RESULTS_SUMMARY.md`](SENIOR_RESULTS_SUMMARY.md) · [`RESULTS_AND_DECISIONS.md`](RESULTS_AND_DECISIONS.md)

---

## 1. Production pipeline (recommended)

```mermaid
flowchart TD
    A["Input: 128×128 frame<br/>full image, no bbox"] --> B["Stage 1 — Category<br/>10 classes"]
    B --> C{"Moondream 10-way<br/>~91.8%"}
    C --> D["Predicted category<br/>e.g. mug, phone, …"]
    D --> E["Stage 2 — Subclass<br/>5 instances in category"]
    E --> F["DINO-small embeddings<br/>prototype gallery"]
    F --> G["Vote on 3 frames<br/>wide pattern 2,4,6"]
    G --> H["Final object label<br/>~82.2% end-to-end"]

    style C fill:#c8e6c9
    style H fill:#c8e6c9
```

---

## 2. All-DINO alternative (full-video demo)

```mermaid
flowchart TD
    A["Full object video<br/>1 prediction / second"] --> B["Sample 5 frames<br/>around each second"]
    B --> C["DINO embed each frame"]
    C --> D["Stage 1 — 10-way category<br/>prototype NN + majority vote"]
    D --> E{"Mode?"}
    E -->|category only| F["Display category<br/>95.8% @ 1 Hz s7"]
    E -->|hierarchical| G["Stage 2 — 5-way subclass<br/>within predicted category"]
    G --> H["Majority vote → object label<br/>90.1% combined 100 videos"]

    style F fill:#c8e6c9
    style H fill:#c8e6c9
```

---

## 3. DINO subclass matching (Stage 2 detail)

```mermaid
flowchart LR
    subgraph train["Offline — build gallery (session 8)"]
        T1["50 objects × 5 instances"] --> T2["DINO-small embed<br/>reference frames"]
        T2 --> T3["Prototype .npz<br/>per category bucket"]
    end

    subgraph infer["Online — per clip or per second"]
        I1["Frames from clip<br/>8-frame or 16-frame"] --> I2["Pick vote indices<br/>e.g. 2,4,6 or 0,5,10,15"]
        I2 --> I3["Embed frames"]
        I3 --> I4["Cosine NN vs gallery<br/>only in predicted category"]
        I4 --> I5["Majority vote<br/>→ instance name"]
    end

    T3 -.-> I4
```

---

## 4. Evaluation paths

```mermaid
flowchart TD
    START["CORe50 eval"] --> P1["Clip benchmark<br/>1850 mixed clips, session 7"]
    START --> P2["Full-video demo<br/>1 Hz, 5-frame vote"]

    P1 --> P1A["Realistic cascade<br/>Moondream → DINO<br/>82.2%"]
    P1 --> P1B["Oracle subclass<br/>GT category given<br/>88–90%"]
    P1 --> P1C["DINO category only<br/>clip eval<br/>92.9% vote"]

    P2 --> P2A["Path 1 — category only<br/>50 videos s7<br/>95.8%"]
    P2 --> P2B["Path 2 — hierarchical<br/>100 videos s3+s7+s10<br/>90.1% object"]

    style P1A fill:#c8e6c9
    style P2B fill:#c8e6c9
```

---

## 5. Why cascade is lower than oracle subclass

```mermaid
flowchart TD
    A["1850 session-7 clips"] --> B{"Stage 1 category<br/>correct?"}
    B -->|~92% yes| C["Stage 2 in right<br/>5-way bucket"]
    B -->|~8% no| D["Stage 2 in wrong bucket<br/>→ almost always wrong object"]
    C --> E{"DINO picks right<br/>instance?"}
    E -->|~89% of correct-cat| F["✓ Correct object<br/>~82% overall"]
    E -->|~11%| G["✗ Wrong subclass<br/>within right category"]
    D --> H["✗ Wrong object<br/>~8% of clips"]

    style F fill:#c8e6c9
    style D fill:#ffcdd2
    style G fill:#fff9c4
```

---

## 6. Frame voting progression (subclass, oracle)

```mermaid
flowchart LR
    V0["Single frame<br/>87.7%"] --> V1["Vote-3 consecutive<br/>88.0%"]
    V1 --> V2["Vote-3 wide 2,4,6<br/>88.8%"]
    V2 --> V3["5 spread on 8 frames<br/>89.4%"]
    V3 --> V4["16-frame clip<br/>vote-4 spread<br/>90.4%"]
    V4 --> V5["vote-5 spread<br/>90.6% s7"]

    style V4 fill:#c8e6c9
```

---

## 7. Model decision tree (what we kept)

```mermaid
flowchart TD
    Q["Need object ID<br/>from video frame?"] --> S1["Stage 1: category"]

    S1 --> M1["Moondream 10-way<br/>✓ PRODUCTION ~92%"]
    S1 --> M2["DINO 10-way vote<br/>✓ optional ~93%"]
    S1 --> M3["YOLOv8-cls<br/>✓ fast fallback ~69%"]

    M1 --> S2["Stage 2: subclass"]
    M2 --> S2

    S2 --> D1["DINO no-bbox vote-3<br/>✓ PRODUCTION ~82% cascade"]
    S2 --> D2["DINO t16 vote-4<br/>✓ best oracle ~90%"]
    S2 --> X1["DINO + bbox<br/>✗ REMOVED ~62%"]
    S2 --> X2["Moondream 2-query<br/>✗ REMOVED ~19%"]
    S2 --> X3["MobileNet / YOLO50 heads<br/>✗ REMOVED &lt;50%"]
    S2 --> X4["Ensemble / temporal train<br/>✗ REMOVED no gain"]

    style M1 fill:#c8e6c9
    style D1 fill:#c8e6c9
    style X1 fill:#ffcdd2
    style X2 fill:#ffcdd2
    style X3 fill:#ffcdd2
    style X4 fill:#ffcdd2
```

---

## 8. Data flow — scripts & outputs

```mermaid
flowchart TB
    subgraph inputs["Inputs"]
        CORe50["CORe50 dataset"]
        PROTO["prototypes/*.npz"]
        CACHE["category cache<br/>checkpoint.jsonl"]
    end

    subgraph clip_eval["Clip evaluation"]
        E1["evaluate_test.py<br/>Moondream cat"]
        E2["evaluate_dino_category.py"]
        E3["evaluate_subclass_only.py"]
    end

    subgraph video_eval["Full-video rendering"]
        R1["render_full_videos_dino.py"]
        R2["combine_dino_video_summaries.py"]
    end

    CORe50 --> E1 & E2 & E3 & R1
    PROTO --> E2 & E3 & R1
    CACHE --> E3

    E1 --> O1["outputs/eval_hierarchical/"]
    E2 --> O2["outputs/eval_dino_category/"]
    E3 --> O3["outputs/eval_subclass_only/"]
    R1 --> O4["outputs/full_videos_dino/<br/>per_second.csv, summary.json, mp4"]
    R2 --> O5["hier50_combined/summary_combined.json"]
```

---

## Quick reference

| Flowchart | Shows |
|-----------|--------|
| §1 | **Production** Moondream → DINO cascade |
| §2 | **All-DINO** full-video @ 1 Hz |
| §3 | How prototype gallery + voting work |
| §4 | Clip benchmark vs full-video eval |
| §5 | Why 82% cascade vs 88–90% oracle |
| §6 | Voting ablation steps |
| §7 | KEEP vs REMOVED models |
| §8 | Scripts and output folders |

#!/usr/bin/env python3
"""
Export per-clip DINO cosine scores for all 5 subclasses in the predicted category.

No Moondream calls. For later analysis: correct vs wrong, margins, thresholds.

Output: run_dir/per_clip_scores.jsonl + run_dir/summary.json
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

from core50_dino.bbox import BboxLoader
from core50_dino.category_cache import load_category_cache
from core50_dino.core50_data import CORE50_CATEGORY_NAMES
from core50_dino.core50_data import CORE50_OBJECT_NAMES
from core50_dino.core50_data import list_test_clips
from core50_dino.core50_data import load_clip_frames
from core50_dino.core50_data import middle_frame
from core50_dino.embedding_backend import create_embedding_backend
from core50_dino.paths import DEFAULT_CATEGORY_CACHE
from core50_dino.paths import PROTOTYPE_OBJ
from core50_dino.subclass_prototypes import PrototypeGallery
from core50_dino.subclass_voting import prepare_frame_for_embed


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data-root",
        default=os.environ.get(
            "CORE50_DATA_ROOT",
            "/home/manav/snn-project/psnn_video_bundle/data/core50",
        ),
    )
    p.add_argument("--test-session", type=int, default=7)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--category-cache",
        type=Path,
        default=DEFAULT_CATEGORY_CACHE,
    )
    p.add_argument(
        "--prototypes-path",
        type=Path,
        default=PROTOTYPE_OBJ,
    )
    p.add_argument("--use-bbox", action="store_true", help="bbox crop (default: full frame)")
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument("--max-clips", type=int, default=None)
    args = p.parse_args()

    use_bbox = args.use_bbox
    cat_cache = load_category_cache(args.category_cache)

    gallery = PrototypeGallery.load(args.prototypes_path)
    embedder = create_embedding_backend("dino_small", device=args.device)
    bbox_loader = BboxLoader(os.path.join(args.data_root, "bbox")) if use_bbox else None

    clips = list_test_clips(args.data_root, sessions=(args.test_session,))
    if args.max_clips:
        clips = clips[: args.max_clips]

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.run_dir or Path(f"outputs/dino_score_export/s{args.test_session}_nobbox_{ts}")
    run_dir.mkdir(parents=True, exist_ok=True)

    ok = 0
    rows: list[dict] = []
    out_path = run_dir / "per_clip_scores.jsonl"

    with open(out_path, "w") as fout:
        for clip in tqdm(clips, desc="export_scores"):
            key = (clip.session, clip.object_id, clip.start_frame)
            gt_obj = clip.object_name
            gt_cat = CORE50_CATEGORY_NAMES[CORE50_OBJECT_NAMES.index(gt_obj) // 5]
            pred_cat = cat_cache.get(key, "unknown")

            frames = load_clip_frames(args.data_root, clip, t_frames=8)
            image = prepare_frame_for_embed(
                args.data_root,
                clip,
                len(frames) // 2,
                frames=frames,
                use_bbox=use_bbox,
                bbox_loader=bbox_loader,
                bbox_expand=1.2,
            )
            emb = embedder.embed(image)
            scores, pred_obj, winner_score = gallery.scores_in_category(emb, pred_cat)
            gt_score = scores.get(gt_obj)
            second_score = None
            if scores:
                sorted_scores = sorted(scores.values(), reverse=True)
                second_score = sorted_scores[1] if len(sorted_scores) > 1 else None

            margin = None
            if winner_score is not None and second_score is not None:
                margin = float(winner_score - second_score)

            correct = pred_obj == gt_obj
            ok += int(correct)

            row = {
                "session": clip.session,
                "object_id": clip.object_id,
                "start_frame": clip.start_frame,
                "gt_category": gt_cat,
                "gt_object": gt_obj,
                "pred_category": pred_cat,
                "pred_object": pred_obj,
                "correct": correct,
                "category_correct": pred_cat == gt_cat,
                "scores_5way": scores,
                "winner_score": winner_score,
                "gt_object_score": gt_score,
                "margin_top1_top2": margin,
            }
            rows.append(row)
            fout.write(json.dumps(row) + "\n")

    summary = {
        "timestamp_utc": ts,
        "test_session": args.test_session,
        "n_clips": len(rows),
        "prototypes_path": str(args.prototypes_path),
        "use_bbox": use_bbox,
        "category_cache": str(args.category_cache),
        "accuracy_cascade": ok / len(rows) if rows else 0.0,
        "output": str(out_path),
    }
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved {len(rows)} clips → {out_path}")
    print(f"Cascade accuracy: {summary['accuracy_cascade'] * 100:.2f}%")
    print(f"Summary: {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Stage-2 (subclass) DINO prototype eval.

Uses cached category predictions from a prior Stage-1 run, or oracle (GT) category.

Methods:
  proto          DINO prototype, single middle frame
  proto_vote     DINO + majority vote (see --vote-frames, --vote-pattern)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

from core50_dino.bbox import BboxLoader
from core50_dino.category_cache import load_category_cache
from core50_dino.core50_data import CORE50_TEST_SESSIONS
from core50_dino.core50_data import CORE50_TRAIN_SESSIONS
from core50_dino.core50_data import list_test_clips
from core50_dino.core50_data import load_clip_frames
from core50_dino.embedding_backend import create_embedding_backend
from core50_dino.paths import DEFAULT_CATEGORY_CACHE
from core50_dino.paths import PROTOTYPE_OBJ
from core50_dino.subclass_prototypes import PrototypeGallery
from core50_dino.subclass_prototypes import build_prototypes
from core50_dino.subclass_voting import majority_vote
from core50_dino.subclass_voting import prepare_frame_for_embed
from core50_dino.subclass_voting import vote_frame_indices


def _acc(ok: int, n: int) -> float:
    return ok / n if n else 0.0


def _proto_predict(
    gallery: PrototypeGallery,
    embedder,
    images: list,
    category: str,
) -> str:
    preds = []
    for img in images:
        emb = embedder.embed(img)
        pred, _ = gallery.predict_in_category(emb, category)
        preds.append(pred)
    return majority_vote(preds) if len(preds) > 1 else preds[0]


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser(description="Subclass-only eval (no Moondream)")
    p.add_argument(
        "--data-root",
        default=os.environ.get(
            "CORE50_DATA_ROOT",
            "/home/manav/snn-project/psnn_video_bundle/data/core50",
        ),
    )
    p.add_argument(
        "--test-session",
        type=int,
        default=7,
        help="single session id, or 0 for all test sessions (3, 7, 10)",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--t-frames", type=int, default=8)
    p.add_argument("--clip-stride", type=int, default=8)
    p.add_argument("--max-clips", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument(
        "--category-source",
        choices=("cached", "oracle"),
        default="cached",
        help="cached=pred_category from prior run; oracle=GT category (upper bound)",
    )
    p.add_argument(
        "--category-cache",
        type=Path,
        default=DEFAULT_CATEGORY_CACHE,
    )
    p.add_argument(
        "--methods",
        default="proto,proto_vote",
        help="proto, proto_vote (DINO only in this repo)",
    )
    p.add_argument("--vote-frames", type=int, default=3, help="1=middle; 3=three frames; 5/8=spread or all")
    p.add_argument(
        "--vote-pattern",
        choices=("consecutive", "wide"),
        default="consecutive",
        help="consecutive=T-1,T,T+1; wide=T-2,T,T+2 (only when vote-frames=3)",
    )
    p.add_argument("--embed-model", choices=("dino_small", "dino_base"), default="dino_small")
    p.add_argument("--train-clip-stride", type=int, default=8)
    p.add_argument(
        "--prototypes-path",
        type=Path,
        default=PROTOTYPE_OBJ,
        help="DINO gallery (default: no-bbox full-frame)",
    )
    p.add_argument("--rebuild-prototypes", action="store_true")
    p.add_argument(
        "--use-bbox",
        action="store_true",
        default=False,
        help="legacy CORe50 bbox crop (default: full frame, no bbox)",
    )
    p.add_argument("--no-bbox", action="store_true", help="explicit full frame (default behaviour)")
    args = p.parse_args()

    use_bbox = args.use_bbox and not args.no_bbox
    methods = {m.strip() for m in args.methods.split(",") if m.strip()}
    unsupported = methods - {"proto", "proto_vote"}
    if unsupported:
        raise SystemExit(
            f"This repo is DINO-only. Unsupported methods: {sorted(unsupported)}. "
            "Use --methods proto,proto_vote"
        )
    need_proto = bool(methods & {"proto", "proto_vote"})

    proto_path = args.prototypes_path or Path(
        f"outputs/prototypes/dino_{args.embed_model}_s{args.train_clip_stride}"
        f"{'_bbox' if use_bbox else '_full'}.npz"
    )

    import random

    test_sessions = CORE50_TEST_SESSIONS if args.test_session == 0 else (args.test_session,)
    clips = list_test_clips(
        args.data_root,
        t_frames=args.t_frames,
        clip_stride=args.clip_stride,
        sessions=test_sessions,
    )
    if args.max_clips:
        clips = random.Random(args.seed).sample(clips, min(args.max_clips, len(clips)))

    cat_cache: dict | None = None
    if args.category_source == "cached":
        cat_cache = load_category_cache(args.category_cache)
        print(f"Loaded {len(cat_cache)} cached categories from {args.category_cache}")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    ses_tag = "s3s7s10" if args.test_session == 0 else f"s{args.test_session}"
    run_dir = args.run_dir or Path(f"outputs/eval_subclass_only/{ses_tag}_{ts}")
    run_dir.mkdir(parents=True, exist_ok=True)

    gallery = embedder = None
    if need_proto:
        embedder = create_embedding_backend(args.embed_model, device=args.device)
        if args.rebuild_prototypes or not proto_path.is_file():
            print(f"Building prototypes → {proto_path}")
            gallery = build_prototypes(
                args.data_root,
                embedder,
                train_sessions=CORE50_TRAIN_SESSIONS,
                t_frames=args.t_frames,
                clip_stride=args.train_clip_stride,
                use_bbox=use_bbox,
            )
            gallery.save(proto_path, meta={"embed_model": args.embed_model, "use_bbox": use_bbox})
        else:
            gallery = PrototypeGallery.load(proto_path)
            print(f"Loaded prototypes: {proto_path}")

    bbox_root = os.path.join(args.data_root, "bbox")
    bbox_loader = BboxLoader(bbox_root) if use_bbox else None
    vote_idxs = vote_frame_indices(
        args.t_frames, args.vote_frames, pattern=args.vote_pattern
    )

    def _images_for_clip(clip_ref, frames, *, with_bbox: bool) -> tuple[list, list]:
        loader = BboxLoader(bbox_root) if with_bbox else None
        imgs = [
            prepare_frame_for_embed(
                args.data_root,
                clip_ref,
                fi,
                frames=frames,
                use_bbox=with_bbox,
                bbox_loader=loader,
                bbox_expand=1.2,
            )
            for fi in vote_idxs
        ]
        mid = args.t_frames // 2
        single = imgs[vote_idxs.index(mid)] if mid in vote_idxs else imgs[len(imgs) // 2]
        return imgs, [single]

    counters: dict[str, int] = defaultdict(int)
    rows: list[dict] = []

    for clip in tqdm(clips, desc="subclass_only"):
        key = (clip.session, clip.object_id, clip.start_frame)
        gt_obj = clip.object_name
        if args.category_source == "oracle":
            pred_cat = clip.category_name
        else:
            pred_cat = cat_cache.get(key, "unknown") if cat_cache else "unknown"

        frames = load_clip_frames(args.data_root, clip, t_frames=args.t_frames)
        vote_images, single_list = _images_for_clip(clip, frames, with_bbox=use_bbox)
        single_image = single_list[0]
        row: dict = {
            "session": clip.session,
            "object_id": clip.object_id,
            "start_frame": clip.start_frame,
            "gt_object": gt_obj,
            "pred_category": pred_cat,
            "category_source": args.category_source,
        }

        if need_proto and gallery and embedder:
            if "proto" in methods:
                p1 = _proto_predict(gallery, embedder, [single_image], pred_cat)
                row["pred_proto"] = p1
                row["ok_proto"] = p1 == gt_obj
            if "proto_vote" in methods:
                pv = _proto_predict(gallery, embedder, vote_images, pred_cat)
                row["pred_proto_vote"] = pv
                row["ok_proto_vote"] = pv == gt_obj

        rows.append(row)
        for k in ("ok_proto", "ok_proto_vote"):
            if k in row and row[k]:
                counters[k] += 1

    n = len(rows)
    per_session: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        ses = int(r["session"])
        per_session[ses]["n"] += 1
        for k in ("ok_proto", "ok_proto_vote"):
            if k in r and r[k]:
                per_session[ses][k] += 1

    summary = {
        "timestamp_utc": ts,
        "test_session": args.test_session,
        "test_sessions": list(test_sessions),
        "n_clips": n,
        "category_source": args.category_source,
        "category_cache": str(args.category_cache) if args.category_source == "cached" else None,
        "use_bbox": use_bbox,
        "embed_model": args.embed_model,
        "prototypes_path": str(proto_path) if need_proto else None,
        "vote_frames": args.vote_frames,
        "vote_pattern": args.vote_pattern if args.vote_frames == 3 else None,
        "vote_indices": vote_idxs,
        "methods": sorted(methods),
        "subclass_accuracy": {},
    }
    label_map = {
        "ok_proto": "proto_single",
        "ok_proto_vote": "proto_vote",
    }
    for ck, name in label_map.items():
        if any(ck in r for r in rows):
            summary["subclass_accuracy"][name] = _acc(counters[ck], n)

    summary["per_session_subclass_accuracy"] = {}
    for ses, sc in sorted(per_session.items()):
        sn = sc["n"]
        summary["per_session_subclass_accuracy"][str(ses)] = {
            label_map[ck]: _acc(sc[ck], sn)
            for ck in label_map
            if any(ck in r for r in rows if r["session"] == ses)
        }

    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    if rows:
        with open(run_dir / "per_clip.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    ses_label = "sessions " + ",".join(str(s) for s in test_sessions)
    print(f"\n=== Subclass-only eval ({ses_label}, n={n}) ===")
    print(f"Category: {args.category_source}  bbox={use_bbox}  embed={args.embed_model}")
    for name, acc in summary["subclass_accuracy"].items():
        print(f"  {name}: {acc * 100:.2f}%")
    if len(test_sessions) > 1:
        print("Per session:")
        for ses, accs in summary["per_session_subclass_accuracy"].items():
            parts = "  ".join(f"{k}={v * 100:.1f}%" for k, v in accs.items())
            print(f"  s{ses}: {parts}")
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    main()

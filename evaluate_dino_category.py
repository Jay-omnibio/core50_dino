#!/usr/bin/env python3
"""DINO 10-way category classification (prototype nearest-neighbor, no Moondream)."""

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

from core50_dino.core50_data import CORE50_TEST_SESSIONS
from core50_dino.core50_data import CORE50_TRAIN_SESSIONS
from core50_dino.core50_data import list_test_clips
from core50_dino.core50_data import load_clip_frames
from core50_dino.embedding_backend import create_embedding_backend
from core50_dino.paths import PROTOTYPE_CAT10
from core50_dino.subclass_prototypes import CategoryPrototypeGallery
from core50_dino.subclass_prototypes import build_category_prototypes
from core50_dino.subclass_voting import majority_vote
from core50_dino.subclass_voting import prepare_frame_for_embed
from core50_dino.subclass_voting import vote_frame_indices


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser(description="DINO 10-way category eval")
    p.add_argument(
        "--data-root",
        default=os.environ.get(
            "CORE50_DATA_ROOT",
            "/home/manav/snn-project/psnn_video_bundle/data/core50",
        ),
    )
    p.add_argument("--test-session", type=int, default=7, help="0 = sessions 3,7,10")
    p.add_argument("--device", default="cuda")
    p.add_argument("--t-frames", type=int, default=8)
    p.add_argument("--clip-stride", type=int, default=8)
    p.add_argument("--vote-frames", type=int, default=1)
    p.add_argument("--vote-pattern", choices=("consecutive", "wide"), default="consecutive")
    p.add_argument(
        "--prototypes-path",
        type=Path,
        default=PROTOTYPE_CAT10,
    )
    p.add_argument("--rebuild-prototypes", action="store_true")
    p.add_argument("--train-clip-stride", type=int, default=8)
    p.add_argument("--run-dir", type=Path, default=None)
    args = p.parse_args()

    test_sessions = CORE50_TEST_SESSIONS if args.test_session == 0 else (args.test_session,)
    embedder = create_embedding_backend("dino_small", device=args.device)

    if args.rebuild_prototypes or not args.prototypes_path.is_file():
        print(f"Building 10-way category prototypes → {args.prototypes_path}")
        gallery = build_category_prototypes(
            args.data_root,
            embedder,
            train_sessions=CORE50_TRAIN_SESSIONS,
            clip_stride=args.train_clip_stride,
            use_bbox=False,
        )
        gallery.save(
            args.prototypes_path,
            meta={"embed": "dino_small", "use_bbox": False, "clip_stride": args.train_clip_stride},
        )
    else:
        gallery = CategoryPrototypeGallery.load(args.prototypes_path)
        print(f"Loaded category prototypes: {args.prototypes_path}")

    clips = list_test_clips(
        args.data_root,
        t_frames=args.t_frames,
        clip_stride=args.clip_stride,
        sessions=test_sessions,
    )
    vote_idxs = vote_frame_indices(args.t_frames, args.vote_frames, pattern=args.vote_pattern)

    ses_tag = "s3s7s10" if args.test_session == 0 else f"s{args.test_session}"
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.run_dir or Path(f"outputs/eval_dino_category/{ses_tag}_cat10_{ts}")
    run_dir.mkdir(parents=True, exist_ok=True)

    ok_single = ok_vote = 0
    per_session: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    rows: list[dict] = []

    for clip in tqdm(clips, desc="dino_cat10"):
        gt = clip.category_name
        frames = load_clip_frames(args.data_root, clip, t_frames=args.t_frames)
        mid = args.t_frames // 2
        mid_img = prepare_frame_for_embed(
            args.data_root,
            clip,
            mid,
            frames=frames,
            use_bbox=False,
            bbox_loader=None,
            bbox_expand=1.2,
        )
        pred_single, _ = gallery.predict(embedder.embed(mid_img))

        preds = []
        for fi in vote_idxs:
            img = prepare_frame_for_embed(
                args.data_root,
                clip,
                fi,
                frames=frames,
                use_bbox=False,
                bbox_loader=None,
                bbox_expand=1.2,
            )
            pred, _ = gallery.predict(embedder.embed(img))
            preds.append(pred)

        pred_vote = majority_vote(preds) if len(preds) > 1 else preds[0]

        ok_s = pred_single == gt
        ok_v = pred_vote == gt
        ok_single += int(ok_s)
        ok_vote += int(ok_v)
        ses = clip.session
        per_session[ses]["n"] += 1
        per_session[ses]["ok_single"] += int(ok_s)
        per_session[ses]["ok_vote"] += int(ok_v)

        rows.append(
            {
                "session": clip.session,
                "object_id": clip.object_id,
                "start_frame": clip.start_frame,
                "gt_category": gt,
                "pred_single": pred_single,
                "pred_vote": pred_vote,
                "correct_single": ok_s,
                "correct_vote": ok_v,
            }
        )

    n = len(rows)

    def _acc(ok: int, total: int) -> float:
        return ok / total if total else 0.0

    summary = {
        "timestamp_utc": ts,
        "test_sessions": list(test_sessions),
        "n_clips": n,
        "t_frames": args.t_frames,
        "vote_frames": args.vote_frames,
        "vote_indices": vote_idxs,
        "prototypes_path": str(args.prototypes_path),
        "category_accuracy": {
            "single_middle": _acc(ok_single, n),
            "vote": _acc(ok_vote, n) if args.vote_frames > 1 else _acc(ok_single, n),
        },
        "per_session": {
            str(ses): {
                "n": sc["n"],
                "single": _acc(sc["ok_single"], sc["n"]),
                "vote": _acc(sc["ok_vote"], sc["n"]),
            }
            for ses, sc in sorted(per_session.items())
        },
    }

    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    if rows:
        with open(run_dir / "per_clip.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print(f"\n=== DINO 10-way category (n={n}) ===")
    for k, v in summary["category_accuracy"].items():
        print(f"  {k}: {v * 100:.2f}%")
    if len(test_sessions) > 1:
        for ses, accs in summary["per_session"].items():
            print(f"  session {ses}: single={accs['single']*100:.2f}% vote={accs['vote']*100:.2f}%")
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    main()

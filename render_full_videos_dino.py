#!/usr/bin/env python3
"""
Render full CORe50 object sequences with DINO labels @ 1 Hz (5-frame vote per second).

Modes:
  category      — 10-way DINO category only
  hierarchical  — DINO category vote → DINO subclass vote; display object id

Low confidence (low score or small margin): show small vote-frame thumbnails.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from core50_dino.core50_data import CORE50_CATEGORY_NAMES
from core50_dino.core50_data import CORE50_OBJECT_NAMES
from core50_dino.core50_data import frame_dir
from core50_dino.embedding_backend import create_embedding_backend
from core50_dino.merge_videos import merge_video_files
from core50_dino.subclass_prototypes import CategoryPrototypeGallery
from core50_dino.subclass_prototypes import PrototypeGallery
from core50_dino.subclass_voting import majority_vote
from core50_dino.paths import PROTOTYPE_CAT10
from core50_dino.paths import PROTOTYPE_OBJ
from core50_dino.subclass_voting import vote_frame_indices


def _bgr_to_pil(frame_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


def _window_offsets(interval_frames: int, n_vote: int) -> list[int]:
    return vote_frame_indices(interval_frames, n_vote)


def _category_predict(gallery: CategoryPrototypeGallery, emb: np.ndarray) -> tuple[str, float, float]:
    scores = gallery.vectors @ emb
    order = np.argsort(scores)[::-1]
    best = int(order[0])
    top1 = float(scores[best])
    top2 = float(scores[order[1]]) if len(order) > 1 else top1
    return CORE50_CATEGORY_NAMES[best], top1, top1 - top2


def _is_confident(score: float, margin: float, *, min_score: float, min_margin: float) -> bool:
    return score >= min_score and margin >= min_margin


def _paste_thumbnails(
    frame_bgr: np.ndarray,
    thumbs: list[np.ndarray],
    *,
    size: int = 28,
) -> np.ndarray:
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    pad = 2
    x0 = w - pad - len(thumbs) * (size + pad)
    y0 = h - pad - size - 36
    for i, th in enumerate(thumbs):
        x = x0 + i * (size + pad)
        if y0 < 0 or x < 0:
            continue
        small = cv2.resize(th, (size, size), interpolation=cv2.INTER_NEAREST)
        out[y0 : y0 + size, x : x + size] = small
        cv2.rectangle(out, (x, y0), (x + size, y0 + size), (200, 200, 200), 1)
    return out


def _draw_overlay(
    frame_bgr: np.ndarray,
    *,
    session: int,
    object_id: int,
    gt_label: str,
    pred_label: str,
    pred_cat: str | None,
    pred_idx: int,
    interval_s: float,
    confident: bool,
    score: float,
    margin: float,
    vote_thumbs: list[np.ndarray] | None,
) -> np.ndarray:
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    ok = pred_label == gt_label
    accent = (40, 200, 40) if ok else (40, 40, 220)
    scale = max(0.32, min(0.55, h / 420.0))
    thickness = 1

    top_lines = [f"s{session} o{object_id}  GT:{gt_label}"]
    top_bar_h = min(h // 4, 20)
    strip = out[0:top_bar_h, :].copy()
    cv2.rectangle(strip, (0, 0), (w, top_bar_h), (0, 0, 0), -1)
    out[0:top_bar_h, :] = cv2.addWeighted(out[0:top_bar_h, :], 0.55, strip, 0.45, 0)
    cv2.putText(
        out, top_lines[0], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA
    )

    status = "OK" if ok else "WRONG"
    conf_tag = "" if confident else " LOW"
    bot_lines = [
        f"#{pred_idx} {interval_s:g}s  DINO",
        f"Pred:{pred_label} {status}{conf_tag}",
        f"sc={score:.2f} m={margin:.2f}",
    ]
    if pred_cat and pred_cat != pred_label:
        bot_lines.insert(2, f"cat:{pred_cat}")

    bot_bar_h = min(h // 2, 12 + 14 * len(bot_lines))
    y0 = h - bot_bar_h
    strip_b = out[y0:h, :].copy()
    cv2.rectangle(strip_b, (0, 0), (w, bot_bar_h), (0, 0, 0), -1)
    out[y0:h, :] = cv2.addWeighted(out[y0:h, :], 0.55, strip_b, 0.45, 0)
    cv2.line(out, (0, y0), (w, y0), accent, 2)
    for i, line in enumerate(bot_lines):
        cv2.putText(
            out,
            line,
            (4, y0 + 12 + i * 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale * 0.9,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    if not confident and vote_thumbs:
        out = _paste_thumbnails(out, vote_thumbs)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Full CORe50 videos with DINO @ 1Hz")
    p.add_argument(
        "--data-root",
        default=os.environ.get(
            "CORE50_DATA_ROOT",
            "/home/manav/snn-project/psnn_video_bundle/data/core50",
        ),
    )
    p.add_argument("--mode", choices=("category", "hierarchical"), required=True)
    p.add_argument("--sessions", type=str, default="7")
    p.add_argument("--object-id", type=int, default=None)
    p.add_argument("--random-k", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--interval-s", type=float, default=1.0)
    p.add_argument("--vote-per-sec", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--min-score", type=float, default=0.55, help="below → show vote thumbnails")
    p.add_argument("--min-margin", type=float, default=0.04, help="top1-top2 below → show thumbnails")
    p.add_argument(
        "--cat-prototypes",
        type=Path,
        default=PROTOTYPE_CAT10,
    )
    p.add_argument(
        "--obj-prototypes",
        type=Path,
        default=PROTOTYPE_OBJ,
    )
    p.add_argument("--merge", action="store_true")
    p.add_argument("--merge-out", type=Path, default=None)
    args = p.parse_args()

    if args.out_dir is None:
        sub = "cat10" if args.mode == "category" else "hier50"
        args.out_dir = Path(f"outputs/full_videos_dino/s7_{sub}_100")

    sessions = tuple(int(s.strip()) for s in args.sessions.split(",") if s.strip())
    rng = random.Random(args.seed)
    if args.object_id is not None:
        pairs = [(ses, int(args.object_id)) for ses in sessions]
    else:
        all_pairs = [(ses, obj) for ses in sessions for obj in range(1, 51)]
        pairs = rng.sample(all_pairs, k=min(int(args.random_k), len(all_pairs)))

    embedder = create_embedding_backend("dino_small", device=args.device)
    cat_gallery = CategoryPrototypeGallery.load(args.cat_prototypes)
    obj_gallery = (
        PrototypeGallery.load(args.obj_prototypes) if args.mode == "hierarchical" else None
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    second_rows: list[dict] = []
    written: list[Path] = []

    interval_frames = max(1, int(round(args.interval_s * float(args.fps))))
    win_offs = _window_offsets(interval_frames, args.vote_per_sec)

    for ses, obj_id in pairs:
        d = frame_dir(args.data_root, ses, obj_id)
        if not os.path.isdir(d):
            continue
        files = sorted(f for f in os.listdir(d) if f.endswith(".png"))
        if not files:
            continue

        first = cv2.imread(str(Path(d) / files[0]))
        if first is None:
            continue
        h, w = first.shape[:2]

        gt_obj = CORE50_OBJECT_NAMES[obj_id - 1]
        gt_cat = CORE50_CATEGORY_NAMES[(obj_id - 1) // 5]
        gt_display = gt_cat if args.mode == "category" else gt_obj

        out_path = args.out_dir / f"s{ses}_o{obj_id}_dino.mp4"
        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (w, h)
        )

        pred_idx = 0
        state = {
            "pred": "...",
            "pred_cat": "...",
            "score": 0.0,
            "margin": 0.0,
            "confident": True,
            "thumbs": None,
        }

        n_frames = len(files)
        tick = 0
        while tick * interval_frames < n_frames:
            i0 = tick * interval_frames
            idxs = [min(i0 + off, n_frames - 1) for off in win_offs]
            vote_bgr = [cv2.imread(str(Path(d) / files[i])) for i in idxs]
            vote_bgr = [f for f in vote_bgr if f is not None]
            if not vote_bgr:
                tick += 1
                continue

            pred_idx += 1
            cat_preds: list[str] = []
            cat_scores: list[float] = []
            cat_margins: list[float] = []
            obj_preds: list[str] = []
            obj_scores: list[float] = []
            obj_margins: list[float] = []

            for fb in vote_bgr:
                emb = embedder.embed(_bgr_to_pil(fb))
                c, cs, cm = _category_predict(cat_gallery, emb)
                cat_preds.append(c)
                cat_scores.append(cs)
                cat_margins.append(cm)

            pred_cat = majority_vote(cat_preds)

            if obj_gallery is not None:
                for fb in vote_bgr:
                    emb = embedder.embed(_bgr_to_pil(fb))
                    o, ws = obj_gallery.predict_in_category(emb, pred_cat)
                    obj_preds.append(o)
                    by_name, _, _ = obj_gallery.scores_in_category(emb, pred_cat)
                    vals = sorted(by_name.values(), reverse=True)
                    om = vals[0] - vals[1] if len(vals) > 1 else vals[0]
                    obj_scores.append(ws)
                    obj_margins.append(om)

            if args.mode == "category":
                pred_label = pred_cat
                # confidence from frames that voted for winner
                sel = [i for i, p in enumerate(cat_preds) if p == pred_cat]
                score = float(np.mean([cat_scores[i] for i in sel])) if sel else 0.0
                margin = float(np.mean([cat_margins[i] for i in sel])) if sel else 0.0
            else:
                assert obj_gallery is not None
                # subclass vote using per-frame category preds, then vote objects
                pred_label = majority_vote(obj_preds)
                sel = [i for i, p in enumerate(obj_preds) if p == pred_label]
                score = float(np.mean([obj_scores[i] for i in sel])) if sel else 0.0
                margin = float(np.mean([obj_margins[i] for i in sel])) if sel else 0.0

            confident = _is_confident(
                score, margin, min_score=args.min_score, min_margin=args.min_margin
            )
            thumbs = None if confident else [cv2.resize(f, (28, 28)) for f in vote_bgr[:5]]

            state = {
                "pred": pred_label,
                "pred_cat": pred_cat,
                "score": score,
                "margin": margin,
                "confident": confident,
                "thumbs": thumbs,
            }

            second_rows.append(
                {
                    "session": ses,
                    "object_id": obj_id,
                    "second_index": pred_idx,
                    "start_frame": i0,
                    "gt_category": gt_cat,
                    "gt_object": gt_obj,
                    "pred_category": pred_cat,
                    "pred_object": pred_label if args.mode == "hierarchical" else pred_cat,
                    "correct_category": pred_cat == gt_cat,
                    "correct_object": (pred_label == gt_obj) if args.mode == "hierarchical" else None,
                    "correct_display": pred_label == gt_display,
                    "score": round(score, 4),
                    "margin": round(margin, 4),
                    "confident": confident,
                    "vote_frame_indices": idxs,
                }
            )

            i1 = min((tick + 1) * interval_frames, n_frames)
            for i in range(i0, i1):
                frame = cv2.imread(str(Path(d) / files[i]))
                if frame is None:
                    continue
                out = _draw_overlay(
                    frame,
                    session=ses,
                    object_id=obj_id,
                    gt_label=gt_display,
                    pred_label=state["pred"],
                    pred_cat=state["pred_cat"] if args.mode == "hierarchical" else None,
                    pred_idx=pred_idx,
                    interval_s=float(args.interval_s),
                    confident=state["confident"],
                    score=state["score"],
                    margin=state["margin"],
                    vote_thumbs=state["thumbs"],
                )
                writer.write(out)
            tick += 1

        writer.release()
        written.append(out_path)
        manifest.append(
            {
                "path": str(out_path),
                "session": ses,
                "object_id": obj_id,
                "gt_category": gt_cat,
                "gt_object": gt_obj,
                "mode": args.mode,
            }
        )

    # Per-second accuracy
    n_sec = len(second_rows)
    ok_display = sum(1 for r in second_rows if r["correct_display"])
    ok_cat = sum(1 for r in second_rows if r["correct_category"])
    summary = {
        "mode": args.mode,
        "n_videos": len(written),
        "n_seconds": n_sec,
        "vote_per_second": args.vote_per_sec,
        "interval_s": args.interval_s,
        "accuracy_per_second": {
            "display_label": ok_display / n_sec if n_sec else 0.0,
            "category": ok_cat / n_sec if n_sec else 0.0,
        },
        "confident_fraction": sum(1 for r in second_rows if r["confident"]) / n_sec if n_sec else 0.0,
    }
    if args.mode == "hierarchical":
        ok_obj = sum(1 for r in second_rows if r.get("correct_object"))
        summary["accuracy_per_second"]["object"] = ok_obj / n_sec if n_sec else 0.0

    with open(args.out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    with open(args.out_dir / "per_second.csv", "w", newline="") as f:
        if second_rows:
            w = csv.DictWriter(f, fieldnames=list(second_rows[0].keys()))
            w.writeheader()
            w.writerows(second_rows)
    with open(args.out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    if args.merge and written:
        merge_out = args.merge_out or (args.out_dir / "all_dino_merged.mp4")
        merge_video_files(written, merge_out, fps=float(args.fps), gap_title=True)
        print(f"Merged: {merge_out}")

    print(f"\n=== DINO full video ({args.mode}) ===")
    print(f"Videos: {len(written)}  Seconds scored: {n_sec}")
    for k, v in summary["accuracy_per_second"].items():
        print(f"  {k} accuracy (per 1s vote): {v * 100:.2f}%")
    print(f"  confident ticks: {summary['confident_fraction'] * 100:.1f}%")
    print(f"Output: {args.out_dir}")


if __name__ == "__main__":
    main()

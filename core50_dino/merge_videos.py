#!/usr/bin/env python3
"""Concatenate clip MP4s into one file (optionally from manifest order)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def _read_video(path: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 8.0
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def _title_card(w: int, h: int, text: str, fps: float, hold_s: float = 0.6) -> list[np.ndarray]:
    n = max(1, int(fps * hold_s))
    card = np.zeros((h, w, 3), dtype=np.uint8)
    scale = max(0.35, min(0.7, h / 380.0))
    cv2.putText(
        card,
        text,
        (12, h // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return [card.copy() for _ in range(n)]


def merge_video_files(
    paths: list[Path],
    out_path: Path,
    *,
    fps: float = 8.0,
    gap_title: bool = True,
) -> None:
    if not paths:
        raise ValueError("No videos to merge")
    all_frames: list[np.ndarray] = []
    w, h = 0, 0
    for i, p in enumerate(tqdm(paths, desc="merge")):
        frames, vfps = _read_video(p)
        if not frames:
            continue
        if w == 0:
            h, w = frames[0].shape[:2]
            fps = vfps or fps
        else:
            frames = [
                cv2.resize(f, (w, h), interpolation=cv2.INTER_NEAREST) if f.shape[:2] != (h, w) else f
                for f in frames
            ]
        if gap_title and i > 0:
            all_frames.extend(_title_card(w, h, f"--- clip {i + 1}/{len(paths)} ---", fps))
        all_frames.extend(frames)

    if not all_frames:
        raise RuntimeError("No frames read from input videos")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )
    for fr in all_frames:
        writer.write(fr)
    writer.release()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("input_dir", type=Path, help="folder with .mp4 clips")
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="output file (default: input_dir/all_clips_merged.mp4)",
    )
    p.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="use manifest.json order if present",
    )
    p.add_argument("--fps", type=float, default=8.0)
    p.add_argument("--no-gap", action="store_true", help="no title cards between clips")
    args = p.parse_args()

    indir = args.input_dir
    manifest_path = args.manifest or (indir / "manifest.json")
    if manifest_path.is_file():
        with open(manifest_path) as f:
            entries = json.load(f)
        paths = [Path(e["path"]) for e in entries]
        paths = [p if p.is_file() else indir / p.name for p in paths]
    else:
        # Default: merge any mp4s in the folder.
        # (Some pipelines name files s7_o36_full.mp4 instead of clip_000_*.mp4.)
        paths = sorted(indir.glob("*.mp4"))

    paths = [p for p in paths if p.is_file()]
    out = args.output or (indir / "all_clips_merged.mp4")
    merge_video_files(paths, out, fps=args.fps, gap_title=not args.no_gap)
    print(f"Wrote {out} ({len(paths)} clips)")


if __name__ == "__main__":
    main()

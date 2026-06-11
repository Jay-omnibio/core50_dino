#!/usr/bin/env python3
"""Plot DINO 5-way scores: green = correct, red = wrong."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--scores",
        type=Path,
        default=Path("outputs/dino_score_export/s7_nobbox_cached/per_clip_scores.jsonl"),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/dino_score_export/s7_nobbox_cached/plots"),
    )
    args = p.parse_args()

    rows = _load_rows(args.scores)
    if not rows:
        raise SystemExit(f"No rows in {args.scores}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    correct = np.array([bool(r["correct"]) for r in rows])
    winner = np.array([float(r["winner_score"]) for r in rows])
    gt_score = np.array([float(r["gt_object_score"] or 0.0) for r in rows])
    margin = np.array([float(r["margin_top1_top2"] or 0.0) for r in rows])
    idx = np.arange(n)

    green = "#2ca02c"
    red = "#d62728"
    colors = np.where(correct, green, red)

    # --- 1) All clips: chosen (winner) score ---
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.scatter(idx[correct], winner[correct], c=green, s=8, alpha=0.7, label=f"correct ({correct.sum()})")
    ax.scatter(idx[~correct], winner[~correct], c=red, s=12, alpha=0.8, label=f"wrong ({(~correct).sum()})")
    ax.set_xlabel("Test clip index")
    ax.set_ylabel("Chosen subclass score (cosine)")
    ax.set_title(f"DINO no-bbox — winner score per clip (n={n}, acc={correct.mean()*100:.1f}%)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    p1 = args.out_dir / "01_winner_score_all_clips.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # --- 2) Heatmap: every clip × 5 subclass scores ---
    mat = np.zeros((n, 5), dtype=np.float32)
    for i, r in enumerate(rows):
        scores = r["scores_5way"]
        vals = sorted(scores.values(), reverse=True)
        for j in range(min(5, len(vals))):
            mat[i, j] = vals[j]
    # columns: rank 1..5 within the 5-way bucket (highest to lowest)

    fig, (ax_bar, ax_hm) = plt.subplots(
        1, 2, figsize=(10, 12), gridspec_kw={"width_ratios": [0.06, 1]}
    )
    bar_img = np.where(correct[:, None], 1.0, 0.0)
    ax_bar.imshow(bar_img, aspect="auto", cmap=matplotlib.colors.ListedColormap([red, green]), vmin=0, vmax=1)
    ax_bar.set_xticks([])
    ax_bar.set_ylabel("Clip index")
    ax_bar.set_title("OK?")

    im = ax_hm.imshow(mat, aspect="auto", cmap="viridis", vmin=0.4, vmax=1.0)
    ax_hm.set_xlabel("Subclass rank in 5-way (1=highest score)")
    ax_hm.set_ylabel("Clip index")
    ax_hm.set_title("All 5 subclass scores (sorted high→low per clip)")
    plt.colorbar(im, ax=ax_hm, fraction=0.02, label="cosine score")
    fig.tight_layout()
    p2 = args.out_dir / "02_heatmap_5way_scores.png"
    fig.savefig(p2, dpi=120)
    plt.close(fig)

    # --- 3) GT object score vs chosen score ---
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(gt_score[correct], winner[correct], c=green, s=10, alpha=0.6, label="correct")
    ax.scatter(gt_score[~correct], winner[~correct], c=red, s=14, alpha=0.75, label="wrong")
    lim = (0.35, 1.02)
    ax.plot(lim, lim, "k--", alpha=0.35, lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Ground-truth object score")
    ax.set_ylabel("Chosen (winner) score")
    ax.set_title("GT vs chosen score\n(wrong picks: winner ≠ GT object)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    p3 = args.out_dir / "03_gt_score_vs_winner.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)

    # --- 4) Margin (top1 - top2) ---
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.scatter(idx[correct], margin[correct], c=green, s=8, alpha=0.7, label="correct")
    ax.scatter(idx[~correct], margin[~correct], c=red, s=12, alpha=0.8, label="wrong")
    ax.set_xlabel("Test clip index")
    ax.set_ylabel("Margin (winner − 2nd)")
    ax.set_title("Decision margin per clip")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    p4 = args.out_dir / "04_margin_top1_top2.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)

    # --- 5) Sample wrong clips: 5 bars each (up to 24 examples) ---
    wrong_rows = [r for r in rows if not r["correct"]][:24]
    if wrong_rows:
        fig, axes = plt.subplots(4, 6, figsize=(16, 10))
        axes = axes.flatten()
        for ax, r in zip(axes, wrong_rows):
            names = list(r["scores_5way"].keys())
            vals = [r["scores_5way"][k] for k in names]
            bar_colors = [green if k == r["gt_object"] else red if k == r["pred_object"] else "#aaaaaa" for k in names]
            ax.bar(range(5), vals, color=bar_colors)
            ax.set_xticks(range(5))
            ax.set_xticklabels([k.replace(r["gt_category"], "")[:4] for k in names], fontsize=6, rotation=45)
            ax.set_ylim(0.35, 1.0)
            ax.set_title(f"gt:{r['gt_object'][-1]} pred:{r['pred_object'][-1]}", fontsize=7)
        for ax in axes[len(wrong_rows) :]:
            ax.axis("off")
        fig.suptitle("Wrong predictions — green=GT, red=chosen, gray=other", fontsize=11)
        fig.tight_layout()
        p5 = args.out_dir / "05_wrong_examples_5bars.png"
        fig.savefig(p5, dpi=150)
        plt.close(fig)

    # --- 6) Errors only (like plot 1, not all clips) ---
    cat_wrong = [r for r in rows if not r["category_correct"]]
    sub_wrong = [r for r in rows if r["category_correct"] and not r["correct"]]
    # cat wrong + sub correct = 0 on CORe50 (disjoint object namespaces)

    fig, ax = plt.subplots(figsize=(12, 5))
    if cat_wrong:
        x1 = np.arange(len(cat_wrong))
        w1 = [float(r["winner_score"]) for r in cat_wrong]
        ax.scatter(
            x1,
            w1,
            c="#e377c2",
            s=22,
            alpha=0.85,
            label=f"wrong category ({len(cat_wrong)}) — subclass always wrong",
        )
    if sub_wrong:
        offset = len(cat_wrong) + 20
        x2 = offset + np.arange(len(sub_wrong))
        w2 = [float(r["winner_score"]) for r in sub_wrong]
        ax.scatter(
            x2,
            w2,
            c="#ff7f0e",
            s=22,
            alpha=0.85,
            label=f"correct category, wrong subclass ({len(sub_wrong)})",
        )
    if cat_wrong and sub_wrong:
        ax.axvline(len(cat_wrong) + 10, color="gray", ls="--", lw=0.8, alpha=0.5)
    ax.set_xlabel("Error index (wrong-cat group | wrong-subclass group)")
    ax.set_ylabel("Chosen subclass score (cosine)")
    ax.set_title(
        f"DINO errors only (n={len(cat_wrong) + len(sub_wrong)} of {n}) — "
        "no 'wrong cat + correct sub' on CORe50"
    )
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    p6 = args.out_dir / "06_errors_only_winner_score.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)

    print(f"Saved plots to {args.out_dir}/")
    for path in sorted(args.out_dir.glob("*.png")):
        print(f"  {path}")


if __name__ == "__main__":
    main()

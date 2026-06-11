#!/usr/bin/env python3
"""Print a table of subclass-only experiment results."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    root = Path("outputs/eval_subclass_only")
    if not root.is_dir():
        print("No results yet. Run: bash run_all_subclass_accuracy.sh")
        return

    rows: list[tuple[str, str, float, str]] = []
    for summary_path in sorted(root.glob("*/summary.json")):
        if summary_path.parent.name.startswith("_"):
            continue
        data = json.loads(summary_path.read_text())
        tag = summary_path.parent.name
        src = data.get("category_source", "?")
        bbox = "bbox" if data.get("use_bbox", True) else "full"
        for method, acc in sorted(data.get("subclass_accuracy", {}).items()):
            rows.append((tag, method, acc * 100, f"{src}/{bbox}"))

    if not rows:
        print("No summaries found.")
        return

    print("\n=== Subclass accuracy results (session 7, %) ===\n")
    print(f"{'Run':<40} {'Method':<22} {'Acc%':>7}  {'Cat/Bbox':<12}")
    print("-" * 85)
    best = 0.0
    best_id = ""
    for tag, method, acc, meta in sorted(rows, key=lambda r: -r[2]):
        print(f"{tag:<40} {method:<22} {acc:>6.2f}%  {meta}")
        if "oracle" not in meta and acc > best:
            best, best_id = acc, f"{tag}/{method}"

    print("-" * 85)
    print(f"Best realistic (cached category): {best:.2f}%  ({best_id})")
    print("\nGoal: 75%+ subclass (cached). Oracle row shows upper bound if category were perfect.")


if __name__ == "__main__":
    main()

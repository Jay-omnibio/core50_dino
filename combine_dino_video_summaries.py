#!/usr/bin/env python3
"""Merge per_second.csv + summary.json from two DINO full-video runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _load_summary(path: Path) -> dict:
    return json.loads(path.read_text())


def _merge_summaries(parts: list[tuple[str, dict]], *, mode: str) -> dict:
  n_sec = sum(s["n_seconds"] for _, s in parts)
  n_vid = sum(s["n_videos"] for _, s in parts)
  acc: dict[str, float] = {}
  for key in ("display_label", "category", "object"):
    num = 0.0
    for _, s in parts:
      a = s.get("accuracy_per_second", {})
      if key not in a:
        continue
      num += a[key] * s["n_seconds"]
    if any(key in s.get("accuracy_per_second", {}) for _, s in parts):
      acc[key] = num / n_sec if n_sec else 0.0
  conf = sum(s["confident_fraction"] * s["n_seconds"] for _, s in parts) / n_sec if n_sec else 0.0
  return {
    "mode": mode,
    "batches": [{"name": n, **s} for n, s in parts],
    "n_videos_total": n_vid,
    "n_seconds_total": n_sec,
    "accuracy_per_second_combined": acc,
    "confident_fraction_combined": conf,
  }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch", action="append", nargs=2, metavar=("NAME", "DIR"), required=True)
    args = p.parse_args()

    parts: list[tuple[str, dict]] = []
    all_rows: list[dict] = []
    for name, dir_s in args.batch:
        d = Path(dir_s)
        s = _load_summary(d / "summary.json")
        parts.append((name, s))
        with open(d / "per_second.csv") as f:
            for row in csv.DictReader(f):
                row["batch"] = name
                all_rows.append(row)

    mode = parts[0][1]["mode"]
    combined = _merge_summaries(parts, mode=mode)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary_combined.json").write_text(json.dumps(combined, indent=2))
    if all_rows:
        fields = ["batch"] + [k for k in all_rows[0].keys() if k != "batch"]
        with open(args.out / "per_second_combined.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(all_rows)
    print(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()

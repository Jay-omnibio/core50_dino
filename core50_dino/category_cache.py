"""Load Moondream category predictions from a prior eval (no re-run)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ClipKey = tuple[int, int, int]


def load_category_cache(path: Path) -> dict[ClipKey, str]:
    """
    Read pred_category per clip from checkpoint.jsonl or per_clip.csv.

    Key: (session, object_id, start_frame).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Category cache not found: {path}")

    out: dict[ClipKey, str] = {}
    if path.suffix == ".jsonl":
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (int(row["session"]), int(row["object_id"]), int(row["start_frame"]))
            out[key] = str(row["pred_category"])
        return out

    if path.suffix == ".csv":
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                key = (int(row["session"]), int(row["object_id"]), int(row["start_frame"]))
                out[key] = str(row["pred_category"])
        return out

    raise ValueError(f"Unsupported cache format: {path} (use .jsonl or .csv)")

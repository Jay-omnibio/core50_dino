"""Canonical paths to shipped artifacts (prototypes, samples)."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"

PROTOTYPE_OBJ = ARTIFACTS_DIR / "prototypes" / "dino_dino_small_s8_full.npz"
PROTOTYPE_CAT10 = ARTIFACTS_DIR / "prototypes" / "dino_dino_small_cat10_s8_full.npz"
SAMPLE_VIDEO = ARTIFACTS_DIR / "sample" / "s7_o10_dino_demo.mp4"
SAMPLE_FRAMES_DIR = ARTIFACTS_DIR / "sample" / "frames_s7_o10"
DEFAULT_CATEGORY_CACHE = ARTIFACTS_DIR / "category_cache" / "s7_moondream_categories.jsonl"

#!/usr/bin/env bash
# Build DINO prototype galleries from CORe50 train sessions (8, 9, 11).
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

mkdir -p outputs/prototypes

python - <<'PY'
from pathlib import Path
from core50_dino.core50_data import CORE50_TRAIN_SESSIONS
from core50_dino.embedding_backend import create_embedding_backend
from core50_dino.subclass_prototypes import PrototypeGallery, build_prototypes, build_category_prototypes

data_root = __import__("os").environ.get("CORE50_DATA_ROOT", "")
if not data_root:
    raise SystemExit("Set CORE50_DATA_ROOT in .env or environment")

embedder = create_embedding_backend("dino_small", device="cuda")
obj_path = Path("outputs/prototypes/dino_dino_small_s8_full.npz")
cat_path = Path("outputs/prototypes/dino_dino_small_cat10_s8_full.npz")

print("Building 50-object gallery →", obj_path)
gallery = build_prototypes(
    data_root, embedder, train_sessions=CORE50_TRAIN_SESSIONS,
    t_frames=8, clip_stride=8, use_bbox=False,
)
gallery.save(obj_path, meta={"embed_model": "dino_small", "use_bbox": False})

print("Building 10-category gallery →", cat_path)
cat_gallery = build_category_prototypes(
    data_root, embedder, train_sessions=CORE50_TRAIN_SESSIONS,
    t_frames=8, clip_stride=8, use_bbox=False,
)
cat_gallery.save(cat_path, meta={"embed_model": "dino_small", "use_bbox": False})
print("Done.")
PY

#!/usr/bin/env bash
# Smoke test: imports, prototypes, single-image predict (CPU or CUDA).
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
elif [[ -f /home/jay/core50_moondream3/.venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source /home/jay/core50_moondream3/.venv/bin/activate
fi

PYTHON="${PYTHON:-python3}"
DEVICE="${DEVICE:-cuda}"
if ! "$PYTHON" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  DEVICE=cpu
  echo "CUDA not available — using CPU (slower)"
fi

echo "=== 1. Package import ==="
"$PYTHON" -c "from core50_dino.paths import PROTOTYPE_OBJ, PROTOTYPE_CAT10; print(PROTOTYPE_OBJ, PROTOTYPE_CAT10)"

echo "=== 2. Prototype files ==="
test -f artifacts/prototypes/dino_dino_small_s8_full.npz
test -f artifacts/prototypes/dino_dino_small_cat10_s8_full.npz
echo "OK"

echo "=== 3. Compile scripts ==="
"$PYTHON" -m py_compile predict_image.py evaluate_dino_category.py evaluate_subclass_only.py render_full_videos_dino.py

echo "=== 4. Load galleries ==="
"$PYTHON" - <<PY
from core50_dino.subclass_prototypes import PrototypeGallery, CategoryPrototypeGallery
from core50_dino.paths import PROTOTYPE_OBJ, PROTOTYPE_CAT10
PrototypeGallery.load(PROTOTYPE_OBJ)
CategoryPrototypeGallery.load(PROTOTYPE_CAT10)
print("galleries OK")
PY

echo "=== 5. Predict on bundled sample frames ==="
"$PYTHON" predict_image.py artifacts/sample/frames_s7_o10 --device "$DEVICE" --vote

echo ""
echo "=== All checks passed (device=$DEVICE) ==="

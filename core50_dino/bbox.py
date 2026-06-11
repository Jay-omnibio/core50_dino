"""CORe50 bounding-box loading and cropping (128×128 frames)."""

from __future__ import annotations

import os

from PIL import Image

_BBOX_SCALE = 128.0 / 350.0


class BboxLoader:
    def __init__(self, bbox_root: str) -> None:
        self.bbox_root = bbox_root
        self._cache: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}

    def _load_one(self, ses: int, obj: int) -> list[tuple[int, int, int, int]]:
        path = os.path.join(self.bbox_root, f"s{ses}", f"CropC_o{obj}.txt")
        with open(path) as f:
            lines = f.readlines()
        boxes: list[tuple[int, int, int, int]] = []
        for line in lines:
            parts = line.split(":", 1)[1].strip().split()
            x0, y0, x1, y1 = (int(p) for p in parts[:4])
            x0s = max(0, min(127, int(round(x0 * _BBOX_SCALE))))
            y0s = max(0, min(127, int(round(y0 * _BBOX_SCALE))))
            x1s = max(x0s + 1, min(128, int(round(x1 * _BBOX_SCALE))))
            y1s = max(y0s + 1, min(128, int(round(y1 * _BBOX_SCALE))))
            boxes.append((x0s, y0s, x1s, y1s))
        return boxes

    def get(self, ses: int, obj: int, frame_idx: int) -> tuple[int, int, int, int]:
        key = (ses, obj)
        if key not in self._cache:
            self._cache[key] = self._load_one(ses, obj)
        boxes = self._cache[key]
        if frame_idx >= len(boxes):
            return boxes[-1]
        return boxes[frame_idx]


def expand_bbox(
    bbox: tuple[int, int, int, int],
    factor: float,
    *,
    w: int = 128,
    h: int = 128,
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    bw = (x1 - x0) * factor
    bh = (y1 - y0) * factor
    nx0 = int(max(0, round(cx - bw / 2)))
    ny0 = int(max(0, round(cy - bh / 2)))
    nx1 = int(min(w, round(cx + bw / 2)))
    ny1 = int(min(h, round(cy + bh / 2)))
    if nx1 <= nx0:
        nx1 = min(w, nx0 + 1)
    if ny1 <= ny0:
        ny1 = min(h, ny0 + 1)
    return nx0, ny0, nx1, ny1


def crop_image(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
) -> Image.Image:
    x0, y0, x1, y1 = bbox
    return image.crop((x0, y0, x1, y1))

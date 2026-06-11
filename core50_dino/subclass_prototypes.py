"""Prototype gallery for CORe50 instance (subclass) matching within a category."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from core50_dino.core50_data import CORE50_CATEGORY_NAMES
from core50_dino.core50_data import CORE50_OBJECT_NAMES
from core50_dino.core50_data import ClipRef
from core50_dino.core50_data import list_clips
from core50_dino.core50_data import load_clip_frames
from core50_dino.core50_data import middle_frame
from core50_dino.core50_data import object_names_for_category
from core50_dino.embedding_backend import EmbeddingBackend
from core50_dino.text_utils import parse_choice


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


class PrototypeGallery:
    """One L2-normalized prototype per CORe50 object (50 total)."""

    def __init__(self, vectors: np.ndarray) -> None:
        if vectors.shape[0] != len(CORE50_OBJECT_NAMES):
            raise ValueError(f"Expected {len(CORE50_OBJECT_NAMES)} prototypes, got {vectors.shape[0]}")
        self.vectors = vectors.astype(np.float32)

    def predict_in_category(
        self,
        embedding: np.ndarray,
        category: str,
    ) -> tuple[str, float]:
        names = object_names_for_category(category)
        if not names:
            fixed = parse_choice(category, CORE50_CATEGORY_NAMES)
            if fixed:
                names = object_names_for_category(fixed)
        if not names:
            return "unknown", float("-inf")

        idxs = [CORE50_OBJECT_NAMES.index(n) for n in names]
        sub = self.vectors[idxs]
        scores = sub @ embedding
        best = int(np.argmax(scores))
        return names[best], float(scores[best])

    def scores_in_category(
        self,
        embedding: np.ndarray,
        category: str,
    ) -> tuple[dict[str, float], str, float]:
        """All cosine scores within category + winner name and score."""
        names = object_names_for_category(category)
        if not names:
            fixed = parse_choice(category, CORE50_CATEGORY_NAMES)
            if fixed:
                names = object_names_for_category(fixed)
        if not names:
            return {}, "unknown", float("-inf")

        idxs = [CORE50_OBJECT_NAMES.index(n) for n in names]
        sub = self.vectors[idxs]
        scores = sub @ embedding
        best = int(np.argmax(scores))
        by_name = {names[i]: float(scores[i]) for i in range(len(names))}
        return by_name, names[best], float(scores[best])

    def save(self, path: Path, meta: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"meta": meta or {}, "object_names": CORE50_OBJECT_NAMES}
        np.savez_compressed(path, vectors=self.vectors, meta_json=json.dumps(payload["meta"]))
        with open(path.with_suffix(".json"), "w") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> PrototypeGallery:
        data = np.load(path)
        return cls(data["vectors"])


class CategoryPrototypeGallery:
    """One L2-normalized prototype per CORe50 category (10 total)."""

    def __init__(self, vectors: np.ndarray) -> None:
        if vectors.shape[0] != len(CORE50_CATEGORY_NAMES):
            raise ValueError(
                f"Expected {len(CORE50_CATEGORY_NAMES)} category prototypes, got {vectors.shape[0]}"
            )
        self.vectors = vectors.astype(np.float32)

    def predict(self, embedding: np.ndarray) -> tuple[str, float]:
        scores = self.vectors @ embedding
        best = int(np.argmax(scores))
        return CORE50_CATEGORY_NAMES[best], float(scores[best])

    def save(self, path: Path, meta: dict | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"meta": meta or {}, "category_names": CORE50_CATEGORY_NAMES}
        np.savez_compressed(path, vectors=self.vectors, meta_json=json.dumps(payload["meta"]))
        with open(path.with_suffix(".json"), "w") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> CategoryPrototypeGallery:
        return cls(np.load(path)["vectors"])


def build_category_prototypes(
    data_root: str,
    embedder: EmbeddingBackend,
    *,
    train_sessions: tuple[int, ...],
    t_frames: int = 8,
    clip_stride: int = 8,
    use_bbox: bool = False,
    bbox_root: str | None = None,
    bbox_expand: float = 1.2,
) -> CategoryPrototypeGallery:
    """Mean DINO embedding per category from training clips (middle frame)."""
    from core50_dino.bbox import BboxLoader

    clips = list_clips(
        data_root,
        t_frames=t_frames,
        clip_stride=clip_stride,
        sessions=train_sessions,
    )
    n_cat = len(CORE50_CATEGORY_NAMES)
    sums = np.zeros((n_cat, 384), dtype=np.float64)
    counts = np.zeros(n_cat, dtype=np.int64)

    bbox_loader = BboxLoader(bbox_root or str(Path(data_root) / "bbox")) if use_bbox else None

    for clip in tqdm(clips, desc="build category prototypes"):
        image = prepare_image_for_embed(
            data_root,
            clip,
            t_frames=t_frames,
            use_bbox=use_bbox,
            bbox_loader=bbox_loader,
            bbox_expand=bbox_expand,
        )
        emb = embedder.embed(image)
        if sums.shape[1] != emb.shape[0]:
            sums = np.zeros((n_cat, emb.shape[0]), dtype=np.float64)
        cat_idx = clip.category_index
        sums[cat_idx] += emb
        counts[cat_idx] += 1

    vectors = np.zeros((n_cat, sums.shape[1]), dtype=np.float32)
    for i in range(n_cat):
        if counts[i] == 0:
            raise RuntimeError(f"No training embeddings for category {CORE50_CATEGORY_NAMES[i]}")
        v = sums[i] / counts[i]
        norm = np.linalg.norm(v)
        vectors[i] = (v / norm).astype(np.float32) if norm > 0 else v.astype(np.float32)

    return CategoryPrototypeGallery(vectors)


def build_prototypes(
    data_root: str,
    embedder: EmbeddingBackend,
    *,
    train_sessions: tuple[int, ...],
    t_frames: int = 8,
    clip_stride: int = 16,
    use_bbox: bool = True,
    bbox_root: str | None = None,
    bbox_expand: float = 1.2,
    max_clips_per_object: int | None = None,
) -> PrototypeGallery:
    from core50_dino.bbox import BboxLoader
    from core50_dino.bbox import crop_image
    from core50_dino.bbox import expand_bbox

    clips = list_clips(
        data_root,
        t_frames=t_frames,
        clip_stride=clip_stride,
        sessions=train_sessions,
    )

    sums = np.zeros((len(CORE50_OBJECT_NAMES), 384), dtype=np.float64)
    counts = np.zeros(len(CORE50_OBJECT_NAMES), dtype=np.int64)

    bbox_loader = None
    if use_bbox:
        root = bbox_root or str(Path(data_root) / "bbox")
        bbox_loader = BboxLoader(root)

    per_obj_seen: dict[int, int] = {}
    for clip in tqdm(clips, desc="build prototypes"):
        if max_clips_per_object is not None:
            n = per_obj_seen.get(clip.object_id, 0)
            if n >= max_clips_per_object:
                continue
            per_obj_seen[clip.object_id] = n + 1

        frames = load_clip_frames(data_root, clip, t_frames=t_frames)
        image = middle_frame(frames)
        frame_idx = clip.start_frame + len(frames) // 2

        if bbox_loader is not None:
            bbox = bbox_loader.get(clip.session, clip.object_id, frame_idx)
            bbox = expand_bbox(bbox, bbox_expand)
            image = crop_image(image, bbox)

        emb = embedder.embed(image)
        if sums.shape[1] != emb.shape[0]:
            sums = np.zeros((len(CORE50_OBJECT_NAMES), emb.shape[0]), dtype=np.float64)
        sums[clip.label] += emb
        counts[clip.label] += 1

    vectors = np.zeros((len(CORE50_OBJECT_NAMES), sums.shape[1]), dtype=np.float32)
    for i in range(len(CORE50_OBJECT_NAMES)):
        if counts[i] == 0:
            raise RuntimeError(f"No training embeddings for object index {i} ({CORE50_OBJECT_NAMES[i]})")
        v = sums[i] / counts[i]
        norm = np.linalg.norm(v)
        vectors[i] = (v / norm).astype(np.float32) if norm > 0 else v.astype(np.float32)

    return PrototypeGallery(vectors)


def prepare_image_for_embed(
    data_root: str,
    clip: ClipRef,
    *,
    t_frames: int,
    use_bbox: bool,
    bbox_loader,
    bbox_expand: float,
    frames: list[Image.Image] | None = None,
) -> Image.Image:
    from core50_dino.bbox import crop_image
    from core50_dino.bbox import expand_bbox

    if frames is None:
        frames = load_clip_frames(data_root, clip, t_frames=t_frames)
    image = middle_frame(frames)
    if use_bbox and bbox_loader is not None:
        frame_idx = clip.start_frame + len(frames) // 2
        bbox = bbox_loader.get(clip.session, clip.object_id, frame_idx)
        bbox = expand_bbox(bbox, bbox_expand)
        image = crop_image(image, bbox)
    return image

"""Image embeddings for prototype-based subclass matching."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from PIL import Image

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _preprocess_vit(image: Image.Image, size: int = 224):
    import torch

    img = image.convert("RGB").resize((size, size), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    for c in range(3):
        arr[:, :, c] = (arr[:, :, c] - _IMAGENET_MEAN[c]) / _IMAGENET_STD[c]
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
    return tensor


class EmbeddingBackend(ABC):
    @abstractmethod
    def embed(self, image: Image.Image) -> np.ndarray:
        """Return L2-normalized feature vector."""

    def embed_batch(self, images: list[Image.Image]) -> np.ndarray:
        return np.stack([self.embed(img) for img in images], axis=0)


DINO_MODEL_IDS = {
    "dino_small": "facebook/dinov2-small",
    "dino_base": "facebook/dinov2-base",
    "dino": "facebook/dinov2-small",
}


class DinoV2Backend(EmbeddingBackend):
    """DINOv2 via transformers (CLS token)."""

    def __init__(self, device: str = "cuda", *, model_id: str = "facebook/dinov2-small") -> None:
        import torch
        from transformers import AutoModel

        self.model_id = model_id
        self._device = device
        if device == "cuda" and not torch.cuda.is_available():
            self._device = "cpu"

        self._model = AutoModel.from_pretrained(model_id)
        self._model.eval()
        self._model.to(self._device)
        self._torch = torch

    def embed(self, image: Image.Image) -> np.ndarray:
        tensor = _preprocess_vit(image).to(self._device)
        with self._torch.no_grad():
            out = self._model(pixel_values=tensor)
        vec = out.last_hidden_state[:, 0, :].squeeze(0).float().cpu().numpy()
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.astype(np.float32)


def create_embedding_backend(
    name: str = "dino",
    *,
    device: str = "cuda",
    model_id: str | None = None,
) -> EmbeddingBackend:
    if name in ("dino", "dino_small", "dino_base"):
        mid = model_id or DINO_MODEL_IDS.get(name, DINO_MODEL_IDS["dino_small"])
        return DinoV2Backend(device=device, model_id=mid)
    raise ValueError(f"Unknown embedding backend: {name}")

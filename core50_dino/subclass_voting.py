"""Temporal frame selection and majority vote for subclass (Stage 2 only)."""

from __future__ import annotations

from collections import Counter

from PIL import Image

from core50_dino.core50_data import ClipRef


def vote_frame_indices(
    t_frames: int,
    n_vote: int,
    *,
    pattern: str = "consecutive",
) -> list[int]:
    """
    Frame indices inside a clip for subclass voting.

    n_vote=1  → middle frame only (benchmark default).
    n_vote=3, pattern=consecutive → T-1, T, T+1 (indices 3,4,5 on 8-frame clip).
    n_vote=3, pattern=wide        → T-2, T, T+2 (indices 2,4,6 on 8-frame clip).
    n_vote=5  → evenly spaced across the clip.
    """
    if n_vote <= 1:
        return [t_frames // 2]
    mid = t_frames // 2
    if n_vote == 3:
        if pattern == "wide":
            return [max(0, mid - 2), mid, min(t_frames - 1, mid + 2)]
        return [max(0, mid - 1), mid, min(t_frames - 1, mid + 1)]
    if n_vote >= t_frames:
        return list(range(t_frames))
    # Even spacing including endpoints
    step = (t_frames - 1) / max(n_vote - 1, 1)
    return sorted({min(t_frames - 1, int(round(k * step))) for k in range(n_vote)})


def prepare_frame_for_embed(
    data_root: str,
    clip: ClipRef,
    frame_offset: int,
    *,
    frames: list[Image.Image],
    use_bbox: bool,
    bbox_loader,
    bbox_expand: float,
) -> Image.Image:
    from core50_dino.bbox import crop_image
    from core50_dino.bbox import expand_bbox

    image = frames[frame_offset]
    if use_bbox and bbox_loader is not None:
        frame_idx = clip.start_frame + frame_offset
        bbox = bbox_loader.get(clip.session, clip.object_id, frame_idx)
        bbox = expand_bbox(bbox, bbox_expand)
        image = crop_image(image, bbox)
    return image


def majority_vote(predictions: list[str]) -> str:
    """Plurality vote; ties keep the earliest winning prediction."""
    valid = [p for p in predictions if p and p != "unknown"]
    if not valid:
        return "unknown"
    counts = Counter(valid)
    best_n = max(counts.values())
    winners = [p for p, n in counts.items() if n == best_n]
    for p in predictions:
        if p in winners:
            return p
    return winners[0]

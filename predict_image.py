#!/usr/bin/env python3
"""Run DINO category + subclass on one image or a folder of frames (no CORe50 dataset required)."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from core50_dino.embedding_backend import create_embedding_backend
from core50_dino.paths import PROTOTYPE_CAT10
from core50_dino.paths import PROTOTYPE_OBJ
from core50_dino.paths import SAMPLE_FRAMES_DIR
from core50_dino.subclass_prototypes import CategoryPrototypeGallery
from core50_dino.subclass_prototypes import PrototypeGallery
from core50_dino.subclass_voting import majority_vote


def _category_predict(gallery: CategoryPrototypeGallery, emb) -> tuple[str, float, float]:
    scores = gallery.vectors @ emb
    order = __import__("numpy").argsort(scores)[::-1]
    best = int(order[0])
    top1 = float(scores[best])
    top2 = float(scores[order[1]]) if len(order) > 1 else top1
    from core50_dino.core50_data import CORE50_CATEGORY_NAMES

    return CORE50_CATEGORY_NAMES[best], top1, top1 - top2


def predict_hierarchical(
    image: Image.Image,
    *,
    embedder,
    cat_gallery: CategoryPrototypeGallery,
    obj_gallery: PrototypeGallery,
) -> dict:
    emb = embedder.embed(image)
    cat, cs, cm = _category_predict(cat_gallery, emb)
    obj, os_ = obj_gallery.predict_in_category(emb, cat)
    return {
        "category": cat,
        "object": obj,
        "category_score": cs,
        "category_margin": cm,
        "object_score": os_,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="DINO predict on image(s)")
    p.add_argument(
        "input",
        type=Path,
        nargs="?",
        default=SAMPLE_FRAMES_DIR,
        help="image file or folder (default: bundled sample frames)",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--cat-prototypes", type=Path, default=PROTOTYPE_CAT10)
    p.add_argument("--obj-prototypes", type=Path, default=PROTOTYPE_OBJ)
    p.add_argument("--vote", action="store_true", help="majority vote when input is a folder")
    args = p.parse_args()

    if not args.cat_prototypes.is_file():
        raise SystemExit(f"Missing category prototypes: {args.cat_prototypes}")
    if not args.obj_prototypes.is_file():
        raise SystemExit(f"Missing object prototypes: {args.obj_prototypes}")

    paths: list[Path]
    if args.input.is_dir():
        paths = sorted(args.input.glob("*.png")) + sorted(args.input.glob("*.jpg"))
    else:
        paths = [args.input]
    if not paths:
        raise SystemExit(f"No images in {args.input}")

    embedder = create_embedding_backend("dino_small", device=args.device)
    cat_gallery = CategoryPrototypeGallery.load(args.cat_prototypes)
    obj_gallery = PrototypeGallery.load(args.obj_prototypes)

    if args.vote or len(paths) > 1:
        cats, objs = [], []
        for path in paths:
            img = Image.open(path).convert("RGB")
            emb = embedder.embed(img)
            cat, _, _ = _category_predict(cat_gallery, emb)
            cats.append(cat)
        final_cat = majority_vote(cats)
        for path in paths:
            img = Image.open(path).convert("RGB")
            emb = embedder.embed(img)
            obj, _ = obj_gallery.predict_in_category(emb, final_cat)
            objs.append(obj)
        final_obj = majority_vote(objs)
        print(f"Images: {len(paths)}  vote=True")
        print(f"  category: {final_cat}")
        print(f"  object:   {final_obj}")
        print(f"  (per-frame categories: {cats})")
    else:
        img = Image.open(paths[0]).convert("RGB")
        r = predict_hierarchical(
            img, embedder=embedder, cat_gallery=cat_gallery, obj_gallery=obj_gallery
        )
        print(f"Image: {paths[0]}")
        print(f"  category: {r['category']}  sc={r['category_score']:.3f} m={r['category_margin']:.3f}")
        print(f"  object:   {r['object']}  sc={r['object_score']:.3f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
prepare_dataset.py
------------------
Helper script for preparing a YOLO logo detection dataset.

What it does
------------
1. Validates your dataset directory structure.
2. Generates a data.yaml automatically.
3. Splits a flat labelled folder into train/val sets.
4. Optionally downloads sample logos from the web for quick testing.

Usage
-----
  # Check existing dataset
  python prepare_dataset.py --check --data dataset/

  # Generate data.yaml from an existing YOLO-structured dataset
  python prepare_dataset.py --gen-yaml --data dataset/ --classes nike adidas apple

  # Split a flat folder (images + labels side-by-side) into train/val
  python prepare_dataset.py --split --src flat_data/ --out dataset/ --val-ratio 0.2

  # Download sample reference logos for the comparator database
  python prepare_dataset.py --download-refs
"""

import argparse
import logging
import random
import shutil
import sys
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
logger = logging.getLogger("prepare_dataset")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ─────────────────────────────────────────────────────────────────────
def check_dataset(data_dir: Path):
    """Validate YOLO dataset structure and report issues."""
    errors, warnings = 0, 0

    for split in ("train", "val"):
        img_dir = data_dir / "images" / split
        lbl_dir = data_dir / "labels" / split

        if not img_dir.exists():
            logger.error("Missing: %s", img_dir); errors += 1
        if not lbl_dir.exists():
            logger.error("Missing: %s", lbl_dir); errors += 1

        if img_dir.exists() and lbl_dir.exists():
            imgs = {p.stem for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS}
            lbls = {p.stem for p in lbl_dir.iterdir() if p.suffix == ".txt"}
            unlabelled = imgs - lbls
            extra_lbls  = lbls - imgs
            logger.info("[%s] %d images, %d labels", split, len(imgs), len(lbls))
            if unlabelled:
                logger.warning("  %d image(s) without labels.", len(unlabelled))
                warnings += 1
            if extra_lbls:
                logger.warning("  %d label(s) without images.", len(extra_lbls))
                warnings += 1

    yaml_path = data_dir / "data.yaml"
    if not yaml_path.exists():
        logger.warning("data.yaml not found – run --gen-yaml to create one.")
        warnings += 1
    else:
        with open(yaml_path) as fh:
            cfg = yaml.safe_load(fh)
        logger.info("data.yaml: %d class(es): %s", cfg.get("nc", "?"), cfg.get("names"))

    if errors == 0 and warnings == 0:
        logger.info("✅ Dataset looks good!")
    else:
        logger.info("Found %d error(s) and %d warning(s).", errors, warnings)


# ─────────────────────────────────────────────────────────────────────
def gen_yaml(data_dir: Path, classes: list[str]):
    """Write a data.yaml for the given dataset directory."""
    data_dir = data_dir.resolve()
    cfg = {
        "path":  str(data_dir),
        "train": "images/train",
        "val":   "images/val",
        "nc":    len(classes),
        "names": classes,
    }
    out = data_dir / "data.yaml"
    with open(out, "w") as fh:
        yaml.dump(cfg, fh, default_flow_style=False)
    logger.info("Wrote: %s", out)
    logger.info("Classes: %s", classes)


# ─────────────────────────────────────────────────────────────────────
def split_dataset(src: Path, out: Path, val_ratio: float, seed: int = 42):
    """
    Split a flat directory (images + side-by-side .txt labels) into
    train/val sub-directories in YOLO format.
    """
    random.seed(seed)

    images = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        logger.error("No images found in %s", src); sys.exit(1)

    random.shuffle(images)
    n_val   = max(1, int(len(images) * val_ratio))
    val_set = set(p.stem for p in images[:n_val])

    for img_path in images:
        split   = "val" if img_path.stem in val_set else "train"
        img_dst = out / "images" / split / img_path.name
        lbl_src = src / (img_path.stem + ".txt")

        img_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, img_dst)

        if lbl_src.exists():
            lbl_dst = out / "labels" / split / lbl_src.name
            lbl_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(lbl_src, lbl_dst)
        else:
            logger.warning("No label for %s – skipped.", img_path.name)

    logger.info("Split complete → train=%d  val=%d", len(images) - n_val, n_val)
    logger.info("Output: %s", out)


# ─────────────────────────────────────────────────────────────────────
def create_placeholder_references():
    """
    Create placeholder reference logo directories with README files,
    so users know exactly where to drop their reference images.
    """
    brands = ["nike", "adidas", "apple"]
    base   = Path("reference_logos")

    for brand in brands:
        d = base / brand
        d.mkdir(parents=True, exist_ok=True)
        readme = d / "README.txt"
        if not readme.exists():
            readme.write_text(
                f"Place authentic {brand.upper()} logo images here.\n"
                "Supported formats: .jpg  .jpeg  .png  .bmp  .webp\n"
                "Recommended: at least 3–5 varied but authentic logos.\n"
            )
    logger.info("Reference logo directories created under: %s", base)
    logger.info("Add authentic logo images to each brand folder, then re-run.")


# ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Dataset preparation helper")
    ap.add_argument("--check",        action="store_true")
    ap.add_argument("--gen-yaml",     action="store_true", dest="gen_yaml")
    ap.add_argument("--split",        action="store_true")
    ap.add_argument("--download-refs",action="store_true", dest="download_refs")

    ap.add_argument("--data",         type=Path, default=Path("dataset"))
    ap.add_argument("--src",          type=Path, default=Path("flat_data"))
    ap.add_argument("--out",          type=Path, default=Path("dataset"))
    ap.add_argument("--classes",      nargs="+", default=["nike", "adidas", "apple"])
    ap.add_argument("--val-ratio",    type=float, default=0.2, dest="val_ratio")
    args = ap.parse_args()

    if args.check:
        check_dataset(args.data)
    elif args.gen_yaml:
        gen_yaml(args.data, args.classes)
    elif args.split:
        split_dataset(args.src, args.out, args.val_ratio)
    elif args.download_refs:
        create_placeholder_references()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

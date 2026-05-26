#!/usr/bin/env python3
"""
analyze_image.py
----------------
Analyse a single image (or a directory of images) for counterfeit logos.

Usage
-----
  python analyze_image.py --image path/to/product.jpg
  python analyze_image.py --image path/to/product.jpg --save results/out.jpg
  python analyze_image.py --folder path/to/images/ --save-dir results/
  python analyze_image.py --image product.jpg --model models/logo_yolov8.pt
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ── project imports ───────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from detector import FakeProductDetector


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-8s %(name)s – %(message)s",
)
logger = logging.getLogger("analyze_image")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


# ─────────────────────────────────────────────────────────────────────
def analyse_single(detector: FakeProductDetector, img_path: Path, save_path: Path | None):
    """Run detection on one image and print/save results."""
    img = cv2.imread(str(img_path))
    if img is None:
        logger.error("Cannot read image: %s", img_path)
        return None

    logger.info("Analysing: %s  (%dx%d)", img_path.name, img.shape[1], img.shape[0])
    t0            = time.perf_counter()
    annotated, detections = detector.detect(img)
    elapsed       = time.perf_counter() - t0

    # ── console report ───────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  Image : {img_path.name}")
    print(f"  Time  : {elapsed*1000:.1f} ms")
    print(f"  Found : {len(detections)} detection(s)")

    for i, det in enumerate(detections, 1):
        cmp = det["comparison"]
        status = "✅ AUTHENTIC" if cmp["is_authentic"] else "❌ FAKE/SUSPICIOUS"
        print(f"\n  [{i}] Brand : {det['brand'].upper()}")
        print(f"      Status : {status}")
        print(f"      Overall: {cmp['overall_score']:.3f}  "
              f"(ORB={cmp['orb_score']:.3f}, "
              f"SSIM={cmp['ssim_score']:.3f}, "
              f"Hist={cmp['hist_score']:.3f})")
        print(f"      Conf   : {cmp['confidence']}  |  YOLO conf: {det['yolo_conf']:.2f}")
    print(f"{'─'*60}\n")

    # ── save annotated image ─────────────────────────────────────────
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), annotated)
        logger.info("Saved annotated image → %s", save_path)
    else:
        # Show in window (may not work in headless environments)
        try:
            cv2.imshow("Fake Product Detector", annotated)
            logger.info("Press any key to close the preview window…")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            logger.warning("Cannot display window (headless). Use --save to save output.")

    return detections


# ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="Fake Product Detector – static image analysis"
    )
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--image",  type=Path, help="Path to a single image file")
    group.add_argument("--folder", type=Path, help="Path to a folder of images")

    ap.add_argument("--save",     type=Path, default=None,
                    help="Save annotated image to this path (single-image mode)")
    ap.add_argument("--save-dir", type=Path, default=None,
                    help="Save all annotated images to this directory (folder mode)")
    ap.add_argument("--model",    type=str,  default="yolov8n.pt",
                    help="YOLOv8 weights file (default: yolov8n.pt)")
    ap.add_argument("--db",       type=str,  default="reference_logos",
                    help="Reference logo database directory")
    ap.add_argument("--conf",     type=float, default=0.35,
                    help="YOLO confidence threshold (default: 0.35)")
    ap.add_argument("--device",   type=str,  default="cpu",
                    help="Inference device: cpu | cuda | 0 (default: cpu)")
    ap.add_argument("--json",     type=Path, default=None,
                    help="Export detection results to a JSON file")
    args = ap.parse_args()

    # ── build detector ───────────────────────────────────────────────
    detector = FakeProductDetector(
        model_path  = args.model,
        db_path     = args.db,
        conf_thresh = args.conf,
        device      = args.device,
    )

    all_results = {}

    # ── single image ─────────────────────────────────────────────────
    if args.image:
        dets = analyse_single(detector, args.image, args.save)
        if dets is not None:
            all_results[str(args.image)] = [
                {k: v for k, v in d.items() if k != "crop"} for d in dets
            ]

    # ── folder of images ─────────────────────────────────────────────
    elif args.folder:
        img_paths = sorted(
            p for p in args.folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS
        )
        if not img_paths:
            logger.error("No images found in folder: %s", args.folder)
            sys.exit(1)

        logger.info("Found %d image(s) in %s", len(img_paths), args.folder)
        for img_path in img_paths:
            save_path = None
            if args.save_dir:
                save_path = args.save_dir / img_path.name
            dets = analyse_single(detector, img_path, save_path)
            if dets is not None:
                all_results[str(img_path)] = [
                    {k: v for k, v in d.items() if k != "crop"} for d in dets
                ]

    # ── JSON export ──────────────────────────────────────────────────
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(all_results, fh, indent=2)
        logger.info("Results exported → %s", args.json)


if __name__ == "__main__":
    main()

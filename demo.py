#!/usr/bin/env python3
"""
demo.py
-------
Quick self-contained demo that works immediately after installation,
even without a webcam, custom model, or reference logos.

It:
  1. Downloads YOLOv8n weights automatically (first run).
  2. Generates synthetic test images for Nike / Adidas / Apple logos.
  3. Creates reference images and detected images.
  4. Runs the full detection + comparison pipeline.
  5. Saves annotated results to  results/

Usage
-----
  python demo.py
  python demo.py --save-dir my_results/
"""

import sys
import logging
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
logger = logging.getLogger("demo")


# ─── synthetic logo generators ───────────────────────────────────────

def make_nike_logo(size=128, distort=False):
    """Draw a simplified Nike swoosh on white."""
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    pts = np.array([
        [size*0.10, size*0.60],
        [size*0.25, size*0.45],
        [size*0.50, size*0.40],
        [size*0.80, size*0.30],
        [size*0.90, size*0.35],
        [size*0.70, size*0.55],
        [size*0.40, size*0.60],
        [size*0.20, size*0.65],
    ], dtype=np.int32)
    if distort:
        noise = np.random.randint(-size//8, size//8, pts.shape)
        pts   = np.clip(pts + noise, 0, size - 1).astype(np.int32)
    cv2.fillPoly(img, [pts], (0, 0, 0))
    return img


def make_adidas_logo(size=128, distort=False):
    """Draw three parallel stripes (simplified Adidas mark)."""
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    stripe_w  = size // 8
    gap       = size // 6
    offsets   = [size//4, size//4 + gap, size//4 + 2*gap]
    for x in offsets:
        x1 = x
        x2 = x + stripe_w
        y1 = size // 5
        y2 = size * 4 // 5
        if distort:
            x1 += np.random.randint(-size//10, size//10)
            x2 += np.random.randint(-size//10, size//10)
        cv2.rectangle(img, (int(x1), y1), (int(x2), y2), (0, 0, 0), -1)
    return img


def make_apple_logo(size=128, distort=False):
    """Draw an approximate Apple silhouette using ellipses."""
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    cx, cy = size // 2, size // 2 + size // 10
    rx, ry = size // 3, size * 2 // 5
    cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, (0, 0, 0), -1)
    # bite
    cv2.ellipse(img, (cx + rx//2, cy - ry//2), (rx//3, ry//3),
                0, 0, 360, (255, 255, 255), -1)
    # stem
    stem_pts = np.array([
        [cx, cy - ry],
        [cx + size//8, cy - ry - size//6],
        [cx + size//6, cy - ry - size//8],
    ], dtype=np.int32)
    cv2.polylines(img, [stem_pts], False, (0, 0, 0), 3)
    if distort:
        noise = np.random.randint(0, 60, img.shape[:2], dtype=np.uint8)
        img   = cv2.add(img, cv2.merge([noise, noise, noise]))
    return img


BRANDS = {
    "nike":   make_nike_logo,
    "adidas": make_adidas_logo,
    "apple":  make_apple_logo,
}


# ─── helpers ─────────────────────────────────────────────────────────

def embed_logo_in_scene(logo, scene_size=(640, 480)):
    """Paste logo onto a plain background to simulate a product photo."""
    scene = np.ones((*scene_size[::-1], 3), dtype=np.uint8) * 220
    lh, lw = logo.shape[:2]
    sh, sw = scene.shape[:2]
    x = (sw - lw) // 2
    y = (sh - lh) // 2
    scene[y:y+lh, x:x+lw] = logo
    return scene


# ─── main demo ───────────────────────────────────────────────────────

def main():
    import argparse
    ap = argparse.ArgumentParser(description="Fake Product Detector – quick demo")
    ap.add_argument("--save-dir", type=Path, default=Path("results"), dest="save_dir")
    ap.add_argument("--no-yolo",  action="store_true", dest="no_yolo",
                    help="Skip YOLO inference (comparator-only demo; much faster)")
    args = ap.parse_args()

    args.save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate reference logos
    logger.info("Generating synthetic reference logos …")
    ref_base = Path("reference_logos")
    for brand, fn in BRANDS.items():
        d = ref_base / brand
        d.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            img = fn(128, distort=False)
            cv2.imwrite(str(d / f"{brand}_ref_{i}.png"), img)

    logger.info("Reference logos written to %s", ref_base)

    # 2. Comparator-only demo (always runs)
    logger.info("\n─── Comparator demo (no YOLO) ───")
    from utils.logo_comparator import LogoComparator
    from utils.logo_database   import LogoDatabase

    db   = LogoDatabase(str(ref_base))
    comp = LogoComparator()

    for brand, fn in BRANDS.items():
        authentic = fn(128, distort=False)
        fake      = fn(128, distort=True)

        auth_refs = db.get_references(brand)
        res_auth  = comp.best_match(authentic, auth_refs)
        res_fake  = comp.best_match(fake, auth_refs)

        print(f"\n  {brand.upper()}")
        print(f"    Authentic image → score={res_auth['overall_score']:.3f}  "
              f"is_authentic={res_auth['is_authentic']}  conf={res_auth['confidence']}")
        print(f"    Distorted image → score={res_fake['overall_score']:.3f}  "
              f"is_authentic={res_fake['is_authentic']}  conf={res_fake['confidence']}")

    # 3. Full pipeline demo (with YOLO)
    if not args.no_yolo:
        logger.info("\n─── Full pipeline demo (YOLO + comparator) ───")
        try:
            from detector import FakeProductDetector
        except Exception as exc:
            logger.error("Could not import detector: %s", exc)
            return

        detector = FakeProductDetector(
            model_path  = "yolov8n.pt",
            db_path     = str(ref_base),
            conf_thresh = 0.15,        # lower threshold for synthetic images
        )

        for brand, fn in BRANDS.items():
            for is_fake in (False, True):
                logo  = fn(200, distort=is_fake)
                scene = embed_logo_in_scene(logo)
                annotated, dets = detector.detect(scene)

                tag  = "fake" if is_fake else "authentic"
                out  = args.save_dir / f"{brand}_{tag}.jpg"
                cv2.imwrite(str(out), annotated)
                logger.info("Saved: %s  (%d detection(s))", out, len(dets))

    logger.info("\n✅  Demo complete. Results saved to: %s", args.save_dir)
    logger.info(
        "\nNext steps:\n"
        "  1. Add real logo images to reference_logos/<brand>/\n"
        "  2. python analyze_image.py --image your_product.jpg\n"
        "  3. python webcam_detect.py   (live detection)\n"
        "  4. python train_logo_model.py --data dataset/data.yaml   (custom model)\n"
    )


if __name__ == "__main__":
    main()

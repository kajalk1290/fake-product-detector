#!/usr/bin/env python3
"""
train_logo_model.py
-------------------
Fine-tune YOLOv8 on your custom logo dataset.

Dataset layout expected (YOLO format)
--------------------------------------
  dataset/
    images/
      train/   *.jpg / *.png
      val/     *.jpg / *.png
    labels/
      train/   *.txt  (one per image, YOLO class+box per line)
      val/     *.txt
    data.yaml

data.yaml template
-------------------
  path: /absolute/path/to/dataset
  train: images/train
  val:   images/val
  nc: 3
  names: ['nike', 'adidas', 'apple']

Usage
-----
  python train_logo_model.py --data dataset/data.yaml --epochs 50
  python train_logo_model.py --data dataset/data.yaml --epochs 100 \\
         --base yolov8s.pt --imgsz 640 --batch 16 --device 0
"""

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-8s %(name)s – %(message)s",
)
logger = logging.getLogger("train_logo_model")


def main():
    ap = argparse.ArgumentParser(
        description="Fine-tune YOLOv8 on a logo detection dataset"
    )
    ap.add_argument("--data",    required=True, type=Path,
                    help="Path to data.yaml")
    ap.add_argument("--base",    default="yolov8n.pt",
                    help="Base YOLOv8 weights to fine-tune (default: yolov8n.pt)")
    ap.add_argument("--epochs",  type=int, default=50)
    ap.add_argument("--imgsz",   type=int, default=640)
    ap.add_argument("--batch",   type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device",  default="cpu",
                    help="cpu | cuda | 0 | 0,1")
    ap.add_argument("--project", default="runs/train",
                    help="Output directory for training runs")
    ap.add_argument("--name",    default="logo_detector",
                    help="Run name (sub-directory inside --project)")
    ap.add_argument("--resume",  action="store_true",
                    help="Resume an interrupted training run")
    args = ap.parse_args()

    if not args.data.exists():
        logger.error("data.yaml not found: %s", args.data)
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    logger.info("Loading base model: %s", args.base)
    model = YOLO(args.base)

    logger.info(
        "Starting training | data=%s | epochs=%d | imgsz=%d | batch=%d | device=%s",
        args.data, args.epochs, args.imgsz, args.batch, args.device,
    )

    results = model.train(
        data    = str(args.data),
        epochs  = args.epochs,
        imgsz   = args.imgsz,
        batch   = args.batch,
        workers = args.workers,
        device  = args.device,
        project = args.project,
        name    = args.name,
        resume  = args.resume,
        # Augmentation – helps generalise to logo variations
        flipud  = 0.0,
        fliplr  = 0.5,
        mosaic  = 0.8,
        scale   = 0.5,
        hsv_h   = 0.015,
        hsv_s   = 0.3,
        hsv_v   = 0.3,
    )

    best_weights = Path(args.project) / args.name / "weights" / "best.pt"
    logger.info("Training complete!")
    logger.info("Best weights saved to: %s", best_weights)
    logger.info(
        "\nTo use your trained model:\n"
        "  python analyze_image.py --image product.jpg --model %s\n"
        "  python webcam_detect.py --model %s",
        best_weights, best_weights,
    )

    return results


if __name__ == "__main__":
    main()

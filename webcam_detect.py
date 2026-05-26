#!/usr/bin/env python3
"""
webcam_detect.py
----------------
Real-time fake-product detection from a webcam (or video file).

Usage
-----
  python webcam_detect.py                            # default webcam (index 0)
  python webcam_detect.py --source 1                 # second webcam
  python webcam_detect.py --source video.mp4         # video file
  python webcam_detect.py --source video.mp4 --save output.mp4
  python webcam_detect.py --model models/logo.pt --conf 0.4

Controls (while running)
------------------------
  Q / ESC  – quit
  S        – save current frame as screenshot
  P        – pause / resume
  R        – reset FPS counter
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
from detector import FakeProductDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-8s %(name)s – %(message)s",
)
logger = logging.getLogger("webcam_detect")


def main():
    ap = argparse.ArgumentParser(
        description="Fake Product Detector – real-time webcam / video"
    )
    ap.add_argument("--source",  default="0",
                    help="Camera index (0,1,…) or path to a video file")
    ap.add_argument("--model",   default="yolov8n.pt",
                    help="YOLOv8 weights (default: yolov8n.pt)")
    ap.add_argument("--db",      default="reference_logos",
                    help="Reference logo database directory")
    ap.add_argument("--conf",    type=float, default=0.35,
                    help="YOLO confidence threshold")
    ap.add_argument("--device",  default="cpu",
                    help="cpu | cuda | 0")
    ap.add_argument("--save",    type=Path, default=None,
                    help="Save annotated video to this path (.mp4)")
    ap.add_argument("--width",   type=int, default=1280)
    ap.add_argument("--height",  type=int, default=720)
    ap.add_argument("--no-show", action="store_true",
                    help="Disable display window (useful with --save on headless servers)")
    args = ap.parse_args()

    # ── open source ──────────────────────────────────────────────────
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        logger.error("Cannot open source: %s", args.source)
        sys.exit(1)

    # Set capture resolution for webcams
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps  = cap.get(cv2.CAP_PROP_FPS) or 30.0
    logger.info("Source opened: %dx%d @ %.1f fps", actual_w, actual_h, src_fps)

    # ── build detector ───────────────────────────────────────────────
    detector = FakeProductDetector(
        model_path  = args.model,
        db_path     = args.db,
        conf_thresh = args.conf,
        device      = args.device,
    )

    # ── optional video writer ─────────────────────────────────────────
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        args.save.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(args.save), fourcc, src_fps, (actual_w, actual_h))
        logger.info("Recording → %s", args.save)

    # ── main loop ─────────────────────────────────────────────────────
    paused      = False
    frame_count = 0
    screenshot_n = 0

    print("\n  🎥  Real-time Fake Product Detector")
    print("  ────────────────────────────────────")
    print("  Q / ESC  quit   |  S  screenshot  |  P  pause/resume  |  R  reset FPS\n")

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                logger.info("End of stream.")
                break

            annotated, detections = detector.detect(frame)
            frame_count += 1

            # console summary every 30 frames
            if frame_count % 30 == 0 and detections:
                for det in detections:
                    cmp    = det["comparison"]
                    status = "AUTHENTIC" if cmp["is_authentic"] else "FAKE"
                    print(f"  frame {frame_count:>6} | {det['brand'].upper():<12} "
                          f"| {status:<10} | score={cmp['overall_score']:.3f}")

            if writer:
                writer.write(annotated)

            if not args.no_show:
                cv2.imshow("Fake Product Detector  [Q=quit  S=screenshot  P=pause]",
                           annotated)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):      # Q or ESC
            break
        elif key in (ord("p"), ord("P")):
            paused = not paused
            logger.info("%s", "Paused" if paused else "Resumed")
        elif key in (ord("r"), ord("R")):
            detector._fps = 0.0
            logger.info("FPS counter reset.")
        elif key in (ord("s"), ord("S")):
            screenshot_n += 1
            path = Path(f"screenshot_{screenshot_n:04d}.jpg")
            cv2.imwrite(str(path), annotated if not paused else frame)
            logger.info("Screenshot saved → %s", path)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    logger.info("Done. Processed %d frame(s).", frame_count)


if __name__ == "__main__":
    main()

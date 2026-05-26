"""
Visualization Utilities
Draws bounding boxes, labels, and score overlays on frames/images.
"""

import cv2
import numpy as np


# ── Colour palette (BGR) ──────────────────────────────────────────────
GREEN  = (0, 220, 80)
RED    = (0, 50, 230)
ORANGE = (0, 140, 255)
WHITE  = (255, 255, 255)
BLACK  = (0, 0, 0)
GRAY   = (150, 150, 150)


def draw_detection(
    frame: np.ndarray,
    box: tuple,
    brand: str,
    result: dict,
    box_format: str = "xyxy",
) -> np.ndarray:
    """
    Draw a single detection onto *frame* (in-place copy returned).

    Parameters
    ----------
    frame      : BGR image
    box        : bounding box – (x1,y1,x2,y2) or (x,y,w,h) depending on box_format
    brand      : detected brand name (or "unknown")
    result     : dict from LogoComparator.compare() / best_match()
    box_format : "xyxy" | "xywh"
    """
    frame = frame.copy()
    h, w = frame.shape[:2]

    # -- normalise box --
    if box_format == "xywh":
        x, y, bw, bh = box
        x1, y1, x2, y2 = x, y, x + bw, y + bh
    else:
        x1, y1, x2, y2 = box

    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

    # -- choose colour --
    score       = result.get("overall_score", 0.0)
    is_auth     = result.get("is_authentic", False)
    confidence  = result.get("confidence", "Low")

    if is_auth:
        colour = GREEN
        label_status = "AUTHENTIC"
    elif score >= 0.40:
        colour = ORANGE
        label_status = "SUSPICIOUS"
    else:
        colour = RED
        label_status = "FAKE"

    # -- bounding box --
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)

    # -- corner ticks --
    tick = 12
    for cx, cy, dx, dy in [
        (x1, y1,  1,  1),
        (x2, y1, -1,  1),
        (x1, y2,  1, -1),
        (x2, y2, -1, -1),
    ]:
        cv2.line(frame, (cx, cy), (cx + dx * tick, cy), colour, 3)
        cv2.line(frame, (cx, cy), (cx, cy + dy * tick), colour, 3)

    # -- label background --
    font       = cv2.FONT_HERSHEY_SIMPLEX
    main_text  = f"{brand.upper()}  {label_status}"
    score_text = f"Score: {score:.2f}  Conf: {confidence}"

    (tw1, th1), _ = cv2.getTextSize(main_text,  font, 0.55, 2)
    (tw2, th2), _ = cv2.getTextSize(score_text, font, 0.42, 1)

    pad      = 5
    bg_w     = max(tw1, tw2) + pad * 2
    bg_h     = th1 + th2 + pad * 3
    label_y1 = max(y1 - bg_h - 2, 0)
    label_y2 = label_y1 + bg_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, label_y1), (x1 + bg_w, label_y2), colour, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # -- text --
    cv2.putText(frame, main_text,  (x1 + pad, label_y1 + th1 + pad),
                font, 0.55, WHITE, 2, cv2.LINE_AA)
    cv2.putText(frame, score_text, (x1 + pad, label_y1 + th1 + th2 + pad * 2),
                font, 0.42, WHITE, 1, cv2.LINE_AA)

    return frame


def draw_score_panel(frame: np.ndarray, results: list[dict]) -> np.ndarray:
    """
    Draw a semi-transparent summary panel in the top-right corner.
    *results* is a list of dicts, each with 'brand' and comparison keys.
    """
    if not results:
        return frame

    frame  = frame.copy()
    font   = cv2.FONT_HERSHEY_SIMPLEX
    rows   = ["=== DETECTIONS ==="] + [
        f"{r.get('brand','?').upper()}: "
        f"{'OK' if r.get('is_authentic') else 'FAKE'} "
        f"({r.get('overall_score', 0):.2f})"
        for r in results
    ]

    line_h = 22
    panel_h = line_h * len(rows) + 12
    panel_w = 260
    ph, pw  = frame.shape[:2]
    px, py  = pw - panel_w - 10, 10

    overlay = frame.copy()
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), BLACK, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    for i, row in enumerate(rows):
        colour = WHITE if i == 0 else (GREEN if "OK" in row else RED)
        cv2.putText(frame, row, (px + 6, py + 16 + i * line_h),
                    font, 0.45, colour, 1, cv2.LINE_AA)

    return frame


def add_fps(frame: np.ndarray, fps: float) -> np.ndarray:
    """Stamp FPS in the bottom-left corner."""
    frame = frame.copy()
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRAY, 1, cv2.LINE_AA)
    return frame

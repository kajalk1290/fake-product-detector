"""
FakeProductDetector – Core Engine
Wraps YOLOv8 logo detection + LogoComparator into a single pipeline.
"""

import cv2
import numpy as np
import logging
import time
from pathlib import Path

from utils.logo_comparator import LogoComparator
from utils.logo_database   import LogoDatabase
from utils.visualizer      import draw_detection, draw_score_panel, add_fps

logger = logging.getLogger(__name__)


class FakeProductDetector:
    """
    End-to-end fake-product detection pipeline.

    1. Run YOLOv8 on the input frame to detect logos.
    2. Crop each detection.
    3. Compare against the reference database.
    4. Annotate the frame and return structured results.
    """

    # Brands the general YOLOv8 model may label differently
    BRAND_ALIASES = {
        "sports shoe": "unknown",
        "shoe":        "unknown",
        "logo":        "unknown",
    }

    def __init__(
        self,
        model_path:   str   = "yolov8n.pt",
        db_path:      str   = "reference_logos",
        conf_thresh:  float = 0.35,
        iou_thresh:   float = 0.45,
        device:       str   = "cpu",
    ):
        """
        Parameters
        ----------
        model_path   : Path to a YOLOv8 .pt weights file.
                       Use the custom logo model if available,
                       otherwise falls back to nano (object detection only).
        db_path      : Path to reference_logos directory.
        conf_thresh  : YOLO confidence threshold.
        iou_thresh   : YOLO NMS IoU threshold.
        device       : 'cpu' | 'cuda' | '0'
        """
        self.conf_thresh = conf_thresh
        self.iou_thresh  = iou_thresh
        self.device      = device

        # ── YOLO ──────────────────────────────────────────────────────
        from ultralytics import YOLO
        logger.info("Loading YOLO model: %s", model_path)
        self.model = YOLO(model_path)
        self.model.to(device)
        logger.info("YOLO model loaded on %s.", device)

        # ── Logo database ─────────────────────────────────────────────
        self.db = LogoDatabase(db_path)
        if self.db.is_empty():
            logger.warning(
                "Reference logo database is empty. "
                "Add images under %s/<brand>/ to enable comparison.", db_path
            )
        else:
            logger.info(self.db.summary())

        # ── Comparator ────────────────────────────────────────────────
        self.comparator = LogoComparator()

        # Runtime FPS tracking
        self._fps_alpha = 0.1
        self._fps       = 0.0
        self._last_t    = time.perf_counter()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        """
        Run the full pipeline on a single BGR frame.

        Returns
        -------
        annotated_frame : np.ndarray  – frame with boxes/labels drawn
        detections      : list[dict]  – one dict per detected logo
        """
        results_raw = self.model.predict(
            frame,
            conf=self.conf_thresh,
            iou=self.iou_thresh,
            verbose=False,
            device=self.device,
        )

        detections: list[dict] = []

        for result in results_raw:
            if result.boxes is None:
                continue
            for box in result.boxes:
                det = self._process_box(frame, box)
                if det:
                    detections.append(det)

        # ── Annotate ─────────────────────────────────────────────────
        annotated = frame.copy()
        for det in detections:
            annotated = draw_detection(
                annotated,
                det["box_xyxy"],
                det["brand"],
                det["comparison"],
            )

        annotated = draw_score_panel(annotated, detections)

        # FPS
        now         = time.perf_counter()
        inst_fps    = 1.0 / max(now - self._last_t, 1e-6)
        self._fps   = self._fps * (1 - self._fps_alpha) + inst_fps * self._fps_alpha
        self._last_t = now
        annotated   = add_fps(annotated, self._fps)

        return annotated, detections

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _process_box(self, frame: np.ndarray, box) -> dict | None:
        """Extract, crop, compare one YOLO box."""
        try:
            xyxy  = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = xyxy
            conf  = float(box.conf[0].cpu().numpy())
            cls   = int(box.cls[0].cpu().numpy())

            # Class name from the model
            raw_name = self.model.names.get(cls, "unknown").lower()
            brand    = self.BRAND_ALIASES.get(raw_name, raw_name)

            # Crop logo region
            pad    = 4
            h, w   = frame.shape[:2]
            crop   = frame[
                max(y1 - pad, 0) : min(y2 + pad, h),
                max(x1 - pad, 0) : min(x2 + pad, w),
            ]

            if crop.size == 0:
                return None

            # Compare against database
            refs    = self.db.get_references(brand)
            if refs:
                comparison = self.comparator.best_match(crop, refs)
            else:
                # No references → run comparison against all brands,
                # pick best match (helpful for generic YOLO model)
                comparison, brand = self._compare_all_brands(crop, brand)

            return {
                "brand":      brand,
                "yolo_conf":  round(conf, 4),
                "box_xyxy":   (x1, y1, x2, y2),
                "crop":       crop,
                "comparison": comparison,
            }
        except Exception as exc:
            logger.debug("Box processing failed: %s", exc)
            return None

    def _compare_all_brands(
        self, crop: np.ndarray, fallback_brand: str
    ) -> tuple[dict, str]:
        """
        When the detected class has no direct DB entry, compare against
        every known brand and return the best-scoring result.
        """
        best_score  = -1.0
        best_result = self.comparator.best_match(crop, [])  # empty → zeros
        best_brand  = fallback_brand

        for brand, refs in self.db.all_references().items():
            result = self.comparator.best_match(crop, refs)
            if result["overall_score"] > best_score:
                best_score  = result["overall_score"]
                best_result = result
                best_brand  = brand

        return best_result, best_brand

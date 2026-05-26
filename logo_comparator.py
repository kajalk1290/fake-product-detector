"""
Logo Comparison Module
Compares detected logos against authentic references using:
- ORB feature matching
- Structural Similarity Index (SSIM)
- Color histogram comparison
"""

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class LogoComparator:
    """
    Compares a detected logo against a set of authentic reference logos
    using multiple computer vision techniques.
    """

    def __init__(
        self,
        orb_weight: float = 0.35,
        ssim_weight: float = 0.40,
        hist_weight: float = 0.25,
        target_size: tuple = (128, 128),
    ):
        """
        Args:
            orb_weight:   Weight for ORB feature-matching score  (0–1)
            ssim_weight:  Weight for SSIM score                  (0–1)
            hist_weight:  Weight for colour-histogram score      (0–1)
            target_size:  (W, H) images are resized to before comparison
        """
        assert abs(orb_weight + ssim_weight + hist_weight - 1.0) < 1e-6, \
            "Weights must sum to 1.0"

        self.orb_weight   = orb_weight
        self.ssim_weight  = ssim_weight
        self.hist_weight  = hist_weight
        self.target_size  = target_size

        # ORB detector – works without a patent restriction
        self.orb = cv2.ORB_create(nfeatures=500)
        self.bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compare(self, detected_img: np.ndarray, reference_img: np.ndarray) -> dict:
        """
        Compare *detected_img* against *reference_img*.

        Returns
        -------
        dict with keys:
            overall_score : float  0–1  (1 = perfect match)
            orb_score     : float  0–1
            ssim_score    : float  0–1
            hist_score    : float  0–1
            is_authentic  : bool
            confidence    : str    "High / Medium / Low"
        """
        det = self._preprocess(detected_img)
        ref = self._preprocess(reference_img)

        orb_score  = self._orb_score(det, ref)
        ssim_score = self._ssim_score(det, ref)
        hist_score = self._histogram_score(det, ref)

        overall = (
            self.orb_weight  * orb_score
            + self.ssim_weight * ssim_score
            + self.hist_weight * hist_score
        )

        is_authentic = overall >= 0.55
        confidence   = self._confidence_label(overall)

        return {
            "overall_score": round(float(overall), 4),
            "orb_score":     round(float(orb_score),  4),
            "ssim_score":    round(float(ssim_score), 4),
            "hist_score":    round(float(hist_score), 4),
            "is_authentic":  is_authentic,
            "confidence":    confidence,
        }

    def best_match(
        self, detected_img: np.ndarray, reference_images: list[np.ndarray]
    ) -> dict:
        """
        Compare *detected_img* against a list of reference images and
        return the result with the highest overall_score.
        """
        if not reference_images:
            return self._empty_result()

        best = max(
            (self.compare(detected_img, ref) for ref in reference_images),
            key=lambda r: r["overall_score"],
        )
        return best

    # ------------------------------------------------------------------
    # Pre-processing
    # ------------------------------------------------------------------

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """Resize and convert to grayscale for uniform comparison."""
        if img is None or img.size == 0:
            return np.zeros((*self.target_size[::-1], 1), dtype=np.uint8)
        resized = cv2.resize(img, self.target_size, interpolation=cv2.INTER_AREA)
        if len(resized.shape) == 3:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        return resized

    # ------------------------------------------------------------------
    # Individual scoring methods
    # ------------------------------------------------------------------

    def _orb_score(self, det: np.ndarray, ref: np.ndarray) -> float:
        """
        ORB keypoint matching score.
        Score = good_matches / max_possible_matches  (capped at 1.0).
        """
        try:
            kp1, des1 = self.orb.detectAndCompute(det, None)
            kp2, des2 = self.orb.detectAndCompute(ref, None)

            if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
                return 0.0

            matches = self.bf.match(des1, des2)
            matches = sorted(matches, key=lambda x: x.distance)

            # "good" matches: distance below median × 0.75
            distances = [m.distance for m in matches]
            threshold = float(np.median(distances)) * 0.75
            good = [m for m in matches if m.distance <= threshold]

            max_possible = min(len(kp1), len(kp2))
            score = len(good) / max_possible if max_possible > 0 else 0.0
            return min(float(score), 1.0)
        except Exception as exc:
            logger.debug("ORB scoring failed: %s", exc)
            return 0.0

    def _ssim_score(self, det: np.ndarray, ref: np.ndarray) -> float:
        """Structural Similarity Index (0–1, normalised from –1…1)."""
        try:
            score, _ = ssim(det, ref, full=True)
            # SSIM ∈ [−1, 1] → normalise to [0, 1]
            return float((score + 1.0) / 2.0)
        except Exception as exc:
            logger.debug("SSIM scoring failed: %s", exc)
            return 0.0

    def _histogram_score(self, det: np.ndarray, ref: np.ndarray) -> float:
        """
        Normalised histogram correlation.
        cv2.compareHist with CORREL returns –1…1; map to 0…1.
        """
        try:
            h1 = cv2.calcHist([det], [0], None, [256], [0, 256])
            h2 = cv2.calcHist([ref], [0], None, [256], [0, 256])
            cv2.normalize(h1, h1)
            cv2.normalize(h2, h2)
            corr = cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)
            return float((corr + 1.0) / 2.0)
        except Exception as exc:
            logger.debug("Histogram scoring failed: %s", exc)
            return 0.0

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _confidence_label(score: float) -> str:
        if score >= 0.75:
            return "High"
        if score >= 0.55:
            return "Medium"
        return "Low"

    @staticmethod
    def _empty_result() -> dict:
        return {
            "overall_score": 0.0,
            "orb_score":     0.0,
            "ssim_score":    0.0,
            "hist_score":    0.0,
            "is_authentic":  False,
            "confidence":    "Low",
        }

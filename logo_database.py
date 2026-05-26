"""
Logo Database Manager
Loads and manages authentic reference logos from disk.
"""

import cv2
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class LogoDatabase:
    """
    Manages a directory-based logo reference database.

    Structure expected on disk:
        reference_logos/
            nike/
                logo1.png
                logo2.jpg
                ...
            adidas/
                ...
            apple/
                ...

    Each sub-directory name becomes the brand key.
    """

    SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

    def __init__(self, db_path: str = "reference_logos"):
        self.db_path = Path(db_path)
        self.logos: dict[str, list] = {}   # brand → [np.ndarray, ...]
        self._load()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if not self.db_path.exists():
            logger.warning("Logo database directory not found: %s", self.db_path)
            return

        for brand_dir in sorted(self.db_path.iterdir()):
            if not brand_dir.is_dir():
                continue
            brand = brand_dir.name.lower()
            images = []
            for img_path in sorted(brand_dir.iterdir()):
                if img_path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
                    continue
                img = cv2.imread(str(img_path))
                if img is not None:
                    images.append(img)
                    logger.debug("Loaded reference: %s", img_path)
                else:
                    logger.warning("Could not read image: %s", img_path)

            if images:
                self.logos[brand] = images
                logger.info("Brand '%s': %d reference image(s) loaded.", brand, len(images))
            else:
                logger.warning("Brand directory '%s' has no valid images.", brand)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def brands(self) -> list[str]:
        return list(self.logos.keys())

    def get_references(self, brand: str) -> list:
        """Return all reference images for *brand* (empty list if unknown)."""
        return self.logos.get(brand.lower(), [])

    def all_references(self) -> dict[str, list]:
        """Return the full brand → images mapping."""
        return dict(self.logos)

    def is_empty(self) -> bool:
        return len(self.logos) == 0

    def summary(self) -> str:
        if self.is_empty():
            return "Logo database is empty."
        lines = ["Logo Database:"]
        for brand, imgs in self.logos.items():
            lines.append(f"  {brand}: {len(imgs)} reference(s)")
        return "\n".join(lines)

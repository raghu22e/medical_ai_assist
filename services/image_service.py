"""Image validation/preprocessing utilities shared by the medical-image
pipeline. Model-specific preprocessing (resize, normalize) lives in
services/model_service.py, right next to the model it feeds - this module
covers the generic checks that happen before we even consider running a
model."""

import io

import cv2
import numpy as np
from PIL import Image

from utils.logger import get_logger

logger = get_logger(__name__)


def load_and_validate(file_bytes: bytes) -> tuple[Image.Image | None, str | None]:
    """Returns (PIL.Image, None) on success or (None, error_message)."""
    try:
        image = Image.open(io.BytesIO(file_bytes))
        image.verify()
        # Re-open after verify() - verify() leaves the file object unusable.
        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        return None, f"Unsupported or corrupted image: {exc}"

    width, height = image.size
    if width < 32 or height < 32:
        return None, "Image resolution is too low to analyze."

    return image, None


def basic_quality_check(pil_image: Image.Image) -> dict:
    """A lightweight blur/exposure check to warn users about unusable scans
    before wasting a model call. Not a medical-grade quality gate."""
    arr = np.array(pil_image.convert("L"))
    laplacian_var = cv2.Laplacian(arr, cv2.CV_64F).var()
    mean_brightness = float(arr.mean())

    # Translation KEYS, not sentences: this is interface feedback about
    # the upload, so it should follow the user's chosen language. The
    # frontend resolves them against i18n/*.json.
    warnings = []
    if laplacian_var < 15:
        warnings.append("quality.blurry")
    if mean_brightness < 20 or mean_brightness > 235:
        warnings.append("quality.exposure")

    return {"sharpness_score": float(laplacian_var), "brightness": mean_brightness, "warnings": warnings}

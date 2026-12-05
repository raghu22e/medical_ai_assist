"""
OCR service - modular so the engine can be swapped via OCR_ENGINE in .env
with no other code changes. This is the sole basis for report analysis;
no Keras model is required for report analysis (see README).

Supported OCR_ENGINE values, all open-source:

    tesseract  (default) - fast, lightweight, needs the Tesseract binary
                            installed separately from the Python package.
    easyocr               - pure pip install, no system binary required,
                            slower first call (downloads model weights),
                            often more robust on photographed (non-scanned)
                            reports.
    paddleocr             - generally the strongest accuracy on structured/
                            tabular documents like lab reports, pip-installable
                            but a heavier dependency (paddlepaddle + paddleocr).

Pick based on your constraints:
    - No system-level install allowed / simplest setup -> easyocr
    - Best accuracy on tables and lab report layouts    -> paddleocr
    - Smallest install footprint, already have Tesseract -> tesseract
"""

import io
import threading

from PIL import Image

from config.config import config
from utils.logger import get_logger

logger = get_logger(__name__)

_lock = threading.Lock()
_easyocr_reader = None
_paddleocr_engine = None


def _tesseract_extract(pil_image: Image.Image) -> str:
    import pytesseract

    if config.TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
    return pytesseract.image_to_string(pil_image)


def _get_easyocr_reader():
    global _easyocr_reader
    if _easyocr_reader is None:
        with _lock:
            if _easyocr_reader is None:
                import easyocr

                # verbose=False matters on Windows: EasyOCR's first-run
                # download progress bar prints U+2588 block characters, which
                # raise UnicodeEncodeError on a cp1252 console and abort the
                # whole OCR call. Silencing it avoids that entirely.
                logger.info(
                    "Initializing EasyOCR (first run downloads ~100MB of weights, please wait)..."
                )
                _easyocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
                logger.info("EasyOCR ready.")
    return _easyocr_reader


def _group_boxes_into_lines(boxes: list[tuple]) -> str:
    """Rebuild visual rows from detected text boxes.

    Detection-based OCR returns one box per cell, so a lab-report row like
    "Creatinine | 1.8 | mg/dL | 0.6 - 1.3" arrives as four separate items.
    Emitting them one-per-line destroys the row, and services/report_service.py
    matches test/value/unit/range on a SINGLE line - so without this grouping
    a perfectly-read report yields zero findings.

    Boxes whose vertical centres fall within half a typical line height are
    treated as the same row and joined left-to-right.

    Each box is (bbox, text, confidence) with bbox = 4 (x, y) corner points.
    """
    entries = []
    for bbox, text, *_ in boxes:
        if not text or not text.strip():
            continue
        ys = [point[1] for point in bbox]
        xs = [point[0] for point in bbox]
        entries.append(
            {
                "text": text.strip(),
                "y": (min(ys) + max(ys)) / 2.0,
                "x": min(xs),
                "height": max(ys) - min(ys),
            }
        )

    if not entries:
        return ""

    heights = sorted(e["height"] for e in entries)
    median_height = heights[len(heights) // 2] or 10.0
    tolerance = median_height * 0.6

    entries.sort(key=lambda e: e["y"])
    rows: list[list[dict]] = [[entries[0]]]
    for entry in entries[1:]:
        current_row_y = sum(e["y"] for e in rows[-1]) / len(rows[-1])
        if abs(entry["y"] - current_row_y) <= tolerance:
            rows[-1].append(entry)
        else:
            rows.append([entry])

    return "\n".join(
        " ".join(e["text"] for e in sorted(row, key=lambda e: e["x"])) for row in rows
    )


def _easyocr_extract(pil_image: Image.Image) -> str:
    import numpy as np

    reader = _get_easyocr_reader()
    # detail=1 keeps the bounding boxes, which is what makes row
    # reconstruction possible - detail=0 throws that geometry away.
    boxes = reader.readtext(np.array(pil_image), detail=1)
    return _group_boxes_into_lines(boxes)


def _get_paddleocr_engine():
    global _paddleocr_engine
    if _paddleocr_engine is None:
        with _lock:
            if _paddleocr_engine is None:
                from paddleocr import PaddleOCR

                _paddleocr_engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    return _paddleocr_engine


def _paddleocr_extract(pil_image: Image.Image) -> str:
    import numpy as np

    engine = _get_paddleocr_engine()
    result = engine.ocr(np.array(pil_image), cls=True)
    # Normalize to (bbox, text, confidence) so the same row-reconstruction
    # used for EasyOCR applies here too.
    boxes = []
    for page in result or []:
        for line in page or []:
            bbox, (text, confidence) = line[0], line[1]
            boxes.append((bbox, text, confidence))
    return _group_boxes_into_lines(boxes)


_ENGINES = {
    "tesseract": _tesseract_extract,
    "easyocr": _easyocr_extract,
    "paddleocr": _paddleocr_extract,
}


_INSTALL_HINTS = {
    "tesseract": (
        "Tesseract's Python wrapper is installed but the Tesseract program itself is not. "
        "Install it from https://github.com/UB-Mannheim/tesseract/wiki, then set "
        "TESSERACT_CMD in .env to its full path "
        "(e.g. C:\\Program Files\\Tesseract-OCR\\tesseract.exe)."
    ),
    "easyocr": (
        "EasyOCR is not installed. Run:  pip install easyocr  "
        "(the first run also downloads its recognition weights, so it needs internet once)."
    ),
    "paddleocr": (
        "PaddleOCR is not installed. Run:  pip install paddlepaddle paddleocr"
    ),
}


_engine_status_cache: dict[str, dict] = {}


def engine_status() -> dict:
    """Reports whether the configured OCR engine can actually run, without
    processing an image. Used by /api/health and by the UI so report upload
    can be disabled up front instead of failing after the user waits.

    Memoized per engine: the probe imports easyocr/paddleocr, which pulls in
    torch and takes seconds. /api/models is called on every page load, so
    without the cache the first load of every page would block on it.
    Installing an engine therefore needs an app restart to be picked up -
    which is the normal workflow anyway.
    """
    engine_name = config.OCR_ENGINE if config.OCR_ENGINE in _ENGINES else "tesseract"
    if engine_name in _engine_status_cache:
        return _engine_status_cache[engine_name]

    try:
        if engine_name == "tesseract":
            import pytesseract

            if config.TESSERACT_CMD:
                pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
            pytesseract.get_tesseract_version()
        elif engine_name == "easyocr":
            import easyocr  # noqa: F401
        elif engine_name == "paddleocr":
            from paddleocr import PaddleOCR  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        logger.warning("OCR engine '%s' is unavailable: %s", engine_name, exc)
        status = {
            "engine": engine_name,
            "available": False,
            "hint": _INSTALL_HINTS.get(engine_name, str(exc)),
        }
    else:
        status = {"engine": engine_name, "available": True, "hint": ""}

    _engine_status_cache[engine_name] = status
    return status


def extract_text(file_bytes: bytes) -> dict:
    """Full OCR extraction used by the report pipeline.

    Returns {"text", "success", "error", "engine", "engine_available"}.
    'engine_available' distinguishes "the engine isn't installed" from
    "the engine ran and found nothing" - the router needs that difference.
    """
    engine_name = config.OCR_ENGINE if config.OCR_ENGINE in _ENGINES else "tesseract"

    try:
        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        return {
            "text": "",
            "success": False,
            "error": f"That file could not be opened as an image ({exc}).",
            "engine": engine_name,
            "engine_available": True,
        }

    status = engine_status()
    if not status["available"]:
        return {
            "text": "",
            "success": False,
            "error": status["hint"],
            "engine": engine_name,
            "engine_available": False,
        }

    try:
        text = _ENGINES[engine_name](image)
        return {
            "text": text,
            "success": True,
            "error": None,
            "engine": engine_name,
            "engine_available": True,
        }
    except Exception as exc:  # noqa: BLE001
        logger.error("OCR extraction failed with engine '%s': %s", engine_name, exc)
        return {
            "text": "",
            "success": False,
            "error": "Text extraction failed on this file. Try a clearer or higher-resolution scan.",
            "engine": engine_name,
            "engine_available": True,
        }


def warm_up() -> None:
    """Load the OCR engine in the background at startup.

    Initializing EasyOCR takes several seconds (and downloads ~100MB the
    very first time). Doing that lazily means the first report a user
    uploads appears to hang. Warming up on a daemon thread moves that cost
    to startup without blocking it.
    """
    import threading

    def _warm():
        try:
            if not engine_status()["available"]:
                return
            if config.OCR_ENGINE == "easyocr":
                _get_easyocr_reader()
            elif config.OCR_ENGINE == "paddleocr":
                _get_paddleocr_engine()
        except Exception as exc:  # noqa: BLE001
            # Warm-up is an optimization; a failure here must not stop the
            # app from starting. The real call will report the error.
            logger.warning("OCR warm-up failed (will retry on first use): %s", exc)

    threading.Thread(target=_warm, name="ocr-warmup", daemon=True).start()


def quick_text_probe(file_bytes: bytes) -> dict:
    """Cheap OCR pass used only by the router's no-choice fallback.
    Returns {"text": str, "engine_available": bool} - an empty text with
    engine_available=False means 'we learned nothing', which is NOT the
    same as 'this image contains no text'."""
    result = extract_text(file_bytes)
    return {
        "text": result["text"] if result["success"] else "",
        "engine_available": result["engine_available"],
    }

"""
Central configuration for the Multimodal Medical AI Assistant.

Every environment-dependent value lives here and ONLY here.
Nothing in the rest of the codebase should call os.environ directly -
they should import from this module instead. This keeps credential
handling centralized and makes it trivial to swap real credentials in
later without touching application logic.
"""

import os
from dotenv import load_dotenv

load_dotenv()


# ----------------------------------------------------------------------
# TLS trust
# ----------------------------------------------------------------------
# On networks that inspect HTTPS (corporate proxies, some antivirus), the
# certificate presented to Python is re-signed by a local root that is in
# the OS trust store but NOT in certifi's bundle. requests/huggingface_hub
# use certifi, so every model download fails with CERTIFICATE_VERIFY_FAILED
# even though the browser works fine.
#
# If config/ca_bundle.pem exists (generate it with
# `python -m scripts.make_ca_bundle`), point the SSL environment at it
# before anything imports requests. Nothing happens if the file is absent,
# so this is a no-op on normal networks.
# Each HTTP stack reads a DIFFERENT variable, so all of them have to be
# set: requests/huggingface_hub use REQUESTS_CA_BUNDLE, stdlib ssl uses
# SSL_CERT_FILE, and httplib2 - which google-api-python-client is built on,
# and therefore the YouTube client - reads only HTTPLIB2_CA_CERTS.
_CA_BUNDLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ca_bundle.pem")
if os.path.exists(_CA_BUNDLE):
    os.environ.setdefault("REQUESTS_CA_BUNDLE", _CA_BUNDLE)
    os.environ.setdefault("SSL_CERT_FILE", _CA_BUNDLE)
    os.environ.setdefault("CURL_CA_BUNDLE", _CA_BUNDLE)
    os.environ.setdefault("HTTPLIB2_CA_CERTS", _CA_BUNDLE)
    os.environ.setdefault("GRPC_DEFAULT_SSL_ROOTS_FILE_PATH", _CA_BUNDLE)


def _bool(value: str, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


# Values that look "filled in" but are really leftover template text. Treating
# these as real credentials is what previously crashed the whole app on
# startup: every API call 500'd because firebase-admin tried to parse
# "PASTE_YOUR_PRIVATE_KEY_HERE" as a PEM key.
_PLACEHOLDER_MARKERS = (
    "paste_your",
    "your_",
    "change-this",
    "change_me",
    "changeme",
    "xxx",
    "todo",
    "<",
)


def _is_placeholder(value: str) -> bool:
    if not value or not value.strip():
        return True
    lowered = value.strip().lower()
    return any(marker in lowered for marker in _PLACEHOLDER_MARKERS)


class Config:
    # ---- Flask ----
    ENV = os.getenv("FLASK_ENV", "development")
    DEBUG = _bool(os.getenv("FLASK_DEBUG"), default=True)
    SECRET_KEY = os.getenv("FLASK_SECRET_KEY", "dev-secret-key-change-me")
    PORT = int(os.getenv("PORT", "5000"))

    # ---- Firebase ----
    FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID", "")
    FIREBASE_CLIENT_EMAIL = os.getenv("FIREBASE_CLIENT_EMAIL", "")
    FIREBASE_PRIVATE_KEY = os.getenv("FIREBASE_PRIVATE_KEY", "").replace("\\n", "\n")
    FIREBASE_STORAGE_BUCKET = os.getenv("FIREBASE_STORAGE_BUCKET", "")

    # Force local JSON storage even when real Firebase credentials are
    # present. The test suite sets this: without it, running the tests
    # would create accounts and conversations in the live Firestore
    # database. Also handy for working offline.
    FORCE_LOCAL_STORAGE = _bool(os.getenv("FORCE_LOCAL_STORAGE"), default=False)

    @property
    def FIREBASE_CONFIGURED(self) -> bool:
        """True only when all three values are present AND the private key is
        a real PEM block. A non-empty placeholder is NOT 'configured' - see
        _is_placeholder() above for why this distinction matters."""
        if _is_placeholder(self.FIREBASE_PROJECT_ID) or _is_placeholder(self.FIREBASE_CLIENT_EMAIL):
            return False
        key = self.FIREBASE_PRIVATE_KEY
        if _is_placeholder(key):
            return False
        return "BEGIN" in key and "PRIVATE KEY" in key

    # ---- YouTube ----
    YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")

    @property
    def YOUTUBE_CONFIGURED(self) -> bool:
        return bool(self.YOUTUBE_API_KEY) and not _is_placeholder(self.YOUTUBE_API_KEY)

    # A YouTube project gets 10,000 quota units/day and search.list costs
    # 100 each - only 100 searches for the whole app, per day. Caching and
    # a cap on queries per analysis are what keep a demo from running dry.
    # See youtube/youtube_service.py.
    YOUTUBE_CACHE_TTL_HOURS = float(os.getenv("YOUTUBE_CACHE_TTL_HOURS", "168"))
    YOUTUBE_MAX_QUERIES = int(os.getenv("YOUTUBE_MAX_QUERIES", "2"))

    # ---- LLM ----
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "mock")
    LLM_API_KEY = os.getenv("LLM_API_KEY", "")
    LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "")

    # Sravana provider - see services/llm_service.py::SravanaProvider.
    # NOTE: the exact Sravana API request/response format has not been
    # verified against official documentation (see README "About the
    # Sravana integration"). Do not assume this works until confirmed
    # against real docs and tested against the real endpoint.
    SRAVANA_API_KEY = os.getenv("SRAVANA_API_KEY", "")
    SRAVANA_MODEL = os.getenv("SRAVANA_MODEL", "")
    SRAVANA_API_URL = os.getenv("SRAVANA_API_URL", "")

    # ---- Models ----
    # Declarative multi-model registry - add/remove models by editing this
    # JSON file, no code changes needed. See models/model_loader.py.
    MODELS_CONFIG_PATH = os.getenv("MODELS_CONFIG_PATH", "config/models_config.json")

    # NOTE: there is deliberately NO report/document classification model in
    # this project. Uploaded reports are handled by OCR + rule-based text
    # extraction only (see services/ocr_service.py and services/report_service.py).
    # Do not reintroduce a "report model" here.

    # ---- Automatic modality detection ----
    # The app works out on its own whether an uploaded image is an eye, skin
    # or brain image, so the user never has to pick. See
    # services/modality_detector.py.
    #
    # CLIP makes detection noticeably more robust but needs a one-time
    # ~600MB download. Set USE_CLIP_DETECTION=false to run on the built-in
    # image analysis alone (no download, fully offline).
    USE_CLIP_DETECTION = _bool(os.getenv("USE_CLIP_DETECTION"), default=True)
    CLIP_MODEL_NAME = os.getenv("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
    # How much CLIP counts relative to the image-analysis heuristics when
    # both are available. 0.0 = heuristics only, 1.0 = CLIP only.
    CLIP_WEIGHT = float(os.getenv("CLIP_WEIGHT", "0.65"))

    # ---- OCR ----
    OCR_ENGINE = os.getenv("OCR_ENGINE", "easyocr")
    TESSERACT_CMD = os.getenv("TESSERACT_CMD", "")

    # ---- RAG ----
    VECTOR_DB_PATH = os.getenv("VECTOR_DB_PATH", "vector_db/")
    # EMBEDDING_MODEL is the name used in the newer spec; EMBEDDING_MODEL_NAME
    # is kept too for backward compatibility - both point to the same setting.
    EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL") or os.getenv(
        "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
    )

    # ---- Caches ----
    # Disk cache for anything expensive or quota-limited (currently the
    # YouTube search responses). Safe to delete at any time.
    CACHE_DIR = os.getenv("CACHE_DIR", ".cache/")

    # ---- Uploads ----
    UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "uploads/")
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH_MB", "15")) * 1024 * 1024
    ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp", "tiff"}

    # ---- Languages ----
    SUPPORTED_LANGUAGES = [
        lang.strip()
        for lang in os.getenv("SUPPORTED_LANGUAGES", "English,Telugu,Tamil").split(",")
        if lang.strip()
    ]


config = Config()

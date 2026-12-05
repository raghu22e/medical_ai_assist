"""Shared constants used across the application."""

# Input router categories (see services/router_service.py)
INPUT_TYPE_TEXT = "text"
INPUT_TYPE_REPORT_IMAGE = "report_image"
INPUT_TYPE_MEDICAL_IMAGE = "medical_image"
INPUT_TYPE_UNSUPPORTED = "unsupported"

ALL_INPUT_TYPES = (
    INPUT_TYPE_TEXT,
    INPUT_TYPE_REPORT_IMAGE,
    INPUT_TYPE_MEDICAL_IMAGE,
    INPUT_TYPE_UNSUPPORTED,
)

# Standard disclaimer appended to AI-generated medical content
MEDICAL_DISCLAIMER = (
    "This information is AI-assisted and educational. It is not a confirmed "
    "medical diagnosis. Please consult a qualified healthcare professional "
    "for medical advice, diagnosis, or treatment."
)

# Confidence threshold below which a medical-image prediction is treated as
# "uncertain" and communicated with extra caution.
LOW_CONFIDENCE_THRESHOLD = 0.55

HTTP_BAD_REQUEST = 400
HTTP_UNAUTHORIZED = 401
HTTP_NOT_FOUND = 404
HTTP_PAYLOAD_TOO_LARGE = 413
HTTP_SERVER_ERROR = 500

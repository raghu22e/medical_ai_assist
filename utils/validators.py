"""Reusable input validation helpers."""

import os
from config.config import config


def allowed_image_file(filename: str) -> bool:
    """Check file extension against the allow-list. Extension checks are a
    first filter only - real content-type sniffing happens in the image
    service before any file is handed to a model."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in config.ALLOWED_IMAGE_EXTENSIONS


def is_within_size_limit(file_storage) -> bool:
    """Flask's MAX_CONTENT_LENGTH already enforces this at the app level;
    this is a secondary explicit check for use inside services."""
    file_storage.stream.seek(0, os.SEEK_END)
    size = file_storage.stream.tell()
    file_storage.stream.seek(0)
    return size <= config.MAX_CONTENT_LENGTH


def is_non_empty_text(value: str) -> bool:
    return bool(value and value.strip())


def validate_signup_payload(data: dict) -> tuple[bool, str]:
    if not data:
        return False, "Missing request body."
    email = data.get("email", "").strip()
    password = data.get("password", "")
    confirm = data.get("confirm_password", "")
    if not email or "@" not in email:
        return False, "A valid email is required."
    if not password or len(password) < 8:
        return False, "Password must be at least 8 characters."
    if password != confirm:
        return False, "Passwords do not match."
    return True, ""


def validate_login_payload(data: dict) -> tuple[bool, str]:
    if not data:
        return False, "Missing request body."
    if not data.get("email") or not data.get("password"):
        return False, "Email and password are required."
    return True, ""

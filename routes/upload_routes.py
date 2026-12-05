import os
import uuid

from flask import Blueprint, request

from config.config import config
from utils.auth import login_required_api
from utils.validators import allowed_image_file, is_within_size_limit
from utils.api_response import ok, err
from utils.logger import get_logger

logger = get_logger(__name__)
upload_bp = Blueprint("upload", __name__)


@upload_bp.route("/api/upload", methods=["POST"])
@login_required_api
def api_upload():
    """Generic file upload endpoint. Returns a file_id that other endpoints
    (e.g. /api/chat) can reference, OR the caller can send the file
    directly to /api/chat as multipart - both paths are supported."""
    if "file" not in request.files:
        return err("MISSING_FILE", "No file provided.", 400)

    file = request.files["file"]
    if file.filename == "":
        return err("MISSING_FILE", "No file selected.", 400)

    if not allowed_image_file(file.filename):
        return err("UNSUPPORTED_FILE_TYPE", "Unsupported file type.", 400)

    if not is_within_size_limit(file):
        return err("FILE_TOO_LARGE", "File is too large.", 413)

    ext = file.filename.rsplit(".", 1)[1].lower()
    file_id = f"{uuid.uuid4().hex}.{ext}"
    dest_path = os.path.join(config.UPLOAD_FOLDER, file_id)
    os.makedirs(config.UPLOAD_FOLDER, exist_ok=True)

    try:
        file.save(dest_path)
    except Exception as exc:  # noqa: BLE001
        logger.error("File save failed: %s", exc)
        return err("SAVE_FAILED", "Could not save file.", 500)

    return ok({"file_id": file_id}, 201)

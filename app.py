"""
Application entry point.

Run with:  python app.py
"""

import os

from flask import Flask, jsonify, redirect, url_for, session

from config.config import config
from utils.logger import get_logger

logger = get_logger(__name__)


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = config.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH
    app.config["DEBUG"] = config.DEBUG

    # flask-cors is optional: the frontend is served from the same Flask
    # app, so cross-origin requests aren't required for normal operation.
    # It's still listed in requirements.txt for anyone splitting the
    # frontend onto a separate origin later.
    try:
        from flask_cors import CORS

        CORS(app, supports_credentials=True)
    except ImportError:
        logger.info("flask-cors not installed - skipping CORS setup (not needed for same-origin use).")

    os.makedirs(config.UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(config.VECTOR_DB_PATH, exist_ok=True)

    # Warm everything expensive on background threads, so the first upload
    # isn't stuck behind initialization. Never blocks startup. Skipped in
    # the reloader's parent process to avoid doing it all twice.
    if not (config.DEBUG and os.environ.get("WERKZEUG_RUN_MAIN") != "true"):
        from services.ocr_service import warm_up as warm_ocr
        from services.modality_detector import warm_up as warm_detector
        from services.model_service import warm_up as warm_models

        # The classifiers matter most here: with four registered models,
        # two of them VGG16-based, the first image upload otherwise paid
        # ~20s of load time while the user watched a spinner.
        warm_models()
        warm_ocr()
        warm_detector()

    # ---- Register blueprints ----
    from routes.auth_routes import auth_bp
    from routes.chat_routes import chat_bp
    from routes.upload_routes import upload_bp
    from routes.analysis_routes import analysis_bp
    from routes.youtube_routes import youtube_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(chat_bp)
    app.register_blueprint(upload_bp)
    app.register_blueprint(analysis_bp)
    app.register_blueprint(youtube_bp)

    @app.route("/")
    def index():
        if session.get("user_id"):
            return redirect(url_for("chat.chat_page"))
        return redirect(url_for("auth.login_page"))

    @app.route("/api/health")
    def health():
        from services.model_service import get_model_info
        from services.ocr_service import engine_status
        from services.modality_detector import detector_status
        from services.knowledge_base import stats as knowledge_stats
        from youtube.youtube_service import cache_stats as youtube_cache_stats
        from services.firebase_service import get_firebase_service
        from config.config import config as cfg
        from utils.api_response import ok

        firebase = get_firebase_service()
        return ok(
            {
                "status": "ok",
                "models": get_model_info(),
                "ocr": engine_status(),
                "modality_detection": detector_status(),
                "knowledge_base": knowledge_stats(),
                "youtube_cache": youtube_cache_stats(),
                "storage": "firebase" if not firebase.mock_mode else "local_mock",
                "firebase_error": firebase.init_error or None,
                "youtube_configured": cfg.YOUTUBE_CONFIGURED,
                "llm_provider": cfg.LLM_PROVIDER,
            }
        )

    @app.errorhandler(413)
    def too_large(_e):
        from utils.api_response import err

        return err("FILE_TOO_LARGE", "Uploaded file is too large.", 413)

    @app.errorhandler(404)
    def not_found(_e):
        from flask import request, render_template
        from utils.api_response import err

        if request.path.startswith("/api/"):
            return err("NOT_FOUND", "Not found.", 404)
        return render_template("error.html", code=404, message="That page doesn't exist."), 404

    @app.errorhandler(Exception)
    def unhandled(e):
        """Catch-all so a stack trace never reaches the browser. The full
        traceback goes to the server log; the user gets a plain sentence."""
        from flask import request, render_template
        from werkzeug.exceptions import HTTPException
        from utils.api_response import err

        if isinstance(e, HTTPException):
            return e

        logger.exception("Unhandled server error on %s", request.path)
        if request.path.startswith("/api/"):
            return err("SERVER_ERROR", "Something went wrong on the server. Please try again.", 500)
        return render_template("error.html", code=500, message="Something went wrong on our side."), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=config.PORT, debug=config.DEBUG)

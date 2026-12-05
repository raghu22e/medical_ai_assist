from flask import Blueprint, render_template, request, session, redirect, url_for

from services.firebase_service import get_firebase_service
from schemas.user_schema import public_user
from utils.validators import validate_signup_payload, validate_login_payload
from utils.auth import login_required_page, login_required_api
from utils.api_response import ok, err
from utils.logger import get_logger

logger = get_logger(__name__)
auth_bp = Blueprint("auth", __name__)


# ---- Pages ----

@auth_bp.route("/login", methods=["GET"])
def login_page():
    if session.get("user_id"):
        return redirect(url_for("chat.chat_page"))
    return render_template("login.html")


@auth_bp.route("/signup", methods=["GET"])
def signup_page():
    if session.get("user_id"):
        return redirect(url_for("chat.chat_page"))
    return render_template("signup.html")


@auth_bp.route("/logout", methods=["GET"])
def logout():
    session.clear()
    return redirect(url_for("auth.login_page"))


# ---- API ----

@auth_bp.route("/api/auth/signup", methods=["POST"])
def api_signup():
    data = request.get_json(silent=True) or {}
    valid, message = validate_signup_payload(data)
    if not valid:
        return err("INVALID_SIGNUP", message, 400)

    service = get_firebase_service()
    try:
        user = service.sign_up(data["email"].strip().lower(), data["password"])
    except ValueError as exc:
        return err("EMAIL_EXISTS", str(exc), 409)
    except Exception as exc:  # noqa: BLE001
        logger.error("Signup failed: %s", exc)
        return err("SIGNUP_FAILED", "Could not create account. Please try again.", 500)

    session["user_id"] = user["user_id"]
    session["email"] = user["email"]
    return ok({"user": public_user(user), "redirect": url_for("auth.profile_page")}, 201)


@auth_bp.route("/api/auth/login", methods=["POST"])
def api_login():
    data = request.get_json(silent=True) or {}
    valid, message = validate_login_payload(data)
    if not valid:
        return err("INVALID_LOGIN", message, 400)

    service = get_firebase_service()
    user = service.verify_login(data["email"].strip().lower(), data["password"])
    if not user:
        return err("INVALID_CREDENTIALS", "Invalid email or password.", 401)

    session["user_id"] = user["user_id"]
    session["email"] = user["email"]
    next_page = url_for("chat.chat_page") if user.get("preferred_language") else url_for("auth.profile_page")
    return ok({"user": public_user(user), "redirect": next_page})


# ---- Profile / language selection ----

@auth_bp.route("/profile", methods=["GET"])
@login_required_page
def profile_page():
    return render_template("profile.html")


@auth_bp.route("/api/user/profile", methods=["GET"])
@login_required_api
def api_get_profile():
    service = get_firebase_service()
    user = service.get_user_by_id(session["user_id"])
    if not user:
        # login_required_api already clears a stale session, so reaching
        # here means storage failed rather than the user being gone.
        return err("USER_NOT_FOUND", "Could not load your profile.", 404)
    return ok({"user": public_user(user)})


@auth_bp.route("/api/user/profile", methods=["PUT"])
@login_required_api
def api_update_profile():
    data = request.get_json(silent=True) or {}
    language = data.get("preferred_language")
    if not language:
        return err("MISSING_LANGUAGE", "preferred_language is required.", 400)

    service = get_firebase_service()
    service.update_preferred_language(session["user_id"], language)
    return ok({"preferred_language": language})

"""Session-based auth guard shared by route modules."""

from functools import wraps

from flask import session, redirect, url_for

from utils.api_response import err
from utils.logger import get_logger

logger = get_logger(__name__)


def _session_is_stale() -> bool:
    """True when the session carries a user_id that no longer resolves to a
    real account - e.g. the user was deleted, or local dev storage was
    cleared while a browser session was still open.

    Without this check the cookie looks valid, every guarded route lets the
    request through, and the page then half-works: the chat shell renders
    but /api/user/profile 404s. Treating it as logged-out is both correct
    and far less confusing.
    """
    from services.firebase_service import get_firebase_service

    try:
        return get_firebase_service().get_user_by_id(session["user_id"]) is None
    except Exception as exc:  # noqa: BLE001
        # A storage outage shouldn't forcibly log everyone out mid-session.
        logger.warning("Could not verify session user: %s", exc)
        return False


def login_required_page(view_fn):
    """For HTML page routes - redirects to /login."""

    @wraps(view_fn)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("auth.login_page"))
        if _session_is_stale():
            session.clear()
            return redirect(url_for("auth.login_page"))
        return view_fn(*args, **kwargs)

    return wrapped


def login_required_api(view_fn):
    """For JSON API routes - returns a standardized 401 instead of
    redirecting, which the frontend turns into a redirect itself."""

    @wraps(view_fn)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            return err("AUTH_REQUIRED", "Authentication required.", 401)
        if _session_is_stale():
            session.clear()
            return err("AUTH_REQUIRED", "Your session has expired. Please log in again.", 401)
        return view_fn(*args, **kwargs)

    return wrapped

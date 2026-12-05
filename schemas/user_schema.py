"""Lightweight dict-shaping helpers for user-facing API responses.
Never include password_hash or any secret in a response payload."""


def public_user(user: dict) -> dict:
    return {
        "user_id": user.get("user_id"),
        "email": user.get("email"),
        "preferred_language": user.get("preferred_language", "English"),
    }

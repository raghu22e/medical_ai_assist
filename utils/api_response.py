"""
Standardized API response envelope.

Success:
    {"success": true, ...payload}

Error:
    {"success": false, "error": {"code": "SOME_CODE", "message": "Human readable."}}
"""

from flask import jsonify


def ok(payload: dict, status: int = 200):
    body = {"success": True}
    body.update(payload)
    return jsonify(body), status


def err(code: str, message: str, status: int = 400):
    return jsonify({"success": False, "error": {"code": code, "message": message}}), status

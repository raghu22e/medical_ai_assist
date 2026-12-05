"""
Central logger configuration.

Rule: never log secrets, tokens, passwords, or full uploaded-file contents.
Log identifiers (user id, filename, request path) - not payload contents.
"""

import logging
import sys

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

_configured = False


def _make_console_utf8_safe() -> None:
    """Windows consoles default to a legacy code page (cp1252), so printing
    any non-Latin-1 character - a Telugu/Tamil label, a progress-bar block,
    an em dash from a dependency - raises UnicodeEncodeError and can abort
    the request that logged it. Switch the streams to UTF-8 and never let
    an unencodable character be fatal."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            # Stream is already detached or not reconfigurable - not fatal.
            pass


def get_logger(name: str) -> logging.Logger:
    global _configured
    if not _configured:
        _make_console_utf8_safe()
        logging.basicConfig(
            level=logging.INFO,
            format=_LOG_FORMAT,
            stream=sys.stdout,
        )
        _configured = True
    return logging.getLogger(name)

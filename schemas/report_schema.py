"""Response shaping for structured report data."""


def report_payload(findings: list[dict], extraction_confidence: str, note: str) -> dict:
    return {
        "findings": findings,
        "extraction_confidence": extraction_confidence,
        "note": note,
    }

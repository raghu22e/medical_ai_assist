"""Response shaping matching services/model_service.py's return structure."""


def prediction_payload(model_type, prediction, confidence, class_index=None, success=True, is_dummy=False, message=None) -> dict:
    return {
        "model_type": model_type,
        "prediction": prediction,
        "confidence": confidence,
        "class_index": class_index,
        "success": success,
        "is_dummy": is_dummy,
        "message": message,
    }

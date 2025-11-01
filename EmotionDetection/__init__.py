import requests
import json

def _empty_result():
    # All values must be None (as required by the lab)
    return {
        "anger": None,
        "disgust": None,
        "fear": None,
        "joy": None,
        "sadness": None,
        "dominant_emotion": None,
    }

def emotion_detector(text_to_analyze: str) -> dict:
    """
    Call Watson EmotionPredict and return a formatted dict.
    If input is blank or service responds with status_code == 400,
    return a dict with all keys set to None.
    """
    # Handle blank input early
    if not text_to_analyze or not str(text_to_analyze).strip():
        return _empty_result()

    url = "https://sn-watson-emotion.labs.skills.network/v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
    headers = {"grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"}
    payload = {"raw_document": {"text": text_to_analyze}}

    # Make the request
    resp = requests.post(url, json=payload, headers=headers)

    # If service indicates bad request, return None-valued dict
    if resp.status_code == 400:
        return _empty_result()

    # Parse JSON normally
    try:
        data = json.loads(resp.text)
    except Exception:
        # Any unexpected parsing issue -> treat as empty result
        return _empty_result()

    predictions = data.get("emotionPredictions") or data.get("predictions") or []
    if not predictions:
        return _empty_result()

    emotion_obj = predictions[0].get("emotion", {})
    try:
        result = {
            "anger":   float(emotion_obj.get("anger", 0.0)),
            "disgust": float(emotion_obj.get("disgust", 0.0)),
            "fear":    float(emotion_obj.get("fear", 0.0)),
            "joy":     float(emotion_obj.get("joy", 0.0)),
            "sadness": float(emotion_obj.get("sadness", 0.0)),
        }
        result["dominant_emotion"] = max(result, key=result.get) if result else None
        return result
    except Exception:
        # Fallback if anything odd occurs
        return _empty_result()

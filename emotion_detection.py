import requests
import json

def emotion_detector(text_to_analyze: str) -> dict:
    """
    Call Watson EmotionPredict and return a formatted dict:
    {
      'anger': anger_score,
      'disgust': disgust_score,
      'fear': fear_score,
      'joy': joy_score,
      'sadness': sadness_score,
      'dominant_emotion': '<name>'
    }
    """
    url = "https://sn-watson-emotion.labs.skills.network/v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
    headers = {"grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"}
    payload = {"raw_document": {"text": text_to_analyze}}

    resp = requests.post(url, json=payload, headers=headers)
    # Parse JSON (the endpoint returns a JSON body)
    data = json.loads(resp.text)

    # Typical shape in this lab:
    # data["emotionPredictions"][0]["emotion"] → dict with anger, disgust, fear, joy, sadness
    predictions = data.get("emotionPredictions") or data.get("predictions") or []
    if not predictions:
        # Fallback structure if response is unexpected
        return {
            "anger": 0.0, "disgust": 0.0, "fear": 0.0, "joy": 0.0, "sadness": 0.0,
            "dominant_emotion": None
        }

    emotion_obj = predictions[0].get("emotion", {})
    result = {
        "anger":   float(emotion_obj.get("anger", 0.0)),
        "disgust": float(emotion_obj.get("disgust", 0.0)),
        "fear":    float(emotion_obj.get("fear", 0.0)),
        "joy":     float(emotion_obj.get("joy", 0.0)),
        "sadness": float(emotion_obj.get("sadness", 0.0)),
    }
    # Compute dominant emotion
    result["dominant_emotion"] = max(result, key=result.get) if result else None
    return result

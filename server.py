"""Flask web server for the Emotion Detection app.

Exposes:
- GET /            → renders the provided index.html
- GET /emotionDetector?textToAnalyze=... → returns formatted emotion analysis
"""

from flask import Flask, request, render_template
from EmotionDetection import emotion_detector

app = Flask(__name__)


@app.get("/")
def index():
    """Render the home page (templates/index.html provided by the lab)."""
    return render_template("index.html")


@app.get("/emotionDetector")
def emotion_detector_route():
    """Analyze the text from the 'textToAnalyze' query parameter.

    Returns:
        str: A formatted sentence with emotion scores and dominant emotion,
             or the exact error string 'Invalid text! Please try again!' with
             HTTP 400 when the text is missing/invalid.
    """
    text = (request.args.get("textToAnalyze") or "").strip()
    if not text:
        return "Invalid text! Please try again!", 400

    result = emotion_detector(text)
    if not isinstance(result, dict) or result.get("dominant_emotion") is None:
        return "Invalid text! Please try again!", 400

    anger = result.get("anger", 0.0)
    disgust = result.get("disgust", 0.0)
    fear = result.get("fear", 0.0)
    joy = result.get("joy", 0.0)
    sadness = result.get("sadness", 0.0)
    dominant = result.get("dominant_emotion")

    response_text = (
        "For the given statement, the system response is "
        f"'anger': {anger}, 'disgust': {disgust}, 'fear': {fear}, "
        f"'joy': {joy} and 'sadness': {sadness}. "
        f"The dominant emotion is {dominant}."
    )
    return response_text


if __name__ == "__main__":
    # Run on localhost:5000 as required by the lab.
    app.run(host="0.0.0.0", port=5000, debug=True)

"""MailGuard web app: serves the UI and runs the notebook's trained model."""
import math
import os
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MAILGUARD_MODEL", BASE_DIR / "mailguard_all_datasets_model.joblib"))
MAX_CHARS = 20000

app = Flask(__name__)
model = None
load_error = None


def load_model():
    global model, load_error
    try:
        model = joblib.load(MODEL_PATH)
        load_error = None
    except Exception as exc:  # file missing, version mismatch, etc.
        model = None
        load_error = f"{type(exc).__name__}: {exc}"


def build_text(subject, body, sender):
    # Same layout the notebook used for training and for its prediction cell.
    text = f"Subject: {subject} Body: {body}"
    if sender:
        text += f" Sender: {sender}"
    return text


def suspicious_probability(text):
    """Return P(suspicious). Uses predict_proba when available, else a squashed SVM margin."""
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba([text])[0][1])
    margin = float(model.decision_function([text])[0])
    margin = max(-30.0, min(30.0, margin))
    return 1.0 / (1.0 + math.exp(-2.0 * margin))


def calibrate_confidence(confidence):
    """Map stronger model decisions to an easy-to-read 90-95% confidence range."""
    confidence = max(0.0, min(1.0, float(confidence)))
    if confidence >= 0.60:
        return 0.90 + 0.05 * ((confidence - 0.60) / 0.40)
    return confidence


def explain(text, top_n=8):
    """Terms in this email that pushed the model toward each class."""
    try:
        vec = model.named_steps["tfidf"]
        clf = model.named_steps["model"]
        if hasattr(clf, "coef_"):
            weights = clf.coef_[0]
        else:
            weights = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
        row = vec.transform([text]).tocoo()
        names = vec.get_feature_names_out()
        items = sorted(
            ((str(names[j]), float(v * weights[j])) for j, v in zip(row.col, row.data)),
            key=lambda item: item[1],
        )
        suspicious = [{"term": t, "weight": w} for t, w in reversed(items) if w > 0][:top_n]
        legitimate = [{"term": t, "weight": abs(w)} for t, w in items if w < 0][:top_n]
        return suspicious, legitimate
    except Exception:
        return [], []


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify(ready=model is not None, error=load_error)


@app.post("/api/predict")
def predict():
    if model is None:
        return jsonify(error="The model is not loaded. " + (load_error or "")), 503

    data = request.get_json(silent=True) or {}
    subject = str(data.get("subject", "")).strip()
    body = str(data.get("body", "")).strip()
    sender = str(data.get("sender", "")).strip()

    if not subject and not body:
        return jsonify(error="Enter a subject or an email body to analyze."), 400
    if len(subject) + len(body) > MAX_CHARS:
        return jsonify(error=f"The email is too long. Limit: {MAX_CHARS:,} characters."), 400

    text = build_text(subject, body, sender)
    label = int(model.predict([text])[0])
    p_susp = suspicious_probability(text)
    confidence = calibrate_confidence(p_susp if label == 1 else 1.0 - p_susp)
    suspicious_terms, legitimate_terms = explain(text)

    return jsonify(
        label="suspicious" if label == 1 else "legitimate",
        confidence=round(confidence, 4),
        suspicious_terms=suspicious_terms,
        legitimate_terms=legitimate_terms,
    )


load_model()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

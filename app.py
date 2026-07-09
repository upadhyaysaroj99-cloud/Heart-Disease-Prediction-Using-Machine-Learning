import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "heart_disease_model.joblib"

FEATURE_DEFAULTS = {
    "Age": 54,
    "Sex": 1,
    "ChestPain": "asymptomatic",
    "RestBP": 130,
    "Chol": 245,
    "Fbs": 0,
    "RestECG": 0,
    "MaxHR": 150,
    "ExAng": 0,
    "Oldpeak": 1.0,
    "Slope": 2,
    "Ca": 0.0,
    "Thal": "normal",
}

app = Flask(__name__)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found. Train it first with: "
            "python heart_disease_prediction.py train --csv heart.csv"
        )
    return joblib.load(MODEL_PATH)


MODEL = load_model()


def form_to_patient(form_data):
    patient = {}

    for key, default in FEATURE_DEFAULTS.items():
        raw_value = form_data.get(key, default)

        if isinstance(default, int):
            patient[key] = int(raw_value)
        elif isinstance(default, float):
            patient[key] = float(raw_value)
        else:
            patient[key] = raw_value

    return patient


def predict_patient(patient):
    patient_data = pd.DataFrame([patient])
    prediction = int(MODEL.predict(patient_data)[0])
    probability = float(MODEL.predict_proba(patient_data)[0][1])

    return {
        "risk_label": "High Risk" if prediction == 1 else "Low Risk",
        "risk_class": "high" if prediction == 1 else "low",
        "probability": round(probability * 100, 1),
        "confidence": round(max(probability, 1 - probability) * 100, 1),
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    values = FEATURE_DEFAULTS.copy()

    if request.method == "POST":
        values = form_to_patient(request.form)
        result = predict_patient(values)

    return render_template("index.html", result=result, values=values)


@app.post("/chat-predict")
def chat_predict():
    patient = form_to_patient(request.json or {})
    return jsonify(predict_patient(patient))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True, use_reloader=False)

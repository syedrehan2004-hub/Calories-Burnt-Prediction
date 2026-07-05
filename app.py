"""
=============================================================
  Calories Burnt Prediction - Flask Web Application
  B.E./B.Tech AI-ML Mini Project
=============================================================
  Run  : python app.py
  Open : http://127.0.0.1:5000
=============================================================
"""

import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, render_template, jsonify

# ── App Setup ────────────────────────────────────────────────
app = Flask(__name__)

# ── Load Model Bundle ────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, "model.pkl")

print(f"🔃  Loading model from {MODEL_PATH} ...")
with open(MODEL_PATH, "rb") as f:
    bundle = pickle.load(f)

model    = bundle["model"]      # trained RandomForestRegressor
features = bundle["features"]   # ordered feature names
metrics  = bundle["metrics"]    # R², MAE, MSE, RMSE

print(f"✅  Model loaded  |  R²={metrics['r2']:.4f}  MAE={metrics['mae']:.2f} kcal")


# ── Helper: Encode Gender ────────────────────────────────────
GENDER_MAP = {"male": 1, "female": 0}


# ── Routes ───────────────────────────────────────────────────

@app.route("/")
def index():
    """Render the prediction form."""
    return render_template("index.html", metrics=metrics)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept form data, run prediction, return result.
    Supports both HTML form POST and JSON (for AJAX).
    """
    try:
        # --- Read inputs -------------------------------------------
        gender     = request.form.get("gender", "male").lower()
        age        = float(request.form.get("age", 0))
        height     = float(request.form.get("height", 0))
        weight     = float(request.form.get("weight", 0))
        duration   = float(request.form.get("duration", 0))
        heart_rate = float(request.form.get("heart_rate", 0))
        body_temp  = float(request.form.get("body_temp", 0))

        # --- Validate basic ranges ---------------------------------
        errors = []
        if age < 1 or age > 120:
            errors.append("Age must be between 1 and 120.")
        if height < 50 or height > 250:
            errors.append("Height must be between 50 and 250 cm.")
        if weight < 10 or weight > 300:
            errors.append("Weight must be between 10 and 300 kg.")
        if duration < 1 or duration > 300:
            errors.append("Duration must be between 1 and 300 minutes.")
        if heart_rate < 30 or heart_rate > 220:
            errors.append("Heart Rate must be between 30 and 220 bpm.")
        if body_temp < 35 or body_temp > 45:
            errors.append("Body Temperature must be between 35 and 45 °C.")
        if errors:
            return render_template("index.html", metrics=metrics,
                                   error=" | ".join(errors))

        # --- Build feature vector (same order as training) ---------
        gender_encoded = GENDER_MAP.get(gender, 1)
        X = pd.DataFrame(
            [[gender_encoded, age, height, weight, duration, heart_rate, body_temp]],
            columns=features
        )

        # --- Predict -----------------------------------------------
        prediction = model.predict(X)[0]
        prediction = round(max(0.0, prediction), 1)

        # --- BMI (bonus info) --------------------------------------
        bmi = weight / ((height / 100) ** 2)
        bmi = round(bmi, 1)
        if bmi < 18.5:
            bmi_cat = "Underweight"
        elif bmi < 25:
            bmi_cat = "Normal weight"
        elif bmi < 30:
            bmi_cat = "Overweight"
        else:
            bmi_cat = "Obese"

        # --- Calorie context ---------------------------------------
        if prediction < 150:
            intensity = "Light"
            intensity_class = "light"
        elif prediction < 400:
            intensity = "Moderate"
            intensity_class = "moderate"
        elif prediction < 700:
            intensity = "Vigorous"
            intensity_class = "vigorous"
        else:
            intensity = "Intense"
            intensity_class = "intense"

        return render_template(
            "index.html",
            metrics=metrics,
            prediction=prediction,
            intensity=intensity,
            intensity_class=intensity_class,
            bmi=bmi,
            bmi_cat=bmi_cat,
            # Pass inputs back so the form stays filled
            gender=gender,
            age=int(age),
            height=height,
            weight=weight,
            duration=int(duration),
            heart_rate=int(heart_rate),
            body_temp=body_temp,
        )

    except (ValueError, TypeError) as e:
        return render_template("index.html", metrics=metrics,
                               error=f"Invalid input: {e}")


# ── Run ──────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🚀  Starting Flask server ...")
    print("    Open  http://127.0.0.1:5000  in your browser.\n")
    app.run(debug=True, host="0.0.0.0", port=5000)

from flask import Flask, request, render_template, jsonify
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
#newly changed 
import os
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "random_forest_balanced.pkl")
rf = joblib.load(MODEL_PATH)

app = Flask(__name__)

# Load trained Random Forest model
# rf = joblib.load("models/random_forest.pkl")
#rf = joblib.load("models/random_forest_balanced.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # -----------------------------
        # 1️⃣ Safe numeric conversion
        # -----------------------------
        numeric_fields = ["followers_count", "friends_count", "post_count"]
        for field in numeric_fields:
            try:
                data[field] = int(data.get(field, 0) or 0)
            except ValueError:
                data[field] = 0

        # -----------------------------
        # 2️⃣ Boolean fields (checkboxes)
        # -----------------------------
        boolean_fields = ["default_profile_image", "profile_use_background_image", "verified"]
        for field in boolean_fields:
            data[field] = bool(data.get(field, False))

        # -----------------------------
        # 3️⃣ Create DataFrame
        # -----------------------------
        df = pd.DataFrame([data])

        # -----------------------------
        # 4️⃣ Feature engineering
        # -----------------------------
        df["username_length"] = df["screen_name"].astype(str).apply(len)
        df["name_length"] = df["user_name"].astype(str).apply(len)  # updated to match index.html
        df["bio_length"] = df["description"].astype(str).apply(len)
        df["has_location"] = df["location"].astype(bool).astype(int)
        df["ff_ratio"] = df["followers_count"] / (df["friends_count"] + 1)

        # Handle created_at safely
        try:
            created_dt = pd.to_datetime(df.at[0, "created_at"], errors="coerce")
            df["account_age_days"] = (datetime.now() - created_dt).days if not pd.isna(created_dt) else 0
        except Exception:
            df["account_age_days"] = 0

        # Replace inf / NaN
        df = df.replace([np.inf, -np.inf], 0).fillna(0)

        # -----------------------------
        # 5️⃣ Select features
        # -----------------------------
        features = [
            "post_count","followers_count","friends_count",
            "default_profile_image","profile_use_background_image","verified",
            "username_length","name_length","bio_length","ff_ratio",
            "account_age_days","has_location"
        ]
        X_new = df[features]

        # -----------------------------
        # 6️⃣ Make prediction
        # -----------------------------
        probs = rf.predict_proba(X_new)[0]
        confidence_genuine, confidence_fake = float(probs[0]), float(probs[1])
        prediction = "Genuine" if confidence_genuine > 0.5 else "Fake"

        # -----------------------------
        # 7️⃣ Return JSON
        # -----------------------------
        return jsonify({
            "prediction": prediction,
            "confidence_genuine": confidence_genuine,
            "confidence_fake": confidence_fake
        })

    except Exception as e:
        # Always return some JSON so frontend doesn't break
        return jsonify({
            "prediction": "Unknown",
            "confidence_genuine": 0.0,
            "confidence_fake": 0.0,
            "error": str(e)
        }), 400

if __name__ == "__main__":
    app.run(debug=True)

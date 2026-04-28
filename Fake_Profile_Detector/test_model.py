import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import json

# Load trained model
rf = joblib.load("models/random_forest_balanced.pkl")
print("✅ Model loaded")

# Load unseen JSON dataset
with open("data/unseen.json", "r") as f:
    df = pd.read_json(f)

# -----------------------------
# Feature engineering
# -----------------------------
df["username_length"] = df["screen_name"].astype(str).apply(len)
df["name_length"] = df["name"].astype(str).apply(len)
df["bio_length"] = df["description"].astype(str).apply(len)
df["has_location"] = df["location"].notnull().astype(int)
df["ff_ratio"] = df["followers_count"] / (df["friends_count"] + 1)
df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
df["account_age_days"] = (datetime.now() - df["created_at"]).dt.days
df = df.replace([np.inf, -np.inf], 0).fillna(0)

# -----------------------------
# Select features
# -----------------------------
features = [
    "post_count","followers_count","friends_count",
    "default_profile_image","profile_use_background_image","verified",
    "username_length","name_length","bio_length","ff_ratio",
    "account_age_days","has_location"
]
X_new = df[features]

# -----------------------------
# Predict probabilities
# -----------------------------
probs = rf.predict_proba(X_new)

# -----------------------------
# Threshold logic
# -----------------------------
threshold_fake = 0.3  # Lower threshold to catch borderline bots
preds = []

for i, p in enumerate(probs):
    confidence_genuine = p[0] if not np.isnan(p[0]) else 0
    confidence_fake = p[1] if not np.isnan(p[1]) else 0

    label = "Fake" if confidence_fake >= threshold_fake else "Genuine"

    preds.append({
        "screen_name": df["screen_name"].iloc[i],
        "prediction": label,
        "confidence_genuine": round(confidence_genuine, 4),
        "confidence_fake": round(confidence_fake, 4)
    })

# -----------------------------
# Save output JSON
# -----------------------------
with open("outputs/predictions.json", "w") as f:
    json.dump(preds, f, indent=2)

print("✅ Predictions saved to outputs/predictions.json")

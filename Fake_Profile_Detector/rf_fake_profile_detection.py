import pandas as pd
import numpy as np
import os
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from imblearn.over_sampling import SMOTE

# -----------------------------
# 1. Load Dataset
# -----------------------------
data_path = "data/twitter_profiles.csv"

if not os.path.exists(data_path):
    raise FileNotFoundError(f"❌ Dataset not found at {data_path}. Check folder structure!")

df = pd.read_csv(data_path)

# -----------------------------
# 2. Feature Engineering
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
# 3. Feature Selection
# -----------------------------
features = [
    "post_count",
    "followers_count",
    "friends_count",
    "default_profile_image",
    "profile_use_background_image",
    "verified",
    "username_length",
    "name_length",
    "bio_length",
    "ff_ratio",
    "account_age_days",
    "has_location",
]

X = df[features]
y = df["label"]

# -----------------------------
# 4. Train-Test Split (BEFORE SMOTE)
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print("📊 Class distribution before SMOTE (Train):", y_train.value_counts().to_dict())

# -----------------------------
# 5. Apply SMOTE ONLY on Training Data
# -----------------------------
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("✅ After SMOTE (Train):", pd.Series(y_train_res).value_counts().to_dict())

# -----------------------------
# 6. Train Random Forest
# -----------------------------
rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    max_depth=12,
    min_samples_split=5,
)
rf.fit(X_train_res, y_train_res)

# -----------------------------
# 7. Predictions
# -----------------------------
y_train_pred = rf.predict(X_train_res)
y_test_pred = rf.predict(X_test)
y_test_prob = rf.predict_proba(X_test)[:, 1]

# -----------------------------
# 8. Metrics
# -----------------------------
train_acc = accuracy_score(y_train_res, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)
roc_auc = roc_auc_score(y_test, y_test_prob)

print("\n=== 🧠 Random Forest (Balanced Training Only) ===")
print("Train Accuracy:", round(train_acc, 4))
print("Test Accuracy :", round(test_acc, 4))
print("ROC-AUC Score :", round(roc_auc, 4))
print("\nClassification Report:\n", classification_report(y_test, y_test_pred))

# -----------------------------
# 9. Create Outputs Folder
# -----------------------------
os.makedirs("outputs", exist_ok=True)

# -----------------------------
# 10. Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_test, y_test_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Genuine","Fake"], yticklabels=["Genuine","Fake"])
plt.title("Confusion Matrix (After Fix - No Leakage)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix_fixed.png")
plt.show()

# -----------------------------
# 11. ROC Curve
# -----------------------------
fpr, tpr, thresholds = roc_curve(y_test, y_test_prob)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0,1], [0,1], 'k--', label="Random Chance")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Random Forest (No Data Leakage)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("outputs/roc_curve_fixed.png")
plt.show()

# -----------------------------
# 12. Feature Importance
# -----------------------------
importances = rf.feature_importances_
feat_imp = pd.Series(importances, index=features).sort_values(ascending=False)
plt.figure(figsize=(8,5))
sns.barplot(x=feat_imp, y=feat_imp.index, hue=feat_imp.index, legend=False, palette="viridis")
plt.title("Feature Importance - Random Forest (No Leakage)")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig("outputs/feature_importance_fixed.png")
plt.show()

# -----------------------------
# 13. Accuracy Comparison Plot
# -----------------------------
plt.figure(figsize=(5,4))
sns.barplot(x=["Train Accuracy", "Test Accuracy"], y=[train_acc, test_acc], hue=["Train Accuracy", "Test Accuracy"], legend=False, palette="mako")
plt.title("Model Accuracy Comparison (After Fix)")
plt.ylim(0,1)
plt.tight_layout()
plt.savefig("outputs/accuracy_comparison_fixed.png")
plt.show()

# -----------------------------
# 14. Save Model
# -----------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(rf, "models/random_forest_fixed.pkl")
print("✅ Model saved at models/random_forest_fixed.pkl")

# -----------------------------
# 15. Summary
# -----------------------------
print("\n📁 All outputs saved inside 'outputs/' folder:")
print("- confusion_matrix_fixed.png")
print("- roc_curve_fixed.png")
print("- feature_importance_fixed.png")
print("- accuracy_comparison_fixed.png")

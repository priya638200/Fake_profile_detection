import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from imblearn.over_sampling import SMOTE
import random
import string

# -------------------------------
# Load original CSV
# -------------------------------
df = pd.read_csv("data/twitter_profiles.csv")
df.columns = df.columns.str.strip()  # remove leading/trailing spaces

# -------------------------------
# Ensure all required columns exist
# -------------------------------
required_cols = ["name","screen_name","followers_count","friends_count","post_count",
                 "lang","location","default_profile_image","profile_use_background_image",
                 "verified","description","created_at","label"]

for col in required_cols:
    if col not in df.columns:
        if col in ["followers_count","friends_count","post_count",
                   "default_profile_image","profile_use_background_image","verified","label"]:
            df[col] = 0
        else:
            df[col] = ""

# -------------------------------
# Fix boolean columns
# -------------------------------
bool_cols = ["default_profile_image", "profile_use_background_image", "verified"]
for col in bool_cols:
    df[col] = df[col].astype(str).str.upper().map({"TRUE":1, "FALSE":0}).fillna(0).astype(int)

# -------------------------------
# Fill missing numeric columns
# -------------------------------
num_cols = ["followers_count","friends_count","post_count"]
df[num_cols] = df[num_cols].fillna(0)

# -------------------------------
# Helper functions for random text
# -------------------------------
def random_username():
    return ''.join(random.choices(string.ascii_letters + string.digits + "_", k=random.randint(5,12)))

def random_name():
    first = ["Alex", "Sam", "Jordan", "Taylor", "Morgan", "Casey", "Jamie", "Chris"]
    last = ["Smith", "Brown", "Lee", "Garcia", "Patel", "Nguyen", "Davis", "Johnson"]
    return random.choice(first) + " " + random.choice(last)

def random_bio():
    activities = ["Gamer", "Musician", "Traveler", "Blogger", "Photographer", 
                  "Entrepreneur", "Foodie", "Tech Enthusiast", "Student", "Fitness Lover"]
    extras = ["Loves coding", "Coffee addict", "Dreamer", "Nature lover", 
              "Life explorer", "Music is life", "Learning every day", "Chasing dreams"]
    return f"{random.choice(activities)}. {random.choice(extras)}."

def random_location():
    cities = ["New York, USA", "London, UK", "Sydney, Australia", "Toronto, Canada",
              "Berlin, Germany", "Tokyo, Japan", "Paris, France", "Mumbai, India"]
    return random.choice(cities)

# -------------------------------
# Generate synthetic fake profiles
# -------------------------------
num_synthetic = 200
synthetic_data = []

for _ in range(num_synthetic):
    followers = random.randint(0, 10)
    friends = random.randint(50, 500)
    posts = random.randint(0, 5)
    default_image = random.choice([0,1])
    background_image = random.choice([0,1])
    verified = 0
    username = random_username()
    name = random_name()
    bio = random_bio()
    location = random.choice([random_location(), ""])
    lang = "en"
    created_at = (datetime.now() - timedelta(days=random.randint(0, 365))).strftime("%d-%m-%Y")
    label = 1

    synthetic_data.append([
        name, username, followers, friends, posts, lang, location,
        default_image, background_image, verified, bio, created_at, label
    ])

synthetic_df = pd.DataFrame(synthetic_data, columns=required_cols)

# -------------------------------
# Combine original + synthetic
# -------------------------------
df_combined = pd.concat([df[required_cols], synthetic_df], ignore_index=True)

# -------------------------------
# Feature Engineering for SMOTE
# -------------------------------
df_combined["username_length"] = df_combined["screen_name"].astype(str).apply(len)
df_combined["name_length"] = df_combined["name"].astype(str).apply(len)
df_combined["bio_length"] = df_combined["description"].astype(str).apply(len)
df_combined["has_location"] = df_combined["location"].apply(lambda x: 0 if pd.isna(x) or str(x).strip() == "" else 1)
df_combined["ff_ratio"] = df_combined["followers_count"] / (df_combined["friends_count"] + 1)
df_combined["created_at_dt"] = pd.to_datetime(df_combined["created_at"], format="%d-%m-%Y", errors="coerce")
df_combined["account_age_days"] = (datetime.now() - df_combined["created_at_dt"]).dt.days.fillna(0)

# Fill NaNs in numeric columns used for SMOTE
smote_features = ["post_count","followers_count","friends_count",
                  "default_profile_image","profile_use_background_image","verified",
                  "username_length","name_length","bio_length","ff_ratio",
                  "account_age_days","has_location"]
df_combined[smote_features] = df_combined[smote_features].fillna(0)

# -------------------------------
# Apply SMOTE to balance classes
# -------------------------------
X = df_combined[smote_features]
y = df_combined["label"]

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

# Create a new balanced DataFrame including SMOTE features
df_balanced = X_res.copy()
df_balanced["label"] = y_res

# Copy original text columns safely (for the new synthetic rows, we can fill with placeholder or keep existing first rows)
text_cols = ["name","screen_name","lang","location","description","created_at"]
for col in text_cols:
    if col in df_combined.columns:
        # Repeat original values if needed to match length
        values = df_combined[col].tolist()
        while len(values) < len(df_balanced):
            values += values
        df_balanced[col] = values[:len(df_balanced)]

# -------------------------------
# Save final CSV
# -------------------------------
df_balanced[required_cols].to_csv("data/twitter_profiles_balanced_augmented.csv", index=False)
print("✅ Balanced and augmented dataset saved as twitter_profiles_balanced_augmented.csv")

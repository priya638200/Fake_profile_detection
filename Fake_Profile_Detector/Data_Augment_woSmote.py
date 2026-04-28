import pandas as pd
import numpy as np
from faker import Faker
from datetime import datetime, timedelta
import random
import string

fake = Faker()
num_rows = 10000  # total dataset size
data = []

for _ in range(num_rows):
    # Assign label: 0 = genuine, 1 = fake
    label = np.random.choice([0, 1], p=[0.6, 0.4])  # 60% genuine, 40% fake

    # Generate common fields
    name = fake.name()
    screen_name = ''.join(random.choices(string.ascii_letters + string.digits + "_", k=random.randint(5,12)))
    lang = random.choice(['en','fr','es','de','it'])
    description = fake.sentence(nb_words=random.randint(5,15))
    created_at = (datetime.now() - timedelta(days=random.randint(0, 3650))).strftime("%Y-%m-%d")
    location = fake.city() if random.random() > 0.2 else ""
    default_profile_image = np.random.choice([0,1])
    profile_use_background_image = np.random.choice([0,1])
    verified = 1 if label==0 and random.random()<0.05 else 0  # small chance genuine verified

    # Generate followers, friends, posts with overlap
    if label == 0:  # genuine
        followers_count = random.randint(50, 3000)
        friends_count = random.randint(50, 1500)
        post_count = random.randint(10, 800)
        # Add overlap: some genuine have low posts/followers
        if random.random() < 0.1:
            followers_count = random.randint(10, 150)
            post_count = random.randint(0, 20)
    else:  # fake
        followers_count = random.randint(0, 500)
        friends_count = random.randint(0, 500)
        post_count = random.randint(0, 50)
        # Add overlap: some fake have higher followers/posts
        if random.random() < 0.1:
            followers_count = random.randint(200, 1500)
            post_count = random.randint(20, 300)

    data.append([
        name, screen_name, followers_count, friends_count, post_count,
        lang, location, default_profile_image, profile_use_background_image,
        verified, description, created_at, label
    ])

# Create DataFrame
columns = ["name","screen_name","followers_count","friends_count","post_count",
           "lang","location","default_profile_image","profile_use_background_image",
           "verified","description","created_at","label"]
df = pd.DataFrame(data, columns=columns)

# Shuffle rows
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save CSV
df.to_csv("data/twitter_profiles_challenging.csv", index=False)
print("✅ Challenging dataset created: twitter_profiles_challenging.csv")
print(df["label"].value_counts())

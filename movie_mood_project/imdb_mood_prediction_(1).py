# movie_mood_training.py
# ============================================
# 🎬 AI Movie Mood Prediction System
# Works in VS Code
# ============================================

# ============================================
# INSTALL REQUIRED LIBRARIES
# Run in terminal:
#
# pip install pandas requests tqdm scikit-learn matplotlib seaborn joblib
# ============================================

import os
import time
import joblib
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix

# ============================================
# CONFIGURATION
# ============================================

OMDB_API_KEY = "YOUR_OMDB_API_KEY"

FETCH_PLOTS = True

MAX_MOVIES = 25000

MIN_VOTES = 1000

MIN_YEAR = 2000

OUTPUT_CSV = "imdb_movies_clean.csv"

# ============================================
# LOAD IMDb DATASETS
# ============================================

print("Loading IMDb datasets...")

IMDB_BASE = "https://datasets.imdbws.com"

# Movie basics
basics = pd.read_csv(
    f"{IMDB_BASE}/title.basics.tsv.gz",
    sep="\t",
    na_values="\\N",
    compression="gzip",
    low_memory=False,
    usecols=[
        "tconst",
        "titleType",
        "primaryTitle",
        "startYear",
        "runtimeMinutes",
        "genres"
    ]
)

# Ratings
ratings = pd.read_csv(
    f"{IMDB_BASE}/title.ratings.tsv.gz",
    sep="\t",
    na_values="\\N",
    compression="gzip",
    usecols=[
        "tconst",
        "averageRating",
        "numVotes"
    ]
)

# ============================================
# MERGE DATASETS
# ============================================

print("Merging datasets...")

df = basics.merge(ratings, on="tconst")

# Keep only movies
df = df[df["titleType"] == "movie"]

# Filter votes
df = df[df["numVotes"] >= MIN_VOTES]

# Remove missing years
df = df[df["startYear"].notna()]

df["startYear"] = df["startYear"].astype(int)

# Filter recent movies
df = df[df["startYear"] >= MIN_YEAR]

# Remove missing genres
df = df[df["genres"].notna()]

# Rename columns
df = df.rename(columns={
    "tconst": "imdb_id",
    "primaryTitle": "title",
    "startYear": "year",
    "runtimeMinutes": "runtime",
    "averageRating": "rating",
    "numVotes": "votes"
})

# Remove extra column
df = df.drop(columns=["titleType"])

# Take limited movies
df = df.head(MAX_MOVIES)

print(f"Loaded {len(df)} movies")

# ============================================
# FETCH OMDb PLOTS
# ============================================

def fetch_omdb(imdb_id):

    try:

        response = requests.get(
            "http://www.omdbapi.com/",
            params={
                "i": imdb_id,
                "apikey": OMDB_API_KEY,
                "plot": "full"
            },
            timeout=5
        )

        data = response.json()

        if data.get("Response") == "True":

            return {
                "plot": data.get("Plot", ""),
                "director": data.get("Director", ""),
                "language": data.get("Language", "")
            }

    except Exception:
        pass

    return {
        "plot": "",
        "director": "",
        "language": ""
    }

# ============================================
# GET MOVIE PLOTS
# ============================================

if FETCH_PLOTS and OMDB_API_KEY != "YOUR_OMDB_API_KEY":

    print("Fetching OMDb plots...")

    results = []

    for imdb_id in tqdm(df["imdb_id"]):

        results.append(fetch_omdb(imdb_id))

        time.sleep(0.05)

    df["plot"] = [r["plot"] for r in results]
    df["director"] = [r["director"] for r in results]
    df["language"] = [r["language"] for r in results]

else:

    print("Skipping OMDb fetching...")

    df["plot"] = ""
    df["director"] = ""
    df["language"] = ""

# ============================================
# CREATE MOOD LABELS
# ============================================

MOOD_MAP = {

    "Comedy": "Happy",
    "Animation": "Happy",
    "Family": "Happy",
    "Fantasy": "Relaxing",

    "Romance": "Romantic",

    "Drama": "Sad",

    "Action": "Exciting",
    "Adventure": "Exciting",

    "Thriller": "Suspenseful",
    "Mystery": "Suspenseful",

    "Horror": "Dark",
    "Crime": "Dark",
    "Sci-Fi": "Dark",

    "Biography": "Inspirational",
    "History": "Inspirational",
    "Sport": "Inspirational"
}

def derive_mood(genre_string):

    if pd.isna(genre_string):

        return "Unknown"

    for genre in genre_string.split(","):

        genre = genre.strip()

        if genre in MOOD_MAP:

            return MOOD_MAP[genre]

    return "Unknown"

# Apply mood labels
df["mood_label"] = df["genres"].apply(derive_mood)

# Remove unknown moods
df = df[df["mood_label"] != "Unknown"]

print(df["mood_label"].value_counts())

# ============================================
# CREATE TEXT FEATURE
# ============================================

df["text"] = (

    df["plot"].fillna("") + " " +

    df["genres"].fillna("") + " " +

    df["director"].fillna("")
)

# ============================================
# TF-IDF VECTORIZATION
# ============================================

print("Creating TF-IDF vectors...")

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english",
    ngram_range=(1, 2)
)

X_text = vectorizer.fit_transform(df["text"])

# ============================================
# NUMERIC FEATURES
# ============================================

numeric_df = df[["rating", "votes"]].fillna(0)

numeric_df["votes"] = np.log1p(numeric_df["votes"])

X_numeric = csr_matrix(numeric_df.values)

# ============================================
# COMBINE FEATURES
# ============================================

X = hstack([X_text, X_numeric])

# ============================================
# ENCODE LABELS
# ============================================

label_encoder = LabelEncoder()

y = label_encoder.fit_transform(df["mood_label"])

print("Classes:")
print(label_encoder.classes_)

# ============================================
# TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================================
# TRAIN LOGISTIC REGRESSION
# ============================================

print("Training Logistic Regression...")

lr_model = LogisticRegression(
    max_iter=1000
)

lr_model.fit(X_train, y_train)

lr_accuracy = lr_model.score(X_test, y_test)

print(f"Logistic Regression Accuracy: {lr_accuracy:.3f}")

# ============================================
# TRAIN RANDOM FOREST
# ============================================

print("Training Random Forest...")

rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_accuracy = rf_model.score(X_test, y_test)

print(f"Random Forest Accuracy: {rf_accuracy:.3f}")

# ============================================
# SELECT BEST MODEL
# ============================================

if lr_accuracy >= rf_accuracy:

    best_model = lr_model
    print("Best Model: Logistic Regression")

else:

    best_model = rf_model
    print("Best Model: Random Forest")

# ============================================
# CLASSIFICATION REPORT
# ============================================

predictions = best_model.predict(X_test)

print(classification_report(
    y_test,
    predictions,
    target_names=label_encoder.classes_
))

# ============================================
# SAVE MODEL FILES
# ============================================

print("Saving model files...")

joblib.dump(best_model, "movie_mood_model.pkl")

joblib.dump(vectorizer, "vectorizer.pkl")

joblib.dump(label_encoder, "label_encoder.pkl")

print("✅ Saved:")
print("movie_mood_model.pkl")
print("vectorizer.pkl")
print("label_encoder.pkl")

# ============================================
# SAVE CLEAN DATASET
# ============================================

df.to_csv(OUTPUT_CSV, index=False)

print(f"Dataset saved as {OUTPUT_CSV}")

# ============================================
# PREDICTION FUNCTION
# ============================================

def predict_movie_mood(movie_text):

    transformed = vectorizer.transform([movie_text])

    numeric = csr_matrix([[7.0, np.log1p(10000)]])

    final_input = hstack([transformed, numeric])

    prediction = best_model.predict(final_input)[0]

    mood = label_encoder.inverse_transform([prediction])[0]

    return mood

# ============================================
# TEST PREDICTION
# ============================================

sample_text = (
    "Action Thriller A secret agent saves the world"
)

predicted_mood = predict_movie_mood(sample_text)

print(f"Predicted Mood: {predicted_mood}")

print("🎬 Project Completed Successfully")


from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# --------------------------------------------------
# FLASK APP
# --------------------------------------------------

app = Flask(__name__)

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

df = pd.read_csv("movie_mood_dataset.csv")

# Remove empty rows
df = df.dropna(subset=['description', 'mood_label'])

# Remove moods with less than 2 samples
mood_counts = df['mood_label'].value_counts()
valid_moods = mood_counts[mood_counts >= 2].index
df = df[df['mood_label'].isin(valid_moods)]

# --------------------------------------------------
# TEXT CLEANING FUNCTION
# --------------------------------------------------

def clean_text(text):

    text = str(text).lower()

    text = re.sub(r'[^a-z\s]', '', text)

    text = re.sub(r'\s+', ' ', text).strip()

    return text

# Clean descriptions
df['cleaned_description'] = df['description'].apply(clean_text)

# Features & labels
X = df['cleaned_description']
y = df['mood_label']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# MODEL PIPELINE
# --------------------------------------------------

model = Pipeline([

    (
        'tfidf',

        TfidfVectorizer(
            stop_words='english',
            max_features=10000,
            ngram_range=(1, 2)
        )
    ),

    (
        'classifier',

        LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            random_state=42
        )
    )
])

# Train model
model.fit(X_train, y_train)

print("✅ Model Trained Successfully")

# --------------------------------------------------
# FLASK ROUTES
# --------------------------------------------------

@app.route('/')
def home():

    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    data = request.json

    description = data['description']

    cleaned_input = clean_text(description)

    prediction = model.predict([cleaned_input])[0]

    probabilities = model.predict_proba([cleaned_input])[0]

    class_labels = model.named_steps['classifier'].classes_

    confidence_scores = {}

    for i in range(len(class_labels)):

        confidence_scores[class_labels[i]] = round(
            float(probabilities[i]) * 100,
            2
        )

    return jsonify({

        'mood': prediction,

        'confidence': confidence_scores
    })

# --------------------------------------------------
# RUN APP
# --------------------------------------------------

if __name__ == '__main__':

    app.run(debug=True)
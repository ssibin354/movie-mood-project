import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB

# Dataset
data = {
    'description': [

        'A haunted house filled with ghosts',
        'Dark spirits attack a family',
        'A killer chasing people in forest',
        'A scary demon inside a hospital',

        'A romantic love story',
        'College students fall in love',
        'Beautiful relationship between couples',

        'Funny comedy movie with friends',
        'Hilarious adventure of two boys',
        'A comedian making everyone laugh',

        'Adventure in magical kingdom',
        'Hero saving the world',
        'Journey through dangerous mountains'
    ],

    'mood': [

        'Scary / Eerie',
        'Scary / Eerie',
        'Scary / Eerie',
        'Scary / Eerie',

        'Romantic',
        'Romantic',
        'Romantic',

        'Funny',
        'Funny',
        'Funny',

        'Adventure',
        'Adventure',
        'Adventure'
    ]
}

# Convert to DataFrame
df = pd.DataFrame(data)

X = df['description']
y = df['mood']

# ML Pipeline
model = Pipeline([
    ('vectorizer', TfidfVectorizer()),
    ('classifier', MultinomialNB())
])

# Train Model
model.fit(X, y)

# Save model
pickle.dump(model, open('movie_mood_model.pkl', 'wb'))

print("Model Trained and Saved Successfully")
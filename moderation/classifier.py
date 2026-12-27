"""The moderation model, shared by the Twitch bot and the web interface."""
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.utils import resample

from moderation.prediction import BANNABLE, LABELS, predict_label

DATA_FILE = Path(__file__).parent.parent / 'data' / 'twitch_chat_data.csv'


def preprocess_text(text):
    """Strip punctuation and special characters, and convert to lowercase."""
    if not text.strip():
        return ""
    return re.sub(r'[^\w\s]', '', text).lower()


def load_data(filename=DATA_FILE):
    """Load the labelled messages, dropping rows with missing values."""
    df = pd.read_csv(filename, usecols=['user_name', 'message', 'banned'])
    return df.dropna()


def train(df):
    """Train on labelled messages and return (vectorizer, model)."""
    # Upsample the banned messages to match the number of allowed ones
    df_majority = df[df['banned'] == 0]
    df_minority = df[df['banned'] == 1]
    df_minority_upsampled = resample(df_minority,
                                     replace=True,
                                     n_samples=len(df_majority),
                                     random_state=42)
    df_upsampled = pd.concat([df_majority, df_minority_upsampled])

    vectorizer = TfidfVectorizer()
    # Clean the text as for live messages, or "I'm" and "im" would not match
    features = vectorizer.fit_transform(df_upsampled['message'].map(preprocess_text))
    model = MultinomialNB()
    model.fit(features, df_upsampled['banned'])
    return vectorizer, model


def explain(vectorizer, model, text):
    """Classify a message the way the bot does, and show the working.

    Each word's weight is its share of the model's log-odds: positive pushes
    towards bannable, negative towards allowed.
    """
    preprocessed = preprocess_text(text)
    features = vectorizer.transform([preprocessed])
    prediction = predict_label(model, features)
    probability = model.predict_proba(features)[0][list(model.classes_).index(BANNABLE)]

    log_prob = model.feature_log_prob_
    names = vectorizer.get_feature_names_out()
    words = [
        {'word': names[i], 'weight': float(value * (log_prob[1, i] - log_prob[0, i]))}
        for i, value in zip(features.indices, features.data)
    ]
    words.sort(key=lambda w: abs(w['weight']), reverse=True)

    known = {w['word'] for w in words}
    tokens = dict.fromkeys(vectorizer.build_analyzer()(preprocessed))
    return {
        'preprocessed': preprocessed,
        'label': LABELS[prediction],
        'probability': float(probability),
        'words': words,
        'unknown': [t for t in tokens if t not in known],
    }

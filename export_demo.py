"""Write the browser-only demo to docs/, ready for GitHub Pages.

Run this again after changing the dataset or static/index.html. The word
weights are public once published, so words that could identify a chatter are
left out: usernames, long numbers, and words only one person used.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

from moderation.classifier import load_data, preprocess_text, train

ROOT = Path(__file__).parent
MARKER = '<!-- demo scripts -->'
# Rows added by hand rather than collected from chat: mostly a public list of
# offensive words ('user') and invented normal messages ('example')
ADDED_BY_HAND = {'user', 'example'}
# Ordinary words that also happen to be part of someone's username
KEEP = {'awesome', 'back', 'dude', 'gaming', 'golden', 'happy', 'just', 'live',
        'number', 'real'}


def public_words(df, vectorizer):
    """Return the words that are safe to publish."""
    analyze = vectorizer.build_analyzer()
    speakers = defaultdict(set)
    for user, message in zip(df['user_name'], df['message']):
        for word in analyze(preprocess_text(message)):
            speakers[word].add(str(user).lower())

    users = {str(user).lower() for user in df['user_name']} - ADDED_BY_HAND
    parts = {part for user in users for part in re.split(r'[_\d]+', user)
             if len(part) >= 4}
    long_names = [user for user in users if len(user) >= 5]

    def is_public(word):
        if word in KEEP:
            return True
        if word in users or word in parts or re.search(r'\d{4}', word):
            return False
        if any(user in word for user in long_names):
            return False
        return speakers[word] & ADDED_BY_HAND or len(speakers[word]) >= 2

    return {word for word in vectorizer.vocabulary_ if is_public(word)}


def export(df, folder):
    """Train on df, write model.js and index.html to folder, return the weights."""
    vectorizer, model = train(df)
    log_ratio = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    weights = {
        word: [round(float(vectorizer.idf_[i]), 5), round(float(log_ratio[i]), 5)]
        for word in sorted(public_words(df, vectorizer))
        for i in [vectorizer.vocabulary_[word]]
    }
    data = json.dumps(weights, separators=(',', ':'))
    (folder / 'model.js').write_text(
        f'// Written by export_demo.py: word -> [idf, log ratio]\nconst MODEL = {data};\n',
        encoding='utf-8', newline='\n')

    page = (ROOT / 'static' / 'index.html').read_text(encoding='utf-8')
    if page.count(MARKER) != 1:
        raise ValueError(f'static/index.html must contain {MARKER} once')
    scripts = '<script src="model.js"></script>\n<script src="demo.js"></script>'
    (folder / 'index.html').write_text(
        page.replace(MARKER, scripts), encoding='utf-8', newline='\n')
    return weights


if __name__ == '__main__':
    print(f"Exported {len(export(load_data(), ROOT / 'docs'))} words to docs/")

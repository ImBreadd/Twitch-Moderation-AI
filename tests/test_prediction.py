import unittest

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from moderation.prediction import ALLOWED, BANNABLE, predict_label


class FakeModel:
    """Returns a fixed result so that unusual predictions can be tested."""

    def __init__(self, result):
        self.result = result

    def predict(self, features):
        return self.result


class PredictLabelTests(unittest.TestCase):
    def test_valid_predictions_are_returned_as_int(self):
        cases = [
            (np.array([0]), ALLOWED),
            (np.array([1]), BANNABLE),
            (np.array([0.0]), ALLOWED),
            (np.array([1.0]), BANNABLE),
        ]
        for result, expected in cases:
            with self.subTest(result=result):
                label = predict_label(FakeModel(result), None)
                self.assertEqual(label, expected)
                self.assertIs(type(label), int)

    def test_unexpected_values_are_rejected(self):
        for value in (2, -1, 0.5, np.nan, "1"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "Unexpected prediction"):
                    predict_label(FakeModel(np.array([value])), None)

    def test_wrong_number_of_predictions_is_rejected(self):
        for result in (np.array([]), np.array([0, 1])):
            with self.subTest(result=result):
                with self.assertRaisesRegex(ValueError, "Expected 1 prediction"):
                    predict_label(FakeModel(result), None)

    def test_with_real_model(self):
        vectorizer = TfidfVectorizer()
        features = vectorizer.fit_transform(["hello friend", "buy cheap followers"])
        model = MultinomialNB().fit(features, [0, 1])

        for message, expected in (("hello", ALLOWED), ("cheap followers", BANNABLE)):
            with self.subTest(message=message):
                label = predict_label(model, vectorizer.transform([message]))
                self.assertEqual(label, expected)


if __name__ == "__main__":
    unittest.main()

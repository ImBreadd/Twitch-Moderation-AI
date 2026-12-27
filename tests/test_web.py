import json
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

import pandas as pd

from moderation.classifier import explain, train
from web import Demo, make_handler

DATA = pd.DataFrame(
    [('ann', f'hello friend {i}', 0) for i in range(20)]
    + [('bob', f'buy cheap followers {i}', 1) for i in range(10)],
    columns=['user_name', 'message', 'banned'])


class ExplainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vectorizer, cls.model = train(DATA)

    def test_labels_and_word_weights(self):
        result = explain(self.vectorizer, self.model, 'Cheap, followers!')
        self.assertEqual(result['label'], 'bannable')
        self.assertEqual(result['preprocessed'], 'cheap followers')
        self.assertTrue(all(w['weight'] > 0 for w in result['words']))

        result = explain(self.vectorizer, self.model, 'hello')
        self.assertEqual(result['label'], 'allowed')
        self.assertLess(result['words'][0]['weight'], 0)

    def test_unknown_words_are_reported(self):
        result = explain(self.vectorizer, self.model, 'zzz hello')
        self.assertEqual(result['unknown'], ['zzz'])

    def test_training_messages_are_cleaned_like_live_ones(self):
        data = DATA.assign(message=DATA['message'].str.replace('hello', "I'm"))
        result = explain(*train(data), "I'm")
        self.assertEqual([w['word'] for w in result['words']], ['im'])

    def test_message_with_no_words(self):
        result = explain(self.vectorizer, self.model, '!!!')
        self.assertEqual(result['label'], 'allowed')
        self.assertEqual(result['words'], [])


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(Demo(DATA)))
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, method, path, body=None):
        connection = HTTPConnection(*self.server.server_address, timeout=10)
        self.addCleanup(connection.close)
        connection.request(method, path, body)
        response = connection.getresponse()
        return response.status, response.read()

    def test_page_is_served(self):
        status, body = self.request('GET', '/')
        self.assertEqual(status, 200)
        self.assertIn(b'<title>Moderation bot</title>', body)

    def test_classify(self):
        status, body = self.request('POST', '/api/classify', '{"message": "cheap followers"}')
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)['label'], 'bannable')

    def test_bad_requests_are_rejected(self):
        for body in ('', 'nope', '[]', '{}', '{"message": " "}', '{"message": 1}', 'x' * 20_000):
            with self.subTest(body=body[:20]):
                self.assertEqual(self.request('POST', '/api/classify', body)[0], 400)

    def test_replay_mixes_allowed_and_banned(self):
        status, body = self.request('GET', '/api/replay')
        self.assertEqual(status, 200)
        self.assertEqual({m['actual'] for m in json.loads(body)}, {'allowed', 'bannable'})

    def test_other_files_are_not_served(self):
        for path in ('/.env', '/../.env', '/twitch_chat_data.csv'):
            self.assertEqual(self.request('GET', path)[0], 404)


if __name__ == '__main__':
    unittest.main()

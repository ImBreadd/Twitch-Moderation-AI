"""Local web interface for watching the moderation model work.

Run `python web.py` and the page opens in your browser. Opening
static/index.html directly does not work, as the page needs this server. It
never connects to Twitch and never writes to the training data.
"""
import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from moderation.classifier import explain, load_data, train

PAGE = Path(__file__).parent / 'static' / 'index.html'
MAX_MESSAGE = 500  # Twitch's own limit
MAX_BODY = 10_000
REPLAY_ALLOWED = 30
REPLAY_BANNED = 10


class Demo:
    def __init__(self, df):
        self.df = df
        self.vectorizer, self.model = train(df)

    def classify(self, message):
        return explain(self.vectorizer, self.model, message)

    def replay(self):
        """Pick a random, shuffled mix of messages from the dataset."""
        allowed = self.df[self.df['banned'] == 0]
        banned = self.df[self.df['banned'] == 1]
        picked = pd.concat([
            allowed.sample(min(REPLAY_ALLOWED, len(allowed))),
            banned.sample(min(REPLAY_BANNED, len(banned))),
        ]).sample(frac=1)
        return [
            {'user': str(row.user_name), 'message': str(row.message),
             'actual': 'bannable' if row.banned == 1 else 'allowed'}
            for row in picked.itertuples()
        ]


def make_handler(demo):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, content_type='application/json'):
            if content_type == 'application/json':
                body = json.dumps(body).encode()
            self.send_response(status)
            self.send_header('Content-Type', f'{content_type}; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/':
                self.reply(200, PAGE.read_bytes(), 'text/html')
            elif self.path == '/api/replay':
                self.reply(200, demo.replay())
            else:
                self.reply(404, {'error': 'Not found'})

        def do_POST(self):
            if self.path != '/api/classify':
                self.reply(404, {'error': 'Not found'})
                return
            try:
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= MAX_BODY:
                    raise ValueError
                message = json.loads(self.rfile.read(length))['message']
                if not isinstance(message, str) or not message.strip():
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                self.close_connection = True
                self.reply(400, {'error': 'Send a JSON object with a non-empty "message".'})
                return
            self.reply(200, demo.classify(message[:MAX_MESSAGE]))

        def log_message(self, *args):
            pass  # One line per chat message would drown out anything useful

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--no-browser', action='store_true',
                        help='do not open the page automatically')
    args = parser.parse_args()

    print('Training the model...')
    demo = Demo(load_data())
    # Only listen on this computer: the page serves real chat messages
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(demo))
    url = f'http://127.0.0.1:{args.port}'
    print(f'Open {url} (Ctrl+C to stop)', flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from export_demo import ROOT, export, public_words
from moderation.classifier import explain, train

DATA = pd.DataFrame(
    [(user, 'hello friend, great stream', 0) for user in ('ann_smith', 'bobby99', 'carol')]
    + [('carol', 'thanks bobby99 and smith, call 5551234 secretword', 0)]
    + [('user', 'buy cheap followers', 1), ('user', 'followers', 1)],
    columns=['user_name', 'message', 'banned'])


class ExportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_identifying_words_are_left_out(self):
        words = public_words(DATA, train(DATA)[0])
        self.assertLessEqual({'hello', 'stream', 'cheap', 'followers'}, words)
        self.assertFalse({'bobby99', 'smith', '5551234', 'secretword'} & words)

    def test_page_loads_the_demo_scripts(self):
        export(DATA, self.folder)
        page = (self.folder / 'index.html').read_text(encoding='utf-8')
        self.assertLess(page.index('src="model.js"'), page.index('src="demo.js"'))
        self.assertLess(page.index('src="demo.js"'), page.index('window.demoApi'))

    def test_published_page_is_up_to_date(self):
        export(DATA, self.folder)
        self.assertEqual((self.folder / 'index.html').read_text(encoding='utf-8'),
                         (ROOT / 'docs' / 'index.html').read_text(encoding='utf-8'),
                         'Run export_demo.py again')

    @unittest.skipUnless(shutil.which('node'), 'Node.js is not installed')
    def test_browser_model_matches_python(self):
        export(DATA, self.folder)
        messages = ['Hello, friend!', 'CHEAP followers followers', 'hello cheap zzz', '???']
        script = ('global.window = {};\n'
                  + (self.folder / 'model.js').read_text(encoding='utf-8')
                  + (ROOT / 'docs' / 'demo.js').read_text(encoding='utf-8')
                  + f'\nconsole.log(JSON.stringify({json.dumps(messages)}.map(classify)));')
        output = subprocess.run(['node', '-'], input=script, capture_output=True,
                                encoding='utf-8', check=True, timeout=30).stdout
        vectorizer, model = train(DATA)
        for message, actual in zip(messages, json.loads(output)):
            with self.subTest(message=message):
                expected = explain(vectorizer, model, message)
                self.assertEqual(actual['label'], expected['label'])
                self.assertEqual(actual['preprocessed'], expected['preprocessed'])
                self.assertEqual(actual['unknown'], expected['unknown'])
                self.assertAlmostEqual(actual['probability'], expected['probability'], 3)


if __name__ == '__main__':
    unittest.main()

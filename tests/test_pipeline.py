"""python -m unittest discover -s tests。圖片都在測試時自動產生，不含任何書籍內容。"""
import hashlib, json, os, shutil, subprocess, sys, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SCRIPTS = Path(__file__).resolve().parent.parent / 'scripts'
FONT = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'Fonts/msjh.ttc'
sys.path.insert(0, str(SCRIPTS))
from review_flagged import accept_insertion


def run(script, *args, check=True, **env):
    base = {k: v for k, v in os.environ.items() if not k.startswith('OCR_')}
    return subprocess.run([sys.executable, '-X', 'utf8', str(SCRIPTS / script), *map(str, args)], capture_output=True,
                          text=True, encoding='utf8', env={**base, **env}, check=check)


def fake_page(batch, stray=False):
    """一頁假的 OCR 結果：頁首書名漏了一個字，內文兩行；stray=True 時多一塊 OCR 沒讀到的墨跡。"""
    d = batch / 'P7'
    d.mkdir(parents=True)
    im = Image.new('RGB', (900, 1200), 'white')
    draw = ImageDraw.Draw(im)

    def line(text, x, y, w):
        words = []
        for i, ch in enumerate(text):
            box = [x + i * w, y, x + i * w + w - 2, y + w - 2]
            draw.rectangle([box[0] + 3, box[1] + 3, box[2] - 3, box[3] - 3], fill='black')
            words.append({'text': ch, 'bbox': box})
        return {'text': text, 'bbox': [x, y, x + len(text) * w - 2, y + w - 2], 'words': words}

    lines = [line('測書名', 700, 10, 16), line('7', 868, 10, 9), line('今天的天氣非常晴朗', 61, 100, 27), line('我們一起出門去散步', 61, 150, 27)]
    if stray:
        draw.rectangle([400, 600, 480, 640], fill='black')
    im.save(batch / 'page.png')
    info = {'page': 7, 'source_path': str(batch / 'page.png'), 'source_sha256': hashlib.sha256((batch / 'page.png').read_bytes()).hexdigest(),
            'width': 900, 'height': 1200, 'lines': [{'id': i, **l} for i, l in enumerate(lines)]}
    (d / 'ocr.json').write_text(json.dumps(info, ensure_ascii=False), encoding='utf8')


def pages(batch):
    return [json.loads(x) for x in (batch / 'pages_text.jsonl').read_text(encoding='utf8').splitlines()]


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_rules_only_to_pdf(self):
        fake_page(self.dir)
        for script in ('postprocess.py', 'apply_review.py', 'export_jsonl.py'):
            run(script, self.dir, OCR_TITLE='測試書名')
        page, = pages(self.dir)
        self.assertEqual(page['running_header'], '測試書名7')     # 漏掉的「試」依書名補回
        self.assertEqual(page['printed_page'], '7')
        self.assertIn('今天的天氣非常晴朗', page['text'])
        run('build_pdf_stdlib.py', self.dir, self.dir / 'out.pdf')
        self.assertTrue((self.dir / 'out.pdf').read_bytes().startswith(b'%PDF'))
        if shutil.which('pdftotext'):
            v = json.loads((self.dir / 'pdf_verification.json').read_text(encoding='utf8'))
            self.assertEqual(v['lines_found'], '3/3')

    def test_without_title_the_top_line_is_body(self):
        fake_page(self.dir)
        for script in ('postprocess.py', 'apply_review.py', 'export_jsonl.py'):
            run(script, self.dir)
        self.assertIsNone(pages(self.dir)[0]['running_header'])
        self.assertIn('測書名', pages(self.dir)[0]['text'])

    def test_model_reads_uncovered_region(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append(json.loads(self.rfile.read(int(self.headers['Content-Length'])))['model'])
                answer = json.dumps({'is_text': True, 'text': '補字', 'uncertain': False}, ensure_ascii=False)
                body = json.dumps({'choices': [{'message': {'content': answer}}]}).encode()
                self.send_response(200); self.end_headers(); self.wfile.write(body)

            def log_message(self, *a):
                pass

        server = HTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close); self.addCleanup(server.shutdown)
        fake_page(self.dir, stray=True)
        run('postprocess.py', self.dir)
        run('review_flagged.py', self.dir, OCR_MODEL_URL=f'http://127.0.0.1:{server.server_port}/v1', OCR_MODEL='m')
        run('apply_review.py', self.dir, self.dir / 'model_review_attempt_01/results.json')
        run('export_jsonl.py', self.dir)
        self.assertEqual(set(seen), {'m'})
        self.assertIn('補字', pages(self.dir)[0]['text'])

    def test_model_may_only_insert_at_marks(self):
        marks = [{'after_char_index': 2}]
        self.assertTrue(accept_insertion('今天天氣', '今天的天氣', marks)[0])
        self.assertFalse(accept_insertion('今天天氣', '今日的天氣', marks)[0])
        self.assertFalse(accept_insertion('今天天氣', '今天天氣好', marks)[0])

    @unittest.skipUnless(sys.platform == 'win32' and FONT.exists(), '需要 Windows OCR')
    def test_windows_ocr_end_to_end_and_resume(self):
        src, out = self.dir / 'pages', self.dir / 'out'
        src.mkdir()
        for n, text in ((2, '圖書館的窗外下著大雨'), (10, '他把雨傘放在門口旁邊')):
            im = Image.new('RGB', (900, 600), 'white')
            ImageDraw.Draw(im).text((61, 100), text, font=ImageFont.truetype(str(FONT), 27), fill='black')
            im.save(src / f'{n}.png')
        first = run('run.py', src, out, check=False)
        if 'zh-Hant-TW unavailable' in first.stderr:
            self.skipTest('沒有安裝繁體中文 OCR 語言套件')
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual([p['reader_page'] for p in pages(out)], [1, 2])
        self.assertIn('圖書館', pages(out)[0]['text'])            # 2.png 排在 10.png 前面
        self.assertIn('雨傘', pages(out)[1]['text'])
        self.assertTrue((out / 'searchable.pdf').exists())
        self.assertIn('跳過', run('run.py', src, out).stdout)


if __name__ == '__main__':
    unittest.main()

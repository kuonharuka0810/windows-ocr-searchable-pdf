"""把每頁 ocr_applied.json（沒有就用 ocr_post.json）匯出成資料庫用的 pages_text.jsonl。

每行一頁：
  reader_page        擷取頁序（P{n}）
  printed_page       頁首讀到的印刷頁碼（字串）；printed_page_inferred=true 表示頁碼是依擷取頁推定
  page_type          規則判定：cover／toc／list／body／no_text
  running_header     頁首（書名＋頁碼），不併入內文
  lines              依閱讀順序：{n, kind, text, bbox[x0,y0,x1,y1], flags, rules, needs_review}
  text               內文各行以換行串接（不含頁首）
  source             來源檔與原圖 sha256
用法：python export_jsonl.py [batch_dir]
"""
import json, re, sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent


def main():
    toc = json.loads((ROOT / 'toc_entries.json').read_text(encoding='utf8')) if (ROOT / 'toc_entries.json').exists() else {'toc_pages': []}
    out = []
    pages = sorted((p for p in ROOT.glob('P*') if p.is_dir() and re.fullmatch(r'P\d+', p.name)), key=lambda p: int(p.name[1:]))
    for d in pages:
        f = d / 'ocr_applied.json'
        if not f.exists():
            f = d / 'ocr_post.json'
        if not f.exists():
            continue
        post = json.loads(f.read_text(encoding='utf8'))
        header = next((l for l in post['lines'] if l['kind'] == 'header'), None)
        body = [l for l in post['lines'] if l['kind'] != 'header']
        printed, inferred = None, False
        if header:
            for c in header['chars']:
                if c['text'].isdigit():
                    printed = (printed or '') + c['text']
                    inferred = inferred or bool(c.get('inferred'))
        if not body:
            ptype = 'no_text'
        elif header is None and post['page'] == 1:
            ptype = 'cover'
        elif post['page'] in toc['toc_pages']:
            ptype = 'toc'
        elif any(l.get('col') is not None or 'R12' in l.get('rules', []) for l in body):
            ptype = 'list'
        else:
            ptype = 'body'
        lines = []
        for i, l in enumerate(body):
            lines.append({'n': i + 1, 'kind': l['kind'], 'text': l['text'], 'bbox': l['bbox'],
                          'flags': l.get('flags', []), 'rules': l.get('rules', []),
                          'needs_review': bool(l.get('send_to_model')) or any('未採用' in x or '需人工' in x for x in l.get('flags', []))})
        out.append({'reader_page': post['page'], 'printed_page': printed, 'printed_page_inferred': inferred,
                    'page_type': ptype, 'running_header': header['text'] if header else None,
                    'lines': lines, 'text': '\n'.join(l['text'] for l in lines),
                    'source': {'file': f'{d.name}/{f.name}', 'source_sha256': post.get('source_sha256'),
                               'model_results': post.get('applied_results', [])}})
    with (ROOT / 'pages_text.jsonl').open('w', encoding='utf8', newline='\n') as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    from collections import Counter
    print(len(out), 'pages', dict(Counter(r['page_type'] for r in out)), sum(len(r['lines']) for r in out), 'lines')


if __name__ == '__main__':
    main()

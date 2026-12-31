"""用 ocr_applied.json（沒有就用 ocr_post.json）建「逐字定位」的隱形文字層 PDF（只用 Python 標準庫＋Pillow）。

本機 Python 沒有 reportlab／pypdfium2，所以直接寫 PDF：
- 每頁：原圖（無損，FlateDecode）＋隱形文字（Tr 3），每個字放在 OCR 字框位置，以水平縮放對齊字寬。
- 字型：Type0／Identity-H，CID＝Unicode 碼位，附 ToUnicode，所以複製、搜尋、pdftotext 都能取回原文字；字型不內嵌（文字隱形，不需要字形）。
- 不寫入：英文亂碼行（旗標「英文行含異常符號」）。頁首照寫（搜尋頁碼用）。
- 驗證：用 pdftotext（本機為 xpdf 版）讀回每頁，統計各行能否在讀回文字中找到（xpdf 版沒有 -bbox，不做字框讀回）。
用法：python build_pdf_stdlib.py <batch_dir> <out.pdf>
"""
import json, re, shutil, subprocess, sys, zlib
from pathlib import Path
from PIL import Image

SCALE = 0.75


def skip_line(l):
    return any('英文行含異常符號' in f for f in l['flags'])


def to_unicode_cmap():
    ranges = [f'<{h:02X}00> <{h:02X}FF> <{h:02X}00>' for h in range(256) if not 0xD8 <= h <= 0xDF]
    body = []
    for i in range(0, len(ranges), 100):
        chunk = ranges[i:i + 100]
        body.append(f'{len(chunk)} beginbfrange\n' + '\n'.join(chunk) + '\nendbfrange')
    return ('/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n'
            '/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n'
            '/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n'
            '1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n' + '\n'.join(body) +
            '\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n').encode('ascii')


def hexstr(t):
    return '<' + ''.join(f'{ord(c):04X}' for c in t if ord(c) <= 0xFFFF and not 0xD800 <= ord(c) <= 0xDFFF) + '>'


def char_width(c):  # 與 /W 一致：ASCII 半形 500，其餘 1000
    return 500 if 32 <= ord(c) <= 126 else 1000


class PDF:
    def __init__(self):
        self.objs = []

    def add(self, data):
        self.objs.append(data)
        return len(self.objs)

    def stream(self, dict_body, data):
        data = zlib.compress(data, 6)
        dict_body += ' /Filter /FlateDecode'
        return self.add(f'<< {dict_body} /Length {len(data)} >>\nstream\n'.encode('latin-1') + data + b'\nendstream')

    def write(self, path, root):
        out = bytearray(b'%PDF-1.5\n%\xe2\xe3\xcf\xd3\n')
        offs = []
        for i, o in enumerate(self.objs, 1):
            offs.append(len(out))
            out += f'{i} 0 obj\n'.encode() + (o if isinstance(o, bytes) else o.encode('latin-1')) + b'\nendobj\n'
        x = len(out)
        out += f'xref\n0 {len(self.objs) + 1}\n0000000000 65535 f \n'.encode()
        for o in offs:
            out += f'{o:010d} 00000 n \n'.encode()
        out += f'trailer\n<< /Size {len(self.objs) + 1} /Root {root} 0 R >>\nstartxref\n{x}\n%%EOF\n'.encode()
        Path(path).write_bytes(out)


def page_content(res, H):
    ops, placed = [], []
    for l in res['lines']:
        if skip_line(l) or not l['chars']:
            continue
        cs = l['chars']
        gap_x = [g['x'] for g in l.get('gaps', [])]
        hs = sorted(c['bbox'][3] - c['bbox'][1] for c in cs if len(c['text']) == 1 and '㐀' <= c['text'] <= '鿿') \
            or sorted(c['bbox'][3] - c['bbox'][1] for c in cs)
        hpx = hs[len(hs) // 2]
        bottom = sorted(c['bbox'][3] for c in cs)[len(cs) // 2]
        size = max(hpx * SCALE, 4)
        y = H - bottom * SCALE + 0.12 * size
        for j, c in enumerate(cs):
            t = c['text']
            if not t.strip():
                continue
            x0, _, x1, _ = c['bbox']
            if j + 1 < len(cs) and not any(x1 <= g <= cs[j + 1]['bbox'][0] for g in gap_x):
                x1 = max(x1, cs[j + 1]['bbox'][0])
            # 英文字詞：字詞後補一個空白，讀回時字詞才不會黏在一起
            text = t + (' ' if j + 1 < len(cs) and t[-1:].isascii() and t[-1:].isalnum() and cs[j + 1]['text'][:1].isascii()
                        and cs[j + 1]['text'][:1].isalnum() else '')
            adv = sum(char_width(ch) for ch in text) / 1000 * size
            tz = max(1.0, 100 * (x1 - x0) * SCALE / adv) if adv else 100
            ops.append(f'{tz:.2f} Tz 1 0 0 1 {x0 * SCALE:.2f} {y:.2f} Tm {hexstr(text)} Tj')
            placed.append(t)
        ops.append('')
    body = 'BT /F1 1 Tf 3 Tr\n' + '\n'.join(o for o in ops if o) + '\nET\n'
    # 字型大小在每行改變：以 Tf 重設
    return body, placed


def split_words(lines, txt):
    """讀回時被空白拆開的英文字詞與數字（逐行比對會先刪空白，看不出來）。"""
    return sorted({w for x in lines for w in re.findall('[A-Za-z0-9]{2,}', x) if w not in txt})


def main():
    batch, out = Path(sys.argv[1]), Path(sys.argv[2])
    pages = sorted((p for p in batch.glob('P*') if p.is_dir() and re.fullmatch(r'P\d+', p.name)), key=lambda p: int(p.name[1:]))
    pdf = PDF()
    pdf.add('')  # 1: catalog（最後填）
    pdf.add('')  # 2: pages
    tu = pdf.stream('', to_unicode_cmap())
    desc = pdf.add('<< /Type /FontDescriptor /FontName /OCRHidden /Flags 4 /FontBBox [0 -120 1000 880] /ItalicAngle 0 '
                   '/Ascent 880 /Descent -120 /CapHeight 700 /StemV 80 >>')
    cid = pdf.add(f'<< /Type /Font /Subtype /CIDFontType2 /BaseFont /OCRHidden /CIDSystemInfo << /Registry (Adobe) '
                  f'/Ordering (Identity) /Supplement 0 >> /FontDescriptor {desc} 0 R /DW 1000 /W [32 [' +
                  ' '.join(['500'] * 95) + '] ] /CIDToGIDMap /Identity >>')
    font = pdf.add(f'<< /Type /Font /Subtype /Type0 /BaseFont /OCRHidden /Encoding /Identity-H '
                   f'/DescendantFonts [{cid} 0 R] /ToUnicode {tu} 0 R >>')
    kids, expected = [], []
    for d in pages:
        f = d / 'ocr_applied.json'
        res = json.loads((f if f.exists() else d / 'ocr_post.json').read_text(encoding='utf8'))
        src = json.loads((d / 'ocr.json').read_text(encoding='utf8'))
        im = Image.open(src['source_path']).convert('RGB')
        W, H = src['width'] * SCALE, src['height'] * SCALE
        r, g, b = im.split()
        gray = r.tobytes() == g.tobytes() == b.tobytes()  # 黑白頁用灰階存，檔案小三分之二，仍為無損
        if gray:
            im = r
        img = pdf.stream(f'/Type /XObject /Subtype /Image /Width {im.width} /Height {im.height} '
                         f'/ColorSpace /{"DeviceGray" if gray else "DeviceRGB"} /BitsPerComponent 8', im.tobytes())
        lines_ops = []
        placed_all = []
        for l in res['lines']:
            if skip_line(l) or not l['chars']:
                continue
            sub = {'lines': [l]}
            body, placed = page_content(sub, H)
            cs = l['chars']
            hs = sorted(c['bbox'][3] - c['bbox'][1] for c in cs if len(c['text']) == 1 and '㐀' <= c['text'] <= '鿿') \
                or sorted(c['bbox'][3] - c['bbox'][1] for c in cs)
            size = max(hs[len(hs) // 2] * SCALE, 4)
            lines_ops.append(body.replace('BT /F1 1 Tf', f'BT /F1 {size:.2f} Tf'))
            placed_all += placed
        content = f'q {W:.2f} 0 0 {H:.2f} 0 0 cm /Im0 Do Q\n'.encode() + ''.join(lines_ops).encode('latin-1')
        cobj = pdf.stream('', content)
        kids.append(pdf.add(f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W:.2f} {H:.2f}] /Contents {cobj} 0 R '
                            f'/Resources << /XObject << /Im0 {img} 0 R >> /Font << /F1 {font} 0 R >> >> >>'))
        expected.append({'page': d.name, 'lines': [l['text'] for l in res['lines'] if not skip_line(l) and l['chars']],
                         'lboxes': [l['bbox'] for l in res['lines'] if not skip_line(l) and l['chars']]})
    pdf.objs[1] = f'<< /Type /Pages /Kids [{" ".join(f"{k} 0 R" for k in kids)}] /Count {len(kids)} >>'
    pdf.objs[0] = '<< /Type /Catalog /Pages 2 0 R /Lang (zh-Hant-TW) >>'
    pdf.write(out, 1)

    # ---- 讀回驗證（pdftotext）----
    if not shutil.which('pdftotext'):
        print('pages', len(kids), '；找不到 pdftotext，PDF 已寫出，但沒有做讀回驗證')
        return
    report, tot_found, tot_lines = [], 0, 0
    for i, exp in enumerate(expected):
        txt = subprocess.run(['pdftotext', '-f', str(i + 1), '-l', str(i + 1), '-raw', '-enc', 'UTF-8', str(out), '-'],
                             capture_output=True).stdout.decode('utf8', 'replace')
        flat = re.sub(r'\s', '', txt)
        found = [x for x in exp['lines'] if re.sub(r'\s', '', x) in flat]
        missing = [x for x in exp['lines'] if re.sub(r'\s', '', x) not in flat]
        tot_found += len(found); tot_lines += len(exp['lines'])
        report.append({'page': exp['page'], 'lines_found': f'{len(found)}/{len(exp["lines"])}', 'missing': missing,
                       'split_words': split_words(exp['lines'], txt)})
    (out.parent / 'pdf_verification.json').write_text(json.dumps({'lines_found': f'{tot_found}/{tot_lines}', 'pages': report},
                                                                 ensure_ascii=False, indent=1), encoding='utf8')
    print('pages', len(kids), 'lines found by pdftotext', f'{tot_found}/{tot_lines}', 'split words', sum(len(r['split_words']) for r in report),
          'size', out.stat().st_size)


if __name__ == '__main__':
    main()

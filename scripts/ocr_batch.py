"""對一張圖跑 Windows 內建 OCR（zh-Hant-TW），輸出 P{n}/ocr.json。不修改來源圖片；已存在的輸出不覆寫。"""
import hashlib, json, os, subprocess, time
from pathlib import Path

PS = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
ENGINE = Path(__file__).resolve().parent / 'windows_ocr_boxes.ps1'


def ocr_page(src, n, batch):
    """回傳行數；這一頁已經有 ocr.json 就回傳 None。"""
    out = Path(batch) / f'P{n}'
    out.mkdir(parents=True, exist_ok=True)
    src = Path(src).resolve()
    image = src.read_bytes()
    digest = hashlib.sha256(image).hexdigest()
    if (out / 'ocr.json').exists():
        if json.loads((out / 'ocr.json').read_text(encoding='utf8'))['source_sha256'] != digest:
            raise SystemExit(f'P{n} 的圖片和上次不同，請改用新的輸出資料夾：{src}')
        return None
    start = time.monotonic()
    cmd = '& { ' + ENGINE.read_text(encoding='utf8') + " } -ImagePath '" + str(src).replace("'", "''") + "'"
    proc = subprocess.run([str(PS), '-NoProfile', '-Command', cmd], capture_output=True, timeout=120)
    if proc.returncode:
        raise SystemExit(f'Windows OCR 失敗（{src.name}）：' + proc.stderr.decode('utf8', 'replace')[:500])
    data = json.loads(proc.stdout.decode('utf-8-sig'))
    lines = []
    for line in data['lines']:
        words = [{'text': w['text'], 'bbox': [round(v) for v in w['bbox']]} for w in line['words']]
        if not words:
            continue
        bs = [w['bbox'] for w in words]
        bb = [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]
        lines.append({'id': len(lines), 'text': line['text'], 'bbox': bb, 'words': words})
    info = {'page': n, 'source_path': str(src), 'source_sha256': digest, 'width': data['width'], 'height': data['height'],
            'engine': 'Windows.Media.Ocr.OcrEngine', 'language': data['language'],
            'ocr_seconds': round(time.monotonic() - start, 3), 'lines': lines}
    (out / 'ocr.json').write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf8')
    return len(lines)

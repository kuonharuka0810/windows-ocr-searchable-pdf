"""書頁圖片資料夾 → 可搜尋 PDF（searchable.pdf）＋ pages_text.jsonl。

用法：python run.py <圖片資料夾> <輸出資料夾>
圖片依檔名中的數字排序，第 1 張就是第 1 頁。中斷後用同樣的指令再跑一次，會跳過做完的 OCR，沿用模型已有的答案。
改了規則或版面設定，請換新的輸出資料夾。
"""
import json, re, subprocess, sys
from pathlib import Path

from config import MODEL_URL
from ocr_batch import ocr_page

HERE = Path(__file__).resolve().parent


def step(script, *args):
    print(f'== {script}', flush=True)
    subprocess.run([sys.executable, '-X', 'utf8', str(HERE / script), *map(str, args)], check=True)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    key = lambda p: [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', p.name.lower())]
    images = sorted((p for p in src.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')), key=key)
    if not images:
        raise SystemExit(f'找不到圖片：{src}')
    for n, p in enumerate(images, 1):
        lines = ocr_page(p, n, out)
        print(f'P{n} {p.name}', '已有結果，跳過' if lines is None else f'{lines} 行', flush=True)
    step('postprocess.py', out)
    results, errors = [], []
    if MODEL_URL:
        prior = sorted(out.glob('model_review_attempt_*/results.json'))
        step('review_flagged.py', out, *(['--retry', prior[-1]] if prior else []))
        results = [sorted(out.glob('model_review_attempt_*/results.json'))[-1]]
        errors = [r for r in json.loads(results[0].read_text(encoding='utf8'))['results'] if r.get('error')]
    else:
        print('沒有設定 OCR_MODEL_URL：只用規則，可疑處留在 pages_text.jsonl 的 needs_review')
    step('apply_review.py', out, *results)
    step('export_jsonl.py', out)
    step('build_pdf_stdlib.py', out, out / 'searchable.pdf')
    print('完成：', out / 'searchable.pdf')
    if errors:
        raise SystemExit(f'有 {len(errors)} 項模型請求失敗，再跑一次同樣的指令只會重送這些：{errors[0]["error"]}')


if __name__ == '__main__':
    main()

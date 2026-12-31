"""只把後處理標為可疑的「行」與「未覆蓋區」送本機 本機模型，每項一次請求、不自動重試。

用法：python review_flagged.py <batch_dir> [--pages P2,P3,...] [--retry <上次中斷的 results.json>]
--retry：沿用上次已有答案的項目，只重送出錯的。
預設處理 batch_dir 內所有有 ocr_post.json 的頁。輸出到 model_review_attempt_NN/（不覆寫既有檔案）。

採用規則（apply 時使用）：模型對「疑似漏字」行的修正，只接受在漏字位置「插入」字元，
其他字一律不得改動；不符合者保留 OCR 原文並記錄為拒收。
規則修正版另加白名單：只把空白改成「·」、只把半形標點改成對應的全形、在兩個英文字母之間插入空白，這三種 replace／insert 也接受。
R2（行尾缺一格）的行另用「行尾格」提示：只裁那一格（含前三字），問格內是什麼標點。
直欄誤讀重建（R12）的行不送模型。
"""
import base64, difflib, hashlib, io, json, re, sys, time, urllib.request
from pathlib import Path

MAX_TOKENS = 4096
DEADLINE = 300
sha = lambda b: hashlib.sha256(b).hexdigest()
enc = lambda x: json.dumps(x, ensure_ascii=False, separators=(',', ':')).encode('utf8')

try:
    from PIL import Image
except ImportError:  # 沒有 Pillow 時退回整頁圖
    Image = None

import postprocess as pp
from config import MODEL, MODEL_URL


def crop_png(path, box, pad_x=24, pad_y=14, mark=False):
    """裁切並放大兩倍。mark=True 時在目標範圍外畫洋紅框，讓模型只讀框內（未覆蓋區用）。"""
    data = Path(path).read_bytes()
    if Image is None:
        return data, False
    from PIL import ImageDraw
    im = Image.open(io.BytesIO(data)).convert('RGB')
    x0, y0, x1, y1 = box
    cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    c = im.crop((cx0, cy0, min(im.width, x1 + pad_x), min(im.height, y1 + pad_y)))
    if mark:
        ImageDraw.Draw(c).rectangle([x0 - cx0 - 3, y0 - cy0 - 3, x1 - cx0 + 2, y1 - cy0 + 2], outline=(255, 0, 255), width=2)
    c = c.resize((c.width * 2, c.height * 2))
    buf = io.BytesIO(); c.save(buf, 'PNG')
    return buf.getvalue(), True


def gap_char_index(line, gx):
    n = 0
    for ch in line['chars']:
        if ch['bbox'][2] <= gx:
            n += len(ch['text'])
    return n


HALF2FULL = {'(': '（', ')': '）', ',': '，', ':': '：', ';': '；', '!': '！', '?': '？', '~': '～', '/': '／', '<': '〈', '>': '〉'}
END_PUNCT = set('。，、；：！？」』）…—')


def line_end_prompt():
    return ('附圖是一行文字最後幾個字的放大裁切圖。洋紅色框內是這一行的最後一格，OCR 沒有讀到內容。'
            '請判斷洋紅框內印的是什麼：通常是一個全形標點（。，、；：！？」』）之一），也可能是空白。'
            '只看洋紅框內，框外的字不要寫。看不清楚就設 uncertain=true。\n'
            '只輸出 JSON：{"char":"。","uncertain":false}（空白時 char 為空字串）')


def line_prompt(line, cropped):
    text = line['text']
    marks = []
    for g in line['gaps']:
        k = len(text) if g.get('line_end') else gap_char_index(line, g['x'])
        marks.append({'after_char_index': k, 'before': text[max(0, k - 4):k], 'after': text[k:k + 4], 'missing_cells': g['cells']})
    for f in line.get('fragments', []):
        k = f['char_index']
        marks.append({'replace_char_index': k, 'ocr_char': text[k:k + 1], 'before': text[max(0, k - 4):k], 'after': text[k + 1:k + 5],
                      'fragment': f['text']})
    where = '附圖是這一行的放大裁切圖。' if cropped else '附圖是整頁，請只看這一行。'
    return ('你是 OCR 校對員。' + where + f'OCR 結果：「{text}」。\n'
            '下列位置疑似有誤：after_char_index 表示該處疑似漏了字或標點（每格約一個全形字）；'
            'replace_char_index 表示該字疑似被 OCR 拆成兩半讀錯（fragment 是另外讀出的碎片）。'
            + json.dumps(marks, ensure_ascii=False) + '\n'
            '只在這些位置補字或改字，以圖中看得到的為準，其他字一律不要改。看不清楚就不改，並設 uncertain=true。\n'
            '只輸出 JSON：{"corrected":"整行文字","uncertain":false}'), marks


def r4s_marks(line):
    marks = []
    # 採用規則只接受「整群換成一個字、其他不變」，同一行還要補字或改字時不問，碎片群留給人工
    if not line.get('cluster_ref') or line['gaps'] or line.get('fragments'):
        return marks
    spans = pp.char_spans(line['chars'])
    for i, j in pp.split_clusters(line, line['cluster_ref']):
        s0, s1 = spans[i][0], spans[j][1]
        marks.append({'replace_span': [s0, s1], 'ocr_chars': line['text'][s0:s1], 'before': line['text'][max(0, s0 - 4):s0],
                      'after': line['text'][s1:s1 + 4], 'note': '這幾個字元疑似是同一個字被 OCR 拆成好幾塊，請寫出圖中那一個字'})
    return marks


def prompt_for(line, cropped):
    prompt, marks = line_prompt(line, cropped)
    extra = r4s_marks(line)
    if extra:
        prompt = prompt.replace('只在這些位置補字或改字', 'replace_span 表示該範圍的字元疑似是同一個字被拆開，請整段換成圖中的那一個字：'
                                + json.dumps(extra, ensure_ascii=False) + '\n只在這些位置補字或改字')
    return prompt, marks + extra


def line_box(line):
    """行的裁切範圍；有行尾缺格時往右延伸到那一格。"""
    bb = list(line['bbox'])
    if any(g.get('line_end') for g in line['gaps']):
        bb[2] = max(g['cell'][2] for g in line['gaps'] if g.get('line_end'))
    return bb


def region_prompt(cropped):
    where = ('附圖是頁面局部的放大裁切圖，洋紅色框內是未被 OCR 涵蓋的區域。只判斷、只讀出洋紅框內的內容；'
             '框外的字已經辨識過，一律不要寫進答案，被框線切到一半的字也不要寫。') if cropped else '附圖是整頁。'
    return (where + '判斷這塊是文字還是圖示／裝飾／框線。若是文字，逐字寫出；若不是，text 留空字串。\n'
            '只輸出 JSON：{"is_text":false,"text":"","uncertain":false}')


def parse_json(content):
    t = content.strip()
    m = re.fullmatch(r'```(?:json)?\s*\n(.*?)\n```', t, re.S | re.I)
    return json.loads(m.group(1) if m else t)


def whitelisted(tag, a, b, orig, i1):
    """白名單：空白→「·」、半形→全形、英文字母之間插入空白。"""
    if tag == 'replace' and a and set(a) <= {' '} and set(b) <= {'·'}:
        return '空白→·'
    if tag == 'replace' and len(a) == len(b) and all(HALF2FULL.get(x) == y for x, y in zip(a, b)):
        return '半形→全形'
    if tag == 'insert' and set(b) == {' '} and 0 < i1 < len(orig) and orig[i1 - 1].isascii() and orig[i1 - 1].isalpha() \
            and orig[i1].isascii() and orig[i1].isalpha():
        return '英文字間補空白'
    return None


def accept_insertion(orig, corrected, marks):
    """只允許在標記位置插入（另有白名單）；回傳 (是否接受, 原因)。"""
    allowed = {m['after_char_index'] for m in marks if 'after_char_index' in m}
    replace_ok = {m['replace_char_index'] for m in marks if 'replace_char_index' in m}
    ops = difflib.SequenceMatcher(None, orig, corrected, autojunk=False).get_opcodes()
    wl = []
    for tag, i1, i2, j1, j2 in ops:
        if tag == 'equal':
            continue
        w = whitelisted(tag, orig[i1:i2], corrected[j1:j2], orig, i1)
        if w:
            wl.append(w); continue
        if tag == 'replace' and i2 - i1 == 1 and j2 - j1 == 1 and i1 in replace_ok:
            continue
        if tag != 'insert':
            return False, f'改動了原有文字（{tag} 「{orig[i1:i2]}」→「{corrected[j1:j2]}」）'
        if i1 not in allowed:
            return False, f'在未標記位置 {i1} 插入「{corrected[j1:j2]}」'
    if corrected == orig:
        return False, '模型未補任何字'
    return True, 'ok' + (f'（白名單：{"、".join(sorted(set(wl)))}）' if wl else '')


def ask(prompt, png):
    body = enc({'model': MODEL, 'temperature': 0, 'max_tokens': MAX_TOKENS, 'stream': False,
                'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': prompt},
                              {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')}}]}]})
    req = urllib.request.Request(MODEL_URL + '/chat/completions', data=body, headers={'Content-Type': 'application/json'})
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=DEADLINE) as r:
        raw = r.read(2_000_000)
        return r.status, raw, round(time.monotonic() - start, 3), sha(body)


def main():
    if not (MODEL_URL and MODEL):
        raise SystemExit('請先設定 OCR_MODEL_URL 和 OCR_MODEL')
    ROOT, args = Path(sys.argv[1]), sys.argv[2:]
    pages = sorted((p.parent.name for p in ROOT.glob('P*/ocr_post.json')), key=lambda x: int(x[1:]))
    if '--pages' in args:
        pages = args[args.index('--pages') + 1].split(',')
    done = {}
    if '--retry' in args:
        prior = json.loads(Path(args[args.index('--retry') + 1]).read_text(encoding='utf8'))['results']
        done = {(r['page'], r['kind'], r['id']): r for r in prior if not r.get('error')}
    n = 1
    while (ROOT / f'model_review_attempt_{n:02d}').exists():
        n += 1
    out = ROOT / f'model_review_attempt_{n:02d}'
    out.mkdir()
    results, total_start = [], time.monotonic()
    for p in pages:
        post = json.loads((ROOT / p / 'ocr_post.json').read_text(encoding='utf8'))
        src = json.loads((ROOT / post['input_ocr']).read_text(encoding='utf8'))
        img = Path(src['source_path'])
        if sha(img.read_bytes()) != post['source_sha256']:
            raise ValueError(f'{p} 原圖雜湊不符')
        items = [('line', l) for l in post['lines'] if l['send_to_model'] and not l.get('no_model') and (l.get('gaps') or l.get('fragments') or r4s_marks(l))]
        items += [('region', {'id': f'r{i}', 'bbox': r}) for i, r in enumerate(post['uncovered_regions'])]
        for kind, it in items:
            if (p, kind, it['id']) in done:
                results.append(done[p, kind, it['id']]); continue
            mode = None
            if kind == 'line' and not it.get('fragments') and it['gaps'] and all(g.get('line_end') for g in it['gaps']):
                mode = 'line_end'
                cell = it['gaps'][0]['cell']
                pitch = (cell[2] - cell[0]) or 27
                box = [max(it['bbox'][0], cell[0] - 3 * pitch), it['bbox'][1], cell[2], it['bbox'][3]]
                png, cropped = crop_png(img, box, pad_x=10, pad_y=10)
                if Image is not None:  # 在裁切圖上標出行尾格
                    from PIL import ImageDraw
                    im = Image.open(io.BytesIO(png)).convert('RGB')
                    ox, oy = max(0, box[0] - 10), max(0, box[1] - 10)
                    ImageDraw.Draw(im).rectangle([(cell[0] - ox) * 2 - 2, (cell[1] - oy) * 2 - 2, (cell[2] - ox) * 2 + 2,
                                                  (cell[3] - oy) * 2 + 2], outline=(255, 0, 255), width=3)
                    buf = io.BytesIO(); im.save(buf, 'PNG'); png = buf.getvalue()
                prompt, marks = line_end_prompt(), [{'after_char_index': len(it['text']), 'line_end': True, 'missing_cells': 1}]
            elif kind == 'line':
                png, cropped = crop_png(img, line_box(it))
                prompt, marks = prompt_for(it, cropped)
            else:
                png, cropped = crop_png(img, it['bbox'], mark=True)
                prompt, marks = region_prompt(cropped), None
            rec = {'page': p, 'kind': kind, 'mode': mode, 'id': it['id'], 'bbox': it['bbox'], 'cropped': cropped,
                   'ocr_text': it.get('text'), 'marks': marks}
            try:
                status, raw, secs, req_sha = ask(prompt, png)
                (out / f'{p}_{kind}_{it["id"]}_response.json').write_bytes(raw)
                data = json.loads(raw)
                ch = data['choices'][0]
                rec.update({'http_status': status, 'seconds': secs, 'request_sha256': req_sha,
                            'finish_reason': ch.get('finish_reason'), 'usage': data.get('usage')})
                ans = parse_json(ch['message']['content'])
                rec['answer'] = ans
                if mode == 'line_end':
                    c = (ans.get('char') or '').strip()
                    ok = c in END_PUNCT and len(c) == 1
                    why = 'ok' if ok else f'行尾格判讀「{c}」不是可接受的標點'
                    if ans.get('uncertain'):
                        ok, why = False, '模型自標不確定'
                    rec.update({'accepted': ok, 'reason': why})
                elif kind == 'line':
                    ok, why = accept_insertion(it['text'], ans.get('corrected', ''), marks)
                    if ans.get('uncertain'):
                        ok, why = False, '模型自標不確定'
                    rec.update({'accepted': ok, 'reason': why})
            except Exception as e:
                rec.update({'error': f'{type(e).__name__}: {e}', 'accepted': False})
            results.append(rec)
            print(json.dumps({k: rec.get(k) for k in ('page', 'kind', 'id', 'seconds', 'accepted', 'reason', 'answer', 'error')}, ensure_ascii=False), flush=True)
    summary = {'pages': pages, 'requests': len(results), 'total_seconds': round(time.monotonic() - total_start, 3),
               'model_seconds': round(sum(r.get('seconds', 0) for r in results), 3), 'results': results}
    (out / 'results.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf8')
    print('DONE', out.name, summary['requests'], 'requests', summary['total_seconds'], 's')


if __name__ == '__main__':
    main()

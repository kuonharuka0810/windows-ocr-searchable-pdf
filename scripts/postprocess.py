"""Windows OCR 後處理（規則層，不呼叫模型）— 規則 v2（R1–R17，另加 R4S）。

v2 新增（皆可用 OCR_RULES_OFF 關閉）：
- R4S：R4 的拆字保護。扁平筆畫上下堆疊或合計寬 ≤1.1×字距時不改為破折號；並在合併後的行中找出「上下堆疊的小碎片群」
  （合計寬 ≤1.1×字距），標為疑似拆字交模型判讀（apply 時接受「整群換成一個字」的答案）。
- R16：條目標題行（字高 ≥1.3×頁面中位行高的大標題，可帶英文名）。英文名逐字分開（Q u a r r y）→ 合併；
  apply 時接受只改中文標題部分的模型答案（見 apply_review.py）。
- R17：行首「：」「；」（框線誤讀）在下一字位於正常文字起點或框線旁時刪除。
v3 新增：R18（標題英文名只差大小寫的模型修正採用模型拼法）、R18L（另含 I、l、1 混淆），實作在 apply_review.py。

讀取既有 Windows OCR 的 ocr.json 與原圖，輸出：
- ocr_post.json：每行原始文字/框、規則修正後文字、逐字框、疑義旗標、觸發的規則（rules）
- overlay_post.png：綠框=未發現問題、橘框=有疑義、紅線=疑似漏字位置、洋紅=未被任何框涵蓋的墨跡
不修改任何輸入檔。

每條規則都可以關閉：環境變數 OCR_RULES_OFF=R1,R4 之類。觸發的規則記在每行的 flags（以「[Rn]」開頭）與 rules 欄位。

用法：python postprocess.py <batch_dir> [image_root]
"""
import json, os, re, sys, hashlib
from pathlib import Path, PureWindowsPath
import numpy as np
from PIL import Image, ImageDraw

from config import BODY_X0, HEADER_Y1, PAGE_NO_X1, TITLE

PUNCT_ASCII = {',': '，', '!': '！', ':': '：', ';': '；', '?': '？', '(': '（', ')': '）'}
VARIANTS = {'囗': '口'}   # 字形相近而 Windows OCR 誤選的字（舊規則）
SPLIT_MERGE = {('丨', '生'): '性'}  # 被拆成兩個字詞框的字（舊規則，R5 擴充）
PUNCT = set('，。、；：！？（）「」『』…—·•.:;,!?()○')
BULLETS = {'·', '•'}
ICON_LIKE = set('○©①②③④⑤⑥⑦⑧⑨')
OPEN_PUNCT = set('（「『(')

RULES_ALL = ['R1', 'R2', 'R3', 'R4', 'R4S', 'R5', 'R6', 'R7', 'R8', 'R9', 'R10', 'R11', 'R12', 'R13', 'R14', 'R15',
             'R16', 'R17', 'R18', 'R18L']
_off = {r.strip() for r in os.environ.get('OCR_RULES_OFF', '').split(',') if r.strip()}
RULES = {r: r not in _off for r in RULES_ALL}

# ---- R5 成對元件表：兩個字框合計寬度 ≤ 1.1×字距才合併 ----
R5_PAIRS = {('丨', '生'): '性', ('亡', '、'): '心', ('丨', '意'): '憶', ('丨', '夬'): '快', ('飠', '欠'): '飲',
            ('氵', '台'): '治', ('-', '人'): '入', ('－', '人'): '入'}
# ---- R6「人→入」詞組（第二字索引為要改的字）----
R6_PHRASES = {'投人': '投入', '融人': '融入', '深人': '深入', '進人': '進入', '嵌人': '嵌入', '人戲': '入戲'}
# ---- R7 罕用字／異體：單字（一般書不會出現的罕用字）與詞組（兩邊都是常用字，只在詞組中改）----
R7_CHARS = {'騒': '騷', '暵': '嘆', '蝢': '頓', '猦': '飄', '哋': '地', '厙': '庫', '丄': '坐'}
R7_PHRASES = {'結東': '結束', '昂昴': '昂昂'}
# ---- R4 破折號：「一一」後面接這些字時多半是「一一列舉」之類的正常用法，不改 ----
R4_KEEP_NEXT = set('列對道作檢說介解回點記細核比過查處描舉分排確清擊破化告為向')
DASH_CH = set('一-－—')
FLAT_CH = DASH_CH | set('，,')
R10_MAP = {'(': '（', ')': '）', '~': '～', '/': '／', ',': '，', '<': '〈', '>': '〉', ':': '：', ';': '；',
           '!': '！', '?': '？'}
R10_PAIRS = {'(': ')', '<': '>'}
URL_RE = re.compile(r'https?://[A-Za-z0-9./_\-~%?=&#:]*')
R1_END_OK = set('。，、：；？！」』）》…—)?!.') | set('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')


def is_cjk(c):
    return bool(c) and ('㐀' <= c <= '鿿' or '豈' <= c <= '﫿' or '぀' <= c <= 'ヿ')


def is_full_punct(c):
    return bool(c) and c in '，。、；：！？（）「」『』《》〈〉…—～／·'


def rule_key(r):
    m = re.match(r'R(\d+)(.*)', r)
    return (int(m.group(1)), m.group(2)) if m else (999, r)


def union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def fire(line, rule, msg):
    line['flags'].append(f'[{rule}] {msg}（規則）')
    line.setdefault('rules', [])
    if rule not in line['rules']:
        line['rules'].append(rule)


def join_text(words):
    out = ''
    for w in words:
        t = w['text']
        if out and out[-1].isascii() and out[-1].isalnum() and t[:1].isascii() and t[:1].isalnum():
            out += ' '
        out += t
    return out


def retext(line):
    line['text'] = join_text(line['chars'])
    if line['chars']:
        line['bbox'] = union([c['bbox'] for c in line['chars']])
    return line['text']


# =====================================================================
# R8 版框虛線
# =====================================================================
def dotted_columns(gray, words=None, rule_on=True):
    """找出點狀直線（版框虛線）所在的 x 與 y 範圍。
    舊規則：點線要貫穿整頁。R8：只要連續佔頁高 ≥30% 就算；15–30% 的短段要有 OCR 在同一 x 讀出標點作佐證。
    回傳 [(x0, x1, y0, y1)]。"""
    h, w = gray.shape
    dark = gray < 128
    if not rule_on:
        bands = np.array_split(dark[50:h - 50], 10, axis=0)
        cols = [x for x in range(w) if min(b[:, x].mean() for b in bands) > 0.15 and max(b[:, x].mean() for b in bands) < 0.9]
        groups = []
        for x in cols:
            if groups and x - groups[-1][-1] <= 2:
                groups[-1].append(x)
            else:
                groups.append([x])
        return [(g[0], g[-1], 0, h) for g in groups if len(g) <= 12]
    B = 30
    nb = h // B
    frac = dark[:nb * B].reshape(nb, B, w).mean(axis=1)  # nb × w
    q = (frac > 0.08) & (frac < 0.9)
    best = {}
    for x in range(w):
        run = start = 0; bx = (0, 0)
        for i in range(nb):
            if q[i, x]:
                run += 1
                if run == 1:
                    start = i
                if run > bx[1] - bx[0]:
                    bx = (start, i + 1)
            else:
                run = 0
        if bx[1] - bx[0] >= 0.15 * nb:
            best[x] = bx
    groups = []
    for x in sorted(best):
        if groups and x - groups[-1][-1] <= 2:
            groups[-1].append(x)
        else:
            groups.append([x])
    out = []
    for g in groups:
        if len(g) > 12:
            continue
        # 兩側要是空白（文字欄位的筆畫不會這樣孤立）
        a, b = g[0], g[-1]
        i0 = min(best[x][0] for x in g); i1 = max(best[x][1] for x in g)
        y0, y1 = i0 * B, i1 * B
        side = np.concatenate([dark[y0:y1, max(0, a - 8):max(0, a - 3)].ravel(), dark[y0:y1, b + 3:b + 8].ravel()])
        if side.size and side.mean() > 0.02:
            continue
        # 虛線是密集的點（每 100px ≥5 段）；項目符號「·」縱向排列時每行只有一點，不算
        xc = (a + b) // 2
        colm = dark[y0:y1, max(0, xc - 1):xc + 2].any(axis=1)
        segs = int(np.sum(colm[1:] & ~colm[:-1]))
        if segs < 5 * (y1 - y0) / 100:
            continue
        span = (i1 - i0) / nb
        if span < 0.30:
            ev = sum(1 for wd in (words or []) if set(wd['text']) <= PUNCT and a - 6 <= (wd['bbox'][0] + wd['bbox'][2]) / 2 <= b + 6
                     and y0 <= wd['bbox'][1] <= y1)
            if ev < 1:
                continue
        out.append((a, b, y0, y1))
    return out


def same_x_punct_borders(lines):
    """R8 備援：同一 x 的「：；·」在連續 ≥3 行的行首或行尾出現 → 視為框線。"""
    out = []
    for side in (0, -1):
        seq = []
        for l in lines:
            ws = l['words']
            w = ws[side] if ws else None
            if w and set(w['text']) <= set('：；:;') and len(ws) > 1:
                seq.append((l, (w['bbox'][0] + w['bbox'][2]) / 2))
            else:
                if len(seq) >= 3:
                    out.append(seq)
                seq = []
        if len(seq) >= 3:
            out.append(seq)
    res = []
    for seq in out:
        xs = [x for _, x in seq]
        if max(xs) - min(xs) <= 6:
            res.append((round(min(xs)) - 3, round(max(xs)) + 3, min(l['bbox'][1] for l, _ in seq), max(l['bbox'][3] for l, _ in seq)))
    return res


def near_border(box, borders, pad=6):
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    return any(a - pad <= cx <= b + pad and y0 - 10 <= cy <= y1 + 10 for a, b, y0, y1 in borders)


# =====================================================================
# 字距與漏字
# =====================================================================
def punct_offset(t):
    if not t or is_cjk(t[0]) or t[0] == '—':
        return 0.0
    if t[0] in OPEN_PUNCT:
        return 0.53
    if t[0] in '）」』)':
        return 0.12
    return 0.4


def line_pitch(words):
    cjk = [w for w in words if len(w['text']) == 1 and is_cjk(w['text'])]
    if len(cjk) < 4:
        return None
    diffs = sorted(b['bbox'][0] - a['bbox'][0] for a, b in zip(cjk, cjk[1:]) if b['bbox'][0] > a['bbox'][0])
    if not diffs:
        return None
    q = diffs[len(diffs) // 3]
    near = [d for d in diffs if 0.7 * q <= d <= 1.3 * q]
    return near[len(near) // 2] if near else None


def missing_char_gaps(words, pitch=None):
    """依字距格線找出行內可能漏掉的字（含標點）。回傳 [(x 位置, 漏掉幾格)], 字距。"""
    cjk = [w for w in words if len(w['text']) == 1 and is_cjk(w['text'])]
    p = line_pitch(words) or pitch
    if p is None or len(cjk) < 2:
        return [], p
    start = cjk[0]['bbox'][0]
    seq = [w for w in words if w['bbox'][0] >= start - 2]
    gaps = []
    for a, b in zip(seq, seq[1:]):
        if not a['text'] or not b['text']:
            continue
        if not (is_cjk(a['text'][-1]) or is_full_punct(a['text'][-1])) and not (is_cjk(b['text'][0]) or is_full_punct(b['text'][0])):
            continue  # 英文單字之間的空白不是漏字
        wa = len(a['text']) if (is_cjk(a['text'][0]) or a['text'][0] == '—') else 1
        pa = a['bbox'][0] / p - punct_offset(a['text']) + (wa - 1)
        pb = b['bbox'][0] / p - punct_offset(b['text'])
        if not (is_cjk(a['text'][0]) or is_full_punct(a['text'][0]) or a['text'][0] == '—'):
            pa = a['bbox'][2] / p - 1  # 英文字：以右緣推算
        n = round(pb - pa) - 1
        if n >= 1:
            gaps.append((round(a['bbox'][2] + (b['bbox'][0] - a['bbox'][2]) / 2), n))
    return gaps, p


def uncovered_ink(gray, line_boxes, borders, block=6, min_blocks=8):
    h, w = gray.shape
    dark = gray < 140
    mask = dark.copy()
    for x0, y0, x1, y1 in line_boxes:
        mask[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4] = False
    for a, b, by0, by1 in borders:
        mask[max(0, by0 - 10):by1 + 10, max(0, a - 4):b + 5] = False
    gh, gw = h // block, w // block
    g = mask[:gh * block, :gw * block].reshape(gh, block, gw, block).mean(axis=(1, 3)) > 0.04
    seen = np.zeros_like(g)
    regions = []
    for y in range(gh):
        for x in range(gw):
            if g[y, x] and not seen[y, x]:
                stack, cells = [(y, x)], []
                seen[y, x] = True
                while stack:
                    cy, cx = stack.pop()
                    cells.append((cy, cx))
                    for ny in range(cy - 2, cy + 3):
                        for nx in range(cx - 2, cx + 3):
                            if 0 <= ny < gh and 0 <= nx < gw and g[ny, nx] and not seen[ny, nx]:
                                seen[ny, nx] = True
                                stack.append((ny, nx))
                if len(cells) >= min_blocks:
                    ys = [c[0] for c in cells]; xs = [c[1] for c in cells]
                    x0, y0, x1, y1 = min(xs) * block, min(ys) * block, (max(xs) + 1) * block, (max(ys) + 1) * block
                    if (x1 - x0) <= 8 or (y1 - y0) <= 8:
                        continue
                    if (x1 - x0) * (y1 - y0) > 20000 and mask[y0:y1, x0:x1].mean() < 0.03:
                        continue
                    regions.append([x0, y0, x1, y1])
    return regions


# =====================================================================
# R12 直欄誤讀
# =====================================================================
def stacked(words):
    if len(words) < 2:
        return False
    for a, b in zip(words, words[1:]):
        ax, bx = a['bbox'], b['bbox']
        ov = min(ax[2], bx[2]) - max(ax[0], bx[0])
        if ov < 0.5 * min(ax[2] - ax[0], bx[2] - bx[0]) or bx[1] < ax[3] - 4:
            return False
    return True


def rebuild_vertical(body):
    """R12：橫排清單被讀成直排（行框又高又窄、逐字框是正方形）→ 打散成字，依 y 分列、依 x 大間距分項。
    回傳 (重建的行, 被取代的原始行)。"""
    vert = [l for l in body if stacked(l['words'])]
    tall = [l for l in vert if (l['bbox'][3] - l['bbox'][1]) > 5 * max(1, l['bbox'][2] - l['bbox'][0])
            or (l['bbox'][3] - l['bbox'][1]) > 5 * np.median([w['bbox'][2] - w['bbox'][0] for w in l['words']])]
    if not tall:
        return [], []
    chars = [w for l in vert for w in l['words']]
    sq = [w for w in chars if 0.6 <= (w['bbox'][2] - w['bbox'][0]) / max(1, w['bbox'][3] - w['bbox'][1]) <= 1.5]
    if len(sq) < 0.8 * len(chars):
        return [], []
    cw = float(np.median([w['bbox'][2] - w['bbox'][0] for w in chars]))
    ch = float(np.median([w['bbox'][3] - w['bbox'][1] for w in chars]))
    ub = union([l['bbox'] for l in vert])
    ub = [ub[0] - cw * 1.5, ub[1] - ch, ub[2] + cw * 1.5, ub[3] + ch]
    used = list(vert)
    for l in body:
        if l in used or len(l['words']) != 1:
            continue
        w = l['words'][0]; b = w['bbox']
        if len(w['text']) == 1 and is_cjk(w['text']) and ub[0] <= b[0] and b[2] <= ub[2] and ub[1] <= b[1] and b[3] <= ub[3] \
                and abs((b[2] - b[0]) - cw) < 0.4 * cw and abs((b[3] - b[1]) - ch) < 0.4 * ch:
            used.append(l); chars.append(w)
    chars = sorted(chars, key=lambda w: (w['bbox'][1] + w['bbox'][3]) / 2)
    rows = []
    for w in chars:
        cy = (w['bbox'][1] + w['bbox'][3]) / 2
        if rows and abs(cy - rows[-1]['cy']) < 0.5 * ch:
            rows[-1]['w'].append(w)
        else:
            rows.append({'cy': cy, 'w': [w]})
    out = []
    for r in rows:
        ws = sorted(r['w'], key=lambda w: w['bbox'][0])
        items = [[ws[0]]]
        for a, b in zip(ws, ws[1:]):
            if b['bbox'][0] - a['bbox'][2] > 0.5 * cw:
                items.append([b])
            else:
                items[-1].append(b)
        for it in items:
            cs = [{'text': w['text'], 'bbox': w['bbox']} for w in it]
            l = {'kind': 'body', 'text_raw': ''.join(w['text'] for w in it), 'bbox_raw': union([w['bbox'] for w in it]),
                 'chars': cs, 'gaps': [], 'pitch': None, 'flags': [], 'send_to_model': False, 'no_model': True,
                 'nomerge': True, 'src': sorted({id(x) for x in used})}
            retext(l)
            fire(l, 'R12', '直欄誤讀：由字框依列重建此項，不送模型補字')
            out.append(l)
    return out, used


# =====================================================================
# 逐行字詞層規則
# =====================================================================
def apply_text_map(line, mapping, rule, label):
    """在字元層做等長替換（詞組或單字）。chars 可能是多字元的英文字詞。"""
    text = ''.join(c['text'] for c in line['chars'])
    idx = []
    for k, c in enumerate(line['chars']):
        idx += [(k, j) for j in range(len(c['text']))]
    hits = []
    for src, dst in mapping.items():
        start = 0
        while True:
            i = text.find(src, start)
            if i < 0:
                break
            hits.append((i, src, dst)); start = i + len(src)
    if not hits:
        return
    buf = [list(c['text']) for c in line['chars']]
    for i, src, dst in hits:
        for j, (s, d) in enumerate(zip(src, dst)):
            if s != d:
                k, o = idx[i + j]
                buf[k][o] = d
        fire(line, rule, f'{label}「{src}」→「{dst}」')
    for c, b in zip(line['chars'], buf):
        t = ''.join(b)
        if t != c['text']:
            c['text'] = t


def process_words(line, words, borders, page_pitch, left_margin):
    """單行的字詞層規則：R8、舊規則、R5、R4、R9、R15、R7、R6。"""
    flags_line = line
    lh = line['bbox_raw'][3] - line['bbox_raw'][1]
    # R8：框線虛線
    dropped = [w['text'] for w in words if set(w['text']) <= PUNCT | {'•'} and near_border(w['bbox'], borders)]
    if dropped:
        words = [w for w in words if not (set(w['text']) <= PUNCT | {'•'} and near_border(w['bbox'], borders))]
        fire(flags_line, 'R8', f'剔除版框虛線誤讀 {"".join(dropped)}')
    if not words:
        return None
    pitch = line_pitch(words) or page_pitch or lh
    # R5（含舊規則「丨生→性」）：拆字合併，兩框合計寬度 ≤ 1.1×字距
    pairs = R5_PAIRS if RULES['R5'] else SPLIT_MERGE
    merged = []
    for w in words:
        if merged and (merged[-1]['text'], w['text']) in pairs:
            p = merged[-1]
            width = max(p['bbox'][2], w['bbox'][2]) - min(p['bbox'][0], w['bbox'][0])
            if not RULES['R5'] or width <= 1.1 * pitch:
                merged.pop()
                t = pairs[(p['text'], w['text'])]
                fire(flags_line, 'R5', f'合併「{p["text"]}{w["text"]}」→「{t}」（合計寬 {width}≤1.1×{pitch:.0f}）')
                merged.append({'text': t, 'bbox': union([p['bbox'], w['bbox']])})
                continue
        merged.append(dict(w))
    words = merged
    n_cjk = sum(is_cjk(c) for w in words for c in w['text'])
    cjk_line = n_cjk >= 2
    for w in words:
        t = w['text']
        if t in VARIANTS:
            fire(flags_line, 'R7', f'異體「{t}」→「{VARIANTS[t]}」')
            w['text'] = VARIANTS[t]
        elif cjk_line and t in PUNCT_ASCII:
            w['text'] = PUNCT_ASCII[t]
    # 舊規則：「…」內連續的「一」「-」是破折號
    inq, run = False, []
    for k, w in enumerate(words + [{'text': ''}]):
        t = w['text']
        if inq and t in ('一', '-', '—', '－'):
            run.append(k); continue
        yiyi = len(run) == 2 and all(words[j]['text'] == '一' for j in run)
        if RULES['R4'] and yiyi and t and t[0] in R4_KEEP_NEXT:
            line['flags'].append(f'[R4] 引號內「一一」後接「{t[0]}」，可能是破折號，沒有改，需人工確認')
        elif RULES['R4'] and len(run) >= 2:
            for j in run:
                words[j]['text'] = '—'
            fire(flags_line, 'R4', '引號內「一一」改為破折號')
        run = []
        if t == '「':
            inq = True
        elif t == '」':
            inq = False
    # R4 破折號：連續 ≥2 個扁平橫線字框（高度 < 40% 行高）夾在中文之間或在行尾
    if RULES['R4']:
        out, k = [], 0
        while k < len(words):
            w = words[k]
            def flat(x):
                return x['text'] in FLAT_CH and (x['bbox'][3] - x['bbox'][1]) < 0.4 * lh
            if w['text'] in DASH_CH and flat(w):
                j = k
                while j + 1 < len(words) and flat(words[j + 1]) and words[j + 1]['bbox'][0] - words[j]['bbox'][2] <= 3:
                    j += 1
                while j > k and words[j]['text'] not in DASH_CH:
                    j -= 1
                run = words[k:j + 1]
                nd = sum(x['text'] in DASH_CH for x in run)
                prev = out[-1]['text'][-1:] if out else ''
                nxt = words[j + 1]['text'][:1] if j + 1 < len(words) else ''
                only_yi = all(x['text'] == '一' for x in run)
                keep = only_yi and len(run) == 2 and nxt in R4_KEEP_NEXT
                ctx_ok = (not prev or is_cjk(prev) or prev in '」』）') and (not nxt or is_cjk(nxt) or nxt in '「『（')
                if nd >= 2 and not keep and ctx_ok:
                    bb = union([x['bbox'] for x in run])
                    if RULES['R4S']:
                        ref = page_pitch or lh  # 行內字距可能被碎片拉小，用頁面字距
                        stk = any(b['bbox'][0] < a['bbox'][0] + 0.5 * (a['bbox'][2] - a['bbox'][0]) for a, b in zip(run, run[1:]))
                        if stk or (bb[2] - bb[0]) <= 1.1 * ref:
                            raw = ''.join(x['text'] for x in run)
                            why = '上下堆疊' if stk else f'合計寬 {bb[2] - bb[0]}≤1.1×{ref:.0f}'
                            fire(flags_line, 'R4S', f'扁平筆畫「{raw}」{why}，判為拆字碎片，不改為破折號')
                            out.extend(run)
                            k = j + 1
                            continue
                    cells = max(2, int(round((bb[2] - bb[0]) / pitch)))
                    cells += cells % 2
                    t = '—' * cells
                    raw = ''.join(x['text'] for x in run)
                    if raw != t:
                        fire(flags_line, 'R4', f'破折號「{raw}」→「{t}」')
                    out.append({'text': t, 'bbox': bb})
                    k = j + 1
                    continue
            out.append(w); k += 1
        words = out
    for w in words:
        if w['text'] in BULLETS:
            w['text'] = '·'
    # R9：標題前的圖示被讀成字（◎、凸、g、○…）：首字獨立、偏低、與第二字有空隙、位於左緣
    if len(words) >= 3:
        w0, w1 = words[0], words[1]
        rest = words[1:]
        hs = np.median([x['bbox'][3] - x['bbox'][1] for x in rest])
        cy_rest = np.median([(x['bbox'][1] + x['bbox'][3]) / 2 for x in rest])
        cy0 = (w0['bbox'][1] + w0['bbox'][3]) / 2
        gap = w1['bbox'][0] - w0['bbox'][2]
        inner = [b['bbox'][0] - a['bbox'][2] for a, b in zip(rest, rest[1:])]
        if (RULES['R9'] and len(w0['text']) == 1 and not w0['text'] in PUNCT and w0['bbox'][0] <= left_margin + 10
                and gap >= 0.3 * hs and (not inner or gap > 2 * max(inner)) and cy0 - cy_rest >= 0.12 * hs
                and hs >= 1.0 * lh * 0.75):
            fire(flags_line, 'R9', f'行首圖示被讀成「{w0["text"]}」，自文字層移除')
            words = words[1:]
    if words and (words[0]['text'] in ICON_LIKE or ('ㄅ' <= words[0]['text'][:1] <= 'ㄯ' and len(words) > 1)):
        t = words[0]['text']
        if RULES['R9']:
            words = words[1:]
            fire(flags_line, 'R9', f'行首「{t}」是圖示，自文字層移除')
        else:
            flags_line['flags'].append(f'行首「{t}」可能是圖示，不寫入文字層（規則）')
    if not words:
        return None
    # R15 拉丁字誤讀
    if RULES['R15']:
        for w in words:
            t = w['text']
            t2 = re.sub(r'([A-Z]{2,})o$', r'\1。', t) if w is not words[-1] and is_cjk(words[words.index(w) + 1]['text'][:1]) else t
            t2 = re.sub(r'([A-Z]{2,})o(?=[一-鿿])', r'\1。', t2)
            if t2 != t:
                fire(flags_line, 'R15', f'「{t}」→「{t2}」（英文後的「。」被讀成 o）')
                w['text'] = t2
        k = 1
        while k < len(words) - 1:
            if words[k]['text'] in ('Ⅹ', 'ⅹ') and words[k - 1]['text'][-1:].isdigit() and words[k + 1]['text'][:1].isdigit():
                fire(flags_line, 'R15', '數字間「Ⅹ」→「x」（與前後數字併為一個字詞）')
                a, b = words[k - 1], words[k + 1]
                words[k - 1:k + 2] = [{'text': a['text'] + 'x' + b['text'], 'bbox': union([a['bbox'], words[k]['bbox'], b['bbox']])}]
            k += 1
    if any(c in '[]_¯|' for w in words for c in w['text']):
        flags_line['flags'].append('英文行含異常符號，辨識品質差')
    line['chars'] = words
    if RULES['R7']:
        apply_text_map(line, R7_PHRASES, 'R7', '異體詞組')
        apply_text_map(line, R7_CHARS, 'R7', '罕用字')
    if RULES['R6']:
        apply_text_map(line, R6_PHRASES, 'R6', '「人→入」詞組')
    retext(line)
    return line


# =====================================================================
# R10 半形→全形
# =====================================================================
def r10_width(line):
    text = ''.join(c['text'] for c in line['chars'])
    if not text:
        return
    protect = set()
    for m in URL_RE.finditer(text):
        protect |= set(range(m.start(), m.end()))
    new = list(text)

    def neighbor_ok(i):
        j = i - 1
        while j >= 0 and text[j] == ' ':
            j -= 1
        k = i + 1
        while k < len(text) and text[k] == ' ':
            k += 1
        a = text[j] if j >= 0 else ''
        b = text[k] if k < len(text) else ''
        return is_cjk(a) or is_cjk(b) or is_full_punct(a) or is_full_punct(b)
    # 括號成對處理
    for o, c in R10_PAIRS.items():
        stack = []
        for i, ch in enumerate(text):
            if i in protect and ch not in '()':
                continue
            if ch == o or (o == '(' and ch == '（') or (o == '<' and ch == '〈'):
                stack.append(i)
            elif ch == c or (c == ')' and ch == '）') or (c == '>' and ch == '〉'):
                if stack:
                    i0 = stack.pop()
                    full0 = text[i0] in '（〈'; full1 = ch in '）〉'
                    if full0 or full1 or neighbor_ok(i0) or neighbor_ok(i):
                        new[i0] = R10_MAP.get(text[i0], text[i0]); new[i] = R10_MAP.get(ch, ch)
                elif ch in ')>' and neighbor_ok(i):
                    new[i] = R10_MAP[ch]
        for i0 in stack:
            if text[i0] in '(<' and neighbor_ok(i0):
                new[i0] = R10_MAP[text[i0]]
    for i, ch in enumerate(text):
        if ch in '~/,:;!?' and i not in protect and neighbor_ok(i):
            new[i] = R10_MAP[ch]
    new = ''.join(new)
    if new == text:
        return
    changed = ''.join(sorted({f'{a}→{b}' for a, b in zip(text, new) if a != b}))
    k = 0
    for c in line['chars']:
        n = len(c['text'])
        c['text'] = new[k:k + n]; k += n
    fire(line, 'R10', f'半形→全形 {changed}')
    retext(line)


# =====================================================================
# R11 依幾何排序、分欄、合併同基線片段
# =====================================================================
def height(l):
    return l['bbox'][3] - l['bbox'][1]


def column_split(ls):
    """在一個區塊內找直的空白欄間（沒有任何行跨越），兩側各 ≥3 行且垂直範圍重疊，就分欄。"""
    if len(ls) < 6:
        return [ls]
    xs0 = min(l['bbox'][0] for l in ls); xs1 = max(l['bbox'][2] for l in ls)
    cover = np.zeros(xs1 - xs0 + 1, bool)
    for l in ls:
        cover[l['bbox'][0] - xs0:l['bbox'][2] - xs0 + 1] = True
    best = None
    i = 0
    while i < len(cover):
        if not cover[i]:
            j = i
            while j < len(cover) and not cover[j]:
                j += 1
            if j - i >= 20:
                x = xs0 + (i + j) // 2
                L = [l for l in ls if l['bbox'][2] <= x]; R = [l for l in ls if l['bbox'][0] >= x]
                if len(L) >= 3 and len(R) >= 3:
                    ly = (min(l['bbox'][1] for l in L), max(l['bbox'][3] for l in L))
                    ry = (min(l['bbox'][1] for l in R), max(l['bbox'][3] for l in R))
                    ov = min(ly[1], ry[1]) - max(ly[0], ry[0])
                    if ov > 0.5 * min(ly[1] - ly[0], ry[1] - ry[0]):
                        best = x; break
            i = j
        else:
            i += 1
    if best is None:
        return [ls]
    L = [l for l in ls if l['bbox'][2] <= best]; R = [l for l in ls if l['bbox'][0] >= best]
    return column_split(L) + column_split(R)


def merge_into(a, b):
    """把 b 併到 a 後面（同一列、b 在右）。"""
    a['chars'] = a['chars'] + b['chars']
    a['text_raw'] = (a.get('text_raw') or '') + ' / ' + (b.get('text_raw') or b['text'])
    a['bbox_raw'] = union([a['bbox_raw'], b.get('bbox_raw', b['bbox'])])
    a['flags'] = a['flags'] + [f for f in b['flags'] if f not in a['flags']]
    a['rules'] = sorted(set(a.get('rules', [])) | set(b.get('rules', [])), key=rule_key)
    a['gaps'] = (a.get('gaps') or []) + (b.get('gaps') or [])
    a['send_to_model'] = a.get('send_to_model', False) or b.get('send_to_model', False)
    a['src'] = (a.get('src') or []) + (b.get('src') or [])
    if b.get('kind') == 'region' or a.get('kind') == 'region':
        a['kind'] = 'body' if 'body' in (a.get('kind'), b.get('kind')) else 'region'
    for k in ('fragments',):
        if b.get(k):
            a.setdefault(k, []).extend(b[k])
    retext(a)


def order_and_merge(lines, rule_on=True):
    """R11：輸出順序依幾何決定。先以大段空白切區塊，區塊內若有直的欄間就分欄，欄內由上而下；
    同一列（垂直重疊 > 一半）的片段依 x 排序，字高相近就合併成一行。"""
    header = [l for l in lines if l['kind'] == 'header']
    body = [l for l in lines if l['kind'] != 'header']
    if not rule_on or not body:
        return header + body
    hs = sorted(height(l) for l in body)
    hm = hs[len(hs) // 2]
    body = sorted(body, key=lambda l: (l['bbox'][1], l['bbox'][0]))
    blocks, cur, bottom = [], [], None
    for l in body:
        if cur and l['bbox'][1] - bottom > 1.0 * hm:
            blocks.append(cur); cur = []
        cur.append(l)
        bottom = l['bbox'][3] if bottom is None or not cur[:-1] else max(bottom, l['bbox'][3])
    if cur:
        blocks.append(cur)
    out = []
    for blk in blocks:
        cols = column_split(blk)
        for ci, col in enumerate(cols):
            cx0 = min(l['bbox'][0] for l in col)
            col = sorted(col, key=lambda l: ((l['bbox'][1] + l['bbox'][3]) / 2, l['bbox'][0]))
            rows = []
            for l in col:
                if rows:
                    r = rows[-1]
                    rb = union([x['bbox'] for x in r])
                    ov = min(rb[3], l['bbox'][3]) - max(rb[1], l['bbox'][1])
                    if ov > 0.5 * min(height(l), rb[3] - rb[1]):
                        r.append(l); continue
                rows.append([l])
            for r in rows:
                r = sorted(r, key=lambda l: l['bbox'][0])
                acc = [r[0]]
                for l in r[1:]:
                    a = acc[-1]
                    ratio = min(height(a), height(l)) / max(height(a), height(l))
                    reg = 'region' in (a.get('kind'), l.get('kind'))
                    can = ratio >= (0.5 if reg else 0.75) and l['bbox'][0] >= a['bbox'][2] - 4
                    if (a.get('nomerge') or l.get('nomerge')) and not ('region' in (a.get('kind'), l.get('kind'))
                                                                     and l['bbox'][0] - a['bbox'][2] < 1.5 * max(height(a), height(l))):
                        can = False
                    if can:
                        merge_into(a, l)
                        fire(a, 'R11', '同一基線的片段依 x 合併為一行')
                    else:
                        acc.append(l)
                for l in acc:
                    l['col'] = ci if len(cols) > 1 else None
                    l['col_x0'] = cx0
                    if len(cols) > 1 and 'R11' not in l.get('rules', []):
                        fire(l, 'R11', f'多欄頁：先分欄（共 {len(cols)} 欄），欄內由上而下')
                out.extend(acc)
    return header + out


# =====================================================================
# 頁面層規則：R3、R1、R2
# =====================================================================
def page_geometry(lines):
    body = [l for l in lines if l['kind'] != 'header' and l['chars']]
    if not body:
        return None
    x0s = sorted(l['bbox'][0] for l in body)
    x1s = sorted(l['bbox'][2] for l in body)
    L = x0s[0] if len(x0s) < 5 else x0s[len(x0s) // 10]
    R = x1s[int(len(x1s) * 0.9)] if len(x1s) >= 5 else x1s[-1]
    hs = sorted(height(l) for l in body)
    hm = hs[len(hs) // 2]
    pitches = [l['pitch'] for l in body if l.get('pitch')]
    pitch = float(np.median(pitches)) if pitches else hm
    prose = (R - L) >= 500 and sum(1 for l in body if l['bbox'][0] <= L + 6 and l['bbox'][2] >= R - 29) >= 0.3 * len(body)
    return {'L': L, 'R': R, 'hm': hm, 'pitch': pitch, 'prose': prose}


def r3_bullets(lines, gray, geo):
    """R3：行首漏掉的項目符號「·」。行的起點對齊項目文字欄（·後一格），且原圖在符號格內有一個小圓點。"""
    body = [l for l in lines if l['kind'] != 'header' and l['chars']]
    bl = [l for l in body if l['text'].startswith('·') and len(l['chars']) > 1]
    if len(bl) < 2:
        return
    groups = {}
    for l in bl:
        groups.setdefault(round(l['bbox'][0] / 8), []).append(l)
    for g in groups.values():
        if len(g) < 2:
            continue
        bx = int(np.median([l['bbox'][0] for l in g]))
        tx = int(np.median([l['chars'][1]['bbox'][0] for l in g]))
        bh = np.median([height(l) for l in g])
        for l in body:
            off = 0.6 * (tx - bx) if l['text'][:1] in OPEN_PUNCT else 0
            if l['text'].startswith('·') or not (-6 <= l['bbox'][0] - tx <= 6 + off) or height(l) > 1.2 * bh:
                continue
            if l.get('col') is not None and g[0].get('col') is not None and l['col'] != g[0]['col']:
                continue
            y0, y1 = l['bbox'][1], l['bbox'][3]
            cell = gray[y0:y1, max(0, bx - 3):max(0, tx - 3)] < 128
            if cell.size == 0 or not cell.any():
                continue
            ys, xs = np.nonzero(cell)
            ih, iw = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
            cy = (ys.min() + ys.max()) / 2 / max(1, (y1 - y0))
            if ih <= 0.35 * (y1 - y0) and iw <= 0.35 * (y1 - y0) and 0.25 <= cy <= 0.75:
                dot = [bx + int(xs.min()) - 3, y0 + int(ys.min()), bx + int(xs.max()) - 2, y0 + int(ys.max()) + 1]
                l['chars'] = [{'text': '·', 'bbox': dot, 'inferred': True}] + l['chars']
                retext(l)
                fire(l, 'R3', '行首項目符號「·」漏（原圖符號格有圓點）')


def end_cell_ink(gray, b, pitch):
    """行尾後一格的墨跡：'punct'＝格內有小墨點（漏讀的標點）且再往右沒有字；'none'＝空白；'big'＝有大字或更右邊還有字。"""
    p = int(round(pitch))
    y0, y1 = b[1], b[3]
    cell = gray[y0:y1, b[2] + 1:b[2] + p + 1] < 200
    beyond = gray[y0:y1, b[2] + p + 2:b[2] + 2 * p] < 200
    if beyond.size and beyond.mean() > 0.01:
        return 'big'
    if cell.size == 0 or not cell.any():
        return 'none'
    ys, xs = np.nonzero(cell)
    if ys.max() - ys.min() + 1 > 0.6 * (y1 - y0) or xs.max() - xs.min() + 1 > 0.7 * p:
        return 'big'
    return 'punct'


def r1_r2(lines, geo, stage, gray=None):
    if not geo or not geo['prose']:
        return
    L, R, hm, pitch = geo['L'], geo['R'], geo['hm'], geo['pitch']
    body = [l for l in lines if l['kind'] != 'header' and l['chars']]
    for i, l in enumerate(body):
        if l.get('no_model'):
            continue
        last = l['text'][-1:]
        b = l['bbox']
        nxt = body[i + 1] if i + 1 < len(body) else None
        prv = body[i - 1] if i > 0 else None
        if last in R1_END_OK or last.isdigit():
            continue
        real = [c['bbox'][3] - c['bbox'][1] for c in l['chars'] if not c.get('inferred') and is_cjk(c['text'][:1])]
        th = float(np.median(real)) if real else height(l)
        if th > 1.1 * hm:
            continue
        # R2：行尾缺一格（交給模型判讀標點）
        ink = end_cell_ink(gray, b, pitch)
        if RULES['R2'] and R - 60 <= b[2] <= R - 15:
            if ink == 'none':
                continue
            if stage == 'post' and not any(g.get('line_end') for g in l.get('gaps', [])):
                l.setdefault('gaps', []).append({'x': b[2] + 2, 'cells': 1, 'line_end': True,
                                                 'cell': [b[2] + 1, b[1], min(b[2] + int(round(pitch)) + 2, R + 4), b[3]]})
                l['flags'].append('[R2] 行尾缺一格，標點種類交模型判讀')
                l.setdefault('rules', []).append('R2')
                l['send_to_model'] = True
            continue
        if not RULES['R1'] or b[2] >= R - 60:
            continue
        if prv is not None and b[0] >= L + 40 and b[1] - prv['bbox'][3] > 40:
            continue  # 小標
        # 段落末行：上一行是同段的滿版行；或本身是縮排的單行段落（上一行間距正常）
        prev_full = prv is not None and prv['bbox'][2] >= R - 29 and b[1] - prv['bbox'][3] <= 40 and prv['bbox'][0] <= L + 60
        single = b[0] >= L + 40 and (prv is None or b[1] - prv['bbox'][3] <= 40)
        if not (prev_full or single or (prv is None and b[0] <= L + 6)):
            continue
        new_para = nxt is None or nxt['bbox'][0] >= L + 40 or nxt['bbox'][1] - b[3] > 40
        if not new_para:
            continue
        if ink != 'punct':
            continue  # 行尾後沒有漏讀的標點墨點（標題、標籤），或後面還有字（交給漏字偵測）
        x = b[2] + 1
        l['chars'].append({'text': '。', 'bbox': [x, b[1], x + int(round(pitch)) - 2, b[3]], 'inferred': True})
        retext(l)
        fire(l, 'R1', '段落末行行尾補「。」')


def compute_gaps(lines, geo):
    for l in lines:
        if l['kind'] == 'header' or l.get('no_model'):
            continue
        n_cjk = sum(is_cjk(c) for w in l['chars'] for c in w['text'])
        old = [g for g in l.get('gaps', []) if g.get('line_end')]
        if n_cjk >= 2:
            gaps, pitch = missing_char_gaps(l['chars'], geo['pitch'] if geo else None)
        else:
            gaps, pitch = [], None
        l['gaps'] = [{'x': x, 'cells': n} for x, n in gaps] + old
        l['pitch'] = pitch or l.get('pitch')
        l['flags'] = [f for f in l['flags'] if not f.startswith('疑似漏字')]
        if gaps:
            l['flags'].append(f'疑似漏字 {sum(g[1] for g in gaps)} 格')


def refresh_model_flag(l):
    if l['kind'] == 'header':
        return
    if l.get('no_model'):
        l['send_to_model'] = False
        return
    l['send_to_model'] = any('（規則）' not in f and not f.startswith('本機模型') and not f.startswith('[R2]') and not f.startswith('[R13]')
                             and not f.startswith('區域') and not f.startswith('併入')
                             for f in l['flags']) or bool(l.get('gaps')) or bool(l.get('fragments'))


# =====================================================================
# R13 目錄交叉比對（跨頁）
# =====================================================================
def toc_entries(pages):
    """pages: {reader_page: post}。目錄頁＝單欄、≥8 行、≥60% 為不帶項目符號的短行且起點對齊。"""
    entries, order = set(), []
    for pg in sorted(pages):
        ls = [l for l in pages[pg]['lines'] if l['kind'] != 'header']
        if len(ls) < 8 or any(l.get('col') is not None for l in ls):
            continue
        short = [l for l in ls if 1 < len(l['text']) <= 12 and not l['text'].startswith('·') and not re.search(r'[，。、：；？！]', l['text'])]
        if len(short) < 0.6 * len(ls):
            continue
        x0 = np.median([l['bbox'][0] for l in short])
        al = [l for l in short if abs(l['bbox'][0] - x0) <= 4]
        if len(al) < 0.6 * len(ls):
            continue
        for l in al:
            t = l['text'].split('·')[-1]
            if t not in entries:
                entries.add(t); order.append((pg, t))
    return entries, order


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def r13_toc(post, entries, toc_pages):
    if not RULES['R13'] or not entries or post['page'] in toc_pages:
        return
    for l in post['lines']:
        if l['kind'] == 'header' or not (l.get('col') is not None or l.get('nomerge')):
            continue
        t = l['text']
        if t in entries or not (1 < len(t) <= 10) or re.search(r'[，。、：；？！·]', t):
            continue
        # 寬度檢查：欄起點到行尾的格數要和目錄項字數相符（先以寬度篩候選，再要求編輯距離最小者唯一）
        pitch = l.get('pitch') or np.median([c['bbox'][2] - c['bbox'][0] for c in l['chars'] if is_cjk(c['text'][:1])] or [height(l)])
        x0 = l.get('col_x0', l['bbox'][0])
        cells = (l['bbox'][2] - x0) / pitch
        cands = sorted(((lev(t, e), e) for e in entries if abs(len(e) - len(t)) <= 2 and abs(cells - len(e)) <= 0.7),
                       key=lambda x: x[0])
        if not cands or (len(cands) > 1 and cands[1][0] == cands[0][0]):
            continue
        d, e = cands[0]
        if d > 2 or d >= len(e) - 1:
            continue
        # 字框依目錄項重新分配（以格線推定）
        cs = [{'text': ch, 'bbox': [round(x0 + k * pitch), l['bbox'][1], round(x0 + (k + 1) * pitch), l['bbox'][3]],
               'inferred': True} for k, ch in enumerate(e)]
        old = l['text']
        l['chars'] = cs; retext(l)
        l['gaps'] = []; l.pop('fragments', None)
        fire(l, 'R13', f'目錄交叉比對「{old}」→「{e}」')
        refresh_model_flag(l)


# =====================================================================
# R4S 拆字碎片群、R16 條目標題、R17 行首框線冒號
# =====================================================================
def char_spans(chars):
    """每個 chars[k] 在 join_text 結果中的 (起, 迄) 位置。"""
    out, pos, prev = [], 0, ''
    for c in chars:
        t = c['text']
        if prev and prev[-1].isascii() and prev[-1].isalnum() and t[:1].isascii() and t[:1].isalnum():
            pos += 1
        out.append((pos, pos + len(t)))
        pos += len(t); prev = t
    return out


def split_clusters(l, ref):
    """合併後的行中，連續的小碎片（窄於 0.7 字距或矮於 0.6 行高、單一字元、非標點），合計寬 ≤1.1×字距，
    且其中至少兩片上下堆疊、至少一片是筆畫型碎片（數字、英文字母或「一丨口十亻…」）→ 同一個字被拆開。
    回傳 [(起字框, 迄字框)]（含）。"""
    cs = l['chars']
    if not ref or len(cs) < 2:
        return []
    lh = height(l)

    def small(c):
        b = c['bbox']; t = c['text']
        return len(t) == 1 and t not in PUNCT and not is_full_punct(t) and not c.get('inferred') \
            and ((b[2] - b[0]) < 0.7 * ref or (b[3] - b[1]) < 0.6 * lh)

    def stk(a, b):
        A, B = a['bbox'], b['bbox']
        ov = min(A[2], B[2]) - max(A[0], B[0])
        return ov > 0.5 * min(A[2] - A[0], B[2] - B[0]) and (B[1] >= A[3] - 3 or A[1] >= B[3] - 3)
    out, i = [], 0
    while i < len(cs):
        if not small(cs[i]):
            i += 1; continue
        j = i
        while j + 1 < len(cs) and small(cs[j + 1]) and union([c['bbox'] for c in cs[i:j + 2]])[2] - cs[i]['bbox'][0] <= 1.1 * ref:
            j += 1
        g = cs[i:j + 1]
        if len(g) >= 2 and any(stk(a, b) for x, a in enumerate(g) for b in g[x + 1:])                 and any(c['text'].isascii() or c['text'] in STROKE_FRAG for c in g):
            out.append((i, j))
        i = j + 1
    return out


def r4s_inline_fragments(out_lines, ref):
    """R4S：整行都是上下堆疊的筆畫碎片（如「1一1一口」），且落在同一列另一行的字間空隙內 → 依 x 插入那一行，
    讓後續的碎片群偵測能把它和右邊的部件（如「十」）視為同一個字。"""
    if not RULES['R4S'] or not ref:
        return out_lines
    drop = set()
    for B in out_lines:
        cs = B['chars']
        if B['kind'] != 'body' or B.get('no_model') or len(cs) < 2 or id(B) in drop:
            continue
        if split_clusters(B, ref) != [(0, len(cs) - 1)]:
            continue
        b = B['bbox']
        for A in out_lines:
            a = A['bbox']
            if A is B or A['kind'] != 'body' or id(A) in drop or A.get('no_model') or not (a[0] < b[0] and a[2] > b[2]):
                continue
            if min(a[3], b[3]) - max(a[1], b[1]) <= 0.5 * min(a[3] - a[1], b[3] - b[1]):
                continue
            if any(min(c['bbox'][2], b[2]) - max(c['bbox'][0], b[0]) > 3 for c in A['chars']):
                continue
            t = B['text']
            k = sum(1 for c in A['chars'] if c['bbox'][0] < b[0])  # 整組插入，保留碎片原本的上下順序
            A['chars'] = A['chars'][:k] + cs + A['chars'][k:]
            A['src'] = (A.get('src') or []) + (B.get('src') or [])
            retext(A)
            fire(A, 'R4S', f'同列的拆字碎片行「{t}」落在本行字間空隙，依 x 併入')
            drop.add(id(B))
            break
    return [l for l in out_lines if id(l) not in drop]


def r4s_mark(l, ref):
    if l['kind'] == 'header' or l.get('no_model') or not l['chars']:
        return
    cl = split_clusters(l, ref)
    if not cl:
        return
    l['cluster_ref'] = ref
    for i, j in cl:
        t = ''.join(c['text'] for c in l['chars'][i:j + 1])
        w = union([c['bbox'] for c in l['chars'][i:j + 1]])
        l['flags'].append(f'[R4S] 疑似拆字：「{t}」字框上下堆疊、合計寬 {w[2] - w[0]}≤1.1×{ref:.0f}，交模型判讀')
        l.setdefault('rules', [])
        if 'R4S' not in l['rules']:
            l['rules'].append('R4S')


STROKE_FRAG = set('一丨丿亅乙口十亻冫氵阝卩匚冂宀乛')
TITLE_PUNCT = re.compile(r'[，。；！？、「」（）：]')


TITLE_LATIN_TAIL = re.compile(r"[A-Za-z][A-Za-z0-9 '&.\-]*$")


def is_title(l, hm):
    """條目標題／大標題（短、沒有句讀標點），符合其一：
    A. 大標題：OCR 中文字框的最大字高 ≥1.3×頁面中位行高；
    B. 中文標題＋英文名：結尾是 ≥3 個字母的英文名，前面是 ≤8 字、含中文的標題（標題字的上半部被切掉時字高會偏小）。"""
    if l['kind'] == 'header' or not l['chars'] or l.get('no_model'):
        return False
    t = l['text']
    if len(t) > 40 or TITLE_PUNCT.search(t):
        return False
    cj = [c for c in l['chars'] if is_cjk(c['text'][:1]) and not c.get('inferred')]
    if not cj:
        return False
    if max(c['bbox'][3] - c['bbox'][1] for c in cj) >= 1.3 * hm:
        return True
    m = TITLE_LATIN_TAIL.search(t)
    return bool(m) and sum(ch.isalpha() for ch in m.group(0)) >= 3 and 1 <= len(t[:m.start()].strip()) <= 8 \
        and any(is_cjk(ch) for ch in t[:m.start()]) and height(l) >= 0.9 * hm


def title_char_height(l):
    """標題的一格：中文字框的最大字高與最大字寬（排除寬 >1.6×高 的合併框）取大者；上半部被切掉的字寬度仍完整。"""
    cj = [c for c in l['chars'] if is_cjk(c['text'][:1]) and not c.get('inferred')]
    if not cj:
        return height(l)
    hs = [c['bbox'][3] - c['bbox'][1] for c in cj]
    ws = [c['bbox'][2] - c['bbox'][0] for c in cj if (c['bbox'][2] - c['bbox'][0]) <= 1.6 * (c['bbox'][3] - c['bbox'][1])]
    return float(max(hs + ws))


def r16_titles(lines, geo):
    if not RULES['R16']:
        return
    for l in lines:
        if not is_title(l, geo['hm']):
            continue
        l['title'] = True
        cs = l['chars']
        out, k, changed = [], 0, []
        while k < len(cs):
            j = k
            while j < len(cs) and (cs[j]['text'] == ' ' or (len(cs[j]['text']) == 1 and cs[j]['text'].isascii() and cs[j]['text'].isalpha())):
                j += 1
            seg = [c for c in cs[k:j] if c['text'] != ' ']
            if len(seg) >= 3:
                # 字母之間的「 」字框是真正的字間空白：依此分成單字，每個單字併成一個字框（join_text 會在單字間補空白）
                words, cur = [], []
                for c in cs[k:j]:
                    if c['text'] == ' ':
                        if cur:
                            words.append(cur); cur = []
                    else:
                        cur.append(c)
                if cur:
                    words.append(cur)
                new = [{'text': ''.join(c['text'] for c in w), 'bbox': union([c['bbox'] for c in w])} for w in words]
                changed.append((join_text(cs[k:j]).strip(), join_text(new)))
                out.extend(new)
                k = j
            else:
                out.append(cs[k]); k += 1
        if changed:
            l['chars'] = out
            retext(l)
            for a, b in changed:
                fire(l, 'R16', f'標題英文名逐字分開「{a}」→「{b}」')


def r17_colon(out_lines, borders, page_pitch):
    if not RULES['R17']:
        return
    xs = set(BODY_X0)
    for l in out_lines:
        if l['kind'] == 'body' and l['chars'] and is_cjk(l['chars'][0]['text'][:1]):
            xs.add(l['chars'][0]['bbox'][0])
    for l in out_lines:
        cs = l['chars']
        if l['kind'] != 'body' or len(cs) < 2 or cs[0]['text'] not in ('：', ':', '；', ';') or not is_cjk(cs[1]['text'][:1]):
            continue
        c0, c1 = cs[0]['bbox'], cs[1]['bbox']
        ref = page_pitch or height(l)
        gap = c1[0] - c0[2]
        on_border = near_border(c0, borders, pad=10)
        at_normal = any(abs(c1[0] - x) <= 4 for x in xs)
        if gap >= 0.5 * ref and (on_border or at_normal):
            t = cs[0]['text']
            l['chars'] = cs[1:]
            retext(l)
            where = '位於框線旁' if on_border else f'下一字在正常文字起點 x={c1[0]}'
            fire(l, 'R17', f'行首「{t}」是框線誤讀（{where}），刪除')


# =====================================================================
def finalize(lines, gray, stage, prev_last=None):
    """R11 排序合併 → R10 → R3 → R1/R2 → 漏字格。postprocess 與 apply_review 共用。"""
    lines = order_and_merge(lines, RULES['R11'])
    for l in lines:
        if l['kind'] != 'header' and RULES['R10']:
            r10_width(l)
    geo = page_geometry(lines)
    if geo:
        r16_titles(lines, geo)
        if stage == 'post' and RULES['R4S']:
            for l in lines:
                r4s_mark(l, geo['pitch'])
    if RULES['R3']:
        r3_bullets(lines, gray, geo)
    if stage == 'post':
        compute_gaps(lines, geo)
    r1_r2(lines, geo, stage, gray)
    for l in lines:
        if stage == 'post':
            refresh_model_flag(l)
    for i, l in enumerate(lines):
        l['id'] = i
    return lines, geo


def process_page(data, image_path, reader_page):
    gray = np.asarray(Image.open(image_path).convert('L'))
    all_words = [w for l in data['lines'] for w in l['words']]
    borders = dotted_columns(gray, all_words, RULES['R8'])
    header_words, body = [], []
    for line in data['lines']:
        if TITLE and line['bbox'][3] <= HEADER_Y1:
            header_words += line['words']
        else:
            body.append(line)
    if RULES['R8']:
        extra = same_x_punct_borders(body)
        for e in extra:
            if not any(abs(e[0] - b[0]) < 8 for b in borders):
                borders.append(e)

    out_lines = []
    # ---- 頁首：固定書名＋頁碼 ----
    if header_words:
        hw = sorted(header_words, key=lambda w: w['bbox'][0])
        title_w = [w for w in hw if not w['text'].isdigit()]
        digit_w = [w for w in hw if w['text'].isdigit()]
        flags, chars, rules = [], [], []
        ocr_title = ''.join(w['text'] for w in title_w)
        # 預期書名，以及「剛好漏讀一個字」的各種讀法 → 漏掉的是第幾個字
        expected = {TITLE: None, **{TITLE[:k] + TITLE[k + 1:]: k for k in range(len(TITLE)) if len(TITLE) > 2}}
        if RULES['R14'] and ocr_title not in expected:
            base = next((v for v in expected if ocr_title.startswith(v)), None)
            if base and len(ocr_title) - len(base) <= 2:
                extra = ocr_title[len(base):]
                title_w = title_w[:len(title_w) - len(extra)]
                ocr_title = ''.join(w['text'] for w in title_w)
                flags.append(f'[R14] 頁碼前的雜字「{extra}」刪除（規則）'); rules.append('R14')
        chars += [{'text': w['text'], 'bbox': w['bbox']} for w in title_w]
        if ocr_title not in expected:
            flags.append('頁首書名與預期不符')
        elif expected[ocr_title] is not None and len(title_w) == len(ocr_title):
            k = expected[ocr_title]
            near = chars[k - 1 if k else 0]['bbox']
            w = near[2] - near[0]
            x0 = near[2] + 1 if k else near[0] - w - 1
            x1 = chars[k]['bbox'][0] - 1 if 0 < k < len(chars) else x0 + w
            chars.insert(k, {'text': TITLE[k], 'bbox': [x0, near[1], x1, near[3]], 'inferred': True})
            flags.append(f'頁首書名補「{TITLE[k]}」（規則）')
        page_no = str(reader_page)
        ocr_digits = ''.join(w['text'] for w in digit_w)
        if ocr_digits == page_no:
            chars += [{'text': w['text'], 'bbox': w['bbox']} for w in digit_w]
        elif page_no.startswith(ocr_digits):
            b = digit_w[0]['bbox'] if digit_w else [PAGE_NO_X1 - 9 * len(page_no), 16, PAGE_NO_X1, 28]
            chars.append({'text': page_no, 'bbox': [b[0], b[1], max(b[2], PAGE_NO_X1), b[3]], 'inferred': True})
            flags.append(f'頁碼「{ocr_digits or "無"}」依擷取頁推定為 {page_no}（印刷頁碼須抽驗）')
        else:
            chars += [{'text': w['text'], 'bbox': w['bbox']} for w in digit_w]
            flags.append(f'頁碼「{ocr_digits}」與擷取頁 {page_no} 不符，需人工')
        rule_only = all('（規則）' in f or '推定' in f for f in flags)
        out_lines.append({'kind': 'header', 'text_raw': ' '.join(w['text'] for w in hw),
                          'text': join_text(chars), 'bbox_raw': union([w['bbox'] for w in hw]),
                          'bbox': union([c['bbox'] for c in chars]), 'chars': chars, 'flags': flags, 'rules': rules,
                          'send_to_model': not rule_only})

    # ---- R12 直欄誤讀 ----
    rebuilt, used = (rebuild_vertical(body) if RULES['R12'] else ([], []))
    used_ids = {id(l) for l in used}
    body_rest = [l for l in body if id(l) not in used_ids]
    for l in rebuilt:
        l['src'] = [k for k, x in enumerate(data['lines']) if id(x) in used_ids]

    # 頁面字距與左緣
    pitches = [p for p in (line_pitch(l['words']) for l in body_rest) if p]
    page_pitch = float(np.median(pitches)) if pitches else None
    x0s = sorted(l['bbox'][0] for l in body_rest) or [50]
    left_margin = x0s[len(x0s) // 10] if len(x0s) >= 5 else x0s[0]

    for line in body_rest:
        words = [dict(w) for w in line['words']]
        t0 = ''.join(w['text'] for w in words)
        if len(t0) == 1 and ('ㄅ' <= t0 <= 'ㄯ' or t0 in ICON_LIKE):
            continue
        l = {'kind': 'body', 'text_raw': line['text'], 'bbox_raw': line['bbox'], 'chars': [], 'flags': [], 'rules': [],
             'gaps': [], 'pitch': None, 'send_to_model': False, 'src': [data['lines'].index(line)]}
        if process_words(l, words, borders, page_pitch, left_margin) is None:
            continue
        l['pitch'] = line_pitch(l['chars'])
        out_lines.append(l)
    out_lines.extend(rebuilt)
    r17_colon(out_lines, borders, page_pitch)
    out_lines = r4s_inline_fragments(out_lines, page_pitch)

    # 很小、又落在另一行範圍內的「行」：拆字碎片（舊規則）
    kept = []
    for l in out_lines:
        b = l['bbox']
        host = None
        if l['kind'] == 'body' and len(l['text']) <= 3 and not l.get('no_model'):
            for h in out_lines:
                hb = h['bbox']
                if h is l or h['kind'] != 'body' or len(h['text']) <= len(l['text']) or h.get('no_model'):
                    continue
                ix = max(0, min(b[2], hb[2]) - max(b[0], hb[0])); iy = max(0, min(b[3], hb[3]) - max(b[1], hb[1]))
                if ix * iy >= 0.6 * (b[2] - b[0]) * (b[3] - b[1]) and (b[3] - b[1]) < 0.8 * (hb[3] - hb[1]):
                    host = h; break
        if host is None:
            kept.append(l); continue
        host.setdefault('fragments', []).append({'text': l['text'], 'bbox': b})
    out_lines, geo = finalize(kept, gray, 'post')
    # 碎片位置要等 finalize 合併各行之後才換算成 text 的字元位置
    for l in out_lines:
        for f in l.get('fragments', []):
            cx = (f['bbox'][0] + f['bbox'][2]) / 2
            k = min(range(len(l['chars'])), key=lambda k: abs((l['chars'][k]['bbox'][0] + l['chars'][k]['bbox'][2]) / 2 - cx))
            f['char_index'] = char_spans(l['chars'])[k][0]
            l['flags'].append(f'疑似拆字：碎片「{f["text"]}」位於第 {f["char_index"]} 字附近')

    raw_regions = uncovered_ink(gray, [w['bbox'] for l in data['lines'] for w in l['words']]
                                + [c['bbox'] for l in out_lines for c in l['chars']], borders)
    regions, icons = [], []
    for r in raw_regions:
        w, h = r[2] - r[0], r[3] - r[1]
        beside = any(0 <= l['bbox'][0] - r[2] <= 30 and min(r[3], l['bbox'][3]) - max(r[1], l['bbox'][1]) > 0.5 * h
                     for l in out_lines)
        if w <= 48 and h <= 48 and beside:
            icons.append(r)
        else:
            regions.append(r)
    return {'borders': [list(b) for b in borders], 'lines': out_lines, 'uncovered_regions': regions, 'icon_regions': icons,
            'rules_enabled': [r for r in RULES_ALL if RULES[r]]}


def draw(image_path, result, path):
    im = Image.open(image_path).convert('RGB')
    d = ImageDraw.Draw(im)
    for l in result['lines']:
        color = (230, 120, 0) if l['send_to_model'] else (0, 160, 60)
        d.rectangle(l['bbox'], outline=color, width=2)
        for c in l['chars']:
            if c.get('inferred'):
                d.rectangle(c['bbox'], outline=(0, 90, 255), width=2)
        for g in l.get('gaps', []):
            d.line([g['x'], l['bbox'][1] - 3, g['x'], l['bbox'][3] + 3], fill=(230, 0, 0), width=3)
    for r in result['uncovered_regions']:
        d.rectangle(r, outline=(220, 0, 220), width=3)
    im.save(path)


def image_of(data, img_root=None):
    win = PureWindowsPath(data['source_path'])
    return img_root / win.parts[-3] / win.parts[-2] / win.parts[-1] if img_root else Path(data['source_path'])


def main():
    batch = Path(sys.argv[1])
    img_root = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    summary, results = [], {}
    pages = sorted((p for p in batch.glob('P*/ocr.json')), key=lambda p: int(p.parent.name[1:]))
    for ocr_path in pages:
        page = ocr_path.parent.name
        data = json.loads(ocr_path.read_text(encoding='utf8'))
        image = image_of(data, img_root)
        assert hashlib.sha256(image.read_bytes()).hexdigest() == data['source_sha256'], page
        res = process_page(data, image, data['page'])
        res.update({'page': data['page'], 'input_ocr': f'{page}/ocr.json',
                    'input_ocr_sha256': hashlib.sha256(ocr_path.read_bytes()).hexdigest(),
                    'source_sha256': data['source_sha256']})
        results[data['page']] = (page, res, image)
    # R13：目錄交叉比對（需要先看過全部頁）
    entries, order = toc_entries({k: v[1] for k, v in results.items()})
    toc_pages = sorted({pg for pg, _ in order})
    for pg, (page, res, image) in results.items():
        r13_toc(res, entries, toc_pages)
        (batch / page / 'ocr_post.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf8')
        draw(image, res, batch / page / 'overlay_post.png')
        n = len(res['lines']); m = sum(l['send_to_model'] for l in res['lines'])
        fired = {}
        for l in res['lines']:
            for r in l.get('rules', []):
                fired[r] = fired.get(r, 0) + 1
        summary.append({'page': page, 'lines': n, 'send_to_model': m, 'rules_fired': fired,
                        'uncovered_regions': len(res['uncovered_regions']), 'borders': res['borders']})
        print(page, n, 'lines,', m, 'to model,', len(res['uncovered_regions']), 'uncovered', res['borders'], fired)
    (batch / 'toc_entries.json').write_text(json.dumps({'toc_pages': toc_pages, 'entries': [t for _, t in order]},
                                                       ensure_ascii=False, indent=1), encoding='utf8')
    (batch / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding='utf8')


if __name__ == '__main__':
    main()

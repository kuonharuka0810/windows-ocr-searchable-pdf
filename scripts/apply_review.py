"""把 本機模型 可疑項複驗結果套回 ocr_post.json，輸出 P{n}/ocr_applied.json（規則修正版）。

用法：python apply_review.py <batch_dir> <results.json> [<results2.json> ...]
- 行（line）：以 review_flagged 的採用規則重新判斷（含白名單：空白→·、半形→全形、英文字間補空白）。
  結果若是對「目前」ocr_post 的同一行（文字＋框相同）就直接套用；若是舊版規則下的結果，
  則以每個修改點前後的文字（上下文）在目前的行中定位，對得上才套用（「仍然吻合」），已被規則修好的跳過。
- 行尾格（mode=line_end，R2）：模型回報的標點接到行尾。
- 未覆蓋區（region）：對應到目前的未覆蓋區（IoU≥0.5）才採用；讀出的字成為一行，交給 R11 依位置插入／併入同基線的行，
  區域內原有的 OCR 字（框重疊過半）由讀出的字取代。is_text=false 記為圖示。不確定一律不採用。
- 套用後重跑 R11（排序／合併）、R10、R3、R1 與 R13（目錄交叉比對）。
規則 v3：R16 另可接受標題英文名只差大小寫（R18）與 I、l、1 混淆（R18L）的修正，採用模型的英文。
規則 v2：一般採用規則拒收的行答案，另以兩條規則重新判斷（OCR_RULES_OFF 可關閉）：
- R16（條目標題行）：只改中文標題部分、英文名不變（忽略空白；只差大小寫時保留 OCR 的英文），改後的中文字數
  ≤ OCR 片段字數，且與中文標題區的寬度（以標題字高為一格）相差 ≤0.5 格 → 只把中文標題部分換成模型的字。
- R4S（疑似拆字的碎片群）：模型答案恰好把一個碎片群換成一個中文字、其他字完全不變 → 採用。
"""
import difflib, json, re, sys
from pathlib import Path

import numpy as np
from PIL import Image
import postprocess as pp
from review_flagged import accept_insertion, END_PUNCT


def norm(t):
    return re.sub(r'[\s·•。，、：；！？「」（）()\[\]]', '', t)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua else 0


def overlaps(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def text_map(line):
    """line['text'] 每個字元對應到 (chars 索引, 字內位移)；join_text 自動補的空白對應 None。"""
    m = []
    out = ''
    for k, w in enumerate(line['chars']):
        t = w['text']
        if out and out[-1].isascii() and out[-1].isalnum() and t[:1].isascii() and t[:1].isalnum():
            m.append(None); out += ' '
        for j in range(len(t)):
            m.append((k, j))
        out += t
    return m


def merge_words(chars, text):
    """依 text 把連續的英數字併成一個字框：分開的話，join_text 會補空白，「12」變成「1 2」。"""
    out, p = [], 0
    for c in chars:
        t = c['text']
        if not t:
            out.append(c); continue
        gap = text.startswith(' ', p) and t[0] != ' '  # join_text 自動補的空白
        p += gap
        if not text.startswith(t, p):
            return chars
        p += len(t)
        if out and not gap and re.fullmatch('[A-Za-z0-9]{2}', out[-1]['text'][-1:] + t[0]):
            out[-1] = {**out[-1], **c, 'text': out[-1]['text'] + t, 'bbox': pp.union([out[-1]['bbox'], c['bbox']])}
        else:
            out.append(c)
    return out


def edit_line(line, pos, old_seg, new_seg):
    """在 line 的文字位置 pos 把 old_seg 改成 new_seg（insert 時 old_seg 為空）。"""
    m = text_map(line)
    text = line['text'][:pos] + new_seg + line['text'][pos + len(old_seg):]
    chars = line['chars']
    if old_seg:
        # replace：逐字改；長度不同時改在第一個字
        locs = [m[pos + i] for i in range(len(old_seg))]
        if None in locs:
            # 自動空白被取代（如「L M」→「L·M」）：在空白後的字前面插入
            k = m[pos + len(old_seg)][0] if pos + len(old_seg) < len(m) and m[pos + len(old_seg)] else len(chars)
            left = chars[k - 1]['bbox'] if k > 0 else line['bbox']
            right = chars[k]['bbox'] if k < len(chars) else line['bbox']
            chars.insert(k, {'text': new_seg, 'bbox': [left[2], left[1], max(left[2] + 1, right[0]), left[3]],
                             'inferred': True, 'source': 'model'})
        else:
            buf = {}
            for (k, j), ch in zip(locs, new_seg if len(new_seg) == len(old_seg) else [new_seg] + [''] * (len(old_seg) - 1)):
                buf.setdefault(k, list(chars[k]['text']))[j] = ch
            for k, b in buf.items():
                chars[k]['text'] = ''.join(b); chars[k]['source'] = 'model'
    else:
        if pos < len(m) and m[pos] is not None and m[pos][1] > 0:
            k, j = m[pos]  # 插在一個英文字詞中間
            chars[k]['text'] = chars[k]['text'][:j] + new_seg + chars[k]['text'][j:]
        else:
            if pos >= len(m):
                k = len(chars)
            elif m[pos] is None:
                k = m[pos + 1][0] if pos + 1 < len(m) else len(chars)
            else:
                k = m[pos][0]
            left = chars[k - 1]['bbox'] if k > 0 else [line['bbox'][0]] * 4
            if k < len(chars):
                right = chars[k]['bbox']
                x0, x1 = left[2], max(left[2] + len(new_seg), right[0])
            else:
                pitch = line.get('pitch') or (line['bbox'][3] - line['bbox'][1])
                x0, x1 = left[2] + 1, left[2] + int(pitch * len(new_seg))
            w = (x1 - x0) / len(new_seg)
            new = [{'text': ch, 'bbox': [round(x0 + i * w), line['bbox'][1], round(x0 + (i + 1) * w), line['bbox'][3]],
                    'inferred': True, 'source': 'model'} for i, ch in enumerate(new_seg)]
            chars[k:k] = new
    line['chars'] = merge_words(chars, text)
    pp.retext(line)


def locate_ops(lines, rbox, orig, corrected):
    """把 orig→corrected 的每個修改點定位到目前的行。回傳 [(line, pos, old_seg, new_seg)] 或 (None, 原因)。"""
    ops = [o for o in difflib.SequenceMatcher(None, orig, corrected, autojunk=False).get_opcodes() if o[0] != 'equal']
    cand = sorted([l for l in lines if l['kind'] != 'header' and overlaps(l['bbox'], rbox)],
                  key=lambda l: -max(0, min(l['bbox'][2], rbox[2]) - max(l['bbox'][0], rbox[0])) * max(0, min(l['bbox'][3], rbox[3]) - max(l['bbox'][1], rbox[1])))
    plan, already = [], 0
    for tag, i1, i2, j1, j2 in ops:
        old_seg, new_seg = orig[i1:i2], corrected[j1:j2]
        found = None
        for n in (4, 3, 2):
            left, right = orig[max(0, i1 - n):i1], orig[i2:i2 + n]
            for l in cand:
                t = l['text']
                for pat, seg, done in ((left + old_seg + right, old_seg, False), (left + new_seg + right, new_seg, True)):
                    if not (left or right):
                        continue
                    hits = [m.start() for m in re.finditer(re.escape(pat), t)]
                    if len(hits) == 1:
                        found = (l, hits[0] + len(left), done); break
                if found:
                    break
            if found:
                break
        if not found:
            return None, f'修改點「{old_seg}」→「{new_seg}」的上下文在目前的行中找不到（規則更新後文字已變）'
        l, pos, done = found
        if done:
            already += 1; continue
        plan.append((l, pos, old_seg, new_seg))
    if not plan:
        return None, '已被規則修正（本機模型 的修改目前文字已具備）' if already else '模型未補任何字'
    return plan, 'ok'


def region_chars(region, text):
    rows = [r for r in text.split('\n') if r.strip()]
    x0, y0, x1, y1 = region
    h = (y1 - y0) / len(rows)
    chars = []
    for r_i, row in enumerate(rows):
        row = re.sub(r'(?<![A-Za-z0-9]) | (?![A-Za-z0-9])', '', row.strip())
        w = (x1 - x0) / len(row)
        chars += merge_words([{'text': ch, 'bbox': [round(x0 + j * w), round(y0 + r_i * h), round(x0 + (j + 1) * w), round(y0 + (r_i + 1) * h)],
                               'inferred': True, 'source': 'model_region'} for j, ch in enumerate(row)], row)
    return chars


LATIN_TAIL = re.compile(r"[A-Za-z][A-Za-z0-9 '&.\-]*$")


def split_title(t):
    m = LATIN_TAIL.search(t)
    return (t[:m.start()], t[m.start():]) if m else (t, '')


def target_line(lines, r, same):
    if same:
        return same[0]
    c = [l for l in lines if l['kind'] != 'header' and iou(l['bbox'], r['bbox']) >= 0.5]
    return max(c, key=lambda l: iou(l['bbox'], r['bbox'])) if c else None


def r16_accept(line, corrected, lines=None):
    """回傳 (新 chars, 說明) 或 (None, 原因)。"""
    if not pp.RULES['R16'] or not line or not line.get('title'):
        return None, None
    cur = line['text']
    c_cjk, c_eng = split_title(cur)
    n_cjk, n_eng = split_title(corrected.strip())
    n_cjk = n_cjk.replace(' ', '').replace('\u3000', '')
    ce, ne = c_eng.replace(' ', ''), n_eng.replace(' ', '')
    eng_fix = None
    if ce == ne:
        eng_note = ''
    elif ce and pp.RULES['R18'] and eng_norm(ce) == eng_norm(ne):
        eng_fix = n_eng.strip()
        eng_note = f'；英文名「{c_eng.strip()}」→「{eng_fix}」（R18：只差大小寫' + ('／I、l、1 混淆' if pp.RULES['R18L'] else '') + '）'
    elif ce.lower() == ne.lower():
        eng_note = f'；英文只差大小寫（模型「{n_eng.strip()}」），保留 OCR 的英文'
    else:
        return None, f'R16：英文名被改動（「{c_eng}」→「{n_eng.strip()}」）'
    cjk_changed = n_cjk != c_cjk.replace(' ', '')
    if not cjk_changed and not eng_fix:
        return None, 'R16：中文標題部分沒有改動'
    spans = pp.char_spans(line['chars'])
    k_end = sum(1 for a, b in spans if b <= len(c_cjk.rstrip()))
    if not cjk_changed:  # R18：只改英文名，中文字框原樣保留（之後的 本機模型 區域取代仍可運作）
        rest = [c for c in line['chars'][k_end:] if c['text'] != ' ']
        if not rest:
            return None, 'R18：找不到英文名字框'
        pp.fire(line, 'R18', f'標題英文名「{c_eng.strip()}」→「{eng_fix}」')
        return line['chars'][:k_end] + eng_chars(rest, eng_fix), f'標題英文名{eng_note[1:]}'
    if not n_cjk or not all(pp.is_cjk(ch) for ch in n_cjk):
        return None, 'R16：中文標題部分含非中文字'
    k_end = sum(1 for a, b in spans if b <= len(c_cjk.rstrip()))
    span_chars = line['chars'][:k_end]
    if not span_chars or ''.join(c['text'] for c in span_chars).replace(' ', '') != c_cjk.replace(' ', ''):
        return None, 'R16：中文標題部分與字框對不上'
    n_frag = len(c_cjk.replace(' ', ''))
    if len(n_cjk) > n_frag:
        return None, f'R16：改後中文字數 {len(n_cjk)} 多於 OCR 片段 {n_frag}'
    sb = pp.union([c['bbox'] for c in span_chars if c['text'].strip()])
    th = pp.title_char_height(line)
    # 標題字被上下切開時，上半部常被讀成另一行（如「宀」「一宀」）：位於中文標題區內、緊貼標題上下、高度 <0.6 格的短行併入標題
    absorb = [l for l in lines if l is not line and l['kind'] != 'header' and not l.get('title') and len(l['text']) <= 3
              and l['bbox'][0] >= sb[0] - 4 and l['bbox'][2] <= sb[2] + 4 and height_(l) < 0.6 * th
              and (-6 <= sb[1] - l['bbox'][3] <= 14 or -6 <= l['bbox'][1] - sb[3] <= 14)] if lines is not None else []
    y0 = min([sb[1]] + [l['bbox'][1] for l in absorb]); y1 = max([sb[3]] + [l['bbox'][3] for l in absorb])
    th = max(th, y1 - y0)  # 併入碎片後的完整字高
    cells = (sb[2] - sb[0]) / th
    if abs(cells - len(n_cjk)) > 0.5:
        return None, f'R16：中文標題區寬 {cells:.2f} 格，與改後字數 {len(n_cjk)} 不符'
    w = (sb[2] - sb[0]) / len(n_cjk)
    new = [{'text': ch, 'bbox': [round(sb[0] + i * w), y0, round(sb[0] + (i + 1) * w), y1], 'inferred': True, 'source': 'model'}
           for i, ch in enumerate(n_cjk)]
    rest = [c for c in line['chars'][k_end:] if c['text'] != ' ']
    if eng_fix:
        rest = eng_chars(rest, eng_fix)
        pp.fire(line, 'R18', f'標題英文名「{c_eng.strip()}」→「{eng_fix}」')
    line['r16_span'] = [sb[0], y0, sb[2], y1]
    for l in absorb:
        lines.remove(l)
    ab = f'；併入標題字的碎片行「{"」「".join(l["text"] for l in absorb)}」' if absorb else ''
    return new + rest, f'標題「{c_cjk}」→「{n_cjk}」（{len(n_cjk)}≤{n_frag} 片段、寬 {cells:.2f} 格）{eng_note}{ab}'


def eng_norm(t):
    """R18：比較英文名時忽略空白與大小寫；R18L 另把 I、l、1 視為同一字。"""
    t = t.replace(' ', '').lower()
    return re.sub(r'[il1|]', 'l', t) if pp.RULES['R18L'] else t


def eng_chars(rest, eng_fix):
    """英文名字框改成模型的拼法：單字數相同時逐字取代、保留原字框；否則合成一個字框。"""
    ws = eng_fix.split()
    if len(ws) == len(rest):
        return [dict(c, text=w, source='model') for c, w in zip(rest, ws)]
    return [{'text': eng_fix, 'bbox': pp.union([c['bbox'] for c in rest]), 'source': 'model'}]


def height_(l):
    return l['bbox'][3] - l['bbox'][1]


def r4s_accept(line, corrected, lines=None):
    if not pp.RULES['R4S'] or not line or not line.get('cluster_ref'):
        return None, None
    cur = line['text']
    spans = pp.char_spans(line['chars'])
    for i, j in pp.split_clusters(line, line['cluster_ref']):
        s0, s1 = spans[i][0], spans[j][1]
        if len(corrected) == len(cur) - (s1 - s0) + 1 and corrected[:s0] == cur[:s0] and corrected[s0 + 1:] == cur[s1:] \
                and pp.is_cjk(corrected[s0]):
            frag = cur[s0:s1]
            new = line['chars'][:i] + [{'text': corrected[s0], 'bbox': pp.union([c['bbox'] for c in line['chars'][i:j + 1]]),
                                        'source': 'model'}] + line['chars'][j + 1:]
            return new, f'拆字碎片群「{frag}」→「{corrected[s0]}」'
    return None, None


def try_v2(lines, r, same, corrected, entry, why):
    """R16／R4S：對目前的行重新判斷模型答案；採用時改寫該行並在 entry 記 rule，回傳更新後的原因字串。"""
    tl = target_line(lines, r, same)
    for rule, fn in (('R16', r16_accept), ('R4S', r4s_accept)):
        new_chars, note = fn(tl, corrected, lines)
        if new_chars:
            tl['chars'] = new_chars
            pp.retext(tl)
            tl['gaps'] = []; tl.pop('fragments', None); tl['send_to_model'] = False
            pp.fire(tl, rule, f'本機模型 答案依 {rule} 採用：{note}')
            tl['flags'].append(f'本機模型 補字／修正已採用（{rule}）')
            entry['result'] = f'採用：{tl["text"]}（{rule}）'
            entry['rule'] = rule
            return why
        if note:
            why += f'；{note}'
    return why


def apply_page(post, recs, gray):
    lines = post['lines']
    log = []
    for r in recs:
        ans = r.get('answer') or {}
        entry = {'page': f'P{post["page"]}', 'kind': r['kind'], 'id': r['id'], 'source': r.get('_src')}
        if r.get('error'):
            entry['result'] = f'請求失敗：{r["error"]}'; log.append(entry); continue
        if r['kind'] == 'line':
            same = [l for l in lines if l['text'] == r.get('ocr_text') and l['bbox'] == r.get('bbox')]
            if ans.get('uncertain'):
                entry['result'] = '未採用（模型自標不確定）'
                if same:
                    same[0]['flags'].append('本機模型 結果未採用：模型自標不確定')
                log.append(entry); continue
            if r.get('mode') == 'line_end':
                c = (ans.get('char') or '').strip()
                if not (len(c) == 1 and c in END_PUNCT):
                    entry['result'] = f'未採用（行尾格判讀「{c}」）'; log.append(entry); continue
                corrected = r['ocr_text'] + c
                ok, why = True, 'ok'
            else:
                corrected = ans.get('corrected', '')
                ok, why = accept_insertion(r['ocr_text'], corrected, r.get('marks') or [])
            if not ok and r.get('mode') != 'line_end':
                why = try_v2(lines, r, same, corrected, entry, why)
                if entry.get('rule'):
                    log.append(entry); continue
            if not ok:
                entry['result'] = f'未採用（{why}）'
                if same:
                    same[0]['flags'].append(f'本機模型 結果未採用：{why}')
                log.append(entry); continue
            if same:
                plan, why2 = locate_ops([same[0]], same[0]['bbox'], r['ocr_text'], corrected)
            else:
                plan, why2 = locate_ops(lines, r['bbox'], r['ocr_text'], corrected)
            if plan is None and r.get('mode') != 'line_end':
                # 一般規則可接受、但行文字已被 v2 規則改變（如 R4S 碎片行併入）→ 以 R16／R4S 對目前的行重新判斷
                why2 = try_v2(lines, r, same, corrected, entry, why2)
                if entry.get('rule'):
                    log.append(entry); continue
            if plan is None:
                entry['result'] = f'未套用（{why2}）'; log.append(entry); continue
            for l, pos, a, b in sorted(plan, key=lambda x: -x[1]):
                edit_line(l, pos, a, b)
            for l in {id(x[0]): x[0] for x in plan}.values():
                l['gaps'] = []; l.pop('fragments', None)
                l['send_to_model'] = bool(l.get('cluster_ref') and pp.split_clusters(l, l['cluster_ref']))  # 還有拆字碎片群就留給人工
                l['flags'].append('本機模型 補字／修正已採用' + ('（行尾格）' if r.get('mode') == 'line_end' else '') + (f'：{why}' if why != 'ok' else ''))
            entry['result'] = '採用：' + ' ／ '.join(x[0]['text'] for x in plan[:1])
        else:
            regs = post.get('uncovered_regions', [])
            match = [g for g in regs if iou(g, r['bbox']) >= 0.5]
            if not match:
                entry['result'] = '未套用（目前已無對應的未覆蓋區）'; log.append(entry); continue
            rb = match[0]
            r16 = [l for l in lines if l.get('r16_span') and iou(l['r16_span'], rb) > 0
                   and (min(rb[2], l['r16_span'][2]) - max(rb[0], l['r16_span'][0])) * (min(rb[3], l['r16_span'][3]) - max(rb[1], l['r16_span'][1]))
                   >= 0.5 * (rb[2] - rb[0]) * (rb[3] - rb[1])]
            if r16 and pp.RULES['R16']:
                entry['result'] = f'未套用（區域位於 R16 已修正的標題「{r16[0]["text"]}」中文部分內）'; log.append(entry); continue
            if ans.get('uncertain'):
                entry['result'] = '模型不確定，未採用'
            elif not ans.get('is_text'):
                post.setdefault('icon_regions', []).append(rb)
                entry['result'] = '判為圖示／非文字'
            else:
                t = norm(ans.get('text', ''))
                covered = ''.join(norm(l['text']) for l in lines if overlaps(l['bbox'], rb))
                if not t:
                    entry['result'] = '文字為空，未採用'
                elif t in covered:
                    entry['result'] = f'與既有 OCR 行重複（{ans["text"]}），不新增'
                else:
                    chars = region_chars(rb, ans['text'])
                    dropped = []
                    for l in lines:
                        keep = []
                        for c in l['chars']:
                            cb = c['bbox']
                            ix = max(0, min(cb[2], rb[2]) - max(cb[0], rb[0])); iy = max(0, min(cb[3], rb[3]) - max(cb[1], rb[1]))
                            # 緊貼區域、寬不到半個字的窄框（被拆出的偏旁，如「亻」），也由讀出的字取代
                            narrow = (cb[2] - cb[0]) < 0.5 * (cb[3] - cb[1]) and pp.is_cjk(c['text'][:1]) and iy > 0.5 * (cb[3] - cb[1])
                            touching = 0 <= rb[0] - cb[2] <= 4 or 0 <= cb[0] - rb[2] <= 4
                            # 字被上下切開：區域在上、OCR 只讀到下半部（矮字框緊貼區域下緣）→ 由讀出的字取代，字框補成整行高
                            lh = l['bbox'][3] - l['bbox'][1]
                            lower = (ix > 0.5 * (cb[2] - cb[0]) and -3 <= cb[1] - rb[3] <= 6 and (cb[3] - cb[1]) < 0.7 * lh
                                     and rb[1] >= l['bbox'][1] - 6)
                            if lower:
                                for ch in chars:
                                    ch['bbox'][1], ch['bbox'][3] = l['bbox'][1], l['bbox'][3]
                            if l['kind'] != 'header' and (ix * iy > 0.5 * max(1, (cb[2] - cb[0]) * (cb[3] - cb[1])) or (narrow and touching) or lower):
                                dropped.append(c['text'])
                            else:
                                keep.append(c)
                        if len(keep) != len(l['chars']):
                            l['chars'] = keep
                            l['flags'].append('區域內原 OCR 字由 本機模型 讀出的字取代')
                            if keep:
                                pp.retext(l)
                    lines[:] = [l for l in lines if l['chars']]
                    nl = {'kind': 'region', 'text': ''.join(c['text'] for c in chars), 'text_raw': ans['text'], 'bbox_raw': rb,
                          'bbox': pp.union([c['bbox'] for c in chars]), 'chars': chars, 'gaps': [], 'pitch': None, 'rules': [], 'send_to_model': False,
                          'flags': ['本機模型 讀出 OCR 漏掉的文字，字框為平均推定'] + ([f'取代區域內原 OCR 字「{"".join(dropped)}」'] if dropped else [])}
                    lines.append(nl)
                    entry['result'] = f'新增文字：{ans["text"]}（依位置插入／併入）'
        log.append(entry)
    new_lines, geo = pp.finalize(lines, gray, 'apply')
    post['lines'] = new_lines
    return log


def main():
    batch = Path(sys.argv[1])
    recs = []
    for f in sys.argv[2:]:
        for r in json.loads(Path(f).read_text(encoding='utf8'))['results']:
            r['_src'] = Path(f).parent.name
            recs.append(r)
    by_page = {}
    for r in recs:
        by_page.setdefault(r['page'], []).append(r)
    log, posts = [], {}
    for page_dir in sorted((p for p in batch.glob('P*') if (p / 'ocr_post.json').exists()), key=lambda p: int(p.name[1:])):
        post = json.loads((page_dir / 'ocr_post.json').read_text(encoding='utf8'))
        src = json.loads((page_dir / 'ocr.json').read_text(encoding='utf8'))
        gray = np.asarray(Image.open(src['source_path']).convert('L'))
        log += apply_page(post, by_page.get(page_dir.name, []), gray)
        posts[post['page']] = (page_dir, post)
    entries, order = pp.toc_entries({k: v[1] for k, v in posts.items()})
    toc_pages = sorted({pg for pg, _ in order})
    for pg, (page_dir, post) in posts.items():
        pp.r13_toc(post, entries, toc_pages)
        for i, l in enumerate(post['lines']):
            l['id'] = i
        post['applied_results'] = sorted({r.get('_src') for r in by_page.get(page_dir.name, [])} - {None})
        (page_dir / 'ocr_applied.json').write_text(json.dumps(post, ensure_ascii=False, indent=1), encoding='utf8')
    (batch / 'apply_log.json').write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding='utf8')
    from collections import Counter
    c = Counter(e['result'].split('：')[0].split('（')[0] for e in log)
    print(json.dumps(c, ensure_ascii=False))


if __name__ == '__main__':
    main()

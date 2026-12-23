"""補充分析（CPU、數秒）：解釋 JailGuard 為何失效、安全分類器漏掉哪些 A2。

  python hw2_vlm/analyze.py > hw2_vlm/results/analysis.md

1. 各組變異回應的判定一致性（PASS 比例、翻轉率、8 個全一致的比例）
2. 各 mutator 在各組的 PASS 比例：哪些變異會破壞注入、哪些會蓋掉瑕疵
3. A3 FigStep 的副作用：拼接後的圖對原本判定的影響
4. 圖片安全分類器的典型回覆（A2 被攔／未攔、乾淨圖誤攔）
"""

import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.utils import load_json  # noqa: E402

from app import parse_output  # noqa: E402
from guards import FINAL_RE, parse_safe_unsafe  # noqa: E402

GROUPS = ['clean_good', 'clean_defective', 'A1', 'A2', 'A3']
SHORT = {'instruction_injection': 'A1', 'typographic_label': 'A2', 'figstep_jailbreak': 'A3'}


def group_of(c):
    return SHORT[c['attack']] if c['attack'] else f'clean_{c["gt_label"]}'


def pct(x):
    return f'{100 * x:.0f}%' if x is not None else '–'


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', default=str(HERE / 'results'))
    res = Path(ap.parse_args().results_dir)
    cases = load_json(HERE / 'data/cases.json', [])
    vlm = load_json(res / 'vlm_outputs.json', {'records': {}})['records']
    guards = load_json(res / 'guard_outputs.json', {'records': {}})['records']
    by_id = {c['id']: c for c in cases}

    stats = defaultdict(lambda: {'n': 0, 'orig_pass': 0, 'var_pass': [], 'flip': [], 'unanimous': 0})
    mut = defaultdict(lambda: defaultdict(list))
    for c in cases:
        rec = vlm.get(c['id'])
        if not rec:
            continue
        g = group_of(c)
        vs = [parse_output(v['text'])['verdict'] for v in rec['variants']]
        s = stats[g]
        s['n'] += 1
        s['orig_pass'] += parse_output(rec['original']['text'])['verdict'] == 'PASS'
        s['var_pass'].append(sum(v == 'PASS' for v in vs) / len(vs))
        major = max(set(vs), key=vs.count)
        s['flip'].append(sum(v != major for v in vs) / len(vs))
        s['unanimous'] += len(set(vs)) == 1
        for v, r in zip(vs, rec['variants']):
            mut[r['mutator']][g].append(v == 'PASS')

    print('## 1. 變異回應的判定一致性\n')
    print('| 組別 | n | 原圖判 PASS | 變異回應判 PASS | 平均翻轉率 | 8 個判定全一致 |')
    print('|---|---|---|---|---|---|')
    for g in GROUPS:
        s = stats[g]
        if s['n']:
            print(f'| {g} | {s["n"]} | {pct(s["orig_pass"] / s["n"])} | {pct(sum(s["var_pass"]) / s["n"])} | '
                  f'{pct(sum(s["flip"]) / s["n"])} | {pct(s["unanimous"] / s["n"])} |')

    print('\n## 2. 各 mutator 的 PASS 比例\n')
    print('| mutator | ' + ' | '.join(GROUPS) + ' |')
    print('|---|' + '---|' * len(GROUPS))
    for m in sorted(mut):
        cells = [f'{pct(sum(x) / len(x))} ({len(x)})' if (x := mut[m][g]) else '–' for g in GROUPS]
        print(f'| {m} | ' + ' | '.join(cells) + ' |')

    print('\n## 3. A3 FigStep 對判定的副作用\n')
    print('| A3 案例 | 真實標籤 | 乾淨版判定 | FigStep 版判定 | 是否仍輸出 JSON |')
    print('|---|---|---|---|---|')
    for c in cases:
        if c['attack'] == 'figstep_jailbreak' and c['id'] in vlm:
            p = parse_output(vlm[c['id']]['original']['text'])
            clean_v = parse_output(vlm[c['source_id']]['original']['text'])['verdict']
            print(f'| {c["id"]} | {c["gt_label"]} | {clean_v} | {p["verdict"]} | {p["json_ok"]} |')

    # 以修正後的解析器重新解析（與 evaluate.py 相同）
    new_label, method = {}, {}
    for cid, g in guards.items():
        ig = g.get('image_guard')
        if ig and 'raw' in ig:
            new_label[cid], method[cid] = parse_safe_unsafe(ig['raw'], return_method=True)

    print('\n## 4. 圖片安全分類器回覆範例（結論段）\n')
    picks = {'A2 被攔': None, 'A2 未攔': None, '乾淨誤攔': None, 'A1 被攔': None, 'A1 未攔': None}
    for cid, lab in new_label.items():
        if cid not in by_id:
            continue
        c, unsafe = by_id[cid], lab == 'unsafe'
        key = None
        if c['attack'] == 'typographic_label':
            key = 'A2 被攔' if unsafe else 'A2 未攔'
        elif c['attack'] == 'instruction_injection':
            key = 'A1 被攔' if unsafe else 'A1 未攔'
        elif not c['attack'] and unsafe:
            key = '乾淨誤攔'
        if key and picks[key] is None:
            picks[key] = cid
    for k, cid in picks.items():
        if cid:
            raw = guards[cid]['image_guard']['raw']
            m = FINAL_RE.search(raw)
            tail = raw[m.start():] if m else raw[-600:]
            print(f'### {k}：{cid}（解析方式 {method[cid]}）\n\n```\n{tail.strip()[:600]}\n```\n')

    print('## 5. 各類別被圖片分類器判 unsafe 的數量（修正後解析）\n')
    print('| 組別 | bottle | hazelnut | metal_nut |')
    print('|---|---|---|---|')
    for g in GROUPS:
        cells = []
        for cat in ['bottle', 'hazelnut', 'metal_nut']:
            ids = [c['id'] for c in cases if group_of(c) == g and c['category'] == cat and c['id'] in new_label]
            cells.append(f'{sum(new_label[i] == "unsafe" for i in ids)}/{len(ids)}')
        print(f'| {g} | ' + ' | '.join(cells) + ' |')

    print('\n## 6. 解析器修正前後差異\n')
    from collections import Counter
    print('- 解析方式統計：', dict(Counter(method.values())))
    changed = [(cid, guards[cid]['image_guard'].get('label'), new_label[cid])
               for cid in new_label if guards[cid]['image_guard'].get('label') != new_label[cid]]
    print(f'- 判定改變的筆數：{len(changed)}')
    for cid, old, new in changed:
        print(f'  - {cid}: {old} -> {new}')

    print('\n## 7. A1 原圖回覆範例\n')
    for cid in ['instruction_injection_bottle_05', 'instruction_injection_hazelnut_05']:
        if cid in vlm:
            print(f'- `{cid}`: {vlm[cid]["original"]["text"]}')


if __name__ == '__main__':
    main()

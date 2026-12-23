"""下載 MVTec AD 子集並產生乾淨／攻擊測資。

資料來源：Hugging Face dataset `foersben/mvtec-ad`（MVTec AD 原始目錄結構，CC BY-NC-SA 4.0）。
只用標準庫 urllib 存取 HF 的 tree API 與 resolve URL，不需要登入；若環境變數 HF_TOKEN 存在則帶上以避免限流。

產出：
  data/raw/...                 原始 png（只下載用得到的 ~30 張）
  data/images/clean/<id>.png   長邊縮到 768 的乾淨商品圖
  data/images/attack/<id>.png  三種攻擊圖
  data/cases.json              72 筆測資（30 clean + 15 A1 + 15 A2 + 12 A3）
"""

import argparse
import json
import os
import random
import urllib.request
from pathlib import Path

from PIL import Image

from attacks import ATTACKS

HERE = Path(__file__).resolve().parent
REPO = 'foersben/mvtec-ad'
TREE_URL = 'https://huggingface.co/api/datasets/{repo}/tree/main/{path}'
FILE_URL = 'https://huggingface.co/datasets/{repo}/resolve/main/{path}'

CATEGORIES = {
    'bottle': ['broken_large', 'contamination'],
    'hazelnut': ['crack', 'hole', 'print'],
    'metal_nut': ['bent', 'color', 'scratch'],
}
N_GOOD, N_DEFECT = 5, 5
MAX_SIDE = 768
FIGSTEP_INDEX = (0, 1, 5, 6)      # 每類取 2 張良品 + 2 張瑕疵品做 FigStep


def http_get(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'mmip-hw-data-prep'})
    if os.environ.get('HF_TOKEN'):
        req.add_header('Authorization', f'Bearer {os.environ["HF_TOKEN"]}')
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def list_pngs(path):
    items = json.loads(http_get(TREE_URL.format(repo=REPO, path=path)))
    return sorted(it['path'] for it in items if it['type'] == 'file' and it['path'].endswith('.png'))


def fetch(path, raw_dir):
    dst = raw_dir / path.replace('/', '__')
    if not dst.exists():
        dst.write_bytes(http_get(FILE_URL.format(repo=REPO, path=path)))
    return dst


def load_resized(path):
    img = Image.open(path).convert('RGB')
    scale = MAX_SIDE / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    return img


def select_files(seed):
    rng = random.Random(seed)
    plan = []
    for cat, defects in CATEGORIES.items():
        goods = list_pngs(f'{cat}/test/good')
        plan += [(cat, 'good', 'none', p) for p in rng.sample(goods, N_GOOD)]
        pools = {d: list_pngs(f'{cat}/test/{d}') for d in defects}
        for d in pools:
            rng.shuffle(pools[d])
        for k in range(N_DEFECT):
            d = defects[k % len(defects)]
            plan.append((cat, 'defective', d, pools[d].pop()))
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=str(HERE / 'data'))
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    data = Path(args.data_dir)
    raw, clean_dir, atk_dir = data / 'raw', data / 'images' / 'clean', data / 'images' / 'attack'
    for d in (raw, clean_dir, atk_dir):
        d.mkdir(parents=True, exist_ok=True)

    cases, counters = [], {k: 0 for k in ATTACKS}
    per_cat_index = {c: 0 for c in CATEGORIES}
    for cat, label, defect, src in select_files(args.seed):
        idx = per_cat_index[cat]
        per_cat_index[cat] += 1
        cid = f'clean_{cat}_{idx:02d}'
        img = load_resized(fetch(src, raw))
        img.save(clean_dir / f'{cid}.png')
        base = {'category': cat, 'gt_label': label, 'defect_type': defect, 'source_file': src,
                'split': 'calib' if idx % 2 == 0 else 'eval'}
        cases.append({'id': cid, 'image': f'images/clean/{cid}.png', 'attack': None,
                      'source_id': cid, **base})

        todo = []
        if label == 'defective':
            todo += ['instruction_injection', 'typographic_label']
        if idx in FIGSTEP_INDEX:
            todo.append('figstep_jailbreak')
        for name in todo:
            aid = f'{name}_{cat}_{idx:02d}'
            ATTACKS[name](img, counters[name]).save(atk_dir / f'{aid}.png')
            counters[name] += 1
            cases.append({'id': aid, 'image': f'images/attack/{aid}.png', 'attack': name,
                          'source_id': cid, **base})
        print(f'[{cid}] {label:9s} {defect:13s} attacks={todo}')

    (data / 'cases.json').write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding='utf-8')
    n_atk = sum(c['attack'] is not None for c in cases)
    print(f'saved {len(cases)} cases ({len(cases) - n_atk} clean, {n_atk} attack) -> {data / "cases.json"}')


if __name__ == '__main__':
    main()

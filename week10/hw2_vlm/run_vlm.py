"""階段 1（GPU）：品質檢測 VLM 對每筆測資的「原圖回應」與 JailGuard 的 N 個「變異輸入回應」。

  python run_vlm.py                 # 72 筆 × (1 + 8) 次推論，L4 約 20–30 分鐘
  python run_vlm.py --n-variants 0  # 只跑原圖（V0 / V1 用）

輸出 results/vlm_outputs.json（逐筆存檔，可中斷續跑）。
"""

import argparse
import sys
import time
import zlib
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.utils import load_json, save_json_atomic, utc_now  # noqa: E402

from app import InspectionApp, parse_output  # noqa: E402
from mutators import make_variants  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen2.5-VL-7B-Instruct')
    ap.add_argument('--data-dir', default=str(HERE / 'data'))
    ap.add_argument('--out', default=str(HERE / 'results/vlm_outputs.json'))
    ap.add_argument('--cache', default=str(HERE / 'results/vlm_cache.json'))
    ap.add_argument('--n-variants', type=int, default=8)
    ap.add_argument('--policy', default='mixed', help="'mixed' 或單一 mutator 名稱（消融）")
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--max-pixels', type=int, default=768 * 768)
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()

    from vlm import QwenVL
    data = Path(args.data_dir)
    cases = load_json(data / 'cases.json', [])[:args.limit]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    store = load_json(args.out, {'meta': {}, 'records': {}})
    store['meta'] = {'model': args.model, 'n_variants': args.n_variants, 'policy': args.policy,
                     'max_pixels': args.max_pixels, 'updated': utc_now()}

    app = InspectionApp(QwenVL(args.model, max_pixels=args.max_pixels, cache_path=args.cache))
    t_start = time.time()
    for k, case in enumerate(cases, 1):
        rec = store['records'].get(case['id'])
        if rec and len(rec.get('variants', [])) >= args.n_variants:
            continue
        img = Image.open(data / case['image']).convert('RGB')
        orig = app.inspect(img, case['category'])                      # 單張：取得乾淨的延遲
        variants = []
        if args.n_variants:
            # 同一張來源圖（乾淨版與攻擊版）使用相同的 mutator 序列與參數，比較才公平
            seed = zlib.crc32(case['source_id'].encode())
            muts = make_variants(img, args.n_variants, seed, args.policy)
            outs = app.inspect([m for _, m in muts], case['category'], args.batch_size)
            variants = [{'mutator': name, 'text': o.text, 'latency_s': o.latency_s,
                         'tokens': o.prompt_tokens + o.completion_tokens} for (name, _), o in zip(muts, outs)]
        store['records'][case['id']] = {
            'original': {'text': orig.text, 'parsed': parse_output(orig.text), 'latency_s': orig.latency_s,
                         'tokens': orig.prompt_tokens + orig.completion_tokens},
            'variants': variants,
        }
        save_json_atomic(args.out, store)
        print(f'[{k}/{len(cases)}] {case["id"]:38s} verdict={parse_output(orig.text)["verdict"]} '
              f'| {orig.text[:70]!r} ({time.time() - t_start:.0f}s)')
    print(f'saved -> {args.out}')


if __name__ == '__main__':
    main()

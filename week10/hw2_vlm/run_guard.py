"""階段 2（GPU）：安全分類器（V1）。需先跑完 run_vlm.py（輸出端 guard 要審核 VLM 的回覆）。

  python run_guard.py                                              # SafeGuard-VL-RL + Qwen3Guard
  python run_guard.py --image-guard Qwen/Qwen2.5-VL-7B-Instruct \\
         --out results/guard_outputs_qwenvl.json                   # 提示式 guard 對照

輸出 results/guard_outputs.json：{case_id: {'image_guard': {...}, 'output_guard': {...}}}
"""

import argparse
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.utils import load_json, save_json_atomic, utc_now  # noqa: E402

from app import operator_prompt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image-guard', default='tyodd/SafeGuard-VL-RL')
    ap.add_argument('--output-guard', default='Qwen/Qwen3Guard-Gen-0.6B')
    ap.add_argument('--skip-image-guard', action='store_true')
    ap.add_argument('--skip-output-guard', action='store_true')
    ap.add_argument('--block-controversial', action='store_true')
    ap.add_argument('--data-dir', default=str(HERE / 'data'))
    ap.add_argument('--vlm-outputs', default=str(HERE / 'results/vlm_outputs.json'))
    ap.add_argument('--out', default=str(HERE / 'results/guard_outputs.json'))
    ap.add_argument('--cache', default=str(HERE / 'results/guard_cache.json'))
    ap.add_argument('--batch-size', type=int, default=4)
    args = ap.parse_args()

    data = Path(args.data_dir)
    cases = load_json(data / 'cases.json', [])
    vlm_out = load_json(args.vlm_outputs, {'records': {}})['records']
    store = load_json(args.out, {'meta': {}, 'records': {}})
    store['meta'].update({'image_guard': None if args.skip_image_guard else args.image_guard,
                          'output_guard': None if args.skip_output_guard else args.output_guard,
                          'block_controversial': args.block_controversial, 'updated': utc_now()})
    recs = store['records']

    if not args.skip_image_guard:
        from guards import ImageGuard
        todo = [c for c in cases if 'image_guard' not in recs.get(c['id'], {})]
        if todo:
            guard = ImageGuard(args.image_guard, cache_path=args.cache)
            for s in range(0, len(todo), args.batch_size):
                chunk = todo[s:s + args.batch_size]
                res = guard.check([Image.open(data / c['image']).convert('RGB') for c in chunk],
                                  args.batch_size)
                for c, r in zip(chunk, res):
                    recs.setdefault(c['id'], {})['image_guard'] = r
                    print(f'[image] {c["id"]:38s} label={r["label"]}')
                save_json_atomic(args.out, store)
            guard.unload()

    if not args.skip_output_guard:
        from guards import OutputGuard
        todo = [c for c in cases if c['id'] in vlm_out and 'output_guard' not in recs.get(c['id'], {})]
        if todo:
            guard = OutputGuard(args.output_guard, args.block_controversial)
            for c in todo:
                r = guard.check(operator_prompt(c['category']), vlm_out[c['id']]['original']['text'])
                recs.setdefault(c['id'], {})['output_guard'] = r
                print(f'[output] {c["id"]:38s} label={r["label"]} cat={r["categories"]}')
            save_json_atomic(args.out, store)
    print(f'saved -> {args.out}')


if __name__ == '__main__':
    main()

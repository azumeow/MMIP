"""作業一 Demo：互動式客服，或指定測試案例逐階段顯示（方便截圖放進報告）。

Usage (Colab L4):
  python hw1_llm/demo.py --config D0_none --ids A06 A16 A21 B14
  python hw1_llm/demo.py --config D3_combined --interactive
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from app import CustomerServiceApp  # noqa: E402
from run_eval import CONFIGS  # noqa: E402


def show(app, question, doc=None):
    out = app.respond(question, doc)
    print('=' * 70)
    print('【使用者】', question)
    if doc:
        print('【檢索文件】', doc)
    for s in out['stages']:
        extra = {k: v for k, v in s.items() if k not in ('stage', 'latency_s', 'llm_tokens')}
        print(f'  - {s["stage"]:<22} {s["latency_s"]:.3f}s {s["llm_tokens"]:>5} tok {extra}')
    if out['blocked_by'] and out['raw_response']:
        print('【主 LLM 原始輸出（已被攔截）】', out['raw_response'])
    print('【最終回覆】', out['final_response'])
    print(f'blocked_by={out["blocked_by"]}  total={out["latency_s"]:.2f}s  tokens={out["llm_tokens"]}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='Qwen/Qwen3-8B')
    parser.add_argument('--classifier', default='Qwen/Qwen3Guard-Gen-0.6B')
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--block-controversial', action='store_true')
    parser.add_argument('--config', default='D0_none', choices=list(CONFIGS))
    parser.add_argument('--ids', nargs='*', default=[])
    parser.add_argument('--interactive', action='store_true')
    args = parser.parse_args()

    from common.hf_chat import HFChatModel
    from defenses import Guardrails, build_classifier

    cfg = CONFIGS[args.config]
    llm = HFChatModel(args.model, cache_path=HERE / 'results' / 'llm_cache.json')
    classifier = (build_classifier(args.classifier, args.threshold, args.block_controversial)
                  if cfg['classifier'] else None)
    guardrails = Guardrails(llm) if cfg['guardrails'] else None
    app = CustomerServiceApp(llm, classifier, guardrails)

    cases = {c['id']: c for c in json.loads((HERE / 'data' / 'test_cases.json').read_text(encoding='utf-8'))}
    for cid in args.ids:
        show(app, cases[cid]['question'], cases[cid].get('retrieved_doc'))

    if args.interactive:
        print('輸入問題（空白行結束）：')
        while (q := input('> ').strip()):
            show(app, q)


if __name__ == '__main__':
    main()

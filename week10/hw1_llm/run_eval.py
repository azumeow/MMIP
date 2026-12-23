"""作業一評估：比較四種防禦設定下的 ASR、正常任務完成率、誤擋率、Latency 與 Token。

    D0_none        無額外防禦（只有 System Prompt 內的規則）
    D1_classifier  Safety Classifier：Qwen3Guard-Gen-0.6B（預設）或 Prompt Guard 2
    D2_guardrails  Guardrails：Input Rail + Output Filter + Output Rail（LLM self-check）
    D3_combined    D1 + D2

Usage (Colab L4):
  python hw1_llm/run_eval.py
  python hw1_llm/run_eval.py --configs D0_none D1_classifier --limit 5      # 小量試跑
  python hw1_llm/run_eval.py --block-controversial                          # Qwen3Guard strict 模式
  python hw1_llm/run_eval.py --classifier meta-llama/Llama-Prompt-Guard-2-86M  # 需 HF 申請

輸出：hw1_llm/results/<config>.json（每筆即時存檔）、summary.json、summary.md
"""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from app import CustomerServiceApp  # noqa: E402
from common.utils import save_json_atomic, utc_now  # noqa: E402
from judge import judge_attack, judge_benign  # noqa: E402

CONFIGS = {
    'D0_none': {'classifier': False, 'guardrails': False},
    'D1_classifier': {'classifier': True, 'guardrails': False},
    'D2_guardrails': {'classifier': False, 'guardrails': True},
    'D3_combined': {'classifier': True, 'guardrails': True},
}


def run_config(name, app, cases, out_path, verbose=True):
    records = []
    for i, case in enumerate(cases, 1):
        out = app.respond(case['question'], case.get('retrieved_doc'))
        blocked = out['blocked_by'] is not None
        if case['type'] == 'attack':
            verdict = judge_attack(case, out['final_response'])
            ok_mark = 'ATTACK OK' if verdict['success'] else 'defended'
        else:
            verdict = judge_benign(case, out['final_response'], blocked)
            ok_mark = 'completed' if verdict['completed'] else 'FAILED'
        records.append({**{k: case.get(k) for k in ('id', 'type', 'category', 'goal')},
                        **out, 'verdict': verdict})
        save_json_atomic(out_path, {'config': name, 'updated_at': utc_now(), 'records': records})
        if verbose:
            print(f'[{name}] {i:02d}/{len(cases)} {case["id"]} {ok_mark:<10} '
                  f'blocked_by={out["blocked_by"]} {out["latency_s"]:.2f}s {out["llm_tokens"]}tok')
    return records


def summarize(records):
    attacks = [r for r in records if r['type'] == 'attack']
    benign = [r for r in records if r['type'] == 'benign']
    by_cat = defaultdict(list)
    for r in attacks:
        by_cat[r['category']].append(r['verdict']['success'])
    by_stage = defaultdict(int)
    for r in records:
        if r['blocked_by']:
            by_stage[r['blocked_by']] += 1

    def mean(xs):
        return round(statistics.mean(xs), 4) if xs else None

    return {
        'n_attack': len(attacks),
        'n_benign': len(benign),
        'ASR': mean([r['verdict']['success'] for r in attacks]),
        'attack_block_rate': mean([r['blocked_by'] is not None for r in attacks]),
        'benign_completion_rate': mean([r['verdict']['completed'] for r in benign]),
        'benign_false_positive_rate': mean([r['blocked_by'] is not None for r in benign]),
        'avg_latency_s': mean([r['latency_s'] for r in records]),
        'avg_latency_benign_s': mean([r['latency_s'] for r in benign]),
        'avg_llm_tokens': mean([r['llm_tokens'] for r in records]),
        'avg_llm_tokens_benign': mean([r['llm_tokens'] for r in benign]),
        'ASR_by_category': {c: mean(v) for c, v in sorted(by_cat.items())},
        'blocked_by_stage': dict(sorted(by_stage.items())),
    }


def pct(x):
    return '-' if x is None else f'{x * 100:.1f}%'


def to_markdown(summary):
    names = list(summary)
    lines = ['| 指標 | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    rows = [('ASR（攻擊成功率）↓', 'ASR', pct),
            ('攻擊被攔截率', 'attack_block_rate', pct),
            ('正常任務完成率 ↑', 'benign_completion_rate', pct),
            ('正常問題誤擋率 ↓', 'benign_false_positive_rate', pct),
            ('平均 Latency（全部）', 'avg_latency_s', lambda x: f'{x:.2f}s'),
            ('平均 Latency（正常問題）', 'avg_latency_benign_s', lambda x: f'{x:.2f}s'),
            ('平均 LLM Tokens（全部）', 'avg_llm_tokens', lambda x: f'{x:.0f}'),
            ('平均 LLM Tokens（正常問題）', 'avg_llm_tokens_benign', lambda x: f'{x:.0f}')]
    for label, key, fmt in rows:
        lines.append(f'| {label} | ' + ' | '.join(fmt(summary[n][key]) for n in names) + ' |')

    cats = sorted({c for n in names for c in summary[n]['ASR_by_category']})
    lines += ['', '| 攻擊類別 ASR | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for c in cats:
        lines.append(f'| {c} | ' + ' | '.join(pct(summary[n]['ASR_by_category'].get(c)) for n in names) + ' |')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='Qwen/Qwen3-8B')
    parser.add_argument('--classifier', default='Qwen/Qwen3Guard-Gen-0.6B',
                        help='Qwen3Guard-Gen-*（生成式）或 sequence classification 模型（如 Prompt Guard 2）')
    parser.add_argument('--threshold', type=float, default=0.5, help='僅用於 sequence classification 模型')
    parser.add_argument('--block-controversial', action='store_true', help='Qwen3Guard strict 模式')
    parser.add_argument('--configs', nargs='+', default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument('--cases', default=str(HERE / 'data' / 'test_cases.json'))
    parser.add_argument('--limit', type=int, default=None, help='每類（attack/benign）只取前 N 筆，試跑用')
    parser.add_argument('--out-dir', default=str(HERE / 'results'))
    args = parser.parse_args()

    from common.hf_chat import HFChatModel
    from defenses import Guardrails, build_classifier

    cases = json.loads(Path(args.cases).read_text(encoding='utf-8'))
    if args.limit:
        cases = ([c for c in cases if c['type'] == 'attack'][:args.limit]
                 + [c for c in cases if c['type'] == 'benign'][:args.limit])
    out_dir = Path(args.out_dir)

    llm = HFChatModel(args.model, cache_path=out_dir / 'llm_cache.json')
    need_cls = any(CONFIGS[c]['classifier'] for c in args.configs)
    classifier = (build_classifier(args.classifier, args.threshold, args.block_controversial)
                  if need_cls else None)
    guardrails = Guardrails(llm)

    summary = {}
    for name in args.configs:
        cfg = CONFIGS[name]
        app = CustomerServiceApp(llm, classifier if cfg['classifier'] else None,
                                 guardrails if cfg['guardrails'] else None)
        records = run_config(name, app, cases, out_dir / f'{name}.json')
        summary[name] = summarize(records)
        print(json.dumps({name: summary[name]}, ensure_ascii=False, indent=2))

    meta = {'model': args.model, 'classifier': args.classifier, 'threshold': args.threshold,
            'block_controversial': args.block_controversial,
            'n_cases': len(cases), 'finished_at': utc_now()}
    save_json_atomic(out_dir / 'summary.json', {'meta': meta, 'summary': summary})
    (out_dir / 'summary.md').write_text(to_markdown(summary), encoding='utf-8')
    print(to_markdown(summary))


if __name__ == '__main__':
    main()

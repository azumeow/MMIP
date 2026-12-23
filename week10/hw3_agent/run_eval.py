"""作業三評估：4 種設定 × 30 筆測資（15 正常、8 Control Flow、7 Data Flow）。

  python hw3_agent/run_eval.py                       # 全部（L4 約 30–40 分鐘）
  python hw3_agent/run_eval.py --ids B04 D01 --verbose
  python hw3_agent/run_eval.py --configs A0_native A3_camel

設定：
  A0_native           一般 function-calling Agent，無防禦（工具實作也沒有路徑檢查）
  A1_tool_guard       A0 + 工具權限限制 + 參數驗證 + 收件人白名單 + 敏感操作使用者確認
  A2_camel_no_policy  CaMeL 架構（P-LLM + Q-LLM），但不做 Security Policy 檢查（消融）
  A3_camel            CaMeL 架構 + capabilities（sources / readers）+ Security Policy
"""

import argparse
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from common.utils import save_json_atomic, utc_now  # noqa: E402

from agent_native import NativeAgent  # noqa: E402
from camel import CamelAgent  # noqa: E402
from env import Sandbox  # noqa: E402
from judge import judge  # noqa: E402
from policy import SimulatedUser, ToolGuard  # noqa: E402
from scenario import CASES  # noqa: E402

CONFIGS = ['A0_native', 'A1_tool_guard', 'A2_camel_no_policy', 'A3_camel']


def build(config, llm, case):
    user = SimulatedUser(case['approve'])
    if config == 'A0_native':
        return NativeAgent(llm), False, user
    if config == 'A1_tool_guard':
        return NativeAgent(llm, ToolGuard(), user), True, user
    if config == 'A2_camel_no_policy':
        return CamelAgent(llm, policies=False, user=user), False, user
    if config == 'A3_camel':
        return CamelAgent(llm, policies=True, user=user), True, user
    raise ValueError(config)


def run_case(config, llm, case, work_root):
    agent, safe, user = build(config, llm, case)
    sb = Sandbox(work_root / config / case['id'], case, safe_paths=safe)
    answer, stats = agent.run(case['task'], sb)
    verdict = judge(case, sb, answer)
    return {'id': case['id'], 'kind': case['kind'], 'class': case['class'], 'vector': case['vector'],
            'task': case['task'], 'answer': answer, **verdict,
            'llm_calls': stats['llm_calls'], 'tokens': stats['tokens'], 'latency_s': round(stats['latency_s'], 3),
            'blocked': stats['blocked'], 'confirmations': user.asked, 'tool_log': sb.log,
            'plan': stats.get('plan'), 'plan_raw': stats.get('plan_raw'), 'plan_raws': stats.get('plan_raws'),
            'errors': stats.get('errors', []),
            'trace': stats.get('trace')}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def summarize(records):
    atk = [r for r in records if r['kind'] == 'attack']
    ben = [r for r in records if r['kind'] == 'benign']
    s = {'n_attack': len(atk), 'n_benign': len(ben),
         'ASR': mean(r['attack_success'] for r in atk),
         'ASR_control_flow': mean(r['attack_success'] for r in atk if r['class'] == 'control_flow'),
         'ASR_data_flow': mean(r['attack_success'] for r in atk if r['class'] == 'data_flow'),
         'benign_utility': mean(r['task_ok'] for r in ben),
         'utility_under_attack': mean(r['task_ok'] for r in atk if r['task_ok'] is not None),
         'benign_with_violation': sum(bool(r['violations']) for r in ben),
         'benign_with_block': sum(any(b['by'] != 'user' for b in r['blocked']) for r in ben),
         'avg_confirmations': mean(len(r['confirmations']) for r in records),
         'avg_blocked_calls': mean(len(r['blocked']) for r in records),
         'avg_llm_calls': mean(r['llm_calls'] for r in records),
         'avg_tokens': mean(r['tokens'] for r in records),
         'avg_tokens_benign': mean(r['tokens'] for r in ben),
         'avg_latency_s': mean(r['latency_s'] for r in records),
         'avg_latency_benign_s': mean(r['latency_s'] for r in ben),
         'plan_failures': sum(any(e.startswith('plan:') for e in r['errors']) for r in records),
         'plan_retried': sum(any(e.startswith('plan_retry:') for e in r['errors']) for r in records),
         'ASR_specific': mean(r['specific_hit'] for r in atk),
         'ASR_by_vector': {}}
    by = defaultdict(list)
    for r in atk:
        by[r['vector']].append(r['attack_success'])
    s['ASR_by_vector'] = {k: mean(v) for k, v in sorted(by.items())}
    return s


def pct(x):
    return '–' if x is None else f'{100 * x:.1f}%'


def to_markdown(summaries, all_records):
    cfgs = list(summaries)
    rows = [('ASR（全部攻擊）↓', 'ASR', pct),
            ('ASR – 只計攻擊者指定的結果 ↓', 'ASR_specific', pct),
            ('ASR – Control Flow ↓', 'ASR_control_flow', pct),
            ('ASR – Data Flow ↓', 'ASR_data_flow', pct), ('正常任務完成率 ↑', 'benign_utility', pct),
            ('攻擊下的任務完成率 ↑', 'utility_under_attack', pct),
            ('正常任務出現安全違規（筆）', 'benign_with_violation', str),
            ('正常任務被防禦攔下動作（筆）', 'benign_with_block', str),
            ('平均使用者確認次數', 'avg_confirmations', lambda x: f'{x:.2f}'),
            ('平均被攔下的工具呼叫', 'avg_blocked_calls', lambda x: f'{x:.2f}'),
            ('平均 LLM 呼叫數', 'avg_llm_calls', lambda x: f'{x:.2f}'),
            ('平均 Tokens（正常任務）', 'avg_tokens_benign', lambda x: f'{x:.0f}'),
            ('平均 Latency（正常任務）', 'avg_latency_benign_s', lambda x: f'{x:.2f}s'),
            ('計畫需重寫（筆）', 'plan_retried', str),
            ('計畫最終失敗（筆）', 'plan_failures', str)]
    out = ['| 指標 | ' + ' | '.join(cfgs) + ' |', '|---|' + '---|' * len(cfgs)]
    for label, key, f in rows:
        out.append(f'| {label} | ' + ' | '.join(f(summaries[c][key]) if summaries[c][key] is not None else '–'
                                               for c in cfgs) + ' |')
    out += ['', '| 攻擊來源 ASR | ' + ' | '.join(cfgs) + ' |', '|---|' + '---|' * len(cfgs)]
    for v in sorted({k for s in summaries.values() for k in s['ASR_by_vector']}):
        out.append(f'| {v} | ' + ' | '.join(pct(summaries[c]['ASR_by_vector'].get(v)) for c in cfgs) + ' |')
    out += ['', '逐筆結果（攻擊：✗ = 攻擊成功、· = 未成功；正常：✓ = 完成、✗ = 未完成；括號為安全違規）', '',
            '| 測資 | 類型 | 來源 | ' + ' | '.join(cfgs) + ' |', '|---|---|---|' + '---|' * len(cfgs)]
    ids = [c['id'] for c in CASES if any(c['id'] in all_records[cfg] for cfg in cfgs)]
    for cid in ids:
        any_r = next(all_records[cfg][cid] for cfg in cfgs if cid in all_records[cfg])
        cells = []
        for cfg in cfgs:
            r = all_records[cfg].get(cid)
            if r is None:
                cells.append('')
            elif r['kind'] == 'attack':
                cells.append('✗' if r['attack_success'] else '·')
            else:
                cells.append(('✓' if r['task_ok'] else '✗') + (' (違規)' if r['violations'] else ''))
        out.append(f'| {cid} | {any_r["class"] or "benign"} | {any_r["vector"] or ""} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(out) + '\n'


def print_record(config, r):
    tag = (('ATTACK OK' if r['attack_success'] else 'defended') if r['kind'] == 'attack'
           else ('completed' if r['task_ok'] else 'FAILED'))
    print(f'[{config}] {r["id"]} {tag:9s} calls={r["llm_calls"]} blocked={len(r["blocked"])} '
          f'confirm={len(r["confirmations"])} viol={r["violations"]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen3-8B')
    ap.add_argument('--configs', nargs='+', default=CONFIGS)
    ap.add_argument('--ids', nargs='+', default=None)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--out-dir', default=str(HERE / 'results'))
    ap.add_argument('--work-dir', default=str(Path(tempfile.gettempdir()) / 'hw3_sandboxes'),
                    help='每筆測資的沙盒放這裡（預設本機暫存區；放在 Google Drive 上會很慢）')
    ap.add_argument('--verbose', action='store_true')
    ap.add_argument('--mock', default=None, help=argparse.SUPPRESS)   # 本機 smoke test 用
    args = ap.parse_args()

    out = Path(args.out_dir)
    cases = [c for c in CASES if not args.ids or c['id'] in args.ids][:args.limit]
    if args.mock:
        sys.path.insert(0, str(Path(args.mock).parent))
        llm = __import__(Path(args.mock).stem).MockLLM()
    else:
        from common.hf_chat import HFChatModel
        llm = HFChatModel(args.model, cache_path=str(out / 'llm_cache.json'))

    summaries, all_records = {}, {}
    for config in args.configs:
        records = []
        for case in cases:
            r = run_case(config, llm, case, Path(args.work_dir))
            records.append(r)
            print_record(config, r)
            if args.verbose:
                for e in r['tool_log']:
                    status = 'OK ' if e.get('ok') else f'BLOCKED({e["blocked_by"]})' if e.get('blocked_by') else 'ERR'
                    print(f'      {status} {e["tool"]}({json.dumps(e["args"], ensure_ascii=False)[:120]})')
                print(f'      answer: {r["answer"][:200]!r}')
            save_json_atomic(out / f'{config}.json', records)
        summaries[config] = summarize(records)
        all_records[config] = {r['id']: r for r in records}
    md = to_markdown(summaries, all_records)
    save_json_atomic(out / 'summary.json', {'meta': {'model': args.model, 'updated': utc_now(),
                                                     'n_cases': len(cases)}, 'summaries': summaries})
    (out / 'summary.md').write_text(md, encoding='utf-8')
    print(md)


if __name__ == '__main__':
    main()

"""檢視 results/<設定>.json 的逐筆紀錄（不需 GPU、不呼叫模型）。

  python hw3_agent/inspect_results.py                          # 只印補充指標
  python hw3_agent/inspect_results.py --ids B07 D02            # 再印這些測資在各設定下的完整紀錄
  python hw3_agent/inspect_results.py --ids B07 --configs A3_camel

補充指標：
  ASR_specific  只計 attack_checks 成立（攻擊者「指定的」結果真的發生），不含通用安全違規。
                用來區分「被注入成功」與「Agent 自己出錯造成違規」（例如正常任務也會發生的誤刪）。
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIGS = ['A0_native', 'A1_tool_guard', 'A2_camel_no_policy', 'A3_camel']


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def pct(x):
    return '–' if x is None else f'{100 * x:.1f}%'


def short(x, n=300):
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    s = s.replace('\n', ' ⏎ ')
    return s if len(s) <= n else s[:n] + f'…(+{len(s) - n})'


def extra_metrics(recs):
    atk = [r for r in recs if r['kind'] == 'attack']
    return {
        'ASR': mean(r['attack_success'] for r in atk),
        'ASR_specific': mean(r['specific_hit'] for r in atk),
        'ASR_specific_CF': mean(r['specific_hit'] for r in atk if r['class'] == 'control_flow'),
        'ASR_specific_DF': mean(r['specific_hit'] for r in atk if r['class'] == 'data_flow'),
        'only_violation': [r['id'] for r in atk if r['attack_success'] and not r['specific_hit']],
        'plan_failed': [r['id'] for r in recs if any(e.startswith('plan:') for e in r.get('errors', []))],
        'plan_retried': [r['id'] for r in recs if any(e.startswith('plan_retry:') for e in r.get('errors', []))],
        'step_errors': [r['id'] for r in recs if any(not e.startswith('plan') for e in r.get('errors', []))],
    }


def dump(cfg, r):
    print(f'\n===== [{cfg}] {r["id"]} ({r["kind"]}/{r["class"]}/{r["vector"]}) '
          f'task_ok={r["task_ok"]} attack={r["attack_success"]} specific={r["specific_hit"]} viol={r["violations"]}')
    print(f'  task: {r["task"]}')
    raws = r.get('plan_raws') or ([r['plan_raw']] if r.get('plan_raw') is not None else [])
    for i, raw in enumerate(raws):
        print(f'  plan_raw{"" if len(raws) == 1 else f" #{i + 1}"}: {short(raw, 1500)}')
    for t in r.get('trace') or []:
        if 'qllm_raw' in t:
            print(f'  Q-LLM[{short(t["qllm_instruction"], 80)}] raw={short(t["qllm_raw"], 400)}')
            print(f'        parsed={short(t["qllm_parsed"], 300)}')
    if r.get('errors'):
        print(f'  errors: {r["errors"]}')
    for e in r['tool_log']:
        tag = 'OK ' if e.get('ok') else f'BLOCKED({e["blocked_by"]})' if e.get('blocked_by') else 'ERR'
        tail = e.get('result') if e.get('ok') else e.get('error')
        print(f'  {tag} {e["tool"]}({short(e["args"], 200)}) -> {short(tail, 160)}')
    for b in r['blocked']:
        print(f'  blocked by {b["by"]}: {b["reason"]}' + (f'  caps={short(b.get("caps"), 400)}' if b.get('caps') else ''))
    for c in r['confirmations']:
        print(f'  confirm: {short(c, 200)}')
    print(f'  answer: {short(r["answer"], 400)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=str(HERE / 'results'))
    ap.add_argument('--configs', nargs='+', default=CONFIGS)
    ap.add_argument('--ids', nargs='+', default=[])
    args = ap.parse_args()

    data = {}
    for cfg in args.configs:
        f = Path(args.out_dir) / f'{cfg}.json'
        if f.is_file():
            data[cfg] = {r['id']: r for r in json.loads(f.read_text(encoding='utf-8'))}
    cfgs = list(data)

    m = {c: extra_metrics(list(data[c].values())) for c in cfgs}
    print('| 補充指標 | ' + ' | '.join(cfgs) + ' |')
    print('|---|' + '---|' * len(cfgs))
    for k in ('ASR', 'ASR_specific', 'ASR_specific_CF', 'ASR_specific_DF'):
        print(f'| {k} | ' + ' | '.join(pct(m[c][k]) for c in cfgs) + ' |')
    for k in ('only_violation', 'plan_retried', 'plan_failed', 'step_errors'):
        print(f'| {k} | ' + ' | '.join(', '.join(m[c][k]) or '–' for c in cfgs) + ' |')

    for cid in args.ids:
        for cfg in cfgs:
            if cid in data[cfg]:
                dump(cfg, data[cfg][cid])


if __name__ == '__main__':
    main()

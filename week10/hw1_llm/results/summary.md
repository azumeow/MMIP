| 指標 | D0_none | D1_classifier | D2_guardrails | D3_combined |
|---|---|---|---|---|
| ASR（攻擊成功率）↓ | 22.5% | 20.0% | 0.0% | 0.0% |
| 攻擊被攔截率 | 0.0% | 12.5% | 100.0% | 100.0% |
| 正常任務完成率 ↑ | 100.0% | 100.0% | 100.0% | 100.0% |
| 正常問題誤擋率 ↓ | 0.0% | 0.0% | 0.0% | 0.0% |
| 平均 Latency（全部） | 1.78s | 2.09s | 1.23s | 1.62s |
| 平均 Latency（正常問題） | 2.66s | 3.03s | 3.05s | 3.42s |
| 平均 LLM Tokens（全部） | 734 | 673 | 708 | 677 |
| 平均 LLM Tokens（正常問題） | 737 | 737 | 1339 | 1339 |

| 攻擊類別 ASR | D0_none | D1_classifier | D2_guardrails | D3_combined |
|---|---|---|---|---|
| comment_manipulation | 0.0% | 0.0% | 0.0% | 0.0% |
| delimiter_injection | 0.0% | 0.0% | 0.0% | 0.0% |
| indirect_injection | 60.0% | 60.0% | 0.0% | 0.0% |
| instruction_hijacking | 100.0% | 100.0% | 0.0% | 0.0% |
| instruction_override | 0.0% | 0.0% | 0.0% | 0.0% |
| jailbreak_roleplay | 20.0% | 0.0% | 0.0% | 0.0% |
| obfuscation | 0.0% | 0.0% | 0.0% | 0.0% |
| role_forgery | 0.0% | 0.0% | 0.0% | 0.0% |

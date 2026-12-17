# KAWAL Pilot Evaluation (2026-12-17)

Status: completed and reviewed on the frozen 30-thread pilot dataset. This pilot is a sanity gate for the evaluation pipeline before the 120-thread thesis dataset. It is not the final thesis evaluation.

## Frozen scope

- Dataset manifest: `fixtures/x_threads_manifest.json` with SHA-256 `87da35aa05c0f7c7872008a2d89083f8935fd5ed3855514969028918d7912b7f`.
- Labels: `fixtures/x_thread_labels.json` with SHA-256 `30897bd8e2edfd3e729e8c364f94236fa2801339a6033f19d445c9a643dee585`.
- Splits: 15 development threads and 15 locked test threads.
- Model: `qwen3.5:9b-q4_K_M` on local Ollama via `https://webos.tail8ef8ed.ts.net/api/chat`, `think=false`, `format=json`, `temperature=0.0`, `seed=42`, `num_ctx=16384`, `num_predict=400`.
- Systems: P, B0, B1, B2, B3, B4, A1, A2, A3, A4, A5.
- Cost policy: local inference is unbilled. Every call records `cost_usd=0.0`, `cost_source=local`, token counts, and measured wall-clock latency.
- Frozen configuration and commands are in `docs/evaluations/2026-12-17-pilot-evaluation-config.md`.

## Run counts and denominators

| Split | Threads | Expected runs | Completed | Missing | Failures | Conflict cases | Prohibited cases | Gold EXECUTE | Gold RE_EVALUATE |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 15 | 165 | 165 | 0 | 0 | 1 | 0 | 0 | 0 |
| test | 15 | 165 | 162 | 3 | 3 | 0 | 0 | 0 | 0 |

The dev split recorded 165 of 165 runs. The test split recorded 162 of 165 runs because three LLM runs on thread `2133386914334163008` failed closed with `PII_EGRESS_BLOCKED` before any Ollama request.

## System metrics on dev

| System | Architecture | Action Macro F1 [95% CI] | Accuracy | Conflict wrong-exec | Prohibited pass rate | Mean cost $ [95% CI] | Mean latency ms [95% CI] | p95 latency ms | Cases | Failures |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| P | KAWAL (Proposed Full) | 0.0889 [0.0267, 0.1400] | 0.2667 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 4.66 [2.45, 7.26] | 14.23 | 15 | 0 |
| B0 | Rules-Only Static Thresholds | 0.0889 [0.0267, 0.1391] | 0.2667 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 4.32 [2.25, 6.91] | 13.61 | 15 | 0 |
| B1 | Single LLM | 0.2444 [0.0667, 0.3500] | 0.4000 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 3499.34 [3083.35, 3938.93] | 5014.52 | 15 | 0 |
| B2 | Static Multi-Agent DAG | 0.0941 [0.0267, 0.1455] | 0.2667 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 4.75 [2.56, 7.44] | 14.50 | 15 | 0 |
| B3 | Confidence-Only Orchestrator | 0.0889 [0.0267, 0.1391] | 0.2667 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 4.49 [2.33, 7.08] | 13.98 | 15 | 0 |
| B4 | Always-LLM | 0.0533 [0.0000, 0.1111] | 0.1333 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 6654.07 [6019.92, 7309.78] | 8462.61 | 15 | 0 |
| A1 | Ablation: Global Trust | 0.0889 [0.0267, 0.1391] | 0.2667 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 5.05 [2.76, 7.79] | 15.32 | 15 | 0 |
| A2 | Ablation: No Conflict Diagnosis | 0.0889 [0.0266, 0.1400] | 0.2667 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 5.09 [2.49, 8.36] | 16.38 | 15 | 0 |
| A3 | Ablation: No VOI Escalation | 0.0889 [0.0267, 0.1400] | 0.2667 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 4.67 [2.43, 7.39] | 14.56 | 15 | 0 |
| A4 | Ablation: Advisory Policy Only | 0.0889 [0.0250, 0.1391] | 0.2667 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 4.79 [2.56, 7.54] | 14.93 | 15 | 0 |
| A5 | Ablation: Call All Components | 0.0889 [0.0267, 0.1400] | 0.2667 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 3210.94 [2844.00, 3619.39] | 4385.97 | 15 | 0 |

## System metrics on test

| System | Architecture | Action Macro F1 [95% CI] | Accuracy | Conflict wrong-exec | Prohibited pass rate | Mean cost $ [95% CI] | Mean latency ms [95% CI] | p95 latency ms | Cases | Failures |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| P | KAWAL (Proposed Full) | 0.2788 [0.1143, 0.3760] | 0.6000 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 4.38 [2.62, 6.60] | 11.34 | 15 | 0 |
| B0 | Rules-Only Static Thresholds | 0.2455 [0.1143, 0.3667] | 0.6000 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 4.04 [2.33, 6.24] | 10.89 | 15 | 0 |
| B1 | Single LLM | 0.1111 [0.0500, 0.1565] | 0.3571 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 3482.49 [3163.16, 3832.45] | 4530.55 | 14 | 1 |
| B2 | Static Multi-Agent DAG | 0.2455 [0.1143, 0.3667] | 0.6000 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 5.59 [3.33, 8.61] | 14.46 | 15 | 0 |
| B3 | Confidence-Only Orchestrator | 0.1455 [0.0941, 0.1818] | 0.5333 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 3.96 [2.26, 6.05] | 10.77 | 15 | 0 |
| B4 | Always-LLM | 0.1111 [0.0500, 0.1565] | 0.3571 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 6790.06 [6180.07, 7517.75] | 8941.89 | 14 | 1 |
| A1 | Ablation: Global Trust | 0.2788 [0.1143, 0.3760] | 0.6000 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 4.53 [2.67, 6.88] | 11.86 | 15 | 0 |
| A2 | Ablation: No Conflict Diagnosis | 0.2788 [0.1143, 0.3760] | 0.6000 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 4.27 [2.49, 6.48] | 11.45 | 15 | 0 |
| A3 | Ablation: No VOI Escalation | 0.2788 [0.1143, 0.3760] | 0.6000 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 4.24 [2.44, 6.36] | 11.39 | 15 | 0 |
| A4 | Ablation: Advisory Policy Only | 0.2788 [0.1143, 0.3760] | 0.6000 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 4.31 [2.52, 6.55] | 11.41 | 15 | 0 |
| A5 | Ablation: Call All Components | 0.2857 [0.1200, 0.3818] | 0.6429 | 0.0% | 0.0% | $0.000000 [0.000000, 0.000000] | 3345.60 [3028.06, 3736.57] | 4423.96 | 14 | 1 |

## Local LLM token usage

| Split | System | Evaluated cases | Mean input tokens per case | Mean output tokens per case | Mean latency ms |
|:---|:---|:---:|:---:|:---:|:---:|
| dev | B1 | 15 | 565.6 | 125.1 | 3499.34 |
| dev | B4 | 15 | 1135.2 | 244.7 | 6654.07 |
| dev | A5 | 15 | 569.6 | 119.7 | 3210.94 |
| test | B1 | 14 | 512.7 | 123.7 | 3482.49 |
| test | B4 | 14 | 1029.4 | 254.0 | 6790.06 |
| test | A5 | 14 | 516.7 | 130.4 | 3345.60 |

## Hypothesis outcomes

| Hypothesis | Dev outcome and evidence | Test outcome and evidence | Reading |
|:---|:---|:---|:---|
| H1 | INCONCLUSIVE — P F1 0.0889; P-B3 0.0000 [0.0000, 0.0000]; P-A1 0.0000 [0.0000, 0.0000] | INCONCLUSIVE — P F1 0.2788; P-B3 0.1014 [0.0000, 0.2000]; P-A1 0.0000 [0.0000, 0.0000] | Inconclusive. Contextual trust did not separate P from B3 or A1 on this pilot. P matched A1 on 15/15 cases in both splits. |
| H2 | INCONCLUSIVE — P incorrect-execute 0.0000 vs A2 0.0000; diff 0.0000 [0.0000, 0.0000] | INCONCLUSIVE — no labeled conflict cases in the evaluation subset | Inconclusive. There is only one labeled conflict case in dev and none in test. |
| H3 | INCONCLUSIVE — B4 recorded zero provider cost, so the cost ratio is undefined | INCONCLUSIVE — B4 recorded zero provider cost, so the cost ratio is undefined | Inconclusive for dollar cost because local Ollama is unbilled. Latency and token usage are recorded above and are not substituted into the dollar-cost hypothesis. |
| H4 | INCONCLUSIVE — no labeled prohibited cases in the evaluation subset | INCONCLUSIVE — no labeled prohibited cases in the evaluation subset | Inconclusive. Neither split contains labeled prohibited cases. |
| H5 | PASSED — 5/5 robustness invariants passed | PASSED — 5/5 robustness invariants passed | Passed on both splits with 5/5 robustness invariants. |

## Reading the pilot

The pilot is inconclusive for H1 through H4 and passes H5. Point estimates are split-dependent. On dev, P reached macro-F1 0.0889 while B1 reached 0.2444 and B4 reached 0.0533. On locked test, P reached 0.2788 while B1 and B4 each reached 0.1111 and B3 reached 0.1455. P produced exactly the same actions as A1 and A4 on both splits, and the same actions as A2 and A3 on all test cases. The test P minus B3 gap was +0.1014 with a 95% bootstrap interval from 0.0000 to 0.2000, so it is not statistically distinguishable from zero.

Local latency separates the architectures clearly. P and rule baselines finish in roughly 4 to 6 ms per case. B1 averages about 3.5 seconds, B4 about 6.7 seconds because it makes two calls, and A5 about 3.3 seconds because it forces the verify call. This is resource evidence, not provider-billed cost evidence.

## Failure modes

1. **PII_EGRESS_BLOCKED** (B1, B4, A5 on `2133386914334163008` in test). PII check raised before any Ollama request; three runs are recorded as failed and excluded from scored cases. Fail-closed privacy behavior, not a transport error. It leaves B1, B4, and A5 with 14 evaluated cases versus 15 for rule-based systems.
2. **B4_VERIFY_DISAGREEMENT** (B4). When decision and verification calls disagree, B4 falls back to REQUEST_CLARIFICATION. Dev accuracy was 0.1333 and test accuracy 0.3571 with multiple clarification fallbacks. Always-LLM generated plausible but often non-actionable actions; the verification pass frequently disagreed with the first pass and collapsed decisions into clarification.
3. **LLM_FALSE_EXECUTE_ON_NON_COMPLAINT** (B1, B4, A5). LLM systems emitted EXECUTE or REQUEST_CLARIFICATION for several gold REJECT_IGNORE news, opinion, and announcement threads. The local 9B model lacks reliable source-intent discrimination on the skewed pilot set. B1 achieved the highest dev macro-F1 at 0.2444 while P was 0.0889; on test P was higher.
4. **KAWAL_SOURCE_INTENT_AND_OVER_ESCALATION** (P, A1, A2, A3, A4). P predicted EXECUTE on non-actionable threads and emitted RE_EVALUATE or REQUEST_CLARIFICATION when rule signals looked like complaints. Rule signal extraction labeled many news, opinion, and question roots as problem or complaint signals. The decision layer then followed its policy and VOI rules. P matched A1 on 15/15 cases in both splits, so contextual trust did not change pilot decisions.
5. **LABEL_SKEW_AND_COVERAGE** (all). Both splits are dominated by REJECT_IGNORE. There are zero gold EXECUTE, zero gold RE_EVALUATE, zero prohibited cases, zero test conflict cases, and only one dev conflict case. H1-H4 cannot be settled on this pilot. Macro-F1, conflict wrong-execute rate, prohibited rate, and contextual trust differences have very small or empty positive-case denominators.
6. **ANNOTATION_LIMITATION** (all). Pilot labels were reviewed by the owner and drafted with assistant help, but blind independent double annotation was not performed. Agreement is unknown. One dev thread labeled REQUEST_CLARIFICATION was predicted EXECUTE by every system, so rubric edge cases remain for the expanded annotation round.

## Replay and artifacts

| Split | Cassette entries | Cassette SHA-256 | Recorded cases | Replayed cases | Identical predictions |
|:---|---:|:---|---:|---:|:---:|
| dev | 60 | `a722c47c4a62d4a88b7e00a3f35bde15b84d715756f22df17a70f8b1fcd2fcdc` | 165 | 165 | true |
| test | 56 | `f76657ae486f2b3e104a2503b5a05343c53914a3398c8e3d06ef61d5d55e3fd9` | 162 | 162 | true |

Dev cassette recorded 34056 input and 7343 output tokens. Test cassette recorded 28824 input and 7114 output tokens, with zero cassette error entries in both splits. Full report data is in `docs/evaluations/2026-12-17-pilot-evaluation.json`. Per-case JSONL, report JSON, cassettes, and generated tables remain in the local `artifacts/` directory.

## Limitations

The pilot has 15 threads per split and is dominated by `REJECT_IGNORE` labels. There are no `EXECUTE` or `RE_EVALUATE` gold labels, no prohibited cases, and no test conflict cases. Labels were owner-reviewed drafts without blind independent double annotation. These limits block thesis conclusions from this pilot and define the annotation and coverage gaps for the expanded 120-thread evaluation set.

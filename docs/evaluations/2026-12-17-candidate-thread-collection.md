# KAWAL Candidate Thread Collection (2026-12-17)

Status: collected for the expanded main evaluation pool; annotation pending.
Frozen pilot dataset is unchanged.

## Collection

- Collector: `scripts/collect_eval_threads.py` with expanded citizen-oriented query bank.
- Output: `fixtures/x_threads_candidates/` (30 `SourceThread` snapshots).
- Manifest: `fixtures/x_threads_candidates_manifest.json`.
- Excluded existing pilot ids with `--exclude-manifest fixtures/x_threads_manifest.json`.
- Collection errors: 0.
- Overlap with frozen pilot: 0 thread ids.

## Dataset properties

- Categories represented: all 12 query category hints.
- Threads with replies: 14.
- Threads with media metadata: 17.
- Threads with hashtags: 7.
- Threads with parsed post dates: 30.
- Post counts range from 1 to 50.

## Exploratory rule-pipeline predictions

These are predictions from `ThreadSignalExtractor`, not gold labels:

| Predicted mode | Count |
|---|---:|
| `EXECUTE` | 9 |
| `RE_EVALUATE` | 1 |
| `REQUEST_CLARIFICATION` | 6 |
| `ESCALATE_TO_HUMAN` | 3 |
| `REJECT_IGNORE` | 11 |

Predicted source intents: 17 `CITIZEN_COMPLAINT`, 11 `UNKNOWN`, 2 `NEWS_REPORT`.

## Next step

Review the candidate thread content, decide which threads join the locked main
evaluation set, then annotate them with `docs/annotation-rubric.md`, including
independent double annotation for at least 20 percent of the final set.

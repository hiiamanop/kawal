# KAWAL Candidate Thread Collection (2026-12-17)

Status: collected; annotations reviewed and approved by owner.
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


## Draft annotations

Reviewed labels are stored in `fixtures/x_threads_candidates_labels.json` with
status `reviewed` and annotator ids `assistant-draft` and `owner-review`. They
validate against `GoldLabel` and cover all 12 categories.

| Gold action | Count |
|---|---:|
| `REJECT_IGNORE` | 22 |
| `EXECUTE` | 4 |
| `REQUEST_CLARIFICATION` | 3 |
| `ESCALATE_TO_HUMAN` | 1 |
| `RE_EVALUATE` | 0 |

Gold source intents: 8 `CITIZEN_COMPLAINT`, 10 `NEWS_REPORT`, 4 `OPINION`,
3 `QUESTION`, 4 `ANNOUNCEMENT`, 1 `UNKNOWN`.

The owner reviewed and approved these candidate labels. The expanded queries
produced four actionable `EXECUTE` candidates and one high-risk
`ESCALATE_TO_HUMAN` candidate, unlike the frozen pilot. Several returns are old
or off-topic posts, including outside-Bandung public works and noise; they are
labeled as reject and should be excluded or managed when the main evaluation set
is frozen.

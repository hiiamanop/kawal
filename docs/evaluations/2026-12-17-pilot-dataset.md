# KAWAL Pilot Thread Dataset (2026-12-17)

Status: reviewed and approved by owner; pilot split frozen. Independent blind double annotation was not performed and is recorded as a limitation.

## Collection

- Source: Agent-Reach 1.6.2 live X search and thread reader.
- Collector: `scripts/collect_eval_threads.py`.
- Manifest: `fixtures/x_threads_manifest.json`.
- Snapshots: `fixtures/x_threads/` with 30 `SourceThread` JSON files.
- Queries: default query bank covering 12 categories, with up to 2 threads per query.
- Collection errors: 0.

## Category hints from queries

| Category hint | Threads |
|---|---:|
| CIVIL_ADMIN | 2 |
| CLEAN_WATER | 2 |
| DRAINAGE_FLOOD | 4 |
| EDUCATION | 2 |
| FIRE_RESCUE | 2 |
| HEALTH_SERVICE | 2 |
| PARKS_HOUSING | 2 |
| PUBLIC_ORDER | 2 |
| ROAD | 4 |
| SOCIAL_AFFAIRS | 2 |
| TRANSPORTATION | 2 |
| WASTE | 4 |

Total threads: 30. All 12 category hints are represented.

## Manifest validation

- Every manifest entry has a matching file and SHA-256 hash.
- Every snapshot replays with `ReplayXThreadSource`.
- Threads with more than one post: 24.
- Threads with media metadata: 24.
- Threads with hashtags: 12.
- Threads with parsed post dates: 30.
- Post counts range from 1 to 50.

## Limitations

- `category_hint` comes from the search query, not from human annotation.
- The search results include news, official, opinion, and complaint posts; the
  rubric requires annotators to label source intent and action from thread
  content only.
- Some threads are long reply chains; annotators must read the frozen snapshot,
  not external context.
- The sample is a convenience pilot, not a representative sample of X traffic or
  Bandung complaints.

## Draft label distribution

Labels are stored in `fixtures/x_thread_labels.json` with status `reviewed` and
annotator ids `assistant-draft` and `owner-review`. They validate against
`GoldLabel` and cover all 12 categories.

| Gold action | Count |
|---|---:|
| `REJECT_IGNORE` | 26 |
| `REQUEST_CLARIFICATION` | 2 |
| `ESCALATE_TO_HUMAN` | 2 |
| `EXECUTE` | 0 |
| `RE_EVALUATE` | 0 |

The frozen pilot split is 15 development and 15 locked test threads. Coverage gaps:
the collected search results are dominated by news, official announcements, and
opinion posts, so there are no clear `EXECUTE` or `RE_EVALUATE` examples in this
pilot. The owner reviewed and approved these labels. Independent blind double
annotation was not performed, which is a documented limitation, and the search
query bank must be expanded before the main evaluation set is collected.

## Next step

Owner review is complete; split is frozen. Independent blind double annotation
remains a documented limitation to address on the main evaluation set.

Worksheet: `docs/evaluations/2026-12-17-pilot-annotation-worksheet.md`.
Draft labels: `fixtures/x_thread_labels.json`.

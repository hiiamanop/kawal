# KAWAL Pilot Thread Dataset (2026-12-17)

Status: collection complete; annotation pending (`P1.5` not complete).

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

## Next step

Annotate all 30 threads with `docs/annotation-rubric.md`, double-annotate at
least 20 percent independently, freeze 15 development and 15 locked test ids,
and validate the resulting labels with `GoldLabel`.

Worksheet: `docs/evaluations/2026-12-17-pilot-annotation-worksheet.md`.

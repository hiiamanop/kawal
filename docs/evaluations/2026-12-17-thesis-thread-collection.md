# KAWAL Thesis Thread Collection (2026-12-17)

Status: in progress. Collected 21 of 90 additional threads before X returned
`RATE_LIMITED`. The existing 30 pilot threads and 30 candidate threads are
unchanged.

## Collection setup

- Collector: `scripts/collect_eval_threads.py --query-bank thesis`.
- Query bank: 72 unique queries, six per category in round-robin order.
- Output directory: `fixtures/x_threads_thesis/`.
- Manifest: `fixtures/x_threads_thesis_manifest.json`.
- Excluded manifests: `fixtures/x_threads_manifest.json` and
  `fixtures/x_threads_candidates_manifest.json`.
- Default Agent-Reach delays were used. No rate limit bypass was attempted.

## Current results

- New valid threads: 21.
- Total unique threads across pilot, candidates, and new collection: 81.
- Overlap with pilot and candidates: 0 thread ids.
- Queries that produced new threads: 9.
- Threads with replies: 17.
- Threads with hashtags: 1.
- Post count range: 1 to 50.
- Hash validation, `SourceThread` replay validation, and manifest replay checks:
  all pass.

Category hints from queries so far:

| Category hint | Threads |
|---|---:|
| CIVIL_ADMIN | 2 |
| CLEAN_WATER | 3 |
| DRAINAGE_FLOOD | 2 |
| FIRE_RESCUE | 2 |
| HEALTH_SERVICE | 2 |
| PUBLIC_ORDER | 2 |
| ROAD | 4 |
| TRANSPORTATION | 2 |
| WASTE | 2 |

EDUCATION, PARKS_HOUSING, and SOCIAL_AFFAIRS had not been reached before the
rate limit stopped new additions.

## Rate limit event

After thread 21, Agent-Reach reported `RATE_LIMITED` with message `HTTP 429:
TweetDetail fetch failed, rate-limited by Twitter (session quota); retry after
cooldown (typically 15-30 min)`. Subsequent search calls in the same run also
returned `RATE_LIMITED`. The run stopped and preserved all 21 valid snapshots.

Collector improvements made during this run:

- The manifest is persisted after every thread so interrupted runs are
  resumable.
- Per-thread progress is printed to stderr.
- `--exclude-manifest` is repeatable, so both existing manifests are excluded
  without a temporary combined file.

## Next step

Resume the same command after the X cooldown to reach 90 additional threads.
No labels have been drafted for these 21 threads yet. Annotation and independent
double annotation remain after collection completes.

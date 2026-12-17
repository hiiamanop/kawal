# KAWAL Thesis Thread Collection (2026-12-17)

Status: paused for X cooldown. Active new collection contains 3 recent, unique,
relevant threads after removing 18 old or off-topic results from the first
partial run. Existing 30 pilot threads and 30 candidate threads are unchanged.

## Active outputs

- Output directory: `fixtures/x_threads_thesis/`.
- Manifest: `fixtures/x_threads_thesis_manifest.json`.
- Query bank: `--query-bank thesis`, 72 unique queries, six per category in
  round-robin order.
- Excluded manifests: `fixtures/x_threads_manifest.json` and
  `fixtures/x_threads_candidates_manifest.json`.
- Total unique threads across pilot, candidates, and new collection: 63.

## Cleanup of the first partial run

The first run collected 21 threads without recency filtering. Review found
2014-2021 posts, Jakarta threads, duplicate content, and off-topic hits. After
applying the new rules, 18 threads were removed and 3 recent relevant threads
were kept:

- `2132491666879914137` DRAINAGE_FLOOD
- `2133446280634618169` DRAINAGE_FLOOD
- `2133453488030146601` FIRE_RESCUE

## Effective collection rules now implemented

- X search operators are appended by default for the thesis bank:
  `since:YYYY-MM-DD lang:id -filter:retweets`. The default lookback is 30 days.
- Search results are filtered before spending a thread-detail request. A result
  must be recent, mention Bandung, Cimahi, Jabar, or Jawa Barat, and match a
  keyword for its category hint.
- Duplicate prevention uses two keys: canonical root `thread_id` and
  `content_sha256` over normalized root text plus author handle. Existing
  manifest and excluded-manifest content fingerprints are loaded before
  collection.
- The collector stops immediately on `RATE_LIMITED` instead of retrying across
  every remaining query.
- Summary counters include `filtered_out`, `skipped_duplicate_content`, and
  `rate_limited`.
- Extra collector search delay defaults to zero for CLI runs because Agent-Reach
  already enforces a 10-second browser search interval internally. Thread delay
  remains 2 seconds.

## Rate limit state

Agent-Reach recorded the first `RATE_LIMITED` at `2026-12-17T06:50:43Z` and
enforces a 3600-second local cooldown, so the channel was blocked until
`2026-12-17T07:50:43Z` or 14:50:43 WIB. A single manual check at 14:33 WIB was
rejected by that cooldown. No bypass was attempted.

A retry at 14:55 WIB with the recency-filtered query bank failed immediately on
the first search with `HTTP 429: SearchTimeline fetch failed — rate-limited by
Twitter (session quota)`. It collected 0 new threads, refreshed the cooldown
timestamp to `2026-12-17T07:55:48Z`, and left the 3 active threads unchanged.
Agent-Reach local cooldown now runs until 15:55:48 WIB. No automatic retry was
scheduled.

## Next attempt

Wait until the X session quota recovers, then retry the same command manually:

```bash
.venv/bin/python scripts/collect_eval_threads.py \
  --out fixtures/x_threads_thesis \
  --manifest fixtures/x_threads_thesis_manifest.json \
  --max-threads 90 \
  --search-limit 20 \
  --threads-per-query 3 \
  --exclude-manifest fixtures/x_threads_manifest.json \
  --exclude-manifest fixtures/x_threads_candidates_manifest.json \
  --query-bank thesis \
  --since 2026-11-17
```

If rate limiting happens again, stop and keep partial results. The pending
annotation worksheet for the 3 active threads is
`docs/evaluations/2026-12-17-thesis-annotation-worksheet.md`. Owner review is
complete and the 3 labels are stored in
`fixtures/x_threads_thesis_labels.json`.

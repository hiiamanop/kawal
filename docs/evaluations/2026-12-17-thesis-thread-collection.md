# KAWAL Thesis Thread Collection (2026-12-17)

Status: paused again for X rate limit. Active new collection is empty after owner
review rejected the first 3 threads as non-complaints. Existing 30 pilot threads
and 30 candidate threads are unchanged.

## Active outputs

- Output directory: `fixtures/x_threads_thesis/`.
- Manifest: `fixtures/x_threads_thesis_manifest.json`.
- Query bank: `--query-bank thesis`, 72 unique queries, six per category in
  round-robin order.
- Excluded manifests: `fixtures/x_threads_manifest.json` and
  `fixtures/x_threads_candidates_manifest.json`.
- Total unique threads across pilot and candidates remains 60.

## First 3 threads rejected

The first three collected threads were reviewed and rejected as non-complaints:

- `2132491666879914137` was a flood report/discussion post with political
  replies, not a citizen request for action.
- `2133446280634618169` was an opinion about Bandung flooding and the Lembang
  fault.
- `2133453488030146601` was a personal remark about rain and sidewalks.

The labels file and worksheet for those threads were removed. The active new
manifest was reset to empty.

## Effective collection rules now implemented

- X search operators are appended by default for the thesis bank:
  `since:YYYY-MM-DD lang:id -filter:retweets`. The default lookback is 30 days.
- Search results are filtered before spending a thread-detail request. A result
  must be recent, mention Bandung, Cimahi, Jabar, or Jawa Barat, match a keyword
  for its category hint, and contain a complaint/request cue such as `lapor`,
  `tolong`, `mohon`, `min`, `kapan`, `perbaiki`, `pemkot`, or `dinas`.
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

The initial `RATE_LIMITED` at `2026-12-17T06:50:43Z` was followed by another
`HTTP 429: SearchTimeline fetch failed` on retry at
`2026-12-17T07:55:48Z`.

A third manual attempt ran at `2026-12-17T11:42:05Z` (18:42 WIB) after the
local cooldown expired. The first query,
`lapor jalan rusak bandung since:2026-11-17 lang:id -filter:retweets`, still
returned `HTTP 429: SearchTimeline fetch failed — rate-limited by Twitter
(session quota)`. The collector stopped immediately before collecting any
thread, with `new_threads: 0`, `rate_limited: true`, and the active manifest
unchanged and empty.

Agent-Reach recorded the new local cooldown at `2026-12-17T11:42:05Z` for 3600
seconds, ending at `12:42:05Z` (`19:42:05` WIB). No automatic retry is
scheduled. The remaining 60-thread target is still blocked because X session
quota has not recovered.

## Next attempt

Wait until after `19:42:05` WIB and run the filtered collection manually only
after explicit confirmation:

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

If rate limiting happens again, stop and keep partial results.

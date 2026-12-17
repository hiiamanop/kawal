# Sources and Agent-Reach

KAWAL uses [Agent-Reach](https://github.com/Panniantong/Agent-Reach) as its
read-only source discovery layer. Agent-Reach is the "eyes" that finds public
complaint posts across platforms. KAWAL does not scrape platforms itself and
does not post, reply, or send messages through Agent-Reach.

## Install

Install from the GitHub release bundle, not from PyPI. Confirm the installed
version prints JSON.

```bash
uv tool install https://github.com/Panniantong/Agent-Reach/releases/latest/download/agent-reach.zip
agent-reach setup
agent-reach version
```

Check available channels and their status.

```bash
agent-reach channels
agent-reach doctor --text
```

Login-gated channels such as X/Twitter, Facebook, and Instagram require the
user to log in through Agent-Reach's own browser. KAWAL never logs in for the
user and never asks for credentials. See the upstream install and session
guides for login steps.

## How KAWAL uses it

Three adapters wrap the same CLI envelope `{schema_version, ok, items, error}`:

- `services/intake/social_reach.py` is the multi-channel collector. It searches
  configured channels and queries and can persist normalized posts into the
  `social_media_posts` table created by
  `infra/migrations/013_m9_social_media_posts.sql`.
- `services/harness/sources.py` contains `AgentReachXSource` for live harness
  batches and `ReplayXSource` for committed post fixtures.
- `services/harness/sources.py` also contains `AgentReachXThreadSource` and
  `ReplayXThreadSource`. They return a `SourceThread` containing the root post,
  replies, quoted post references, hashtags, and media URLs. The harness analyzes
  the combined thread context as one unit.

All adapters are read-only and never write to the source platform.

## Find sources

Dry run the collector without a database:

```bash
python scripts/run_social_collector.py --dry-run \
  --channels twitter \
  --query "jalan rusak bandung" \
  --limit 5
```

Persist results to PostgreSQL:

```bash
python scripts/run_social_collector.py \
  --channels twitter,facebook,instagram \
  --query "banjir bandung" \
  --limit 10
```

Run the harness directly on live X search results:

```bash
python scripts/run_harness_x_batch.py \
  --live-source \
  --query "jalan rusak bandung" \
  --limit 5 \
  --save-fixtures fixtures/x_posts
```

Read one thread with its replies, quotes, hashtags, and media as a single
analysis unit:

```bash
python scripts/run_harness_x_batch.py \
  --thread-target "https://x.com/<author>/status/<id>" \
  --out runs/thread
```

Use `--thread-fixture path/to/thread.json` to replay a recorded `SourceThread`
snapshot without a live session.

Configuration lives in `.env` and falls back to `agent-reach` on `PATH` or
`~/.local/bin/agent-reach`:

- `KAWAL_AGENT_REACH_BIN` optional binary path
- `KAWAL_AGENT_REACH_TIMEOUT_SECONDS` per-invocation timeout
- `KAWAL_SOCIAL_CHANNELS` comma-separated channels for the collector
- `KAWAL_SOCIAL_QUERIES` comma-separated default queries

## Thread as the analysis unit

A complaint is read from one thread, not from a sequence of separately timed
events. `SourceThread.context_text()` opens with the root post, includes every
reply returned by Agent-Reach, humanizes hashtag terms into the context, and
keeps media URLs and quoted post references attached to the thread metadata.

```bash
agent-reach twitter thread "https://x.com/<author>/status/<id>"
```

## Replay boundary

Live discovery depends on Agent-Reach sessions and upstream platforms. Recorded
fixtures under `fixtures/x_posts/` and recorded `SourceThread` snapshots are the
reproducible input for CI and thesis evaluation. Use live mode to find and
capture sources, then run analysis and evaluation against committed fixtures so
results can be replayed without an active session.

## Error handling

Agent-Reach failures are structured. KAWAL surfaces the upstream code and hint
rather than retrying blindly:

- `NEED_SETUP` means the CLI or a channel dependency is missing.
- `NEED_LOGIN` means the user must log in through Agent-Reach.
- `UPSTREAM_BROKEN`, `TIMEOUT`, `RATE_LIMITED`, and `PLATFORM_BLOCKED` are
  reported to the operator without switching accounts or bypassing controls.

## Collect evaluation threads

Collect 30 frozen thread snapshots for the pilot dataset:

```bash
python scripts/collect_eval_threads.py \
  --max-threads 30 \
  --search-delay-seconds 10 \
  --thread-delay-seconds 1 \
  --threads-per-query 2
```

The collector writes `SourceThread` snapshots to `fixtures/x_threads/` and
updates `fixtures/x_threads_manifest.json` with provenance and SHA-256 hashes.
It skips existing thread ids, records per-query errors without crashing, and is
the only supported live path for evaluation dataset collection.

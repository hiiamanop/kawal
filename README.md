# KAWAL

KAWAL is a research prototype for processing Indonesian citizen complaints with
auditable, multi-agent decisions. Agent-Reach is the read-only source discovery
layer that finds public complaint posts. Recorded fixtures are the reproducible
input for analysis and evaluation.

The project scope and evidence contract are fixed in
[docs/DIRECTION.md](docs/DIRECTION.md).

The repository is not production software. It does not create real government
tickets, send replies to citizens, or replace human review.

## Status

| Area | State |
|---|---|
| Source discovery | Agent-Reach CLI adapters for multi-channel collection and live X search |
| Harness X | M1 through M8 implemented; recorded fixtures drive evaluation |
| Monitor console | Local FastAPI and SQLite UI for scans, trust decisions, and forwarding drafts |
| Decision and reliability components | Unit-tested decision, trust, conflict, policy, simulator, and reliability modules |
| Thread context | SourceThread model and Agent-Reach X thread reader for root post, replies, quotes, hashtags, and media |
| Production readiness | Not production-ready |

## Source flow

```text
Agent-Reach search or read (live discovery, read-only)
  -> AgentReachClient or AgentReachXSource
  -> normalized post and optional social_media_posts persistence
  -> saved fixture
  -> ReplayXSource
  -> harness analysis and evaluation

Agent-Reach twitter thread <post URL or id>
  -> AgentReachXThreadSource
  -> SourceThread with root post, replies, quotes, hashtags, and media
  -> context_text() as one analysis unit
  -> harness analysis and evaluation
```

Agent-Reach is installed from its GitHub release and configured outside KAWAL.
See [docs/sources.md](docs/sources.md) for installation, login channels,
collector usage, and error handling.

## What the X harness does

```text
recorded X post or thread context
  -> ReplayXSource or ReplayXThreadSource
  -> deterministic Triage / Extraction / Verifier
  -> source-intent and location guards
  -> trust decision
       ACCEPTED only when agents agree and guards pass
       NEEDS_REVIEW on disagreement or missing evidence
       REJECTED for non-actionable or non-citizen content
  -> FileRunSink trace, case, cost, and cache provenance
```

The LLM path follows the same orchestrator contract:

```text
LLM Triage -> rule or LLM Extraction -> LLM Verifier -> rule or LLM Arbiter
```

The trust rules are deliberately conservative:

- Triage and Verifier disagreement always becomes `NEEDS_REVIEW`.
- The Arbiter explains a conflict; it never authorizes `ACCEPTED`.
- A complaint must have a `SPECIFIC` location to be accepted.
- News, opinions, questions, and announcements are not actionable complaints.
- LLM output is validated against Pydantic schemas before it reaches a case.
- LLM calls retry once on empty or invalid output and record the attempt count.
- Prompt injection and PII are blocked before remote egress.

## Semantic cache (M6)

M6 adds a versioned cache for accepted analyses:

- exact hash lookup;
- pgvector HNSW lookup for high-confidence semantic matches;
- in-memory store for offline tests;
- source, location, category, evidence, and version guards on every reuse;
- cache provenance in runs and batch summaries;
- cost, hit-rate, and false-reuse metrics.

Only accepted, rule-consistent, PII-free cases are cached. A cache hit still runs
current deterministic Triage, Extraction, and Verifier guards. If any guard
fails, the full pipeline runs.

The live 18-post evaluation produced 2 exact hits, 0 false reuse, and reduced LLM
calls from 36 to 32. A duplicate stream that keeps the 15 non-complaints produced
6 exact hits out of 24 posts and reduced LLM calls from 48 to 36. A five-scenario
sweep with base IndoBERT using CLS pooling found thresholds 0.80 through 0.92
give perfect precision and recall; 0.95 lost one paraphrase. See
[docs/evaluations/2026-11-26-harness-x-m6-cache.md](docs/evaluations/2026-11-26-harness-x-m6-cache.md).

## Monitor console

The harness monitor console is a local FastAPI and SQLite UI for scanning X
complaints, inspecting trust decisions, and preparing department forwarding
drafts.

```bash
python scripts/run_monitor.py --port 8088
```

It binds to `127.0.0.1` by default. Forwarding is human-in-the-loop: the console
creates local Markdown and JSON drafts and never sends them automatically. Live
scans need an authenticated Agent-Reach X session; replay scans use committed
fixtures.

## Repository layout

```text
kawal/
├── contracts/              Pydantic request, result, and case schemas
├── docs/                   design notes, milestone docs, evaluations, source guide
├── fixtures/               recorded X posts and ground-truth labels
├── infra/migrations/       PostgreSQL migrations, including pgvector
├── policies/               OPA policy bundle and data
├── scripts/                harness runners, collectors, scoring, research helpers
├── services/harness/       X harness agents, orchestrator, cache, sinks
├── services/monitor/       harness monitor console and local store
├── services/intake/        Agent-Reach clients and generic message connectors
├── services/core/          decision, trust, conflict, policy, gateway, orchestration
├── services/evaluation/    evaluation runner, statistics, robustness, stress checks
├── services/simulator/     idempotent ticket simulator
├── services/reliability/   retries, circuit breaker, DLQ, reconciliation
├── services/intelligence/  chunking, NER parsing, calibration, retrieval, cache
├── tests/                  core, research, and integration tests
├── docker-compose.yml      PostgreSQL/pgvector, Redpanda, OPA, simulator
└── requirements*.txt       runtime, dev, ML, and simulator dependencies
```

## Quickstart

### Prerequisites

- Linux, macOS, or WSL2
- Python 3.11 or newer
- Docker or Podman with Compose for the optional infrastructure services
- Agent-Reach for live source discovery, installed from GitHub as described in
  [docs/sources.md](docs/sources.md)

### Install

```bash
git clone https://github.com/hiiamanop/kawal.git
cd kawal
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

Install `requirements-ml.txt` only if you need the local model stack:

```bash
pip install -r requirements-ml.txt
```

### Configuration

Core tests run without a `.env` file or an API key. The scripts unset provider
keys so a local `.env` cannot turn CI into a live-model run.

For live local LLM evaluation and source collection:

```bash
cp .env.example .env
```

Set `KAWAL_OLLAMA_BASE_URL` and `KAWAL_OLLAMA_MODEL` for the local Ollama
server. Thread evaluation uses the native `/api/chat` endpoint with
`think=false` and records local unbilled cost separately from token usage.
OpenRouter variables remain only for the legacy harness agents. Never commit
`.env`.

Run the frozen thread evaluation on a split with:

```bash
python scripts/evaluate_thesis.py --split dev \
  --ollama-base-url "$KAWAL_OLLAMA_BASE_URL" \
  --ollama-model "$KAWAL_OLLAMA_MODEL"
```

## Discover sources with Agent-Reach

Dry run the multi-channel collector:

```bash
python scripts/run_social_collector.py --dry-run \
  --channels twitter \
  --query "jalan rusak bandung" \
  --limit 5
```

Capture live X results as fixtures through the harness batch runner:

```bash
python scripts/run_harness_x_batch.py \
  --live-source \
  --query "jalan rusak bandung" \
  --limit 5 \
  --save-fixtures fixtures/x_posts
```

Full setup and channel notes are in [docs/sources.md](docs/sources.md).

## Run the X harness

Rule-only single post:

```bash
python scripts/run_harness_x.py \
  --fixture fixtures/x_posts/x_mgt_radio_2026159892885832085.json \
  --out runs/demo
```

Batch over recorded posts:

```bash
python scripts/run_harness_x_batch.py \
  --fixture fixtures/x_posts \
  --limit 18 \
  --out runs/batch
```

Rule versus LLM comparison:

```bash
python scripts/compare_harness_agents.py \
  --fixture fixtures/x_posts \
  --limit 18 \
  --model tencent/hy4-flash \
  --input-price-per-million 0.035 \
  --output-price-per-million 0.1405 \
  --out runs/compare \
  --no-reasoning
```

Score a comparison against ground-truth labels:

```bash
python scripts/score_harness_comparison.py \
  --comparison runs/compare/comparison-<id>/comparison.json \
  --labels fixtures/x_labels.json
```

Record or replay an LLM cassette:

```bash
# record
python scripts/compare_harness_agents.py ... --cassette runs/cassette.json

# replay without an API key
python scripts/compare_harness_agents.py ... \
  --cassette runs/cassette.json \
  --replay-cassette
```

Evaluate the semantic cache:

```bash
python scripts/evaluate_harness_cache.py \
  --fixture fixtures/x_posts \
  --labels fixtures/x_labels.json \
  --out runs/m6 \
  --analysis-version harness-x-m6-v1 \
  --cache-store memory \
  --cache-namespace m6-eval \
  --cache-reset \
  --passes 2 \
  --inner rule
```

Use `--inner llm` for the live LLM path. Use `--cache-store postgres` with
`--cache-dsn` for pgvector. The compose Postgres image is
`docker.io/pgvector/pgvector:pg16`; run migration
`infra/migrations/014_m6_harness_semantic_cache.sql` before a Postgres evaluation.

Recorded fixtures are the reproducible path. Live discovery depends on the local
Agent-Reach session and the upstream platform.

## Read a thread as one context

Replay a recorded thread snapshot containing a root post, replies, hashtags,
and media references:

```bash
python scripts/run_harness_x_batch.py \
  --thread-fixture path/to/thread.json \
  --out runs/thread
```

Read a live X thread through Agent-Reach instead:

```bash
python scripts/run_harness_x_batch.py \
  --thread-target "https://x.com/<author>/status/<id>" \
  --out runs/thread-live
```

`SourceThread.context_text()` joins every post in the thread, puts the root
post first, and includes hashtag terms so the analysis receives the full
complaint context as one unit. Thread metadata remains available in the post
`raw` payload for provenance.

## Test

Core, offline lane:

```bash
bash scripts/ci.sh
```

Research and integration lane:

```bash
bash scripts/research_ci.sh
```

[tests/quarantine.txt](tests/quarantine.txt) is empty. Missing Postgres, M3, and
thesis artifacts produce skips. See [docs/testing.md](docs/testing.md) for lane
details.

## Earlier research components

The repository keeps earlier message-based research components for M1-M5:
decision pipeline, transactional outbox, clarification state machine, policy
gateway, simulator, and reliability tests. They use an offline connector and an
in-memory outbound connector. No live inbound or outbound messaging channel is
configured.

These components are not connected to Agent-Reach source discovery. The current
end-to-end evaluation target remains the harness path from recorded source posts
or thread context through analysis and monitor review.

## Documentation

- [Direction contract](docs/DIRECTION.md)
- [Annotation rubric](docs/annotation-rubric.md)
- [Sources and Agent-Reach](docs/sources.md)
- [Harness X M6](docs/harness-x-m6.md)
- [Testing lanes and quarantine](docs/testing.md)
- [M6 design](docs/superpowers/specs/2026-11-26-harness-x-m6-semantic-cache-design.md)
- [M6 implementation plan](docs/superpowers/plans/2026-11-26-harness-x-m6-semantic-cache.md)
- [Security policy](docs/SECURITY.md)
- [Evaluation artifacts](docs/evaluations/)

## License

No license file is tracked in this checkout. Add a license before
redistributing the code outside this repository.

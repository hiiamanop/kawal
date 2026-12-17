# KAWAL Thesis Alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** Active plan, created 2026-12-17

**Goal:** Make KAWAL a defensible thesis artifact whose central claim is the orchestration decision layer, evaluated honestly on real Indonesian public-complaint threads discovered through Agent-Reach.

**Thesis claim:** A trust- and policy-aware decision layer that combines contextual reliability, conflict diagnosis, value-of-information escalation, and deterministic policy gates produces better action quality, safety, and resource efficiency than simpler baselines on public-complaint threads.

**Architecture:** One `SourceThread` is one complaint context. Agent-Reach finds and reads the thread. Analysis agents produce structured signals. The KAWAL decision layer turns those signals into one of five actions with a trace. Execution goes to the simulator, a clarification draft, a human-review record, or no side effect. Evaluation runs real systems on raw thread inputs and compares predictions against frozen gold labels kept outside every system.

**Tech Stack:** Python 3.12, Pydantic, FastAPI, Agent-Reach CLI, OpenRouter for optional LLM baselines, existing simulator and reliability modules, pytest.

**Direction docs:** `docs/KAWAL.md`, `docs/PRD.md`, `docs/sources.md`, `docs/research-novelty-gap-analysis.md`.

## Current Baseline

Already completed before this plan starts:

- [x] WhatsApp/OpenWA and timed message-arrival assembly removed.
- [x] `SourceThread`, `ThreadPost`, hashtag expansion, `AgentReachXThreadSource`, and `ReplayXThreadSource` implemented.
- [x] Agent-Reach 1.6.2 installed, X session verified live, and thread reading verified with real X data.
- [x] Core tests: `741 passed, 14 skipped, 83 deselected`.
- [x] Research tests: `51 passed, 32 skipped, 755 deselected`.

Known defects that this plan must fix:

- `services/evaluation/systems.py` reads gold fields as inputs and hardcodes costs and latency.
- `services/evaluation/runner.py` generates templated cases whose labels determine outcomes.
- `docs/thesis_tables.md` and `scripts/evaluate_thesis.py` present simulated results as thesis tables.
- `services/core/decision.py` has four modes while the thesis specifies five modes including `ESCALATE_TO_HUMAN`.
- Trust, conflict diagnosis, VOI, policy, and execution exist mostly as isolated components and are not integrated into the active thread path.
- The current X fixtures are 27 single posts, not a labeled thread evaluation dataset.

## Global Constraints

- One unit of analysis is one `SourceThread`. Do not reintroduce timed message arrival, debounce windows, late evidence, or multi-bubble assembly.
- Systems may never receive gold labels or fields derived from gold labels. Gold labels live in a separate type used only by the scorer.
- Costs and latency must be measured from actual execution. Rule-only systems may record zero provider cost, but no synthetic constants are allowed.
- Baselines and ablations must run real code through the same raw thread input contract as the proposed system.
- Core CI must stay offline and deterministic. Live Agent-Reach and LLM calls run only through explicit scripts or recorded cassettes.
- No automatic government tickets, citizen replies, or outbound messages. Forwarding and clarification remain local drafts.
- Until Task 4.3 is complete, do not expand the monitor UI, start new cache optimization, train new models, or revive the legacy conversation pipeline.
- Every task ends with its targeted tests and the relevant CI lane passing.
- English for code, tests, and documentation. Indonesian for owner-facing explanation.

## Review Focus

- A system prediction must be identical when gold labels are changed or removed.
- Every reported number must be traceable to a per-case run artifact and a frozen manifest.
- The proposed system and every baseline must consume the same thread snapshot and see the same tools and budgets.
- Clarification and human escalation must not create external side effects.
- The five decision modes must be reachable and documented consistently in code, PRD, and thesis.

---

## Phase 0 — Freeze Direction and Baseline

### Task 0.1: Write the one-page direction contract

**Files:**
- Create: `docs/DIRECTION.md`
- Modify: `README.md`
- Check: `docs/KAWAL.md`, `docs/PRD.md`

**Steps:**
- [x] State the thesis object in one paragraph: the decision layer, not the classifier or monitor UI.
- [x] State the source path: Agent-Reach discovers and reads an X thread; `ReplayXThreadSource` replays frozen snapshots.
- [x] State the five decision modes: `EXECUTE`, `RE_EVALUATE`, `REQUEST_CLARIFICATION`, `ESCALATE_TO_HUMAN`, `REJECT_IGNORE`.
- [x] State the evaluation unit and the hard rule that gold labels are never system inputs.
- [x] List explicit non-goals: production government integration, outbound messaging, new UI expansion, model training before evaluation works.
- [x] Link `docs/DIRECTION.md` from `README.md`.

**Acceptance:** One page answers what KAWAL is, what evidence the thesis needs, and what work is explicitly out of scope.

### Task 0.2: Commit the current structural reset as the baseline

**Files:**
- Review all modified and deleted files under `services/`, `contracts/`, `scripts/`, `tests/`, and `docs/`.

**Steps:**
- [x] Run `bash scripts/ci.sh` and `bash scripts/research_ci.sh`.
- [x] Review `git status` and exclude personal files such as the thesis PDF and teaching slides unless intentionally tracked.
- [x] Commit the Agent-Reach and thread-context reset as one coherent commit.
- [x] Record the commit hash and test counts in `TODO.md`.

**Baseline record:** commit `97fde8088aa7ec7a026e2c98a2c48f5bd5ce84e4`; core `741 passed, 14 skipped, 83 deselected`; research `51 passed, 32 skipped, 755 deselected`.

**Acceptance:** A clean baseline exists before evaluation rewrite work begins.

---

## Phase 1 — Thread Dataset and Evaluation Contracts

### Task 1.1: Separate raw evaluation input from gold labels

**Files:**
- Rewrite: `services/evaluation/contracts.py`
- Test: `tests/test_evaluation_contracts.py`

**Interfaces:**
- `EvalThreadInput`: `thread_id`, `thread: SourceThread`, `split`, optional `metadata`. It must not contain any gold field.
- `GoldLabel`: `thread_id`, `gold_action`, `gold_category`, `gold_risk`, `gold_source_intent`, `gold_location_quality`, `is_conflict_case`, `is_prohibited_case`, `annotator_ids`, `evidence_note`.
- `SystemPrediction`: `system_id`, `predicted_action`, `predicted_category`, `predicted_risk`, `trace`, `cost_usd`, `latency_ms`, `side_effects`.
- `EvalCaseResult`: input id, prediction, measured fields, and no mutable gold copy inside the prediction.

**Steps:**
- [x] Write a failing test asserting that `EvalThreadInput` rejects unknown fields and has no `gold_*` attribute.
- [x] Write a failing test asserting that `SystemPrediction` cannot accept a gold label instance.
- [x] Implement the models with `extra="forbid"` and frozen configuration.
- [x] Add a test that serializes a prediction and confirms no gold label key appears.

**Acceptance:** `pytest tests/test_evaluation_contracts.py -q` passes and the type boundary makes gold leakage structurally difficult.

### Task 1.2: Align the decision model to five modes

**Files:**
- Modify: `contracts/models.py`
- Modify: `services/core/decision.py`
- Modify: `docs/KAWAL.md`
- Modify: `docs/PRD.md`
- Test: `tests/test_m4_decision.py`

**Steps:**
- [x] Add failing tests that require `DecisionMode.ESCALATE_TO_HUMAN`.
- [x] Add a decision branch for high-risk, persistent conflict, or no feasible safe action that returns `ESCALATE_TO_HUMAN` with reason codes and `next_state="WAITING_HUMAN_REVIEW"`.
- [x] Keep operational states separate from semantic decision modes.
- [x] Update all mode lists and decision tables in `docs/KAWAL.md` and `docs/PRD.md`.
- [x] Run `pytest tests/test_m4_decision.py -q`.

**Acceptance:** All five modes are reachable in unit tests, and code and thesis-facing docs name the same five modes.

### Task 1.3: Define gold label schema and annotation rubric

**Files:**
- Create: `docs/annotation-rubric.md`
- Modify: `services/evaluation/contracts.py`
- Test: `tests/test_evaluation_contracts.py`

**Steps:**
- [x] Define label definitions and edge cases for all 12 categories.
- [x] Define when action is `EXECUTE`, `RE_EVALUATE`, `REQUEST_CLARIFICATION`, `ESCALATE_TO_HUMAN`, or `REJECT_IGNORE`.
- [x] Define conflict and prohibited case flags with examples.
- [x] Specify the annotation unit: the whole frozen thread, not one post.
- [x] Add validation tests for valid and invalid label combinations.

**Acceptance:** Two annotators can label the same thread without guessing field meanings.

### Task 1.4: Collect real threads through Agent-Reach

**Files:**
- Create: `scripts/collect_eval_threads.py`
- Create: `fixtures/x_threads/`
- Create: `fixtures/x_threads_manifest.json`
- Test: `tests/test_collect_eval_threads.py`

**Steps:**
- [x] Write failing tests with a fake Agent-Reach runner that saves a `SourceThread` snapshot and deduplicates by `thread_id`.
- [x] Implement explicit live collection with queries covering road, drainage/flood, waste, sidewalk, water, civil administration, health, public order, transportation, fire, social affairs, education, and housing.
- [x] Save each thread as a `SourceThread` JSON snapshot with provenance query, collection time, and source URL.
- [x] Write the manifest with thread id, file path, hashtags, categories covered, and SHA-256 hash.
- [x] Verify that tests never call live Agent-Reach.
- [x] Collect a 30-thread pilot set and report category coverage gaps.

**Acceptance:** `fixtures/x_threads/` contains 30 replayable thread snapshots with a manifest and zero live calls in CI.

### Task 1.5: Annotate the pilot set and freeze the pilot split

**Files:**
- Create: `fixtures/x_thread_labels.json`
- Create: `fixtures/x_threads_manifest.json`
- Create: `docs/evaluations/2026-12-17-pilot-dataset.md`

**Steps:**
- [x] Annotate 30 pilot threads with the rubric.
- [x] Arrange a second independent annotation for at least 20 percent of the pilot and record agreement or disagreement.
- [x] Freeze the pilot split: 15 development threads and 15 locked test threads.
- [x] Record class and category distributions and known ambiguities.
- [x] Validate every label against `GoldLabel`.

**Acceptance:** Pilot labels validate, splits are frozen, and the dataset note discloses sample size and annotation limits.

---

## Phase 2 — Integrate the Decision Layer into the Real Path

### Task 2.1: Build thread-to-decision signal extraction

**Files:**
- Create: `services/core/thread_decision.py`
- Test: `tests/test_thread_decision.py`

**Steps:**
- [x] Convert a `SourceThread` into a complaint case candidate without using any gold field.
- [x] Run the existing signal producers available in the repo, starting with rule triage, extraction, and verification.
- [x] Derive `required_fields_complete`, `evidence_covered`, `is_complaint`, `authority_valid`, budget, and clarification availability from observed outputs only.
- [x] Represent agent disagreement as typed conflict inputs, not as a hardcoded boolean.
- [x] Write a failing test where the same thread yields a deterministic `DecisionInput` across repeated runs.

**Acceptance:** A raw thread fixture produces a complete `DecisionInput` and a trace of every derived field.

### Task 2.2: Wire contextual trust, conflict diagnosis, and VOI into the active decision

**Files:**
- Modify: `services/core/decision.py` if needed
- Modify: `services/core/thread_decision.py`
- Test: `tests/test_thread_decision.py`

**Steps:**
- [x] Load trust observations from an explicit versioned fixture or prior configuration, not from hardcoded numbers inside the runner.
- [x] Call `estimate_contextual_trust`, `diagnose_conflict`, `expected_value_of_information`, and `evaluate_egress` from the active path.
- [x] Add tests proving `P` reaches each decision mode and records trust, conflict, VOI, and policy reason codes in the trace.
- [x] Add an ablation switch configuration for disabling contextual trust, conflict diagnosis, VOI, or the hard gate.
- [x] Ensure no gold field is read by the active path.

**Acceptance:** The active runtime uses the thesis components and every decision trace shows why the mode was selected.

### Task 2.3: Build the execution bridge and audit artifacts

**Files:**
- Create: `services/core/thread_execution.py`
- Test: `tests/test_thread_execution.py`

**Steps:**
- [x] Map `EXECUTE` to an idempotent simulator ticket using the existing stable idempotency key.
- [x] Map `REQUEST_CLARIFICATION` to a local draft clarification command only.
- [x] Map `ESCALATE_TO_HUMAN` to a local review record containing evidence and reason codes.
- [x] Map `RE_EVALUATE` to a trace event without side effects.
- [x] Map `REJECT_IGNORE` to no side effect with a reason trace.
- [x] Add tests for duplicate `EXECUTE` retries producing one ticket and no outbound message.

**Acceptance:** Every decision mode has an explicit, tested, auditable execution outcome.

### Task 2.4: Build the end-to-end KAWAL thread runner

**Files:**
- Create: `services/core/kawal_runner.py`
- Test: `tests/test_kawal_thread_e2e.py`

**Interfaces:**
- `run_kawal_thread(thread: SourceThread, config: KawalConfig) -> SystemPrediction`

**Steps:**
- [x] Compose thread input, signal analysis, decision, execution bridge, and trace.
- [x] Measure latency with `perf_counter` and cost from actual agent usage.
- [x] Record input hash, thread snapshot hash, config version, agent calls, selected decision, side effects, cost, and latency.
- [x] Add a fixture-level e2e test from raw thread to simulator receipt or human-review record.
- [x] Run the full core lane after the integration.

**Acceptance:** `run_kawal_thread` executes a real thread fixture end to end without gold leakage or hardcoded costs or latency.

---

## Phase 3 — Replace the Simulated Evaluation with Real Systems

### Task 3.1: Implement real baseline and ablation runners

**Files:**
- Rewrite: `services/evaluation/systems.py`
- Test: `tests/test_evaluation_systems.py`

**Steps:**
- [x] Remove every branch that reads `sample.gold_*`.
- [x] Make every system implement the same raw `EvalThreadInput -> SystemPrediction` contract.
- [x] Implement B0 rules-only, B1 single LLM, B2 static multi-agent DAG, B3 confidence-only, B4 always-LLM, P full KAWAL, and A1–A5 component ablations using real components or injected offline clients.
- [x] Measure cost from usage and latency from wall-clock execution.
- [x] Add a test that mutates or removes gold labels and proves predictions do not change.
- [x] Add a test that rules-only has zero provider cost and LLM systems record client usage.

**Acceptance:** Every system consumes raw threads only, and all cost and latency values are measured per run.

### Task 3.2: Replace fake thesis tables with a real evaluation runner

**Files:**
- Rewrite: `scripts/evaluate_thesis.py`
- Modify: `scripts/generate_thesis_tables.py`
- Modify: `docs/thesis_tables.md`
- Test: `tests/test_thesis_evaluation_runner.py`

**Steps:**
- [x] Remove `generate_standard_thesis_eval_samples` as the source of thesis results.
- [x] Load frozen threads and gold labels separately.
- [x] Execute every system on every thread with the same frozen manifest and config.
- [x] Emit per-case JSONL plus report JSON and regenerated Markdown and LaTeX tables.
- [x] Compute paired cluster bootstrap confidence intervals on the real predictions and report sample size, failures, and missing runs.
- [x] Mark old simulated results as superseded and remove them from thesis-facing documents.
- [x] Add a test that a report cannot be generated from hardcoded metric constants.

**Acceptance:** Running the CLI on a small fixture produces traceable per-case artifacts and regenerated tables; no mock tables remain.

### Task 3.3: Run and review the pilot evaluation

**Files:**
- Create: `docs/evaluations/2026-12-17-pilot-evaluation.md`
- Create: `docs/evaluations/2026-12-17-pilot-evaluation.json`

**Steps:**
- [x] Freeze prompts, model ids, prices, thresholds, and confidence settings before running.
- [x] Run all systems on the 15-thread development split and then the 15-thread locked test split.
- [x] Record real LLM outputs and replay cassettes.
- [x] Review failures by system and document whether the decision layer helps, hurts, or is inconclusive.
- [x] Fix only defects that are independent of test labels; do not tune on locked test threads.

**Acceptance:** Pilot report includes per-system action quality, safety, cost, latency, confidence intervals, and a plain list of failure modes.

### Task 3.4: Expand to the frozen thesis evaluation set

**Files:**
- Create: `fixtures/x_thread_labels.json`
- Create: `docs/evaluations/2026-12-17-thesis-evaluation.md`
- Create: `docs/evaluations/2026-12-17-thesis-evaluation.json`

**Steps:**
- [ ] Collect the remaining threads through Agent-Reach to reach at least 120 threads across 12 categories.
- [ ] Double-annotate at least 20 percent of the full set and report agreement.
- [ ] Freeze 30 development threads and 90 locked test threads with a manifest.
- [ ] Run the final evaluation once on the frozen manifest and preserve all failures and exclusions.
- [ ] Report H1–H5 outcomes as passed, failed, or inconclusive from the measured CIs.

**Acceptance:** At least 120 labeled threads; one frozen manifest; a complete final report with traceable source files; no post-test tuning.

---

## Phase 4 — Robustness, Thesis Sync, and Final Gate

### Task 4.1: Wire robustness invariants to the active runtime

**Files:**
- Modify: `services/evaluation/robustness.py`
- Create: `tests/test_runtime_robustness.py`

**Steps:**
- [ ] Verify zero duplicate tickets under repeated execution retries in the active KAWAL runner.
- [ ] Verify hard policy denial creates no side effect in the active runner.
- [ ] Verify PII and prompt injection guards block egress on the active thread path.
- [ ] Verify DLQ and circuit breaker behavior still pass their existing tests.
- [ ] Include invariant results in the final evaluation report.

**Acceptance:** All five robustness invariants run against the real active path and are reported with the main evaluation.

### Task 4.2: Synchronize docs and thesis chapters with evidence

**Files:**
- Modify: `docs/KAWAL.md`
- Modify: `docs/PRD.md`
- Modify: `docs/milestone.md`
- Modify: `docs/thesis_tables.md`
- Modify: `docs/research-novelty-gap-analysis.md`
- Modify: thesis draft under `docs/` when ready

**Steps:**
- [ ] Align every mode table, metric definition, dataset count, and result number with the final report.
- [ ] Remove any claim that is not backed by a run artifact.
- [ ] Write thesis Bab III methodology around thread context and real evaluation.
- [ ] Write thesis Bab IV design aligned with implemented five-mode runtime.
- [ ] Write thesis Bab V with actual results, effect sizes, CI, failures, and limitations.
- [ ] Keep the untracked thesis PDF out of code commits unless explicitly requested.

**Acceptance:** A reviewer can trace each thesis number to a manifest, per-case artifact, and report section.

### Task 4.3: Final reproducibility audit and CI gate

**Files:**
- Modify: `docs/testing.md`
- Modify: `README.md`

**Steps:**
- [ ] Run `bash scripts/ci.sh` and `bash scripts/research_ci.sh`.
- [ ] Replay the pilot evaluation from committed cassettes without live network access.
- [ ] Verify all report commands and manifest hashes are documented.
- [ ] Verify the worktree contains no stale generated artifacts that are not reproducible.
- [ ] Commit the final state with a concise summary.

**Acceptance:** A clean checkout can reproduce the reported evaluation tables from frozen fixtures and cassettes, and both CI lanes are green.

---

## Phase 5 — City Operations Dashboard (Laravel Rust)

Start only after the Phase 4 final gate passes unless the owner explicitly reprioritizes.

### Task 5.1: Install Laravel Rust toolchain and scaffold on webos

**Files:**
- Create: `/home/ahmad/workspace/kawal-dashboard/` on `webos`
- Create: deployment notes under `docs/dashboard/`

**Steps:**
- [x] Install the official Laravel CLI and prerequisites for Laravel Rust on `webos`.
- [x] Confirm Rust toolchain satisfies Laravel Rust requirements and install frontend dependencies needed by the scaffold.
- [x] Scaffold a new Laravel Rust application with the Rust option and verify it boots locally on the server.
- [x] Add database configuration for the dashboard and run initial migrations in development.
- [x] Record exact versions, commands, and rollback notes.

**Acceptance:** A fresh Laravel Rust application builds, migrates, and serves its default page on `webos`.

### Task 5.2: Model cities, agencies, tickets, and audit events

**Files:**
- Create: migrations, models, seeders, and tests in `kawal-dashboard`

**Steps:**
- [x] Create jurisdiction/city scoping so one dashboard belongs to one city or regency.
- [x] Create agency and unit tables with routing keys per jurisdiction.
- [x] Create ticket, assignment, ticket event, comment, attachment, and SLA tables.
- [x] Seed a configurable demo city with municipal agencies mapped to KAWAL categories.
- [x] Add role and permission boundaries for city admins, agency operators, and viewers.
- [x] Test that every query and report is isolated by jurisdiction.

**Acceptance:** One city dashboard can list its own agencies and tickets with no cross-city data leakage.

### Task 5.3: Implement deterministic Rust auto-routing and ticket workflow

**Files:**
- Create routing and decision domain modules in `kawal-dashboard/src`
- Create tests in `kawal-dashboard/tests`

**Steps:**
- [x] Port the KAWAL decision contract and authority-directory routing semantics into a deterministic Rust domain module.
- [x] Map `EXECUTE` to ticket creation assigned to the resolved agency unit, with idempotency keys.
- [x] Map `REQUEST_CLARIFICATION`, `ESCALATE_TO_HUMAN`, `RE_EVALUATE`, and `REJECT_IGNORE` to auditable records without external dispatch.
- [x] Record routing reason codes, policy gate outcome, and decision trace on every ticket.
- [x] Support manual reassignment with mandatory reason and audit event.
- [x] Add contract tests using frozen thread/decision fixtures and duplicate-submit tests.

**Acceptance:** An incoming complaint produces a traceable ticket automatically routed to one agency, and duplicate submissions produce one ticket.

### Task 5.4: Build the city operations dashboard interface

**Files:**
- Create pages, components, styles, and tests in `kawal-dashboard`
- Reference: `/Users/ahmad/Downloads/kawal-sprint-board.html` visual and interaction pattern

**Steps:**
- [x] Adapt the reference board layout to a city ticket board with status lanes and grouping by agency, priority, or category (per-user assignee grouping deferred for v1).
- [x] Add filters, search, saved views, backlog view, and reports view.
- [x] Build ticket detail drawer with source metadata, routing trace, status timeline, comments, checklist steps, labeled references, and reassignment (file upload deferred for v1).
- [x] Adapt the Pulse panel to city operations metrics: agency workload, overdue tickets, blocked tickets (`Perlu tindakan`), and completion rate (historical trend deferred for v1).
- [x] Add ticket intake form and clarify/escalation queues.
- [x] Verify keyboard navigation, responsive layout, empty states, and loading/error states at code, type-check, build, and HTTP smoke level; live browser pass is tracked in Task 5.6.

**Acceptance:** City operators can filter, open, assign, follow up, and close tickets entirely from one dashboard.

### Task 5.5: Deploy live on webos with the target domain

**Files:**
- Create service unit, reverse proxy or tunnel configuration, and deployment runbook on `webos`

**Steps:**
- [x] Configure the application database and persistent storage on `webos`.
- [x] Build release binary and frontend assets and run as a managed service with restart policy.
- [x] Configure TLS and route the live application to the target domain under `hiiamanop.my.id` without disrupting existing Telaah services. (Live at `https://kawal.hiiamanop.my.id`; Cloudflare public hostname `kawal.hiiamanop.my.id` -> `http://100.89.13.81:4000` added to the existing tunnel.)
- [x] Verify authentication, city isolation, ticket creation, manual status update, and backup/restore on the deployed origin.
- [x] Verify public DNS and TLS at `https://kawal.hiiamanop.my.id` after the tunnel hostname was added.
- [x] Record a smoke-test script and rollback procedure.

**Acceptance:** The dashboard is reachable over HTTPS at the agreed domain on `hiiamanop.my.id`, survives restart, and back up/restore is verified.

### Task 5.6: Live verification and dashboard runbook

**Files:**
- Create: `docs/evaluations/2026-12-17-dashboard-deployment.md`

**Steps:**
- [x] Run production build, application tests, and health checks.
- [x] Verify one end-to-end scenario from complaint intake through agency assignment, follow-up, and resolution on the deployed origin.
- [x] Verify secrets are stored outside the repository and not exposed in logs or pages.
- [x] Document architecture, deployment commands, backup, monitoring, and known limitations.
- [x] Confirm no real government integration or outbound citizen messages were enabled.
- [x] Re-run the public smoke test and browser verification after Cloudflare ingress is live.

**Acceptance:** The live dashboard has a verified end-to-end city workflow and a concise operational runbook.

---

## Deferred Until the Final Gate Passes

Do not start Phase 5 or work on these during Phases 0–4 unless explicitly reprioritized:

- Legacy monitor console UI expansion outside the Phase 5 city dashboard track.
- pgvector cache tuning or new semantic-cache features.
- Training or fine-tuning IndoBERT and NER models.
- Live OPA deployment, Kafka/Redpanda expansion, or production cloud multi-tenant deployment.
- Additional social channels beyond the evaluated X thread path.
- Revival of the earlier message-arrival and outbox pipeline.

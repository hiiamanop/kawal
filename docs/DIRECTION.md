# KAWAL Direction Contract

Status: active, amended 2026-12-17 to include the city operations dashboard track

This document is the single reference for what KAWAL is building and what counts
as evidence. If another note conflicts with this contract, follow this document
and update the stale note during the relevant task.

## What KAWAL is

KAWAL is a research prototype for a **trust- and policy-aware decision layer**
over Indonesian public-complaint threads. It is not a classifier project, a
social-media scraper, or a production government dispatch system.

The thesis claim is that a decision layer combining contextual reliability,
conflict diagnosis, value-of-information escalation, and deterministic policy
gates produces better action quality, safety, and resource efficiency than
simpler baselines on public-complaint threads.

A complaint thread arrives with multiple possible signals. The decision layer
chooses what to do next and records why. Analysis agents are replaceable
workers; the decision layer is the object being evaluated.

KAWAL also has an official **city operations dashboard track**. It is a separate
product application built with **Laravel Rust**, the full-stack Rust framework
on Axum and Tokio. It uses the same decision and routing semantics. The Python
research stack remains the thesis reference implementation; dashboard outcomes
are product evidence, not thesis evaluation evidence unless they are evaluated
separately.

## Source path and analysis unit

Agent-Reach is the read-only eyes of KAWAL. It finds public posts with
`agent-reach twitter search` and reads one X thread with
`agent-reach twitter thread <url-or-id>`. KAWAL wraps those calls in
`AgentReachXSource` and `AgentReachXThreadSource`.

The unit of analysis is one `SourceThread`. It contains the root post, replies,
quoted post references, hashtags, links, and media metadata. `context_text()`
puts the root post first, includes the replies, and adds humanized hashtag
terms. `to_social_post()` exposes the same context to the existing harness.

Deterministic evaluation uses frozen snapshots replayed with
`ReplayXThreadSource` or `ReplayXSource`. Live Agent-Reach calls are for
collection and verification, not for CI or the reproducibility path.

Each analysis starts from a complete thread snapshot collected at one point in
time. Do not reintroduce timed arrival windows or incremental conversation
assembly.

## Decision contract

The target thesis model has five semantic decision modes:

| Mode | Meaning |
|---|---|
| `EXECUTE` | Evidence and authority are sufficient and policy allows the action |
| `RE_EVALUATE` | A bounded extra task has positive expected value of information |
| `REQUEST_CLARIFICATION` | A required fact is missing or ambiguous and needs a draft question |
| `ESCALATE_TO_HUMAN` | Risk, persistent conflict, ambiguous policy, or missing capability requires human review |
| `REJECT_IGNORE` | The content is conclusively non-complaint, out of scope, or spam |

Operational states such as `WAITING_DEPENDENCY`, `BLOCKED`, and `UNRESOLVED` are
not decision modes.

The decision layer uses these components: contextual reliability, conflict
diagnosis, expected value of information, deterministic policy gate, execution
bridge, and an auditable decision trace. The runtime in `services/core/decision.py` implements the five-mode contract,
including `ESCALATE_TO_HUMAN` as a local review record without external side
effects.

Execution outcomes never include external side effects beyond the local ticket
simulator. `EXECUTE` may create an idempotent simulator ticket.
`REQUEST_CLARIFICATION` produces a local draft only. `ESCALATE_TO_HUMAN`
produces a local review record only.

## City operations dashboard track

The city operations dashboard is in scope as an official KAWAL product track.
Its purpose is to show how the decision layer becomes an operational workflow:
one dashboard for one city or regency, containing multiple municipal agencies
(dinas or units) that can receive and follow up tickets.

- **One Laravel Rust application.** The dashboard is built with the Laravel Rust
  framework rather than PHP Laravel plus a separate Rust service. Laravel Rust
  is a full-stack Rust framework on Axum and Tokio with routing, middleware,
  models and migrations, queues and workflows, authentication, sessions, tests,
  and Inertia page integration.
- **Application responsibilities.** The Laravel Rust app owns per-city
  jurisdiction configuration, agency and unit directories, ticket intake,
  assignment, status lifecycle, internal comments and follow-up records, SLA
  timers, audit timeline, reporting, authentication and roles, and the dashboard
  interface.
- **Rust decision and auto-routing module.** The KAWAL routing engine lives in
  the same Rust codebase as a deterministic domain module with clear boundaries
  from HTTP, database, and queue adapters. It resolves jurisdiction authority
  routes, evaluates the KAWAL decision contract and policy gates, and returns
  assignment results with an auditable decision trace. The app persists the
  ticket and trace; routing decisions remain deterministic and replayable.
- **Scope boundary.** One dashboard is scoped to one `jurisdiction_id` city or
  regency. Agencies, tickets, users, and reports in that dashboard are isolated
  to that jurisdiction. `EXECUTE` creates a ticket in the application database
  assigned to the routed agency. `REQUEST_CLARIFICATION` and
  `ESCALATE_TO_HUMAN` create review or clarification records, not external
  dispatch. Operators may reassign a ticket with a recorded reason. Internal
  status updates and follow-up notes are in scope.
- **Not included yet.** Real government system integrations, real outbound
  messages or replies to citizens, and production external dispatch remain out
  of scope. Dashboard operations happen inside the local application database
  and simulator boundaries until a separate integration task is approved.
- **Evaluation separation.** Production routing must preserve the KAWAL decision
  contract and authority directory semantics, but changes in the Laravel Rust
  application do not retroactively alter frozen Python thesis results. Any
  production implementation claims require their own contract and evaluation
  evidence.

## Evaluation contract

One frozen thread is one evaluation case. Every system receives only a raw
thread input. Gold labels are stored in a separate type and are used only by
the scorer. A system prediction must be unchanged when gold labels are changed
or removed.

The systems under test are B0 rules-only, B1 single LLM, B2 static multi-agent
DAG, B3 confidence-only, B4 always-LLM, P full KAWAL, and ablations A1 through
A5. Every system executes real code through the same raw input contract. Costs
come from actual usage and latency from measured wall-clock time. No synthetic
metric tables are allowed.

The evaluation reports action quality, safety, cost, and latency with paired
cluster bootstrap confidence intervals, denominator counts, failure cases, and
frozen manifest hashes. Hypotheses H1 through H5 are reported as passed, failed,
or inconclusive from measured results only.

The pilot dataset target is 30 labeled threads with a frozen development and
locked test split. The main dataset target is at least 120 labeled threads
across 12 categories with at least 20 percent independently double-annotated.

## Evidence required for the thesis

- Frozen thread snapshots and label files with manifest hashes.
- Per-case run artifacts from every system on the locked evaluation set.
- A generated report with confidence intervals and traceable failure analysis.
- Robustness evidence for duplicate prevention, policy fail-closed behavior,
  PII and prompt-injection egress blocking, circuit breaker, and DLQ.
- Reproducible commands that replay the evaluation without live sessions.
- Core and research test lanes passing on the final state.

## Explicitly out of scope until Task P4.3 passes

- Production government integrations and real external dispatch.
- Outbound messages or replies to citizens.
- Further expansion of the legacy monitor console UI beyond the official city
  operations dashboard track defined above.
- Semantic-cache or pgvector optimization.
- IndoBERT or NER training.
- Live OPA deployment and production cloud multi-tenant infrastructure.
- Additional social channels beyond the evaluated X thread path.
- Reviving the earlier timed message pipeline.
- Presenting simulated metrics or dashboard demo data as thesis results.

## References

- Active plan: `docs/superpowers/plans/2026-12-17-kawal-thesis-alignment.md`
- Active checklist: `TODO.md`
- Laravel Rust documentation: `https://laravel.com/rust/docs`
- KAWAL design notes: `docs/KAWAL.md`
- Source guide: `docs/sources.md`
- PRD: `docs/PRD.md`
- Security policy: `docs/SECURITY.md`

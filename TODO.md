# TODO

Active plan: [2026-12-17 KAWAL Thesis Alignment Plan](docs/superpowers/plans/2026-12-17-kawal-thesis-alignment.md)

Only this list is active. Historical completed work remains in git history.

## Baseline done

- [x] Remove WhatsApp/OpenWA and timed message-arrival assembly <!-- done 2026-12-17 -->
- [x] Add SourceThread context model, Agent-Reach thread reader, and replay fixtures <!-- done 2026-12-17 -->
- [x] Install Agent-Reach, verify live X search and thread reading <!-- done 2026-12-17 -->
- [x] Core tests: 741 passed, 14 skipped, 83 deselected <!-- done 2026-12-17 -->
- [x] Research tests: 51 passed, 32 skipped, 755 deselected <!-- done 2026-12-17 -->

## Phase 0 — Freeze direction and baseline

- [x] P0.1 Write `docs/DIRECTION.md` and link it from README <!-- priority=critical done=2026-12-17 -->
- [x] P0.2 Commit current Agent-Reach and thread-context reset as clean baseline <!-- priority=critical done=2026-12-17 hash=97fde8088aa7ec7a026e2c98a2c48f5bd5ce84e4 -->
  - Baseline commit `97fde8088aa7ec7a026e2c98a2c48f5bd5ce84e4`
  - Core tests `741 passed, 14 skipped, 83 deselected`
  - Research tests `51 passed, 32 skipped, 755 deselected`

## Phase 1 — Thread dataset and evaluation contracts

- [x] P1.1 Separate `EvalThreadInput` from `GoldLabel` in evaluation contracts <!-- done=2026-12-17 priority=critical -->
- [x] P1.2 Align decision model to five modes including `ESCALATE_TO_HUMAN` <!-- done=2026-12-17 priority=critical -->
- [x] P1.3 Write annotation rubric and label validation tests <!-- done=2026-12-17 priority=critical -->
- [x] P1.4 Build Agent-Reach thread collection script, snapshot fixtures, and manifest <!-- priority=critical done=2026-12-17 -->
- [x] P1.5 Annotate 30-thread pilot set and freeze pilot split <!-- priority=critical done=2026-12-17 note=owner-reviewed;blind-double-annotation-limitation -->

## Phase 2 — Decision layer in the active path

- [x] P2.1 Build thread-to-decision signal extraction without gold fields <!-- priority=critical done=2026-12-17 -->
- [x] P2.2 Wire contextual trust, conflict diagnosis, VOI, and policy into active decision <!-- priority=critical done=2026-12-17 -->
- [x] P2.3 Build execution bridge for all five modes and audit artifacts <!-- priority=critical done=2026-12-17 -->
- [x] P2.4 Build `run_kawal_thread` end-to-end runner with measured cost and latency <!-- priority=critical done=2026-12-17 -->

## Phase 3 — Real evaluation

- [x] P3.1 Replace simulated systems with real B0–B4, P, and A1–A5 runners <!-- priority=critical done=2026-12-17 -->
- [x] P3.2 Replace fake thesis tables with real evaluation runner and report artifacts <!-- priority=critical done=2026-12-17 -->
- [x] P3.3 Run pilot evaluation on 30 threads and review failures <!-- priority=high done=2026-12-17 -->
- [ ] P3.4 Expand to 120-thread frozen evaluation set and run final evaluation <!-- priority=high candidates=30-ready candidate_labels=reviewed -->

## Phase 4 — Robustness and thesis

- [ ] P4.1 Wire robustness invariants to active runtime <!-- priority=high -->
- [ ] P4.2 Synchronize docs and thesis Bab III–V with measured evidence <!-- priority=high -->
- [ ] P4.3 Run final reproducibility audit and full CI gate <!-- priority=high -->

## Phase 5 — City Operations Dashboard (Laravel Rust)

Start only after Phase 4 passes unless explicitly reprioritized.

- [x] P5.1 Install Laravel Rust toolchain and scaffold dashboard on webos <!-- priority=high done=2026-12-17 -->
- [x] P5.2 Model cities, agencies, tickets, roles, and audit events <!-- priority=high done=2026-12-17 -->
- [x] P5.3 Implement deterministic Rust auto-routing and ticket workflow <!-- priority=high done=2026-12-17 -->
- [x] P5.4 Build city dashboard UI from the KAWAL sprint board reference <!-- priority=high done=2026-12-17 -->
- [x] P5.5 Deploy live on webos at hiiamanop.my.id <!-- priority=high done=2026-12-17 note="live at kawal.hiiamanop.my.id" -->
- [x] P5.6 Run live verification and write dashboard runbook <!-- priority=high done=2026-12-17 -->

## Explicitly deferred

Do not start Phase 5 or expand legacy monitor UI, cache features, model training, live OPA, production cloud multi-tenant work, multi-channel work, or the legacy pipeline until P4.3 passes unless explicitly reprioritized.

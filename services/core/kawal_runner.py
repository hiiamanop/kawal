from __future__ import annotations

from hashlib import sha256
import json
from time import perf_counter
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from contracts.harness import SourceThread
from services.core.thread_decision import (
    ThreadDecisionConfig,
    ThreadSignalExtractor,
)
from services.core.thread_execution import ThreadDecisionExecutor
from services.evaluation.contracts import SystemID, SystemPrediction


class KawalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(default="kawal-thread-v1", min_length=1)
    decision: ThreadDecisionConfig = Field(default_factory=ThreadDecisionConfig)
    ticket_title: str | None = None


def _snapshot_sha256(thread: SourceThread) -> str:
    payload = json.dumps(
        thread.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return sha256(payload.encode("utf-8")).hexdigest()


class KawalThreadRunner:
    """Execute one SourceThread through extraction, decision, and execution."""

    def __init__(
        self,
        *,
        extractor: ThreadSignalExtractor | None = None,
        executor: ThreadDecisionExecutor | None = None,
    ) -> None:
        self._extractor = extractor or ThreadSignalExtractor()
        self._executor = executor or ThreadDecisionExecutor()

    def run(
        self,
        thread: SourceThread,
        config: KawalConfig | None = None,
    ) -> SystemPrediction:
        cfg = config or KawalConfig()
        started = perf_counter()
        signal = self._extractor.extract(thread, cfg.decision)
        after_signal = perf_counter()
        outcome = self._executor.execute(thread, signal, title=cfg.ticket_title)
        finished = perf_counter()

        extraction_ms = (after_signal - started) * 1000.0
        execution_ms = (finished - after_signal) * 1000.0
        total_ms = (finished - started) * 1000.0
        snapshot_hash = _snapshot_sha256(thread)
        trace: dict[str, Any] = {
            "system_id": SystemID.P.value,
            "config_version": cfg.version,
            "thread_id": thread.thread_id,
            "case_id": signal.case_id,
            "input_sha256": signal.trace.get("input_sha256"),
            "thread_snapshot_sha256": snapshot_hash,
            "agent_calls": list(signal.agent_calls),
            "signal": signal.trace,
            "decision": signal.decision_plan.model_dump(mode="json"),
            "execution": outcome.model_dump(mode="json"),
            "audit_events": list(outcome.audit_events),
            "status": outcome.status,
            "cost_usd": signal.cost_usd,
            "latency_breakdown_ms": {
                "signal_extraction": round(extraction_ms, 4),
                "execution": round(execution_ms, 4),
                "total": round(total_ms, 4),
            },
        }
        return SystemPrediction(
            system_id=SystemID.P,
            thread_id=thread.thread_id,
            predicted_action=signal.decision_plan.mode,
            predicted_category=signal.category,
            predicted_risk=signal.triage.risk,
            trace=trace,
            cost_usd=signal.cost_usd,
            latency_ms=total_ms,
            side_effects=outcome.side_effects,
        )


def run_kawal_thread(
    thread: SourceThread,
    config: KawalConfig | None = None,
    *,
    extractor: ThreadSignalExtractor | None = None,
    executor: ThreadDecisionExecutor | None = None,
) -> SystemPrediction:
    return KawalThreadRunner(extractor=extractor, executor=executor).run(thread, config)

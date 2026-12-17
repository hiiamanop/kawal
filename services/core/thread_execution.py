from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from contracts.harness import SourceThread
from contracts.models import (
    Category,
    DecisionMode,
    OutboundMessageCommand,
    OutboundPurpose,
    RiskLevel,
    TicketCreateRequest,
    TicketPriority,
    TicketReceipt,
    TicketVisibility,
)
from services.clarification.dispatcher import format_clarification_message
from services.clarification.engine import start_clarification_session
from services.core.orchestrator import CATEGORY_TITLES
from services.core.thread_decision import ThreadSignalResult
from services.reliability.client import ReliableTicketClient
from services.simulator.store import TicketSimulator


class ThreadExecutionError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class HumanReviewRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    review_id: str = Field(min_length=1)
    thread_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    mode: DecisionMode
    reason_codes: tuple[str, ...]
    category: Category
    risk_level: RiskLevel
    missing_fields: tuple[str, ...]
    evidence: dict[str, Any] = Field(default_factory=dict)


class ThreadExecutionOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    thread_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    mode: DecisionMode
    status: Literal[
        "TICKETED",
        "CLARIFICATION_DRAFTED",
        "HUMAN_REVIEW_REQUIRED",
        "RE_EVALUATION_REQUESTED",
        "REJECTED",
    ]
    ticket_receipt: TicketReceipt | None = None
    clarification_draft: OutboundMessageCommand | None = None
    human_review: HumanReviewRecord | None = None
    audit_events: tuple[dict[str, Any], ...] = ()
    side_effects: tuple[str, ...] = ()


class ThreadDecisionExecutor:
    """Translate a thread decision plan into local execution artifacts."""

    def __init__(self, ticket_client: ReliableTicketClient | None = None) -> None:
        if ticket_client is None:
            simulator = TicketSimulator()
            ticket_client = ReliableTicketClient(simulator=simulator)
        self._ticket_client = ticket_client
        self._simulator = ticket_client.simulator

    @property
    def simulator(self) -> TicketSimulator:
        return self._simulator

    def execute(
        self,
        thread: SourceThread,
        signal: ThreadSignalResult,
        *,
        title: str | None = None,
    ) -> ThreadExecutionOutcome:
        if thread.thread_id != signal.thread_id:
            raise ThreadExecutionError("THREAD_SIGNAL_MISMATCH")

        plan = signal.decision_plan
        base_audit: dict[str, Any] = {
            "event": "decision.executed",
            "thread_id": signal.thread_id,
            "case_id": signal.case_id,
            "mode": plan.mode.value,
            "reason_codes": list(plan.reason_codes),
            "input_sha256": signal.trace.get("input_sha256"),
        }

        if plan.mode == DecisionMode.EXECUTE:
            request = self._build_ticket_request(thread, signal, title=title)
            key = f"{signal.tenant_id}:{signal.case_id}:ticket:create:v1"
            receipt = self._ticket_client.create_ticket(request, key)
            return ThreadExecutionOutcome(
                thread_id=signal.thread_id,
                case_id=signal.case_id,
                mode=plan.mode,
                status="TICKETED",
                ticket_receipt=receipt,
                audit_events=(
                    base_audit,
                    {
                        "event": "ticket.created",
                        "ticket_id": receipt.ticket_id,
                        "idempotency_key": key,
                    },
                ),
                side_effects=("simulator_ticket",),
            )

        if plan.mode == DecisionMode.REQUEST_CLARIFICATION:
            draft = self._build_clarification_draft(thread, signal)
            return ThreadExecutionOutcome(
                thread_id=signal.thread_id,
                case_id=signal.case_id,
                mode=plan.mode,
                status="CLARIFICATION_DRAFTED",
                clarification_draft=draft,
                audit_events=(
                    base_audit,
                    {
                        "event": "clarification.drafted",
                        "idempotency_key": draft.idempotency_key,
                        "purpose": draft.purpose.value,
                    },
                ),
                side_effects=("clarification_draft",),
            )

        if plan.mode == DecisionMode.ESCALATE_TO_HUMAN:
            review = self._build_human_review(signal)
            return ThreadExecutionOutcome(
                thread_id=signal.thread_id,
                case_id=signal.case_id,
                mode=plan.mode,
                status="HUMAN_REVIEW_REQUIRED",
                human_review=review,
                audit_events=(
                    base_audit,
                    {
                        "event": "human_review.created",
                        "review_id": review.review_id,
                        "reason_codes": list(review.reason_codes),
                    },
                ),
                side_effects=("human_review_record",),
            )

        if plan.mode == DecisionMode.RE_EVALUATE:
            return ThreadExecutionOutcome(
                thread_id=signal.thread_id,
                case_id=signal.case_id,
                mode=plan.mode,
                status="RE_EVALUATION_REQUESTED",
                audit_events=(
                    base_audit,
                    {
                        "event": "re_evaluation.requested",
                        "selected_task_id": plan.selected_task_id,
                        "reason_codes": list(plan.reason_codes),
                    },
                ),
                side_effects=(),
            )

        if plan.mode == DecisionMode.REJECT_IGNORE:
            return ThreadExecutionOutcome(
                thread_id=signal.thread_id,
                case_id=signal.case_id,
                mode=plan.mode,
                status="REJECTED",
                audit_events=(
                    base_audit,
                    {
                        "event": "case.rejected",
                        "reason_codes": list(plan.reason_codes),
                    },
                ),
                side_effects=(),
            )

        raise ThreadExecutionError("UNKNOWN_DECISION_MODE")

    def _build_ticket_request(
        self,
        thread: SourceThread,
        signal: ThreadSignalResult,
        *,
        title: str | None = None,
    ) -> TicketCreateRequest:
        if not signal.authority_unit_id:
            raise ThreadExecutionError("AUTHORITY_UNIT_MISSING")
        description = thread.context_text()[:64_000]
        resolved_title = title or CATEGORY_TITLES.get(
            signal.category, f"Aduan {signal.category.value}"
        )
        priority = {
            RiskLevel.LOW: TicketPriority.LOW,
            RiskLevel.MEDIUM: TicketPriority.NORMAL,
            RiskLevel.HIGH: TicketPriority.HIGH,
            RiskLevel.URGENT: TicketPriority.URGENT,
        }[signal.triage.risk]
        payload = {
            "tenant_id": signal.tenant_id,
            "case_id": signal.case_id,
            "case_revision": signal.decision_input.revision,
            "category": signal.category.value,
            "priority": priority.value,
            "visibility": TicketVisibility.NORMAL.value,
            "title": resolved_title,
            "description": description,
            "jurisdiction_id": signal.jurisdiction_id,
            "authority_unit_id": signal.authority_unit_id,
        }
        payload_hash = sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
                "utf-8"
            )
        ).hexdigest()
        return TicketCreateRequest(
            tenant_id=signal.tenant_id,
            case_id=signal.case_id,
            case_revision=signal.decision_input.revision,
            category=signal.category,
            priority=priority,
            visibility=TicketVisibility.NORMAL,
            title=resolved_title,
            description=description,
            jurisdiction_id=signal.jurisdiction_id,
            authority_unit_id=signal.authority_unit_id,
            source_decision_id=f"decision-{signal.case_id}-rev{signal.decision_input.revision}",
            payload_hash=payload_hash,
        )

    def _build_clarification_draft(
        self,
        thread: SourceThread,
        signal: ThreadSignalResult,
    ) -> OutboundMessageCommand:
        missing_fields = signal.missing_fields or ("location",)
        session = start_clarification_session(
            case_id=signal.case_id,
            tenant_id=signal.tenant_id,
            conversation_id=thread.thread_id,
            category=signal.category,
            missing_fields=missing_fields,
        )
        text = format_clarification_message(session)
        payload_hash = sha256(text.encode("utf-8")).hexdigest()
        return OutboundMessageCommand(
            tenant_id=signal.tenant_id,
            conversation_id=thread.thread_id,
            case_id=signal.case_id,
            recipient_phone=thread.root_post().author_handle or thread.thread_id,
            text=text,
            quoted_source_message_id=thread.root_post().post_id,
            idempotency_key=f"{signal.tenant_id}:{signal.case_id}:clarification:round_1",
            purpose=OutboundPurpose.CLARIFICATION,
            payload_hash=payload_hash,
        )

    @staticmethod
    def _build_human_review(signal: ThreadSignalResult) -> HumanReviewRecord:
        plan = signal.decision_plan
        evidence = {
            "input_sha256": signal.trace.get("input_sha256"),
            "source_intent": signal.trace.get("source_intent"),
            "location": signal.trace.get("location"),
            "conflicts": signal.trace.get("conflicts", []),
            "policy": signal.trace.get("policy"),
            "trust": signal.trace.get("trust"),
        }
        return HumanReviewRecord(
            review_id=f"review-{signal.case_id}-rev{signal.decision_input.revision}",
            thread_id=signal.thread_id,
            case_id=signal.case_id,
            mode=plan.mode,
            reason_codes=plan.reason_codes,
            category=signal.category,
            risk_level=signal.triage.risk,
            missing_fields=signal.missing_fields,
            evidence=evidence,
        )

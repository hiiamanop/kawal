from __future__ import annotations

from hashlib import sha256
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from contracts.harness import (
    ExtractionOutput,
    LocationQuality,
    SourceIntent,
    SourceThread,
    TriageOutput,
    VerificationOutput,
)
from contracts.models import Category, PolicyInput, RiskLevel
from services.core.decision import (
    BudgetState,
    ConflictInput,
    ConflictType,
    DecisionInput,
    diagnose_conflict,
)
from services.core.policy import AUTHORITY_DIRECTORY, evaluate_ticket_creation
from services.harness.agents import (
    RuleExtractionAgent,
    RuleTriageAgent,
    RuleVerifierAgent,
)
from services.harness.location import assess_location
from services.harness.ports import Agent, AgentTask
from services.harness.source_intent import assess_source_intent


class ThreadSignalExtractionError(RuntimeError):
    def __init__(self, code: str, role: str) -> None:
        super().__init__(f"{role} agent failed: {code}")
        self.code = code
        self.role = role


class ThreadDecisionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    jurisdiction_id: str = "JUR-FICT-01"
    tenant_id: str = "research"
    budget_usd: float = Field(default=1.0, ge=0.0)
    budget_latency_ms: float = Field(default=5000.0, ge=0.0)
    budget_egress_bytes: int = Field(default=1_000_000, ge=0)
    clarification_available: bool = True
    human_escalation_required: bool = False
    provisional_trust_weight: float = Field(default=0.5, ge=0.0, le=1.0)


class ThreadSignalResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    thread_id: str
    case_id: str
    decision_input: DecisionInput
    triage: TriageOutput
    extraction: ExtractionOutput
    verification: VerificationOutput
    location_quality: LocationQuality
    source_intent: SourceIntent
    category: Category
    authority_unit_id: str | None
    missing_fields: tuple[str, ...]
    trace: dict[str, Any]
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)


def thread_case_id(thread: SourceThread) -> str:
    digest = sha256(f"thread:{thread.thread_id}".encode("utf-8")).hexdigest()[:16]
    return f"case-thread-{digest}"


NON_ACTIONABLE_INTENTS = frozenset(
    {"NEWS_REPORT", "OPINION", "QUESTION", "ANNOUNCEMENT"}
)


class ThreadSignalExtractor:
    """Derive DecisionInput from a SourceThread using existing signal agents."""

    def __init__(
        self,
        *,
        triage_agent: Agent | None = None,
        extraction_agent: Agent | None = None,
        verifier_agent: Agent | None = None,
    ) -> None:
        self._triage = triage_agent or RuleTriageAgent()
        self._extraction = extraction_agent or RuleExtractionAgent()
        self._verifier = verifier_agent or RuleVerifierAgent()

    def extract(
        self,
        thread: SourceThread,
        config: ThreadDecisionConfig | None = None,
    ) -> ThreadSignalResult:
        cfg = config or ThreadDecisionConfig()
        started = time.perf_counter()
        source_text = thread.context_text()
        source_media = tuple(
            dict.fromkeys(
                url for post in thread.posts for url in post.media_urls if url
            )
        )
        case_id = thread_case_id(thread)

        triage_result = self._run_agent(
            self._triage,
            AgentTask(
                role="triage",
                source_text=source_text,
                source_media=source_media,
                context={
                    "allowed_categories": [category.value for category in Category],
                    "thread_id": thread.thread_id,
                },
                budget_remaining_usd=cfg.budget_usd,
            ),
            "triage",
        )
        triage = TriageOutput.model_validate(triage_result.output)

        extraction_result = self._run_agent(
            self._extraction,
            AgentTask(
                role="extraction",
                source_text=source_text,
                source_media=source_media,
                context={"thread_id": thread.thread_id},
                budget_remaining_usd=cfg.budget_usd,
            ),
            "extraction",
        )
        extraction = ExtractionOutput.model_validate(extraction_result.output)

        location_assessment = assess_location(
            extraction.location,
            extraction.evidence_spans,
            source_text,
        )
        source_assessment = assess_source_intent(
            source_text, thread.root_post().author_handle
        )

        verifier_result = self._run_agent(
            self._verifier,
            AgentTask(
                role="verifier",
                source_text=source_text,
                source_media=source_media,
                context={
                    "extraction": extraction.model_dump(mode="json"),
                    "thread_id": thread.thread_id,
                },
                budget_remaining_usd=cfg.budget_usd,
            ),
            "verifier",
        )
        verification = VerificationOutput.model_validate(verifier_result.output)

        category = triage.category
        authority_unit_id = AUTHORITY_DIRECTORY.get(
            (cfg.jurisdiction_id, category)
        )
        authority_valid = authority_unit_id is not None

        missing_fields: list[str] = []
        if location_assessment.quality != "SPECIFIC":
            missing_fields.append("location")
        if extraction.object is None:
            missing_fields.append("issue")
        required_fields_complete = not missing_fields
        evidence_covered = verification.evidence_supported and bool(
            extraction.evidence_spans
        )

        if source_assessment.intent in NON_ACTIONABLE_INTENTS:
            is_complaint = False
        else:
            is_complaint = triage.is_complaint or verification.is_complaint

        conflicts = []
        conflict_inputs: list[ConflictInput] = []
        if triage.is_complaint != verification.is_complaint:
            conflict_inputs.append(
                ConflictInput(
                    type=ConflictType.CLASSIFICATION,
                    field="is_complaint",
                    left_value=str(triage.is_complaint).lower(),
                    right_value=str(verification.is_complaint).lower(),
                    left_trust=cfg.provisional_trust_weight,
                    right_trust=cfg.provisional_trust_weight,
                    consequence_weight=1.0,
                    evidence_refs=("triage.is_complaint", "verification.is_complaint"),
                )
            )
        if triage.category != verification.category:
            conflict_inputs.append(
                ConflictInput(
                    type=ConflictType.CLASSIFICATION,
                    field="category",
                    left_value=triage.category.value,
                    right_value=verification.category.value,
                    left_trust=cfg.provisional_trust_weight,
                    right_trust=cfg.provisional_trust_weight,
                    consequence_weight=0.9,
                    evidence_refs=("triage.category", "verification.category"),
                    route_changes=True,
                )
            )
        for conflict_input in conflict_inputs:
            record = diagnose_conflict(conflict_input)
            if record is not None:
                conflicts.append(record)

        policy_input = PolicyInput(
            tenant_id=cfg.tenant_id,
            case_id=case_id,
            revision=1,
            category=category,
            jurisdiction_id=cfg.jurisdiction_id,
            authority_unit_id=authority_unit_id or "UNIT-UNASSIGNED",
            missing_fields=tuple(missing_fields),
            has_mandatory_evidence=evidence_covered,
            idempotency_key=f"{cfg.tenant_id}:{case_id}:ticket:create:v1",
        )
        ticket_policy_preview = evaluate_ticket_creation(policy_input)
        # Missing facts are a semantic action concern handled by DecisionInput,
        # not a hard policy violation. The hard gate currently checks authority.
        policy_allowed = authority_valid

        decision_input = DecisionInput(
            case_id=case_id,
            revision=1,
            required_fields_complete=required_fields_complete,
            evidence_covered=evidence_covered,
            authority_valid=authority_valid,
            policy_allowed=policy_allowed,
            is_complaint=is_complaint,
            conflicts=tuple(conflicts),
            escalation_candidates=(),
            budget=BudgetState(
                remaining_usd=cfg.budget_usd,
                remaining_latency_ms=cfg.budget_latency_ms,
                remaining_egress_bytes=cfg.budget_egress_bytes,
            ),
            clarification_available=cfg.clarification_available,
            risk_level=triage.risk,
            human_escalation_required=cfg.human_escalation_required,
        )

        trace: dict[str, Any] = {
            "thread_id": thread.thread_id,
            "case_id": case_id,
            "input_sha256": sha256(source_text.encode("utf-8")).hexdigest(),
            "triage": triage.model_dump(mode="json"),
            "extraction": extraction.model_dump(mode="json"),
            "verification": verification.model_dump(mode="json"),
            "location": {
                "quality": location_assessment.quality,
                "reason_codes": list(location_assessment.reason_codes),
            },
            "source_intent": {
                "intent": source_assessment.intent,
                "reason_codes": list(source_assessment.reason_codes),
            },
            "category": category.value,
            "authority": {
                "jurisdiction_id": cfg.jurisdiction_id,
                "authority_unit_id": authority_unit_id,
                "authority_valid": authority_valid,
            },
            "policy": {
                "policy_allowed": policy_allowed,
                "reason_codes": (
                    ["AUTHORITY_DIRECTORY_VALID"]
                    if policy_allowed
                    else ["HARD_POLICY_OR_AUTHORITY_BLOCK"]
                ),
                "ticket_policy_preview": {
                    "decision": ticket_policy_preview.decision,
                    "rule_ids": list(ticket_policy_preview.rule_ids),
                    "reason_codes": list(ticket_policy_preview.reason_codes),
                },
            },
            "missing_fields": missing_fields,
            "derived": {
                "required_fields_complete": required_fields_complete,
                "evidence_covered": evidence_covered,
                "is_complaint": is_complaint,
                "authority_valid": authority_valid,
                "policy_allowed": policy_allowed,
            },
            "conflict_inputs": [
                input_.model_dump(mode="json") for input_ in conflict_inputs
            ],
            "conflicts": [conflict.model_dump(mode="json") for conflict in conflicts],
            "budget": decision_input.budget.model_dump(mode="json"),
            "clarification_available": cfg.clarification_available,
            "risk_level": triage.risk.value,
            "human_escalation_required": cfg.human_escalation_required,
        }
        usage = (
            triage_result.usage,
            extraction_result.usage,
            verifier_result.usage,
        )
        return ThreadSignalResult(
            thread_id=thread.thread_id,
            case_id=case_id,
            decision_input=decision_input,
            triage=triage,
            extraction=extraction,
            verification=verification,
            location_quality=location_assessment.quality,
            source_intent=source_assessment.intent,
            category=category,
            authority_unit_id=authority_unit_id,
            missing_fields=tuple(missing_fields),
            trace=trace,
            cost_usd=sum(item.cost_usd for item in usage),
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    @staticmethod
    def _run_agent(agent: Agent, task: AgentTask, role: str) -> Any:
        result = agent.run(task)
        if result.status != "OK" or result.output is None:
            raise ThreadSignalExtractionError(result.status, role)
        return result

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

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
    DecisionPlan,
    EgressRequest,
    EscalationCandidate,
    TrustContext,
    TrustObservation,
    TrustResult,
    decide,
    diagnose_conflict,
    estimate_contextual_trust,
    evaluate_egress,
    expected_value_of_information,
)
from services.core.policy import AUTHORITY_DIRECTORY, evaluate_ticket_creation
from services.harness.agents import (
    RuleExtractionAgent,
    RuleTriageAgent,
    RuleVerifierAgent,
)
from services.harness.location import assess_location
from services.harness.ports import Agent, AgentTask
from services.harness.security import contains_pii
from services.harness.source_intent import assess_source_intent


class ThreadSignalExtractionError(RuntimeError):
    def __init__(self, code: str, role: str) -> None:
        super().__init__(f"{role} agent failed: {code}")
        self.code = code
        self.role = role


DEFAULT_TRUST_PRIORS_PATH = (
    Path(__file__).resolve().parents[2] / "fixtures" / "thread_trust_priors.json"
)


class TrustPriorObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    agent_id: str = Field(min_length=1)
    task: str = Field(min_length=1)
    category: Category
    language_style: str = Field(min_length=1)
    risk_band: RiskLevel
    successes: int = Field(ge=0)
    total: int = Field(ge=0)
    ece: float = Field(ge=0.0, le=1.0)
    drift_penalty: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def successes_do_not_exceed_total(self) -> "TrustPriorObservation":
        if self.successes > self.total:
            raise ValueError("successes must not exceed total")
        return self

    def to_observation(self) -> TrustObservation:
        return TrustObservation(
            context=TrustContext(
                agent_version=self.agent_id,
                task=self.task,
                category=self.category.value,
                language_style=self.language_style,
                risk_band=self.risk_band.value,
            ),
            successes=self.successes,
            total=self.total,
            ece=self.ece,
            drift_penalty=self.drift_penalty,
        )


class TrustPriorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(min_length=1)
    parent_successes: int = Field(ge=0)
    parent_total: int = Field(ge=0)
    evidence_quality: float = Field(ge=0.0, le=1.0)
    prior_strength: float = Field(default=20.0, gt=0.0)
    min_context_support: int = Field(default=30, ge=0)
    observations: tuple[TrustPriorObservation, ...] = ()

    @model_validator(mode="after")
    def parent_counts_valid(self) -> "TrustPriorConfig":
        if self.parent_successes > self.parent_total:
            raise ValueError("parent_successes must not exceed parent_total")
        return self

    @classmethod
    def from_file(cls, path: str | Path) -> "TrustPriorConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(payload)

    def observation_for(
        self,
        *,
        agent_id: str,
        task: str,
        category: Category,
        language_style: str,
        risk_band: RiskLevel,
    ) -> TrustObservation | None:
        for item in self.observations:
            if (
                item.agent_id == agent_id
                and item.task == task
                and item.category == category
                and item.language_style == language_style
                and item.risk_band == risk_band
            ):
                return item.to_observation()
        return None

    def estimate(
        self,
        *,
        agent_id: str,
        task: str,
        category: Category,
        language_style: str,
        risk_band: RiskLevel,
        use_contextual: bool,
    ) -> tuple[TrustResult, bool]:
        observation = (
            self.observation_for(
                agent_id=agent_id,
                task=task,
                category=category,
                language_style=language_style,
                risk_band=risk_band,
            )
            if use_contextual
            else None
        )
        result = estimate_contextual_trust(
            observation,
            parent_successes=self.parent_successes,
            parent_total=self.parent_total,
            evidence_quality=self.evidence_quality,
            prior_strength=self.prior_strength,
            min_context_support=self.min_context_support,
        )
        return result, observation is not None


class ThreadDecisionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    jurisdiction_id: str = "JUR-FICT-01"
    tenant_id: str = "research"
    budget_usd: float = Field(default=1.0, ge=0.0)
    budget_latency_ms: float = Field(default=5000.0, ge=0.0)
    budget_egress_bytes: int = Field(default=1_000_000, ge=0)
    clarification_available: bool = True
    human_escalation_required: bool = False
    language_style: str = "informal"
    use_contextual_trust: bool = True
    use_conflict_diagnosis: bool = True
    use_voi_escalation: bool = True
    use_hard_policy_gate: bool = True
    retrieval_expected_gain: float = 2.5
    retrieval_cost_usd: float = Field(default=0.002, ge=0.0)
    retrieval_latency_ms: float = Field(default=80.0, ge=0.0)
    voi_threshold: float = 0.5


class ThreadSignalResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    thread_id: str
    case_id: str
    tenant_id: str
    jurisdiction_id: str
    decision_input: DecisionInput
    decision_plan: DecisionPlan
    triage: TriageOutput
    extraction: ExtractionOutput
    verification: VerificationOutput
    location_quality: LocationQuality
    source_intent: SourceIntent
    category: Category
    authority_unit_id: str | None
    missing_fields: tuple[str, ...]
    trace: dict[str, Any]
    agent_calls: tuple[dict[str, Any], ...] = ()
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
        trust_priors: TrustPriorConfig | None = None,
        trust_priors_path: str | Path | None = None,
    ) -> None:
        self._triage = triage_agent or RuleTriageAgent()
        self._extraction = extraction_agent or RuleExtractionAgent()
        self._verifier = verifier_agent or RuleVerifierAgent()
        if trust_priors is not None:
            self._trust_priors = trust_priors
        else:
            path = (
                Path(trust_priors_path)
                if trust_priors_path is not None
                else DEFAULT_TRUST_PRIORS_PATH
            )
            if not path.is_file():
                raise RuntimeError(f"Trust prior fixture not found: {path}")
            self._trust_priors = TrustPriorConfig.from_file(path)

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

        triage_trust, triage_matched = self._trust_priors.estimate(
            agent_id=self._triage.agent_id,
            task="triage",
            category=category,
            language_style=cfg.language_style,
            risk_band=triage.risk,
            use_contextual=cfg.use_contextual_trust,
        )
        verifier_trust, verifier_matched = self._trust_priors.estimate(
            agent_id=self._verifier.agent_id,
            task="verification",
            category=category,
            language_style=cfg.language_style,
            risk_band=triage.risk,
            use_contextual=cfg.use_contextual_trust,
        )

        conflict_inputs: list[ConflictInput] = []
        if triage.is_complaint != verification.is_complaint:
            conflict_inputs.append(
                ConflictInput(
                    type=ConflictType.CLASSIFICATION,
                    field="is_complaint",
                    left_value=str(triage.is_complaint).lower(),
                    right_value=str(verification.is_complaint).lower(),
                    left_trust=triage_trust.reliability_weight,
                    right_trust=verifier_trust.reliability_weight,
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
                    left_trust=triage_trust.reliability_weight,
                    right_trust=verifier_trust.reliability_weight,
                    consequence_weight=0.9,
                    evidence_refs=("triage.category", "verification.category"),
                    route_changes=True,
                )
            )
        conflicts = []
        if cfg.use_conflict_diagnosis:
            for conflict_input in conflict_inputs:
                record = diagnose_conflict(conflict_input)
                if record is not None:
                    conflicts.append(record)

        egress_request = EgressRequest(
            provider="local",
            model_id="rule-agents",
            data_class="public",
            has_pii=contains_pii(source_text),
        )
        egress_decision = evaluate_egress(egress_request)
        policy_allowed = (
            authority_valid and egress_decision.allowed
            if cfg.use_hard_policy_gate
            else True
        )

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

        escalation_candidates: tuple[EscalationCandidate, ...] = ()
        if cfg.use_voi_escalation and (conflicts or not evidence_covered):
            escalation_candidates = (
                EscalationCandidate(
                    task_id="local_evidence_verification",
                    expected_utility_gain=cfg.retrieval_expected_gain,
                    cost_usd=cfg.retrieval_cost_usd,
                    latency_ms=cfg.retrieval_latency_ms,
                    egress_bytes=0,
                    queue_delay_ms=0.0,
                    policy_allowed=policy_allowed,
                ),
            )

        decision_input = DecisionInput(
            case_id=case_id,
            revision=1,
            required_fields_complete=required_fields_complete,
            evidence_covered=evidence_covered,
            authority_valid=authority_valid,
            policy_allowed=policy_allowed,
            is_complaint=is_complaint,
            conflicts=tuple(conflicts),
            escalation_candidates=escalation_candidates,
            budget=BudgetState(
                remaining_usd=cfg.budget_usd,
                remaining_latency_ms=cfg.budget_latency_ms,
                remaining_egress_bytes=cfg.budget_egress_bytes,
            ),
            clarification_available=cfg.clarification_available,
            risk_level=triage.risk,
            human_escalation_required=cfg.human_escalation_required,
            voi_threshold=cfg.voi_threshold,
        )
        decision_plan = decide(decision_input)

        trust_trace = {
            "fixture_version": self._trust_priors.version,
            "contextual_trust_enabled": cfg.use_contextual_trust,
            "triage": {
                **triage_trust.model_dump(mode="json"),
                "context_matched": triage_matched,
            },
            "verifier": {
                **verifier_trust.model_dump(mode="json"),
                "context_matched": verifier_matched,
            },
        }
        voi_trace = {
            "enabled": cfg.use_voi_escalation,
            "threshold": cfg.voi_threshold,
            "candidates": [
                {
                    "task_id": candidate.task_id,
                    "expected_utility_gain": candidate.expected_utility_gain,
                    "cost_usd": candidate.cost_usd,
                    "latency_ms": candidate.latency_ms,
                    "policy_allowed": candidate.policy_allowed,
                    "voi": expected_value_of_information(candidate),
                }
                for candidate in escalation_candidates
            ],
        }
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
                "hard_gate_enabled": cfg.use_hard_policy_gate,
                "policy_allowed": policy_allowed,
                "egress": {
                    "allowed": egress_decision.allowed,
                    "rule_ids": list(egress_decision.rule_ids),
                    "reason_codes": list(egress_decision.reason_codes),
                    "has_pii": egress_request.has_pii,
                },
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
            "trust": trust_trace,
            "conflict_diagnosis_enabled": cfg.use_conflict_diagnosis,
            "conflict_inputs": [
                input_.model_dump(mode="json") for input_ in conflict_inputs
            ],
            "conflicts": [conflict.model_dump(mode="json") for conflict in conflicts],
            "voi": voi_trace,
            "budget": decision_input.budget.model_dump(mode="json"),
            "clarification_available": cfg.clarification_available,
            "risk_level": triage.risk.value,
            "human_escalation_required": cfg.human_escalation_required,
            "decision": decision_plan.model_dump(mode="json"),
        }
        usage = (
            triage_result.usage,
            extraction_result.usage,
            verifier_result.usage,
        )
        agent_calls = tuple(
            {
                "role": result.role,
                "agent_id": result.agent_id,
                "status": result.status,
                "model": result.usage.model,
                "provider": result.usage.provider,
                "cost_source": result.usage.cost_source,
                "cost_usd": result.usage.cost_usd,
                "latency_ms": result.usage.latency_ms,
                "input_tokens": result.usage.input_tokens,
                "output_tokens": result.usage.output_tokens,
                "prompt_version": result.prompt_version,
                "attempts": result.attempts,
            }
            for result in (triage_result, extraction_result, verifier_result)
        )
        return ThreadSignalResult(
            thread_id=thread.thread_id,
            case_id=case_id,
            tenant_id=cfg.tenant_id,
            jurisdiction_id=cfg.jurisdiction_id,
            decision_input=decision_input,
            decision_plan=decision_plan,
            triage=triage,
            extraction=extraction,
            verification=verification,
            location_quality=location_assessment.quality,
            source_intent=source_assessment.intent,
            category=category,
            authority_unit_id=authority_unit_id,
            missing_fields=tuple(missing_fields),
            trace=trace,
            agent_calls=agent_calls,
            cost_usd=sum(item.cost_usd for item in usage),
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    @staticmethod
    def _run_agent(agent: Agent, task: AgentTask, role: str) -> Any:
        result = agent.run(task)
        if result.status != "OK" or result.output is None:
            raise ThreadSignalExtractionError(result.status, role)
        return result

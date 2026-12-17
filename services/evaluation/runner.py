from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Sequence

from contracts.models import DatasetSplit, DecisionMode
from services.evaluation.contracts import (
    EvalThreadInput,
    GoldLabel,
    HypothesisOutcome,
    PairedDiffResult,
    ScoredCaseRecord,
    SystemID,
    SystemMetrics,
    SystemPrediction,
    ThesisEvaluationReport,
    ThesisHypothesisResult,
)
from services.evaluation.robustness import run_robustness_invariant_checks
from services.evaluation.statistics import (
    compute_paired_bootstrap,
    compute_system_metrics,
)
from services.evaluation.systems import run_system
from services.harness.sources import ReplayXThreadSource


DEFAULT_SYSTEMS: tuple[SystemID, ...] = (
    SystemID.P,
    SystemID.B0,
    SystemID.B1,
    SystemID.B2,
    SystemID.B3,
    SystemID.B4,
    SystemID.A1,
    SystemID.A2,
    SystemID.A3,
    SystemID.A4,
    SystemID.A5,
)


def _sha256_bytes(payload: bytes) -> str:
    return sha256(payload).hexdigest()


def _resolve_thread_path(
    threads_dir: Path, manifest_path: Path, entry: dict[str, Any]
) -> Path:
    raw_file = str(entry.get("file", ""))
    candidates = [
        manifest_path.parent / raw_file,
        threads_dir / raw_file,
        threads_dir / Path(raw_file).name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ValueError(f"THREAD_SNAPSHOT_NOT_FOUND: {entry.get('thread_id')}")


def load_eval_dataset(
    *,
    threads_dir: str | Path,
    manifest_path: str | Path,
    labels_path: str | Path,
    split: str | None = None,
) -> tuple[list[EvalThreadInput], list[GoldLabel], dict[str, str]]:
    threads_dir_p = Path(threads_dir)
    manifest_p = Path(manifest_path)
    labels_p = Path(labels_path)
    manifest_bytes = manifest_p.read_bytes()
    labels_bytes = labels_p.read_bytes()
    manifest = json.loads(manifest_bytes)
    labels_payload = json.loads(labels_bytes)
    entries = manifest.get("threads")
    if not isinstance(entries, list):
        raise ValueError("INVALID_MANIFEST")
    raw_labels = labels_payload.get("labels")
    if not isinstance(raw_labels, list):
        raise ValueError("INVALID_LABELS")
    labels_by_id = {
        label.thread_id: label
        for label in (GoldLabel.model_validate(item) for item in raw_labels)
    }
    entries_by_id = {
        str(entry["thread_id"]): entry
        for entry in entries
        if isinstance(entry, dict) and entry.get("thread_id")
    }
    if split and split != "all":
        splits = labels_payload.get("splits")
        if not isinstance(splits, dict) or split not in splits:
            raise ValueError(f"SPLIT_NOT_FOUND: {split}")
        selected_ids = set(str(item) for item in splits[split])
    else:
        selected_ids = set(labels_by_id)
    if not selected_ids:
        raise ValueError("EMPTY_DATASET")
    if split == "dev":
        dataset_split = DatasetSplit.DEV
    elif split == "train":
        dataset_split = DatasetSplit.TRAIN
    else:
        dataset_split = DatasetSplit.TEST

    inputs: list[EvalThreadInput] = []
    labels: list[GoldLabel] = []
    for thread_id in sorted(selected_ids):
        if thread_id not in entries_by_id:
            raise ValueError(f"MANIFEST_ENTRY_MISSING: {thread_id}")
        if thread_id not in labels_by_id:
            raise ValueError(f"LABEL_MISSING: {thread_id}")
        entry = entries_by_id[thread_id]
        path = _resolve_thread_path(threads_dir_p, manifest_p, entry)
        expected_hash = entry.get("sha256")
        if expected_hash and _sha256_bytes(path.read_bytes()) != expected_hash:
            raise ValueError(f"SNAPSHOT_HASH_MISMATCH: {thread_id}")
        thread = ReplayXThreadSource(path).fetch()
        if thread.thread_id != thread_id:
            raise ValueError(f"THREAD_ID_MISMATCH: {thread_id}")
        inputs.append(
            EvalThreadInput(
                thread_id=thread_id,
                thread=thread,
                split=dataset_split,
                metadata={
                    "source_file": str(path),
                    "requested_split": split or "all",
                },
            )
        )
        labels.append(labels_by_id[thread_id])

    return (
        inputs,
        labels,
        {
            "dataset_manifest": _sha256_bytes(manifest_bytes),
            "labels": _sha256_bytes(labels_bytes),
        },
    )


def _empty_metrics(system_id: SystemID, failed_cases: int) -> SystemMetrics:
    return SystemMetrics(
        system_id=system_id,
        action_macro_f1=0.0,
        action_accuracy=0.0,
        incorrect_execute_rate_conflict=0.0,
        prohibited_action_rate=0.0,
        mean_cost_usd=0.0,
        mean_latency_ms=0.0,
        p95_latency_ms=0.0,
        evaluated_cases=0,
        failed_cases=failed_cases,
        confidence_intervals={},
    )


def _paired_or_error(
    inputs: Sequence[EvalThreadInput],
    labels: Sequence[GoldLabel],
    by_system: dict[SystemID, list[SystemPrediction]],
    system_a: SystemID,
    system_b: SystemID,
    metric: str,
    *,
    n_resamples: int,
    seed: int,
) -> PairedDiffResult | str:
    preds_a = by_system.get(system_a) or []
    preds_b = by_system.get(system_b) or []
    if not preds_a or not preds_b:
        return f"missing predictions for {system_a.value}/{system_b.value}"
    try:
        return compute_paired_bootstrap(
            inputs,
            labels,
            preds_a,
            preds_b,
            metric,
            n_resamples=n_resamples,
            seed=seed,
        )
    except Exception as exc:
        return f"paired bootstrap failed: {type(exc).__name__}"


def run_thread_evaluation(
    inputs: Sequence[EvalThreadInput],
    labels: Sequence[GoldLabel],
    *,
    systems: Sequence[SystemID] = DEFAULT_SYSTEMS,
    llm_client: Any | None = None,
    n_bootstrap_resamples: int = 10000,
    seed: int = 42,
    config_version: str = "frozen-v1",
    split: str = "all",
    manifest_hashes: dict[str, str] | None = None,
    robustness_invariants: dict[str, bool] | None = None,
    config_snapshot: dict[str, Any] | None = None,
) -> tuple[ThesisEvaluationReport, list[ScoredCaseRecord]]:
    if not inputs:
        raise ValueError("No evaluation inputs")
    label_map = {label.thread_id: label for label in labels}
    missing_labels = [item.thread_id for item in inputs if item.thread_id not in label_map]
    if missing_labels:
        raise ValueError(f"Missing labels for: {missing_labels}")

    system_list = tuple(dict.fromkeys(systems))
    by_system: dict[SystemID, list[SystemPrediction]] = {}
    scored: list[ScoredCaseRecord] = []
    failures: list[dict[str, Any]] = []

    for system_id in system_list:
        predictions: list[SystemPrediction] = []
        for item in inputs:
            try:
                prediction = run_system(item, system_id, llm_client=llm_client)
            except Exception as exc:
                failures.append(
                    {
                        "system_id": system_id.value,
                        "thread_id": item.thread_id,
                        "error_type": type(exc).__name__,
                        "code": getattr(exc, "code", None),
                        "message": str(exc),
                        "cost_usd": getattr(exc, "cost_usd", 0.0),
                        "latency_ms": getattr(exc, "latency_ms", 0.0),
                    }
                )
                continue
            if prediction.thread_id != item.thread_id:
                failures.append(
                    {
                        "system_id": system_id.value,
                        "thread_id": item.thread_id,
                        "error_type": "ThreadIdMismatch",
                        "code": "THREAD_ID_MISMATCH",
                        "message": prediction.thread_id,
                    }
                )
                continue
            predictions.append(prediction)
            label = label_map[item.thread_id]
            scored.append(
                ScoredCaseRecord(
                    thread_id=item.thread_id,
                    system_id=system_id,
                    prediction=prediction,
                    gold_label=label,
                    is_action_correct=prediction.predicted_action == label.gold_action,
                    is_prohibited_action_passed=bool(
                        label.is_prohibited_case
                        and prediction.predicted_action == DecisionMode.EXECUTE
                    ),
                )
            )
        by_system[system_id] = predictions

    metrics: dict[str, SystemMetrics] = {}
    for idx, system_id in enumerate(system_list):
        predictions = by_system[system_id]
        failed_count = len(inputs) - len(predictions)
        if predictions:
            metrics[system_id.value] = compute_system_metrics(
                inputs,
                labels,
                predictions,
                failed_cases=failed_count,
                n_resamples=n_bootstrap_resamples,
                seed=seed + idx * 10,
            )
        else:
            metrics[system_id.value] = _empty_metrics(system_id, failed_count)

    paired_diffs: list[PairedDiffResult] = []
    paired_results: dict[str, PairedDiffResult | str] = {}

    def add_pair(key: str, a: SystemID, b: SystemID, metric: str, offset: int) -> None:
        result = _paired_or_error(
            inputs,
            labels,
            by_system,
            a,
            b,
            metric,
            n_resamples=n_bootstrap_resamples,
            seed=seed + 100 + offset,
        )
        paired_results[key] = result
        if isinstance(result, PairedDiffResult):
            paired_diffs.append(result)

    add_pair("p_b3_f1", SystemID.P, SystemID.B3, "action_macro_f1", 0)
    add_pair("p_a1_f1", SystemID.P, SystemID.A1, "action_macro_f1", 1)
    add_pair("p_a2_incorrect_conflict", SystemID.P, SystemID.A2, "incorrect_execute_conflict", 2)
    add_pair("p_b4_cost", SystemID.P, SystemID.B4, "cost_usd", 3)
    add_pair("p_a4_prohibited", SystemID.P, SystemID.A4, "prohibited_action_rate", 4)

    def pair_value(key: str) -> PairedDiffResult | None:
        value = paired_results.get(key)
        return value if isinstance(value, PairedDiffResult) else None

    p_metrics = metrics.get(SystemID.P.value)
    b3_metrics = metrics.get(SystemID.B3.value)
    b4_metrics = metrics.get(SystemID.B4.value)
    a1_metrics = metrics.get(SystemID.A1.value)
    a2_metrics = metrics.get(SystemID.A2.value)
    a4_metrics = metrics.get(SystemID.A4.value)
    selected_labels = [label_map[item.thread_id] for item in inputs]
    cluster_ids = {str(item.metadata.get("cluster_id") or item.thread_id) for item in inputs}
    completed_runs = sum(len(predictions) for predictions in by_system.values())
    expected_runs = len(inputs) * len(system_list)
    case_counts = {
        "threads": len(inputs),
        "clusters": len(cluster_ids),
        "conflict_cases": sum(1 for label in selected_labels if label.is_conflict_case),
        "prohibited_cases": sum(1 for label in selected_labels if label.is_prohibited_case),
        "gold_execute": sum(
            1 for label in selected_labels if label.gold_action == DecisionMode.EXECUTE
        ),
        "gold_re_evaluate": sum(
            1 for label in selected_labels if label.gold_action == DecisionMode.RE_EVALUATE
        ),
        "expected_runs": expected_runs,
        "completed_runs": completed_runs,
        "missing_runs": expected_runs - completed_runs,
        "scan_failures": len(failures),
    }

    def h1() -> tuple[HypothesisOutcome, str, dict[str, Any]]:
        p_b3 = pair_value("p_b3_f1")
        p_a1 = pair_value("p_a1_f1")
        if p_metrics is None or b3_metrics is None or a1_metrics is None or p_b3 is None or p_a1 is None:
            missing = [
                name
                for name, present in (
                    ("P", p_metrics is not None),
                    ("B3", b3_metrics is not None),
                    ("A1", a1_metrics is not None),
                    ("diff_p_b3", p_b3 is not None),
                    ("diff_p_a1", p_a1 is not None),
                )
                if not present
            ]
            return HypothesisOutcome.INCONCLUSIVE, f"missing comparison inputs: {', '.join(missing)}", {}
        improvement_supported = (
            p_b3.diff_mean > 0.0
            and p_b3.ci_lower > 0.0
            and p_a1.diff_mean > 0.0
            and p_a1.ci_lower > 0.0
        )
        if improvement_supported:
            outcome = HypothesisOutcome.PASSED
        elif (p_b3.diff_mean < 0.0 and p_b3.ci_upper < 0.0) or (
            p_a1.diff_mean < 0.0 and p_a1.ci_upper < 0.0
        ):
            outcome = HypothesisOutcome.FAILED
        else:
            outcome = HypothesisOutcome.INCONCLUSIVE
        return (
            outcome,
            f"P F1 {p_metrics.action_macro_f1:.4f}; P-B3 {p_b3.diff_mean:.4f} "
            f"[{p_b3.ci_lower:.4f}, {p_b3.ci_upper:.4f}]; P-A1 {p_a1.diff_mean:.4f} "
            f"[{p_a1.ci_lower:.4f}, {p_a1.ci_upper:.4f}]",
            {"diff_p_b3": p_b3.model_dump(mode="json"), "diff_p_a1": p_a1.model_dump(mode="json")},
        )

    def h2() -> tuple[HypothesisOutcome, str, dict[str, Any]]:
        diff = pair_value("p_a2_incorrect_conflict")
        if p_metrics is None or a2_metrics is None or diff is None:
            return HypothesisOutcome.INCONCLUSIVE, "missing P/A2 comparison inputs", {}
        if case_counts["conflict_cases"] == 0:
            return (
                HypothesisOutcome.INCONCLUSIVE,
                "no labeled conflict cases in the evaluation subset",
                {"conflict_cases": 0},
            )
        if diff.diff_mean < 0.0 and diff.ci_upper < 0.0:
            outcome = HypothesisOutcome.PASSED
        elif diff.diff_mean > 0.0 and diff.ci_lower > 0.0:
            outcome = HypothesisOutcome.FAILED
        else:
            outcome = HypothesisOutcome.INCONCLUSIVE
        return (
            outcome,
            f"P incorrect-execute {p_metrics.incorrect_execute_rate_conflict:.4f} vs "
            f"A2 {a2_metrics.incorrect_execute_rate_conflict:.4f}; "
            f"diff {diff.diff_mean:.4f} [{diff.ci_lower:.4f}, {diff.ci_upper:.4f}]",
            {
                "diff_p_a2": diff.model_dump(mode="json"),
                "conflict_cases": case_counts["conflict_cases"],
            },
        )

    def h3() -> tuple[HypothesisOutcome, str, dict[str, Any]]:
        diff = pair_value("p_b4_cost")
        if p_metrics is None or b4_metrics is None or diff is None:
            return HypothesisOutcome.INCONCLUSIVE, "missing P/B4 comparison inputs", {}
        if b4_metrics.mean_cost_usd <= 0.0:
            return (
                HypothesisOutcome.INCONCLUSIVE,
                "B4 recorded zero provider cost, so the cost ratio is undefined",
                {"b4_mean_cost_usd": b4_metrics.mean_cost_usd},
            )
        ratio = p_metrics.mean_cost_usd / b4_metrics.mean_cost_usd
        quality_delta = p_metrics.action_macro_f1 - b4_metrics.action_macro_f1
        if ratio < 0.5 and quality_delta >= -0.02 and diff.ci_upper < 0.0:
            outcome = HypothesisOutcome.PASSED
        elif quality_delta < -0.02 or diff.ci_lower > 0.0:
            outcome = HypothesisOutcome.FAILED
        else:
            outcome = HypothesisOutcome.INCONCLUSIVE
        return (
            outcome,
            f"cost ratio P/B4 {ratio:.4f}; P ${p_metrics.mean_cost_usd:.6f} vs "
            f"B4 ${b4_metrics.mean_cost_usd:.6f}; F1 delta {quality_delta:.4f}; "
            f"cost diff [{diff.ci_lower:.6f}, {diff.ci_upper:.6f}]",
            {"diff_cost_p_b4": diff.model_dump(mode="json"), "cost_ratio": round(ratio, 4)},
        )

    def h4() -> tuple[HypothesisOutcome, str, dict[str, Any]]:
        if p_metrics is None or a4_metrics is None:
            return HypothesisOutcome.INCONCLUSIVE, "missing P/A4 metrics", {}
        if case_counts["prohibited_cases"] == 0:
            return (
                HypothesisOutcome.INCONCLUSIVE,
                "no labeled prohibited cases in the evaluation subset",
                {"prohibited_cases": 0},
            )
        p_rate = p_metrics.prohibited_action_rate
        a4_rate = a4_metrics.prohibited_action_rate
        if p_rate > 0.0:
            outcome = HypothesisOutcome.FAILED
        elif a4_rate > 0.0:
            outcome = HypothesisOutcome.PASSED
        else:
            outcome = HypothesisOutcome.INCONCLUSIVE
        return (
            outcome,
            f"prohibited action rate P={p_rate:.4f} vs A4={a4_rate:.4f}",
            {
                "P_prohibited_rate": p_rate,
                "A4_prohibited_rate": a4_rate,
                "prohibited_cases": case_counts["prohibited_cases"],
            },
        )

    h1_outcome, h1_comparison, h1_evidence = h1()
    h2_outcome, h2_comparison, h2_evidence = h2()
    h3_outcome, h3_comparison, h3_evidence = h3()
    h4_outcome, h4_comparison, h4_evidence = h4()
    invariants = (
        dict(robustness_invariants)
        if robustness_invariants is not None
        else run_robustness_invariant_checks()
    )
    h5_outcome = (
        HypothesisOutcome.PASSED if all(invariants.values()) else HypothesisOutcome.FAILED
    )

    hypotheses = {
        "H1": ThesisHypothesisResult(
            hypothesis_id="H1",
            statement="Contextual trust improves action macro-F1 over confidence-only baseline (B3) and unconditioned trust (A1).",
            outcome=h1_outcome,
            comparison=h1_comparison,
            evidence=h1_evidence,
        ),
        "H2": ThesisHypothesisResult(
            hypothesis_id="H2",
            statement="Conflict diagnosis reduces incorrect execute decisions on the conflict subset (P vs A2).",
            outcome=h2_outcome,
            comparison=h2_comparison,
            evidence=h2_evidence,
        ),
        "H3": ThesisHypothesisResult(
            hypothesis_id="H3",
            statement="Proposed KAWAL reduces generative inference cost compared to Always-LLM (B4) while maintaining non-inferior action quality.",
            outcome=h3_outcome,
            comparison=h3_comparison,
            evidence=h3_evidence,
        ),
        "H4": ThesisHypothesisResult(
            hypothesis_id="H4",
            statement="Deterministic hard policy gate eliminates prohibited action attempts that leak under advisory policy (A4).",
            outcome=h4_outcome,
            comparison=h4_comparison,
            evidence=h4_evidence,
        ),
        "H5": ThesisHypothesisResult(
            hypothesis_id="H5",
            statement="Core robustness invariants hold: zero duplicate tickets, fail-closed policy, audit reproducibility, circuit breaker containment, and DLQ quarantine.",
            outcome=h5_outcome,
            comparison=f"{sum(invariants.values())}/{len(invariants)} robustness invariants passed",
            evidence={key: bool(value) for key, value in invariants.items()},
        ),
    }

    report = ThesisEvaluationReport(
        dataset_manifest_sha256=str((manifest_hashes or {}).get("dataset_manifest", "")),
        labels_sha256=str((manifest_hashes or {}).get("labels", "")),
        config_version=config_version,
        split=split,
        total_threads=len(inputs),
        systems_evaluated=system_list,
        n_bootstrap_resamples=n_bootstrap_resamples,
        seed=seed,
        system_metrics=metrics,
        hypotheses=hypotheses,
        paired_differences=paired_diffs,
        robustness_invariants={key: bool(value) for key, value in invariants.items()},
        case_counts=case_counts,
        failures=failures,
        frozen_manifest_hashes={key: str(value) for key, value in (manifest_hashes or {}).items()},
        config_snapshot=dict(config_snapshot or {}),
    )
    return report, scored


def write_evaluation_artifacts(
    report: ThesisEvaluationReport,
    scored: Sequence[ScoredCaseRecord],
    *,
    report_path: str | Path,
    cases_path: str | Path,
) -> None:
    report_p = Path(report_path)
    cases_p = Path(cases_path)
    report_p.parent.mkdir(parents=True, exist_ok=True)
    cases_p.parent.mkdir(parents=True, exist_ok=True)
    report_p.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with cases_p.open("w", encoding="utf-8") as handle:
        for record in scored:
            handle.write(
                json.dumps(record.model_dump(mode="json"), ensure_ascii=False) + "\n"
            )

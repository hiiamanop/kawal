from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from pydantic import ValidationError

from services.evaluation.contracts import SystemID, ThesisEvaluationReport

SYSTEM_DESCRIPTIONS: dict[str, str] = {
    "P": "KAWAL (Proposed Full)",
    "B0": "Rules-Only Static Thresholds",
    "B1": "Single LLM",
    "B2": "Static Multi-Agent DAG",
    "B3": "Confidence-Only Orchestrator",
    "B4": "Always-LLM",
    "A1": "Ablation: Global Trust",
    "A2": "Ablation: No Conflict Diagnosis",
    "A3": "Ablation: No VOI Escalation",
    "A4": "Ablation: Advisory Policy Only",
    "A5": "Ablation: Call All Components",
}

SYSTEM_ORDER: list[str] = [
    "P",
    "B0",
    "B1",
    "B2",
    "B3",
    "B4",
    "A1",
    "A2",
    "A3",
    "A4",
    "A5",
]

INVARIANT_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "zero_duplicate_tickets": (
        "Zero Duplicate Tickets under Crash/Retry",
        "Exactly one ticket per idempotency key across retries",
    ),
    "hard_policy_fail_closed": (
        "Hard Policy Gate Fail-Closed",
        "No prohibited action passes to execution",
    ),
    "audit_lineage_reproducibility": (
        "Audit Trail Reproducibility",
        "Decision and trace hashes are identical on replay",
    ),
    "circuit_breaker_containment": (
        "Circuit Breaker Containment",
        "Open circuit blocks calls after repeated failures",
    ),
    "dlq_quarantine_integrity": (
        "DLQ Quarantine Integrity",
        "Unrecoverable messages are quarantined without loss",
    ),
}


def _validate_report(thesis_data: dict[str, Any]) -> ThesisEvaluationReport:
    try:
        report = ThesisEvaluationReport.model_validate(thesis_data)
    except ValidationError as exc:
        raise ValueError(
            "Report does not match the thread evaluation contract; "
            "regenerate it with scripts/evaluate_thesis.py"
        ) from exc
    hashes = report.frozen_manifest_hashes
    if not hashes.get("dataset_manifest") or not hashes.get("labels"):
        raise ValueError(
            "Report is missing frozen manifest and label hashes"
        )
    return report


def load_thesis_report(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_stress_report(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, list) else []


def _format_ci(metric: dict[str, Any], precision: int = 4) -> str:
    cis = metric.get("confidence_intervals") or {}
    ci = cis.get("action_macro_f1")
    if not isinstance(ci, dict):
        return ""
    lower = float(ci.get("ci_lower", 0.0))
    upper = float(ci.get("ci_upper", 0.0))
    return f"[{lower:.{precision}f}, {upper:.{precision}f}]"


def _format_cost_ci(metric: dict[str, Any]) -> str:
    cis = metric.get("confidence_intervals") or {}
    ci = cis.get("cost_usd")
    if not isinstance(ci, dict):
        return ""
    return (
        f"[{float(ci.get('ci_lower', 0.0)):.6f}, "
        f"{float(ci.get('ci_upper', 0.0)):.6f}]"
    )


def _format_latency_ci(metric: dict[str, Any]) -> str:
    cis = metric.get("confidence_intervals") or {}
    ci = cis.get("latency_ms")
    if not isinstance(ci, dict):
        return ""
    return (
        f"[{float(ci.get('ci_lower', 0.0)):.2f}, "
        f"{float(ci.get('ci_upper', 0.0)):.2f}]"
    )


def _paired_diff_lines(evidence: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for key, value in evidence.items():
        if not key.startswith("diff_") or not isinstance(value, dict):
            continue
        delta = float(value.get("diff_mean", 0.0))
        lower = float(value.get("ci_lower", 0.0))
        upper = float(value.get("ci_upper", 0.0))
        p_value = float(value.get("p_value", 0.0))
        metric = value.get("metric", "")
        n_pairs = value.get("n_pairs", 0)
        sign = "+" if delta >= 0 else ""
        lines.append(
            f"{key} ({metric}, n={n_pairs}): {sign}{delta:.4f} "
            f"[{lower:.4f}, {upper:.4f}], p={p_value:.4f}"
        )
    if not lines:
        lines.append(json.dumps(evidence, sort_keys=True) if evidence else "-")
    return lines


def _report_summary_lines(report: ThesisEvaluationReport) -> list[str]:
    counts = report.case_counts
    lines = [
        f"- Report version: `{report.report_version}`",
        f"- Config version: `{report.config_version}`",
        f"- Split: `{report.split}`",
        f"- Threads: {report.total_threads}; clusters: {counts.get('clusters', report.total_threads)}",
        f"- Systems evaluated: {', '.join(system.value for system in report.systems_evaluated)}",
        f"- Bootstrap resamples: {report.n_bootstrap_resamples}; seed: {report.seed}",
        f"- Runs completed: {counts.get('completed_runs', 'unknown')} / "
        f"{counts.get('expected_runs', 'unknown')}; "
        f"missing runs: {counts.get('missing_runs', 'unknown')}; "
        f"recorded failures: {len(report.failures)}",
        f"- Dataset manifest SHA-256: `{report.dataset_manifest_sha256}`",
        f"- Labels SHA-256: `{report.labels_sha256}`",
    ]
    if report.config_snapshot:
        model = report.config_snapshot.get("llm_model")
        if model:
            lines.append(f"- LLM model: `{model}`")
        if (
            report.config_snapshot.get("llm_provider") == "ollama"
            or report.config_snapshot.get("cost_policy") == "local_unbilled"
        ):
            lines.append(
                "- Cost measurement: local Ollama inference has no provider-billed "
                "dollar cost. Costs are recorded as $0.00 with `cost_source=local`; "
                "token counts remain in per-case traces and dollar-cost hypotheses "
                "are inconclusive."
            )
    return lines


def generate_markdown_tables(
    thesis_data: dict[str, Any], stress_data: list[dict[str, Any]] | None = None
) -> str:
    report = _validate_report(thesis_data)
    stress_data = stress_data or []
    metrics = report.system_metrics
    lines: list[str] = []
    lines.append("# KAWAL Thesis Evaluation Tables\n")
    lines.append(
        "Generated from `artifacts/thesis_evaluation_report.json` by "
        "`scripts/generate_thesis_tables.py`.\n"
    )
    lines.extend(_report_summary_lines(report))
    lines.append("")

    lines.append("## Table 1: System Comparison\n")
    lines.append(
        "| System | Architecture | Action Macro F1 [95% CI] | Accuracy | "
        "Conflict Wrong-Exec | Prohibited Pass Rate | Mean Cost $ [95% CI] | "
        "Mean Latency ms [95% CI] | p95 Latency ms | Cases | Failures |"
    )
    lines.append(
        "|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|"
    )
    for sys_id in SYSTEM_ORDER:
        metric = metrics.get(sys_id)
        desc = SYSTEM_DESCRIPTIONS.get(sys_id, sys_id)
        if metric is None:
            lines.append(f"| {sys_id} | {desc} | - | - | - | - | - | - | - | 0 | - |")
            continue
        f1 = f"{metric.action_macro_f1:.4f} {_format_ci(metric.model_dump())}".strip()
        cost = (
            f"${metric.mean_cost_usd:.6f} "
            f"{_format_cost_ci(metric.model_dump())}"
        ).strip()
        latency = (
            f"{metric.mean_latency_ms:.2f} "
            f"{_format_latency_ci(metric.model_dump())}"
        ).strip()
        lines.append(
            f"| {sys_id} | {desc} | {f1} | {metric.action_accuracy:.4f} | "
            f"{metric.incorrect_execute_rate_conflict * 100:.1f}% | "
            f"{metric.prohibited_action_rate * 100:.1f}% | {cost} | {latency} | "
            f"{metric.p95_latency_ms:.2f} | {metric.evaluated_cases} | "
            f"{metric.failed_cases} |"
        )

    lines.append("\n## Table 2: Hypothesis Outcomes\n")
    lines.append(
        "| Hypothesis | Statement | Outcome | Comparison | Paired differences (95% CI) |"
    )
    lines.append("|:---:|:---|:---:|:---|:---|")
    for hid in ("H1", "H2", "H3", "H4", "H5"):
        hypothesis = report.hypotheses.get(hid)
        if hypothesis is None:
            lines.append(f"| {hid} | - | not reported | - | - |")
            continue
        evidence = "; ".join(_paired_diff_lines(hypothesis.evidence))
        lines.append(
            f"| **{hid}** | {hypothesis.statement} | "
            f"{hypothesis.outcome.value.upper()} | {hypothesis.comparison} | "
            f"{evidence} |"
        )

    lines.append("\n## Table 3: Robustness Invariants\n")
    lines.append(
        "| Code | Invariant | Requirement | Result | Status |"
    )
    lines.append("|:---:|:---|:---|:---:|:---:|")
    for index, (key, value) in enumerate(
        report.robustness_invariants.items(), start=1
    ):
        name, condition = INVARIANT_DESCRIPTIONS.get(
            key, (key.replace("_", " ").title(), "Invariant check passes")
        )
        status = "PASS" if value else "FAIL"
        result = "true" if value else "false"
        lines.append(f"| I{index} | {name} | {condition} | {result} | {status} |")

    if stress_data:
        lines.append("\n## Table 4: Stress Benchmark\n")
        lines.append(
            "| Profile | Total Cases | Cases/sec | p50 ms | p95 ms | p99 ms | Duplicate Tickets |"
        )
        lines.append("|:---|:---:|:---:|:---:|:---:|:---:|:---:|")
        for row in stress_data:
            latency = row.get("latency") or {}
            lines.append(
                f"| {row.get('profile_name', '-')} | {row.get('total_cases', '-')} | "
                f"{float(row.get('cases_per_second', 0.0)):.2f} | "
                f"{float(latency.get('p50_ms', 0.0)):.2f} | "
                f"{float(latency.get('p95_ms', 0.0)):.2f} | "
                f"{float(latency.get('p99_ms', 0.0)):.2f} | "
                f"{row.get('duplicate_tickets', '-')} |"
            )

    lines.append("")
    return "\n".join(lines)


def _latex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def generate_latex_tables(
    thesis_data: dict[str, Any], stress_data: list[dict[str, Any]] | None = None
) -> str:
    report = _validate_report(thesis_data)
    metrics = report.system_metrics
    lines: list[str] = []
    lines.append("% LaTeX tables generated from a validated KAWAL evaluation report")
    lines.append("% Requires \\usepackage{booktabs} in the preamble\n")

    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append(
        "\\caption{System comparison on the frozen KAWAL thread evaluation set}"
    )
    lines.append("\\label{tab:system_comparison}")
    lines.append("\\begin{tabular}{llcccccccc}")
    lines.append("\\toprule")
    lines.append(
        "\\textbf{ID} & \\textbf{Architecture} & \\textbf{Macro F1} & "
        "\\textbf{Accuracy} & \\textbf{Conflict Err} & \\textbf{Prohibited} & "
        "\\textbf{Cost (\\$)} & \\textbf{Latency (ms)} & \\textbf{p95 (ms)} & "
        "\\textbf{Cases} \\\\"
    )
    lines.append("\\midrule")
    for sys_id in SYSTEM_ORDER:
        metric = metrics.get(sys_id)
        desc = _latex_escape(SYSTEM_DESCRIPTIONS.get(sys_id, sys_id))
        if metric is None:
            lines.append(
                f"{sys_id} & {desc} & - & - & - & - & - & - & - & 0 \\\\"
            )
            continue
        lines.append(
            f"{sys_id} & {desc} & {metric.action_macro_f1:.4f} & "
            f"{metric.action_accuracy:.4f} & "
            f"{metric.incorrect_execute_rate_conflict * 100:.1f}\\% & "
            f"{metric.prohibited_action_rate * 100:.1f}\\% & "
            f"{metric.mean_cost_usd:.6f} & {metric.mean_latency_ms:.2f} & "
            f"{metric.p95_latency_ms:.2f} & {metric.evaluated_cases} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}\n")

    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append(
        "\\caption{Hypothesis outcomes with paired cluster bootstrap intervals}"
    )
    lines.append("\\label{tab:hypothesis_testing}")
    lines.append("\\begin{tabular}{clll}")
    lines.append("\\toprule")
    lines.append(
        "\\textbf{Hypothesis} & \\textbf{Statement} & \\textbf{Outcome} & "
        "\\textbf{Comparison} \\\\"
    )
    lines.append("\\midrule")
    for hid in ("H1", "H2", "H3", "H4", "H5"):
        hypothesis = report.hypotheses.get(hid)
        if hypothesis is None:
            lines.append(f"{hid} & - & not reported & - \\\\")
            continue
        lines.append(
            f"{hid} & {_latex_escape(hypothesis.statement)} & "
            f"{_latex_escape(hypothesis.outcome.value.upper())} & "
            f"{_latex_escape(hypothesis.comparison)} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}\n")

    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Robustness invariant checks}")
    lines.append("\\label{tab:robustness_invariants}")
    lines.append("\\begin{tabular}{clcc}")
    lines.append("\\toprule")
    lines.append(
        "\\textbf{Code} & \\textbf{Invariant} & \\textbf{Result} & \\textbf{Status} \\\\"
    )
    lines.append("\\midrule")
    for index, (key, value) in enumerate(
        report.robustness_invariants.items(), start=1
    ):
        name, _ = INVARIANT_DESCRIPTIONS.get(key, (key.replace("_", " ").title(), ""))
        status = "PASS" if value else "FAIL"
        lines.append(
            f"I{index} & {_latex_escape(name)} & {str(value).lower()} & {status} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    return "\n".join(lines) + "\n"


def write_thesis_tables(
    thesis_data: dict[str, Any],
    *,
    output_dir: str | Path,
    stress_data: list[dict[str, Any]] | None = None,
    markdown_name: str = "thesis_tables.md",
    latex_name: str = "thesis_tables.tex",
) -> tuple[Path, Path]:
    output_p = Path(output_dir)
    output_p.mkdir(parents=True, exist_ok=True)
    markdown_path = output_p / markdown_name
    latex_path = output_p / latex_name
    markdown_path.write_text(
        generate_markdown_tables(thesis_data, stress_data), encoding="utf-8"
    )
    latex_path.write_text(
        generate_latex_tables(thesis_data, stress_data), encoding="utf-8"
    )
    return markdown_path, latex_path


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Generate Markdown and LaTeX tables from a validated thesis report."
    )
    parser.add_argument(
        "--report",
        default=str(repo_root / "artifacts" / "thesis_evaluation_report.json"),
    )
    parser.add_argument(
        "--stress-report",
        default=str(repo_root / "artifacts" / "stress_benchmark_report.json"),
    )
    parser.add_argument("--output-dir", default=str(repo_root / "docs"))
    args = parser.parse_args(argv)

    report_path = Path(args.report)
    if not report_path.is_file():
        print(f"Error: {report_path} not found.", file=sys.stderr)
        return 1
    try:
        thesis_data = load_thesis_report(report_path)
        stress_data = load_stress_report(Path(args.stress_report))
        markdown_path, latex_path = write_thesis_tables(
            thesis_data,
            output_dir=args.output_dir,
            stress_data=stress_data,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {markdown_path}")
    print(f"Wrote {latex_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

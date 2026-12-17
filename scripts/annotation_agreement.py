#!/usr/bin/env python3
"""Compare two independent KAWAL thread annotation files."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.models import Category, DecisionMode, RiskLevel
from services.evaluation.contracts import GoldLabel

AGR_FIELDS: tuple[str, ...] = (
    "gold_action",
    "gold_category",
    "gold_risk",
    "gold_source_intent",
    "gold_location_quality",
    "is_conflict_case",
    "is_prohibited_case",
)


def _value(label: GoldLabel, field: str) -> str | bool:
    value = getattr(label, field)
    if isinstance(value, (DecisionMode, Category, RiskLevel)):
        return value.value
    return value


def load_annotation_file(path: str | Path) -> dict[str, GoldLabel]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_labels = payload.get("labels") if isinstance(payload, dict) else payload
    if not isinstance(raw_labels, list):
        raise ValueError(f"INVALID_LABELS_FILE: {path}")
    labels: dict[str, GoldLabel] = {}
    for item in raw_labels:
        label = GoldLabel.model_validate(item)
        if label.thread_id in labels:
            raise ValueError(f"DUPLICATE_THREAD_LABEL: {label.thread_id}")
        labels[label.thread_id] = label
    return labels


def cohen_kappa(values_a: list[str | bool], values_b: list[str | bool]) -> float:
    if len(values_a) != len(values_b):
        raise ValueError("Annotation sequences must have the same length")
    n = len(values_a)
    if n == 0:
        return 0.0
    observed = sum(a == b for a, b in zip(values_a, values_b)) / n
    counts_a = Counter(values_a)
    counts_b = Counter(values_b)
    expected = sum(
        (counts_a.get(value, 0) / n) * (counts_b.get(value, 0) / n)
        for value in set(counts_a) | set(counts_b)
    )
    if 1.0 - expected < 1e-12:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def compute_annotation_agreement(
    labels_a: dict[str, GoldLabel],
    labels_b: dict[str, GoldLabel],
    *,
    annotator_a: str = "annotator_a",
    annotator_b: str = "annotator_b",
) -> dict[str, Any]:
    ids_a = set(labels_a)
    ids_b = set(labels_b)
    common_ids = sorted(ids_a & ids_b)
    if not common_ids:
        raise ValueError("NO_COMMON_THREADS")
    field_reports: dict[str, dict[str, Any]] = {}
    disagreements: list[dict[str, Any]] = []
    full_agreement_ids: list[str] = []
    for thread_id in common_ids:
        label_a = labels_a[thread_id]
        label_b = labels_b[thread_id]
        agrees_all = True
        for field in AGR_FIELDS:
            value_a = _value(label_a, field)
            value_b = _value(label_b, field)
            if value_a != value_b:
                agrees_all = False
                disagreements.append(
                    {
                        "thread_id": thread_id,
                        "field": field,
                        "annotator_a": value_a,
                        "annotator_b": value_b,
                    }
                )
        if agrees_all:
            full_agreement_ids.append(thread_id)

    for field in AGR_FIELDS:
        values_a = [_value(labels_a[thread_id], field) for thread_id in common_ids]
        values_b = [_value(labels_b[thread_id], field) for thread_id in common_ids]
        agreements = sum(a == b for a, b in zip(values_a, values_b))
        n = len(common_ids)
        field_reports[field] = {
            "compared": n,
            "agreements": agreements,
            "agreement_rate": round(agreements / n, 4),
            "cohen_kappa": round(cohen_kappa(values_a, values_b), 4),
        }

    return {
        "annotator_a": annotator_a,
        "annotator_b": annotator_b,
        "threads_compared": len(common_ids),
        "only_in_a": sorted(ids_a - ids_b),
        "only_in_b": sorted(ids_b - ids_a),
        "full_agreement_threads": len(full_agreement_ids),
        "full_agreement_rate": round(len(full_agreement_ids) / len(common_ids), 4),
        "fields": field_reports,
        "disagreements": disagreements,
    }


def agreement_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# KAWAL Double Annotation Agreement Report",
        "",
        f"- Annotator A: `{report['annotator_a']}`",
        f"- Annotator B: `{report['annotator_b']}`",
        f"- Threads compared: {report['threads_compared']}",
        f"- Full label agreement: {report['full_agreement_threads']}/"
        f"{report['threads_compared']} ({report['full_agreement_rate'] * 100:.1f}%)",
        f"- Only in A: {len(report['only_in_a'])}",
        f"- Only in B: {len(report['only_in_b'])}",
        "",
        "## Field agreement",
        "",
        "| Field | Compared | Agreements | Agreement rate | Cohen's kappa |",
        "|:---|---:|---:|---:|---:|",
    ]
    for field, values in report["fields"].items():
        lines.append(
            f"| {field} | {values['compared']} | {values['agreements']} | "
            f"{values['agreement_rate'] * 100:.1f}% | {values['cohen_kappa']:.4f} |"
        )
    lines.append("")
    if report["only_in_a"]:
        lines.append("Only in A: " + ", ".join(report["only_in_a"]))
        lines.append("")
    if report["only_in_b"]:
        lines.append("Only in B: " + ", ".join(report["only_in_b"]))
        lines.append("")
    lines.append("## Disagreements")
    lines.append("")
    if not report["disagreements"]:
        lines.append("No field disagreements.")
    else:
        lines.append("| Thread | Field | Annotator A | Annotator B |")
        lines.append("|:---|:---|:---|:---|")
        for item in report["disagreements"]:
            lines.append(
                f"| {item['thread_id']} | {item['field']} | "
                f"{item['annotator_a']} | {item['annotator_b']} |"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute agreement between two independent annotation files."
    )
    parser.add_argument("--annotator-a", required=True)
    parser.add_argument("--annotator-b", required=True)
    parser.add_argument("--name-a", default="annotator_a")
    parser.add_argument("--name-b", default="annotator_b")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-md", default=None)
    args = parser.parse_args(argv)

    try:
        labels_a = load_annotation_file(args.annotator_a)
        labels_b = load_annotation_file(args.annotator_b)
        report = compute_annotation_agreement(
            labels_a,
            labels_b,
            annotator_a=args.name_a,
            annotator_b=args.name_b,
        )
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    json_text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    markdown_text = agreement_markdown(report)
    if args.output_json:
        path = Path(args.output_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json_text, encoding="utf-8")
    if args.output_md:
        path = Path(args.output_md)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown_text, encoding="utf-8")
    if not args.output_json and not args.output_md:
        print(json_text, end="")
    else:
        print(
            f"Compared {report['threads_compared']} threads; "
            f"{len(report['disagreements'])} field disagreements."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

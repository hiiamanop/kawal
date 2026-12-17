from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_thesis_tables import load_stress_report, write_thesis_tables
from scripts.harness_llm_cli import add_llm_arguments, build_chat_client
from services.core.thread_decision import (
    DEFAULT_TRUST_PRIORS_PATH,
    ThreadDecisionConfig,
    TrustPriorConfig,
)
from services.evaluation.contracts import SystemID, ThesisEvaluationReport
from services.evaluation.runner import (
    DEFAULT_SYSTEMS,
    load_eval_dataset,
    run_thread_evaluation,
    write_evaluation_artifacts,
)
from services.evaluation.systems import (
    PROMPT_VERSION,
    DecisionLLMClient,
    OpenRouterDecisionClient,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the KAWAL thread evaluation on frozen snapshots and labels."
    )
    parser.add_argument(
        "--threads-dir",
        default=str(REPO_ROOT / "fixtures" / "x_threads"),
    )
    parser.add_argument(
        "--manifest",
        default=str(REPO_ROOT / "fixtures" / "x_threads_manifest.json"),
    )
    parser.add_argument(
        "--labels",
        default=str(REPO_ROOT / "fixtures" / "x_thread_labels.json"),
    )
    parser.add_argument(
        "--split",
        choices=("all", "train", "dev", "test"),
        default="all",
    )
    parser.add_argument(
        "--systems",
        default=",".join(system.value for system in DEFAULT_SYSTEMS),
        help="Comma-separated system IDs to evaluate.",
    )
    parser.add_argument(
        "--report-path",
        default=str(REPO_ROOT / "artifacts" / "thesis_evaluation_report.json"),
    )
    parser.add_argument(
        "--cases-path",
        default=str(REPO_ROOT / "artifacts" / "thesis_evaluation_cases.jsonl"),
    )
    parser.add_argument(
        "--tables-dir",
        default=str(REPO_ROOT / "docs"),
    )
    parser.add_argument(
        "--stress-report",
        default=str(REPO_ROOT / "artifacts" / "stress_benchmark_report.json"),
    )
    parser.add_argument("--skip-tables", action="store_true")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config-version", default="thread-eval-v1")
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--timeout-seconds", type=float, default=45.0)
    add_llm_arguments(parser)
    return parser


def _parse_systems(raw: str) -> tuple[SystemID, ...]:
    parsed: list[SystemID] = []
    for part in raw.split(","):
        value = part.strip().upper()
        if not value:
            continue
        try:
            parsed.append(SystemID(value))
        except ValueError as exc:
            raise ValueError(f"Unknown system id: {value}") from exc
    if not parsed:
        raise ValueError("At least one system is required")
    return tuple(dict.fromkeys(parsed))


def main(
    argv: list[str] | None = None,
    *,
    llm_client: DecisionLLMClient | None = None,
) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        systems = _parse_systems(args.systems)
        inputs, labels, manifest_hashes = load_eval_dataset(
            threads_dir=args.threads_dir,
            manifest_path=args.manifest,
            labels_path=args.labels,
            split=args.split,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    chat_client: Any | None = None
    if llm_client is None:
        try:
            chat_client = build_chat_client(args)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        llm_client = OpenRouterDecisionClient(
            chat_client,
            max_tokens=args.max_tokens,
            timeout_seconds=args.timeout_seconds,
        )
    model_id = getattr(
        chat_client,
        "model_id",
        getattr(llm_client, "model_id", "injected-client"),
    )
    trust_priors = TrustPriorConfig.from_file(DEFAULT_TRUST_PRIORS_PATH)
    config_snapshot = {
        "systems": [system.value for system in systems],
        "split": args.split,
        "bootstrap_resamples": args.bootstrap_resamples,
        "seed": args.seed,
        "llm_adapter": type(llm_client).__name__,
        "llm_model": model_id,
        "llm_max_tokens": args.max_tokens,
        "llm_timeout_seconds": args.timeout_seconds,
        "llm_input_price_per_million": args.input_price_per_million,
        "llm_output_price_per_million": args.output_price_per_million,
        "cassette_path": args.cassette,
        "cassette_mode": (
            None
            if not args.cassette
            else "replay" if args.replay_cassette else "record"
        ),
        "prompt_version": PROMPT_VERSION,
        "decision_config": ThreadDecisionConfig().model_dump(mode="json"),
        "trust_priors_version": trust_priors.version,
        "trust_priors_sha256": hashlib.sha256(
            DEFAULT_TRUST_PRIORS_PATH.read_bytes()
        ).hexdigest(),
    }

    report, scored = run_thread_evaluation(
        inputs,
        labels,
        systems=systems,
        llm_client=llm_client,
        n_bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed,
        config_version=args.config_version,
        split=args.split,
        manifest_hashes=manifest_hashes,
        config_snapshot=config_snapshot,
    )
    write_evaluation_artifacts(
        report,
        scored,
        report_path=args.report_path,
        cases_path=args.cases_path,
    )
    if not args.skip_tables:
        write_thesis_tables(
            report.model_dump(mode="json"),
            output_dir=args.tables_dir,
            stress_data=load_stress_report(Path(args.stress_report)),
        )

    print(
        f"Evaluated {report.total_threads} threads across {len(systems)} systems "
        f"({report.case_counts.get('completed_runs', 0)}/"
        f"{report.case_counts.get('expected_runs', 0)} runs completed)."
    )
    for hid in ("H1", "H2", "H3", "H4", "H5"):
        hypothesis = report.hypotheses[hid]
        print(f"{hid}: {hypothesis.outcome.value.upper()} — {hypothesis.comparison}")
    if report.failures:
        print(f"Recorded {len(report.failures)} failed runs.", file=sys.stderr)
        for failure in report.failures[:10]:
            print(
                f"  {failure.get('system_id')} {failure.get('thread_id')}: "
                f"{failure.get('code') or failure.get('error_type')}",
                file=sys.stderr,
            )
    print(f"Report written to {Path(args.report_path)}")
    print(f"Per-case artifacts written to {Path(args.cases_path)}")
    if not args.skip_tables:
        print(f"Tables written to {Path(args.tables_dir)}")
    return 0 if not report.failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

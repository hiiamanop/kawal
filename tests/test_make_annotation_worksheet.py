from __future__ import annotations

import hashlib
import json
from pathlib import Path

from contracts.harness import SourceThread, ThreadPost
from scripts.make_annotation_worksheet import (
    load_unlabeled_entries,
    main as worksheet_main,
)
from services.evaluation.contracts import GoldLabel


def _write_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    threads_dir = tmp_path / "threads"
    threads_dir.mkdir()
    entries = []
    for thread_id, text in (
        ("t1", "Lapor jalan rusak parah di Jl. Kopo Bandung."),
        ("t2", "Jalan berlubang di Bandung belum diperbaiki."),
    ):
        thread = SourceThread(
            thread_id=thread_id,
            root_post_id=thread_id,
            url=f"https://x.com/warga/status/{thread_id}",
            posts=(
                ThreadPost(
                    post_id=thread_id,
                    author_handle="warga",
                    text=text,
                    is_root=True,
                    hashtags=("#Bandung",),
                ),
            ),
        )
        path = threads_dir / f"x_thread_{thread_id}.json"
        path.write_text(json.dumps({"thread": thread.model_dump(mode="json")}))
        entries.append(
            {
                "thread_id": thread_id,
                "file": f"threads/{path.name}",
                "category_hint": "ROAD",
                "query": "lapor jalan rusak bandung",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"version": 1, "threads": entries}))
    labels = tmp_path / "labels.json"
    label = GoldLabel(
        thread_id="t1",
        gold_action="EXECUTE",
        gold_category="ROAD",
        gold_risk="MEDIUM",
        gold_source_intent="CITIZEN_COMPLAINT",
        gold_location_quality="SPECIFIC",
        annotator_ids=("owner",),
        evidence_note="Road and location are named.",
    )
    labels.write_text(
        json.dumps(
            {
                "labels": [
                    label.model_dump(mode="json"),
                ]
            }
        )
    )
    return manifest, labels, threads_dir


def test_load_unlabeled_entries_skips_labeled_and_validates_hash(tmp_path: Path) -> None:
    manifest, labels, _ = _write_fixture(tmp_path)
    rows = load_unlabeled_entries([str(manifest)], [str(labels)])
    assert [row["thread_id"] for row in rows] == ["t2"]
    assert rows[0]["post_count"] == 1
    assert rows[0]["category_hint"] == "ROAD"
    assert "Jalan berlubang" in rows[0]["root_excerpt"]


def test_load_unlabeled_entries_rejects_hash_mismatch(tmp_path: Path) -> None:
    manifest, _, threads_dir = _write_fixture(tmp_path)
    path = threads_dir / "x_thread_t2.json"
    path.write_text(path.read_text() + " ")
    try:
        load_unlabeled_entries([str(manifest)])
    except ValueError as exc:
        assert "SNAPSHOT_HASH_MISMATCH" in str(exc)
    else:
        raise AssertionError("expected hash mismatch")


def test_worksheet_cli_writes_markdown(tmp_path: Path) -> None:
    manifest, labels, _ = _write_fixture(tmp_path)
    output = tmp_path / "worksheet.md"
    assert (
        worksheet_main(
            [
                "--manifest",
                str(manifest),
                "--labels",
                str(labels),
                "--output",
                str(output),
                "--title",
                "Pilot Worksheet",
            ]
        )
        == 0
    )
    text = output.read_text()
    assert "# Pilot Worksheet" in text
    assert "t2" in text
    assert "t1" not in text
    assert "docs/annotation-rubric.md" in text

#!/usr/bin/env python3
"""Generate a Markdown annotation worksheet from frozen thread manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from services.evaluation.contracts import GoldLabel
from services.harness.sources import ReplayXThreadSource


def _entry_path(manifest_path: Path, entry: dict[str, Any]) -> Path:
    raw_file = str(entry.get("file", ""))
    candidates = [
        manifest_path.parent / raw_file,
        REPO_ROOT / raw_file,
        REPO_ROOT / "fixtures" / raw_file,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ValueError(f"THREAD_FILE_NOT_FOUND: {entry.get('thread_id')}")


def load_labeled_ids(paths: list[str] | None) -> set[str]:
    labeled: set[str] = set()
    for raw_path in paths or []:
        payload = json.loads(Path(raw_path).read_text(encoding="utf-8"))
        raw_labels = payload.get("labels") if isinstance(payload, dict) else payload
        if not isinstance(raw_labels, list):
            raise ValueError(f"INVALID_LABELS_FILE: {raw_path}")
        for item in raw_labels:
            label = GoldLabel.model_validate(item)
            labeled.add(label.thread_id)
    return labeled


def load_unlabeled_entries(
    manifest_paths: list[str],
    labels_paths: list[str] | None = None,
) -> list[dict[str, Any]]:
    labeled_ids = load_labeled_ids(labels_paths)
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for raw_manifest in manifest_paths:
        manifest_path = Path(raw_manifest)
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = payload.get("threads") if isinstance(payload, dict) else None
        if not isinstance(entries, list):
            raise ValueError(f"INVALID_MANIFEST: {raw_manifest}")
        for entry in entries:
            if not isinstance(entry, dict) or not entry.get("thread_id"):
                continue
            thread_id = str(entry["thread_id"])
            if thread_id in seen or thread_id in labeled_ids:
                continue
            seen.add(thread_id)
            path = _entry_path(manifest_path, entry)
            expected_hash = entry.get("sha256")
            if expected_hash and hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
                raise ValueError(f"SNAPSHOT_HASH_MISMATCH: {thread_id}")
            thread = ReplayXThreadSource(path).fetch()
            if thread.thread_id != thread_id:
                raise ValueError(f"THREAD_ID_MISMATCH: {thread_id}")
            rows.append(
                {
                    "thread_id": thread_id,
                    "category_hint": entry.get("category_hint"),
                    "query": entry.get("query"),
                    "post_count": len(thread.posts),
                    "hashtags": list(thread.all_hashtags()),
                    "url": thread.url,
                    "file": str(path),
                    "root_excerpt": thread.root_post().text[:240].replace("\n", " "),
                    "thread": thread,
                }
            )
    rows.sort(key=lambda item: item["thread_id"])
    return rows


def _cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ").strip()


def render_worksheet(
    rows: list[dict[str, Any]],
    *,
    title: str,
    manifest_paths: list[str],
) -> str:
    lines = [f"# {title}\n"]
    lines.append(
        "Read the full frozen snapshot before choosing labels. Use "
        "`docs/annotation-rubric.md`. Do not inspect system predictions before "
        "finishing the annotation.\n"
    )
    lines.append(
        "Status: pending annotation. Manifests: "
        + ", ".join(f"`{path}`" for path in manifest_paths)
        + ".\n"
    )
    if not rows:
        lines.append("No unlabeled threads found in the supplied manifests.\n")
        return "\n".join(lines)

    lines.append("| Thread ID | Category hint | Posts | Hashtags | Snapshot file | Root excerpt |")
    lines.append("|:---|---|---:|---|---|---|")
    for row in rows:
        hashtags = ", ".join(row["hashtags"]) if row["hashtags"] else "-"
        lines.append(
            f"| `{row['thread_id']}` | {row['category_hint'] or '-'} | "
            f"{row['post_count']} | {_cell(hashtags)} | "
            f"`{row['file']}` | {_cell(row['root_excerpt'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a Markdown worksheet of unlabeled frozen threads."
    )
    parser.add_argument("--manifest", action="append", required=True)
    parser.add_argument("--labels", action="append", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--title",
        default="KAWAL Thesis Annotation Worksheet",
    )
    args = parser.parse_args(argv)
    try:
        rows = load_unlabeled_entries(args.manifest, args.labels)
        markdown = render_worksheet(
            rows,
            title=args.title,
            manifest_paths=args.manifest,
        )
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown, encoding="utf-8")
    print(f"Wrote worksheet with {len(rows)} unlabeled threads to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

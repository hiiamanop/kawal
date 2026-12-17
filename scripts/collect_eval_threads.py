#!/usr/bin/env python3
"""Collect frozen SourceThread snapshots for KAWAL evaluation.

Live collection is explicit and never runs in CI. Tests inject fake sources.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.harness import SourceThread
from contracts.models import Category
from services.harness.sources import (
    AgentReachSourceError,
    AgentReachXSource,
    AgentReachXThreadSource,
    SourceError,
)


@dataclass(frozen=True)
class QuerySpec:
    query: str
    category_hint: Category | None = None


DEFAULT_QUERIES: tuple[QuerySpec, ...] = (
    QuerySpec("lapor jalan rusak bandung", Category.ROAD),
    QuerySpec("lapor banjir bandung", Category.DRAINAGE_FLOOD),
    QuerySpec("lapor sampah menumpuk bandung", Category.WASTE),
    QuerySpec("lapor pdam bocor bandung", Category.CLEAN_WATER),
    QuerySpec("lapor ktp dukcapil bandung", Category.CIVIL_ADMIN),
    QuerySpec("lapor puskesmas bandung", Category.HEALTH_SERVICE),
    QuerySpec("lapor parkir liar bandung", Category.PUBLIC_ORDER),
    QuerySpec("lapor angkot bandung", Category.TRANSPORTATION),
    QuerySpec("lapor pohon tumbang bandung", Category.FIRE_RESCUE),
    QuerySpec("lapor bansos bandung", Category.SOCIAL_AFFAIRS),
    QuerySpec("lapor sekolah rusak bandung", Category.EDUCATION),
    QuerySpec("lapor taman rusak bandung", Category.PARKS_HOUSING),
    QuerySpec("lubang jalan bandung", Category.ROAD),
    QuerySpec("saluran air mampet bandung", Category.DRAINAGE_FLOOD),
    QuerySpec("tps ilegal bandung", Category.WASTE),
    QuerySpec("air pdam mati bandung", Category.CLEAN_WATER),
    QuerySpec("ktp belum jadi bandung", Category.CIVIL_ADMIN),
    QuerySpec("puskesmas tutup bandung", Category.HEALTH_SERVICE),
    QuerySpec("pungli parkir bandung", Category.PUBLIC_ORDER),
    QuerySpec("lampu lalu lintas mati bandung", Category.TRANSPORTATION),
    QuerySpec("kebakaran bandung", Category.FIRE_RESCUE),
    QuerySpec("bansos belum cair bandung", Category.SOCIAL_AFFAIRS),
    QuerySpec("sekolah rusak bandung", Category.EDUCATION),
    QuerySpec("taman kota bandung", Category.PARKS_HOUSING),
    QuerySpec("trotoar rusak bandung", Category.ROAD),
)


_THESIS_QUERY_SEEDS: tuple[tuple[Category, tuple[str, ...]], ...] = (
    (
        Category.ROAD,
        (
            "lapor jalan rusak bandung",
            "jalan berlubang parah bandung",
            "aspal jalan rusak bandung",
            "jalan amblas bandung",
            "trotoar rusak bandung",
            "jalan rusak kabupaten bandung",
        ),
    ),
    (
        Category.DRAINAGE_FLOOD,
        (
            "lapor banjir bandung",
            "banjir bandung selatan",
            "got tersumbat bandung",
            "selokan mampet bandung",
            "drainase tersumbat bandung",
            "banjir cimahi",
        ),
    ),
    (
        Category.WASTE,
        (
            "lapor sampah menumpuk bandung",
            "sampah berserakan bandung",
            "sampah liar bandung",
            "tps liar bandung",
            "tumpukan sampah bandung",
            "buang sampah sembarangan bandung",
        ),
    ),
    (
        Category.CLEAN_WATER,
        (
            "lapor pdam bocor bandung",
            "air pdam mati bandung",
            "pdam gangguan bandung",
            "air keruh bandung",
            "pdam bandung keluhan",
            "air bersih kampung bandung",
        ),
    ),
    (
        Category.CIVIL_ADMIN,
        (
            "lapor ktp dukcapil bandung",
            "ktp belum jadi bandung",
            "dukcapil bandung keluhan",
            "akta lahir belum jadi bandung",
            "kk belum jadi bandung",
            "ktp salah data bandung",
        ),
    ),
    (
        Category.HEALTH_SERVICE,
        (
            "lapor puskesmas bandung",
            "puskesmas tutup bandung",
            "puskesmas bandung keluhan",
            "antrean puskesmas bandung",
            "bpjs bandung susah",
            "rumah sakit bandung keluhan",
        ),
    ),
    (
        Category.PUBLIC_ORDER,
        (
            "lapor parkir liar bandung",
            "pungli parkir bandung",
            "pkl liar bandung",
            "pedagang kaki lima bandung",
            "parkir liar cimahi",
            "preman parkir bandung",
        ),
    ),
    (
        Category.TRANSPORTATION,
        (
            "lapor angkot bandung",
            "lampu lalu lintas mati bandung",
            "angkot bandung",
            "macet bandung",
            "terminal bandung rusak",
            "ojek online bandung keluhan",
        ),
    ),
    (
        Category.FIRE_RESCUE,
        (
            "lapor pohon tumbang bandung",
            "pohon roboh bandung",
            "kebakaran bandung",
            "kebakaran lahan bandung",
            "damkar bandung",
            "pohon tumbang cimahi",
        ),
    ),
    (
        Category.SOCIAL_AFFAIRS,
        (
            "lapor bansos bandung",
            "bansos belum cair bandung",
            "bantuan sosial bandung",
            "pkh bandung",
            "blt bandung",
            "bantuan lansia bandung",
        ),
    ),
    (
        Category.EDUCATION,
        (
            "lapor sekolah rusak bandung",
            "sekolah ambruk bandung",
            "atap sekolah bocor bandung",
            "spp mahal bandung",
            "guru bandung keluhan",
            "sekolah negeri bandung",
        ),
    ),
    (
        Category.PARKS_HOUSING,
        (
            "lapor taman rusak bandung",
            "taman rusak bandung",
            "taman bandung kotor",
            "fasilitas taman bandung",
            "rumah rusak bandung",
            "taman kota bandung rusak",
        ),
    ),
)

THESIS_QUERIES: tuple[QuerySpec, ...] = tuple(
    QuerySpec(query, category)
    for round_index in range(max(len(queries) for _, queries in _THESIS_QUERY_SEEDS))
    for category, queries in _THESIS_QUERY_SEEDS
    if round_index < len(queries)
    for query in (queries[round_index],)
)

THESIS_LOOKBACK_DAYS = 30
LOCATION_TERMS = ("bandung", "cimahi", "jabar", "jawa barat")
COMPLAINT_CUES = (
    "lapor",
    "melapor",
    "aduan",
    "keluhan",
    "tolong",
    "mohon",
    "bantu",
    "perbaiki",
    "diperbaiki",
    "benerin",
    "dibenerin",
    "beresin",
    "diberesin",
    "urusin",
    "kapan",
    "min ",
    "admin",
    "pemkot",
    "pemda",
    "dinas",
    "satpol",
    "tanggung jawab",
    "cek dong",
    "cek donk",
)
CATEGORY_TERMS: dict[Category, tuple[str, ...]] = {
    Category.ROAD: (
        "jalan",
        "lubang",
        "aspal",
        "trotoar",
        "amblas",
        "jembatan",
        "berlubang",
        "jalanan",
    ),
    Category.DRAINAGE_FLOOD: (
        "banjir",
        "got",
        "selokan",
        "drainase",
        "saluran",
        "genangan",
        "tergenang",
        "mampet",
    ),
    Category.WASTE: ("sampah", "tpa", "tps", "limbah", "bungkus", "kotoran"),
    Category.CLEAN_WATER: ("pdam", "air", "keruh", "bocor", "bersih"),
    Category.CIVIL_ADMIN: (
        "ktp",
        "dukcapil",
        "akta",
        "kartu keluarga",
        "kk",
        "nik",
        "kependudukan",
        "administrasi",
    ),
    Category.HEALTH_SERVICE: (
        "puskesmas",
        "rumah sakit",
        "bpjs",
        "dokter",
        "klinik",
        "obat",
        "pasien",
        "kesehatan",
    ),
    Category.PUBLIC_ORDER: (
        "parkir",
        "pkl",
        "pedagang",
        "preman",
        "pungli",
        "satpol",
        "jukir",
        "kaki lima",
    ),
    Category.TRANSPORTATION: (
        "angkot",
        "ojek",
        "bus",
        "terminal",
        "lampu",
        "macet",
        "lalu lintas",
        "transportasi",
        "trayek",
    ),
    Category.FIRE_RESCUE: (
        "pohon",
        "tumbang",
        "roboh",
        "kebakaran",
        "damkar",
        "penyelamatan",
        "banjir",
    ),
    Category.SOCIAL_AFFAIRS: (
        "bansos",
        "bantuan",
        "pkh",
        "blt",
        "lansia",
        "sosial",
        "disabilitas",
        "yatim",
    ),
    Category.EDUCATION: (
        "sekolah",
        "guru",
        "spp",
        "siswa",
        "atap",
        "pendidikan",
        "kelas",
        "murid",
    ),
    Category.PARKS_HOUSING: (
        "taman",
        "rusun",
        "rumah",
        "fasilitas",
        "pemukiman",
        "perumahan",
    ),
}


def normalize_content_text(text: str) -> str:
    lowered = text.casefold()
    lowered = re.sub(r"https?://\S+", " ", lowered)
    lowered = re.sub(r"^rt\s+@\w+:\s*", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered)
    return lowered.strip()


def content_fingerprint(text: str, author_handle: str = "") -> str:
    normalized = normalize_content_text(text)
    author = author_handle.casefold().lstrip("@").strip()
    return hashlib.sha256(f"{author}|{normalized}".encode("utf-8")).hexdigest()


def with_recency_operators(
    queries: Sequence[QuerySpec],
    since: str | None,
) -> tuple[QuerySpec, ...]:
    if not since:
        return tuple(queries)
    try:
        parsed = datetime.strptime(since, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("since must use YYYY-MM-DD") from exc
    suffix = f" since:{parsed.strftime('%Y-%m-%d')} lang:id -filter:retweets"
    return tuple(
        QuerySpec(
            spec.query if " since:" in spec.query else f"{spec.query}{suffix}",
            spec.category_hint,
        )
        for spec in queries
    )


def _contains_term(text: str, term: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(term)}", text) is not None


def thesis_result_matches(
    post: Any,
    spec: QuerySpec,
    since_date: date,
) -> bool:
    posted_at = getattr(post, "posted_at", None)
    if not isinstance(posted_at, datetime):
        return False
    if posted_at.tzinfo is None:
        posted_at = posted_at.replace(tzinfo=timezone.utc)
    cutoff = datetime(
        since_date.year,
        since_date.month,
        since_date.day,
        tzinfo=timezone.utc,
    )
    if posted_at < cutoff:
        return False
    text = str(getattr(post, "text", "") or "").casefold()
    if not any(_contains_term(text, term) for term in LOCATION_TERMS):
        return False
    if spec.category_hint is not None:
        terms = CATEGORY_TERMS.get(spec.category_hint, ())
        if terms and not any(_contains_term(text, term) for term in terms):
            return False
    if not any(_contains_term(text, cue) for cue in COMPLAINT_CUES):
        return False
    return True


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", value).strip("._")
    return (cleaned or "thread")[:100]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ThreadCollector:
    """Collect and persist SourceThread snapshots with an updateable manifest."""

    def __init__(
        self,
        out_dir: str | Path,
        manifest_path: str | Path,
        *,
        search_source: Any | None = None,
        thread_source: Any | None = None,
        search_delay_seconds: float = 10.0,
        thread_delay_seconds: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        exclude_manifest_path: str | Path | Sequence[str | Path] | None = None,
        progress_fn: Callable[[dict[str, Any]], None] | None = None,
        result_filter: Callable[[Any, QuerySpec], bool] | None = None,
    ) -> None:
        self._out_dir = Path(out_dir)
        self._manifest_path = Path(manifest_path)
        self._search_source = search_source or AgentReachXSource()
        self._thread_source = thread_source or AgentReachXThreadSource()
        self._search_delay = max(0.0, search_delay_seconds)
        self._thread_delay = max(0.0, thread_delay_seconds)
        self._sleep = sleep_fn
        self._calls = 0
        self._search_calls = 0
        if exclude_manifest_path is None:
            self._exclude_manifest_paths: list[Path] = []
        elif isinstance(exclude_manifest_path, (str, Path)):
            self._exclude_manifest_paths = [Path(exclude_manifest_path)]
        else:
            self._exclude_manifest_paths = [
                Path(item) for item in exclude_manifest_path
            ]
        self._excluded_ids = self._load_excluded_ids(self._exclude_manifest_paths)
        self._progress_fn = progress_fn
        self._result_filter = result_filter

    @staticmethod
    def _load_excluded_ids(
        path: str | Path | Sequence[str | Path] | None,
    ) -> set[str]:
        if path is None:
            return set()
        paths = [path] if isinstance(path, (str, Path)) else list(path)
        excluded: set[str] = set()
        for item in paths:
            manifest_path = Path(item)
            if not manifest_path.is_file():
                continue
            try:
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            entries = payload.get("threads") if isinstance(payload, dict) else None
            if not isinstance(entries, list):
                continue
            excluded.update(
                str(entry["thread_id"])
                for entry in entries
                if isinstance(entry, dict) and entry.get("thread_id")
            )
        return excluded

    def _load_entry_content_hash(
        self, manifest_path: Path, entry: dict[str, Any]
    ) -> str | None:
        stored = entry.get("content_sha256")
        if isinstance(stored, str) and len(stored) == 64:
            return stored
        raw_file = entry.get("file")
        if not raw_file:
            return None
        candidates = [manifest_path.parent / str(raw_file), Path(str(raw_file))]
        for candidate in candidates:
            if not candidate.is_file():
                continue
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            thread_payload = payload.get("thread", payload)
            posts = thread_payload.get("posts") if isinstance(thread_payload, dict) else None
            if not isinstance(posts, list) or not posts:
                continue
            root = next(
                (
                    post
                    for post in posts
                    if isinstance(post, dict) and post.get("is_root")
                ),
                posts[0],
            )
            if isinstance(root, dict):
                return content_fingerprint(
                    str(root.get("text") or ""),
                    str(root.get("author_handle") or ""),
                )
        return None

    def _initial_content_hashes(self) -> set[str]:
        hashes: set[str] = set()
        for manifest_path in [self._manifest_path, *self._exclude_manifest_paths]:
            if not manifest_path.is_file():
                continue
            try:
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            entries = payload.get("threads") if isinstance(payload, dict) else None
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                fingerprint = self._load_entry_content_hash(manifest_path, entry)
                if fingerprint:
                    hashes.add(fingerprint)
        return hashes

    def _pace(self, *, search: bool) -> None:
        if search:
            if self._search_calls > 0 and self._search_delay > 0:
                self._sleep(self._search_delay)
            self._search_calls += 1
        elif self._calls > 0 and self._thread_delay > 0:
            self._sleep(self._thread_delay)
        self._calls += 1

    def _load_manifest(self) -> dict[str, Any]:
        if not self._manifest_path.is_file():
            return {"version": 1, "threads": []}
        try:
            payload = json.loads(self._manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Invalid manifest: {self._manifest_path}") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("threads"), list):
            raise RuntimeError(f"Invalid manifest shape: {self._manifest_path}")
        return payload

    def _save_manifest(self, manifest: dict[str, Any]) -> None:
        manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
        manifest["threads"] = sorted(
            manifest["threads"], key=lambda entry: str(entry.get("thread_id", ""))
        )
        self._manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self._manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def collect(
        self,
        queries: Sequence[QuerySpec],
        *,
        max_threads: int = 30,
        search_limit: int = 5,
        threads_per_query: int = 2,
    ) -> dict[str, Any]:
        if max_threads < 1:
            raise ValueError("max_threads must be positive")
        if search_limit < 1:
            raise ValueError("search_limit must be positive")
        if threads_per_query < 1:
            raise ValueError("threads_per_query must be positive")

        self._out_dir.mkdir(parents=True, exist_ok=True)
        manifest = self._load_manifest()
        entries: dict[str, dict[str, Any]] = {
            str(entry["thread_id"]): entry
            for entry in manifest["threads"]
            if isinstance(entry, dict) and entry.get("thread_id")
        }
        existing_count = len(entries)
        processed_posts: set[str] = set()
        seen_content_hashes = self._initial_content_hashes()
        errors: list[dict[str, str]] = []
        new_count = 0
        filtered_out = 0
        skipped_duplicate_content = 0
        rate_limited = False

        passes = 0
        while len(entries) < max_threads and passes < 4:
            passes += 1
            made_progress = False
            for spec in queries:
                if len(entries) >= max_threads:
                    break
                self._pace(search=True)
                try:
                    posts = self._search_source.fetch(spec.query, limit=search_limit)
                except (SourceError, AgentReachSourceError) as exc:
                    code = getattr(exc, "code", "ERROR")
                    errors.append(
                        {
                            "stage": "search",
                            "query": spec.query,
                            "code": code,
                            "message": str(exc),
                        }
                    )
                    if code == "RATE_LIMITED":
                        rate_limited = True
                        break
                    continue

                added_for_query = 0
                for post in posts:
                    if len(entries) >= max_threads or added_for_query >= threads_per_query:
                        break
                    post_key = str(getattr(post, "post_id", ""))
                    if post_key in processed_posts:
                        continue
                    processed_posts.add(post_key)
                    if self._result_filter is not None and not self._result_filter(post, spec):
                        filtered_out += 1
                        continue
                    post_text = str(getattr(post, "text", "") or "")
                    if not post_text:
                        post_text = f"id:{post_key}"
                    post_author = str(getattr(post, "author_handle", "") or "")
                    fingerprint = content_fingerprint(post_text, post_author)
                    if fingerprint in seen_content_hashes:
                        skipped_duplicate_content += 1
                        continue
                    seen_content_hashes.add(fingerprint)
                    target = getattr(post, "url", "") or post_key
                    self._pace(search=False)
                    try:
                        thread = self._thread_source.fetch(str(target))
                    except (SourceError, AgentReachSourceError) as exc:
                        code = getattr(exc, "code", "ERROR")
                        errors.append(
                            {
                                "stage": "thread",
                                "query": spec.query,
                                "target": str(target),
                                "code": code,
                                "message": str(exc),
                            }
                        )
                        if code == "RATE_LIMITED":
                            rate_limited = True
                            break
                        continue
                    if thread.thread_id in entries or thread.thread_id in self._excluded_ids:
                        continue
                    path = self._out_dir / f"x_thread_{_safe_name(thread.thread_id)}.json"
                    payload = {
                        "thread": thread.model_dump(mode="json"),
                        "provenance": {
                            "query": spec.query,
                            "category_hint": spec.category_hint.value if spec.category_hint else None,
                            "collected_at": datetime.now(timezone.utc).isoformat(),
                        },
                    }
                    path.write_text(
                        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                    entries[thread.thread_id] = {
                        "thread_id": thread.thread_id,
                        "file": str(path.relative_to(self._manifest_path.parent))
                        if path.is_relative_to(self._manifest_path.parent)
                        else str(path),
                        "url": thread.url,
                        "author_handle": thread.root_post().author_handle,
                        "category_hint": spec.category_hint.value if spec.category_hint else None,
                        "query": spec.query,
                        "post_count": len(thread.posts),
                        "hashtags": list(thread.all_hashtags()),
                        "collected_at": datetime.now(timezone.utc).isoformat(),
                        "content_sha256": content_fingerprint(
                            thread.root_post().text,
                            thread.root_post().author_handle,
                        ),
                        "sha256": _sha256_file(path),
                    }
                    manifest["queries"] = [
                        {"query": query, "category_hint": hint or None}
                        for query, hint in sorted(
                            {
                                (
                                    str(item.get("query")),
                                    str(item.get("category_hint") or ""),
                                )
                                for item in entries.values()
                            }
                        )
                    ]
                    manifest["threads"] = sorted(
                        entries.values(), key=lambda item: str(item["thread_id"])
                    )
                    self._save_manifest(manifest)
                    new_count += 1
                    made_progress = True
                    added_for_query += 1
                    if self._progress_fn is not None:
                        self._progress_fn(
                            {
                                "collected": len(entries),
                                "max_threads": max_threads,
                                "thread_id": thread.thread_id,
                                "category_hint": (
                                    spec.category_hint.value
                                    if spec.category_hint
                                    else None
                                ),
                                "query": spec.query,
                            }
                        )
                if rate_limited:
                    break
            if rate_limited or not made_progress:
                break

        manifest["threads"] = sorted(entries.values(), key=lambda item: item["thread_id"])
        self._save_manifest(manifest)
        category_counts: dict[str, int] = {}
        for entry in manifest["threads"]:
            hint = entry.get("category_hint") or "UNHINTED"
            category_counts[str(hint)] = category_counts.get(str(hint), 0) + 1
        return {
            "total_threads": len(manifest["threads"]),
            "existing_threads": existing_count,
            "new_threads": new_count,
            "category_counts": dict(sorted(category_counts.items())),
            "filtered_out": filtered_out,
            "skipped_duplicate_content": skipped_duplicate_content,
            "rate_limited": rate_limited,
            "errors": errors,
            "manifest_path": str(self._manifest_path),
            "out_dir": str(self._out_dir),
        }


def parse_queries(raw_queries: Sequence[str]) -> tuple[QuerySpec, ...]:
    specs: list[QuerySpec] = []
    for raw in raw_queries:
        value = raw.strip()
        if not value:
            continue
        if "|" in value:
            category_raw, query = value.split("|", 1)
            specs.append(QuerySpec(query.strip(), Category(category_raw.strip().upper())))
        else:
            specs.append(QuerySpec(value))
    return tuple(specs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect Agent-Reach X threads for evaluation")
    parser.add_argument("--out", default="fixtures/x_threads", help="Thread snapshot directory")
    parser.add_argument(
        "--manifest",
        default="fixtures/x_threads_manifest.json",
        help="Manifest JSON path",
    )
    parser.add_argument("--max-threads", type=int, default=30)
    parser.add_argument("--search-limit", type=int, default=5)
    parser.add_argument("--threads-per-query", type=int, default=2)
    parser.add_argument(
        "--search-delay-seconds",
        type=float,
        default=0.0,
        help="Extra delay before search calls; Agent-Reach already paces browser searches",
    )
    parser.add_argument("--thread-delay-seconds", type=float, default=2.0)
    parser.add_argument(
        "--exclude-manifest",
        action="append",
        default=None,
        help="Optional manifest whose thread ids should not be collected again; repeatable",
    )
    parser.add_argument(
        "--query-bank",
        choices=("default", "thesis"),
        default="default",
        help="Named query bank to use when --query is not provided.",
    )
    parser.add_argument(
        "--query",
        action="append",
        dest="queries",
        default=None,
        help="Optional query, optionally CATEGORY|query; repeatable",
    )
    parser.add_argument(
        "--since",
        default=None,
        help="Recency cutoff in YYYY-MM-DD; appends since/lang/id/retweet X operators",
    )
    parser.add_argument(
        "--no-result-filter",
        action="store_true",
        help="Disable recency, location, and category prefiltering of search results",
    )
    args = parser.parse_args(argv)

    if args.queries:
        queries = parse_queries(args.queries)
    elif args.query_bank == "thesis":
        queries = THESIS_QUERIES
    else:
        queries = DEFAULT_QUERIES
    since_value = args.since
    if since_value is None and args.query_bank == "thesis":
        since_value = (
            datetime.now(timezone.utc).date() - timedelta(days=THESIS_LOOKBACK_DAYS)
        ).isoformat()
    try:
        queries = with_recency_operators(queries, since_value)
        since_date = (
            datetime.strptime(since_value, "%Y-%m-%d").date()
            if since_value
            else None
        )
    except ValueError as exc:
        parser.error(str(exc))
    result_filter = None
    if since_date is not None and not args.no_result_filter:
        result_filter = lambda post, spec: thesis_result_matches(
            post, spec, since_date
        )
    collector = ThreadCollector(
        args.out,
        args.manifest,
        search_delay_seconds=args.search_delay_seconds,
        thread_delay_seconds=args.thread_delay_seconds,
        exclude_manifest_path=args.exclude_manifest,
        progress_fn=lambda item: print(
            f"[collect] {item['collected']}/{item['max_threads']} "
            f"{item['thread_id']} {item['category_hint'] or 'UNHINTED'}",
            file=sys.stderr,
            flush=True,
        ),
        result_filter=result_filter,
    )
    summary = collector.collect(
        queries,
        max_threads=args.max_threads,
        search_limit=args.search_limit,
        threads_per_query=args.threads_per_query,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Feed labeled X thread snapshots into the live KAWAL city dashboard.

This is an explicit operator/demo utility. It reads frozen SourceThread files
and owner-reviewed labels, maps each thread to dashboard intake fields, and can
post them through the real authenticated dashboard intake. Non-complaints are
sent with their reviewed source intent so dashboard routing records them as
rejected instead of merely marking them done.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from http.cookiejar import CookieJar
from pathlib import Path
from typing import Any, Mapping


USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36"

LOCATION_OVERRIDES = {
    "1584925841057755137": "Jl. Terusan PSM No. 253, RT 10 RW 06, Kiaracondong, Bandung",
    "1790653675146453007": "Kota Bandung",
    "1953267590174015734": "Jl. Trunojoyo, Bandung (dekat Rumah Buah)",
    "1993927403119497657": "Desa Cisomang Barat, Kecamatan Cikalong Wetan, Bandung Barat",
    "2131940171037937798": "Perlintasan Jl. Merdeka No. 14, Bandung",
}


def collapse_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def root_post(thread: Mapping[str, Any]) -> Mapping[str, Any]:
    posts = thread.get("posts") or []
    for post in posts:
        if isinstance(post, Mapping) and post.get("is_root"):
            return post
    if posts and isinstance(posts[0], Mapping):
        return posts[0]
    return {}


def build_ticket_payload(
    thread: Mapping[str, Any],
    label: Mapping[str, Any],
) -> dict[str, Any]:
    ticket_id = str(thread.get("thread_id") or label.get("thread_id") or "")
    root = root_post(thread)
    text = collapse_whitespace(str(root.get("text") or ""))
    if not text:
        text = f"Thread X {ticket_id}"
    title = text if len(text) <= 200 else text[:199].rstrip() + "…"
    handle = str(root.get("author_handle") or "").strip()
    author = handle if handle.startswith("@") else f"@{handle}" if handle else None
    url = str(thread.get("url") or root.get("url") or "").strip()
    if not url and handle:
        url = f"https://x.com/{handle.lstrip('@')}/status/{ticket_id}"
    if url and not url.startswith(("http://", "https://")):
        url = ""
    action = str(label.get("gold_action") or "REJECT_IGNORE").upper()
    intent = str(label.get("gold_source_intent") or "UNKNOWN").lower()
    quality = str(label.get("gold_location_quality") or "MISSING").upper()
    location = LOCATION_OVERRIDES.get(ticket_id) if quality == "SPECIFIC" else None
    if action == "REQUEST_CLARIFICATION":
        location = None
    return {
        "title": title,
        "description": text[:5000],
        "category": str(label.get("gold_category") or "ROAD").lower(),
        "risk": str(label.get("gold_risk") or "MEDIUM").lower(),
        "location_text": location or "",
        "source_author": (author or "")[:100],
        "source_url": url[:500],
        "source_intent": intent,
        "is_prohibited": "1" if action == "ESCALATE_TO_HUMAN" else "0",
        "has_conflict": "1" if label.get("is_conflict_case") else "0",
        "idempotency_key": f"x-thread-{ticket_id}",
        "source_channel": "x",
    }


def predict_dashboard_status(payload: Mapping[str, Any]) -> str:
    if payload.get("source_intent") != "citizen_complaint":
        return "rejected"
    if str(payload.get("is_prohibited")) == "1" or str(payload.get("has_conflict")) == "1":
        return "escalated"
    if not str(payload.get("location_text") or "").strip():
        return "waiting_clarification"
    return "assigned"


def iter_labeled_threads(threads_dir: Path, labels_path: Path):
    labels = json.loads(labels_path.read_text(encoding="utf-8"))["labels"]
    by_id = {str(label["thread_id"]): label for label in labels}
    for path in sorted(threads_dir.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        thread = raw.get("thread", raw)
        thread_id = str(thread.get("thread_id") or "")
        label = by_id.get(thread_id)
        if label is None:
            continue
        yield thread, label


def build_plan(threads_dir: Path, labels_path: Path) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    for thread, label in iter_labeled_threads(threads_dir, labels_path):
        payload = build_ticket_payload(thread, label)
        plan.append(
            {
                "thread_id": str(thread.get("thread_id") or label.get("thread_id")),
                "gold_action": label.get("gold_action"),
                "gold_category": label.get("gold_category"),
                "payload": payload,
                "predicted_status": predict_dashboard_status(payload),
            }
        )
    return plan


def xsrf_from_jar(jar: CookieJar) -> str:
    for cookie in jar:
        if cookie.name == "XSRF-TOKEN":
            return urllib.parse.unquote(cookie.value)
    raise RuntimeError("XSRF-TOKEN cookie not found")


class DashboardClient:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.jar = CookieJar()
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(self.jar)
        )

    def get(self, path: str) -> tuple[int, str, str]:
        request = urllib.request.Request(
            self.base_url + path,
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
        )
        with self.opener.open(request, timeout=30) as response:
            return response.status, response.geturl(), response.read().decode("utf-8", "replace")

    def post_form(self, path: str, fields: Mapping[str, Any], csrf: bool) -> tuple[int, str, str]:
        data = urllib.parse.urlencode(
            {key: "" if value is None else str(value) for key, value in fields.items()}
        ).encode("utf-8")
        headers = {"Content-Type": "application/x-www-form-urlencoded", "User-Agent": USER_AGENT}
        if csrf:
            headers["X-XSRF-TOKEN"] = xsrf_from_jar(self.jar)
        request = urllib.request.Request(self.base_url + path, data=data, headers=headers, method="POST")
        with self.opener.open(request, timeout=30) as response:
            return response.status, response.geturl(), response.read().decode("utf-8", "replace")

    def login(self, email: str, password: str) -> None:
        self.get("/login")
        status, url, body = self.post_form(
            "/login", {"email": email, "password": password, "remember": "0"}, csrf=True
        )
        if status != 200 or "/login" in url or email not in html.unescape(body):
            raise RuntimeError("dashboard login failed")
        self.get("/login")  # refresh XSRF cookie if session rotated it

    def create_ticket(self, slug: str, payload: Mapping[str, Any]) -> None:
        self.post_form(f"/cities/{slug}/tickets", payload, csrf=True)

    def dashboard_api(self, slug: str) -> dict[str, Any]:
        _, _, body = self.get(f"/api/cities/{slug}/dashboard")
        return json.loads(body)


def summarize(plan: list[Mapping[str, Any]]) -> dict[str, Any]:
    predictions: dict[str, int] = {}
    for item in plan:
        status = str(item["predicted_status"])
        predictions[status] = predictions.get(status, 0) + 1
    return {
        "total_threads": len(plan),
        "predicted_statuses": dict(sorted(predictions.items())),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads-dir", type=Path, default=Path("fixtures/x_threads_candidates"))
    parser.add_argument("--labels", type=Path, default=Path("fixtures/x_threads_candidates_labels.json"))
    parser.add_argument("--base-url", default="https://kawal.hiiamanop.my.id")
    parser.add_argument("--jurisdiction-slug", default="bandung")
    parser.add_argument("--apply", action="store_true", help="Post tickets to the dashboard")
    parser.add_argument("--json", action="store_true", help="Print full plan as JSON")
    args = parser.parse_args(argv)

    plan = build_plan(args.threads_dir, args.labels)
    summary: dict[str, Any] = summarize(plan)
    summary["jurisdiction_slug"] = args.jurisdiction_slug
    summary["applied"] = False

    if args.apply:
        email = os.environ.get("KAWAL_ADMIN_EMAIL", "").strip()
        password = os.environ.get("KAWAL_ADMIN_PASSWORD", "")
        if not email or not password:
            print("KAWAL_ADMIN_EMAIL and KAWAL_ADMIN_PASSWORD are required for --apply", file=sys.stderr)
            return 2
        client = DashboardClient(args.base_url)
        client.login(email, password)
        created = 0
        for item in plan:
            client.create_ticket(args.jurisdiction_slug, item["payload"])
            created += 1
        api = client.dashboard_api(args.jurisdiction_slug)
        tickets = api.get("tickets", [])
        imported = [ticket for ticket in tickets if ticket.get("source_channel") == "x"]
        statuses: dict[str, int] = {}
        found_keys = set()
        for ticket in imported:
            status = str(ticket.get("status"))
            statuses[status] = statuses.get(status, 0) + 1
            found_keys.add(str(ticket.get("idempotency_key") or ""))
        missing = sorted(
            item["payload"]["idempotency_key"] for item in plan if item["payload"]["idempotency_key"] not in found_keys
        )
        summary["applied"] = True
        summary["posted_requests"] = created
        summary["dashboard_total_tickets"] = len(tickets)
        summary["imported_tickets"] = len(imported)
        summary["imported_statuses"] = dict(sorted(statuses.items()))
        summary["missing_idempotency_keys"] = missing
        summary["dashboard_summary"] = api.get("summary")

    print(json.dumps({"summary": summary, "plan": plan if args.json else None}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

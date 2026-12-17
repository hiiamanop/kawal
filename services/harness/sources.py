from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Callable, Mapping, Sequence

from contracts.harness import SocialPost, SourceThread, ThreadPost, extract_hashtags


_STATUS_ID_PATTERN = re.compile(r"/status/(\d+)")


class SourceError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class AgentReachSourceError(SourceError):
    pass


def _containers(item: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    raw = item.get("raw")
    if isinstance(raw, Mapping):
        return (item, raw)
    return (item,)


def _first_text(item: Mapping[str, Any], keys: Sequence[str]) -> str:
    for container in _containers(item):
        for key in keys:
            value = container.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
            if isinstance(value, Mapping):
                for nested_key in ("name", "username", "screen_name", "id"):
                    nested = value.get(nested_key)
                    if isinstance(nested, str) and nested.strip():
                        return nested.strip()
    return ""


def _first_value(item: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for container in _containers(item):
        for key in keys:
            if key in container and container[key] is not None:
                return container[key]
    return None


def _parse_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        timestamp = float(value)
        if timestamp > 1e11:
            timestamp /= 1000.0
        return datetime.fromtimestamp(timestamp, tz=timezone.utc)
    if isinstance(value, str) and value.strip():
        text = value.strip()
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            try:
                return datetime.strptime(text, "%a %b %d %H:%M:%S %z %Y")
            except ValueError:
                try:
                    timestamp = float(text)
                except ValueError:
                    return None
                if timestamp > 1e11:
                    timestamp /= 1000.0
                return datetime.fromtimestamp(timestamp, tz=timezone.utc)
    return None


def _media_urls(item: Mapping[str, Any]) -> tuple[str, ...]:
    urls: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        if value and value not in seen:
            seen.add(value)
            urls.append(value)

    for container in _containers(item):
        media = container.get("media_urls") or container.get("media") or container.get("images")
        if isinstance(media, str):
            add(media)
        elif isinstance(media, Sequence) and not isinstance(media, (str, bytes)):
            for entry in media:
                if isinstance(entry, str):
                    add(entry)
                elif isinstance(entry, Mapping):
                    url = entry.get("url") or entry.get("media_url") or entry.get("src")
                    if isinstance(url, str):
                        add(url)
    return tuple(urls)


def _status_id_from_url(url: str) -> str | None:
    match = _STATUS_ID_PATTERN.search(url)
    return match.group(1) if match else None


def _post_from_item(
    item: Mapping[str, Any], collected_at: datetime
) -> SocialPost | None:
    text = _first_text(item, ("text", "content", "full_text", "body"))
    if not text:
        return None

    url = _first_text(item, ("url", "link", "permalink", "post_url"))
    post_id = _first_text(item, ("id", "tweet_id", "post_id", "note_id"))
    if not post_id:
        post_id = (
            _status_id_from_url(url)
            or url
            or hashlib.sha256(text.encode("utf-8")).hexdigest()
        )

    author = _first_text(
        item, ("author", "username", "user", "screen_name", "account", "author_handle")
    )
    posted_at = _parse_datetime(
        _first_value(item, ("posted_at", "created_at", "timestamp", "date"))
    )
    return SocialPost(
        post_id=str(post_id),
        platform="x",
        url=url,
        author_handle=author,
        text=text,
        media_urls=_media_urls(item),
        posted_at=posted_at,
        collected_at=collected_at,
        raw=dict(item),
    )


class ReplayXSource:
    """Read recorded X posts from a JSON file or a directory of JSON files."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def fetch(self, query: str = "", limit: int = 1) -> list[SocialPost]:
        del query
        collected_at = datetime.now(timezone.utc)
        if self._path.is_dir():
            files = sorted(self._path.glob("*.json"))
            if not files:
                raise SourceError(
                    "FIXTURE_NOT_FOUND", f"No JSON fixtures found in: {self._path}"
                )
            posts: list[SocialPost] = []
            for fixture in files:
                posts.extend(self._load_file(fixture, collected_at))
                if len(posts) >= max(0, limit):
                    break
            return posts[: max(0, limit)]

        if not self._path.is_file():
            raise SourceError("FIXTURE_NOT_FOUND", f"Fixture not found: {self._path}")
        return self._load_file(self._path, collected_at)[: max(0, limit)]

    @staticmethod
    def _load_file(path: Path, collected_at: datetime) -> list[SocialPost]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SourceError("FIXTURE_INVALID", f"Invalid fixture: {path}") from exc

        if isinstance(payload, Mapping) and isinstance(payload.get("post"), Mapping):
            return [SocialPost.model_validate(payload["post"])]

        items = payload.get("items") if isinstance(payload, Mapping) else payload
        if isinstance(items, Mapping):
            items = [items]
        if not isinstance(items, list):
            raise SourceError(
                "FIXTURE_INVALID", "Fixture must contain a post or an items list"
            )

        return [
            post
            for item in items
            if isinstance(item, Mapping)
            for post in [_post_from_item(item, collected_at)]
            if post is not None
        ]


class AgentReachXSource:
    """Read X search results through the Agent-Reach CLI.

    The CLI is read-only. This adapter never posts, replies, or sends DMs.
    """

    def __init__(
        self,
        binary: str | None = None,
        runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self._binary = (
            binary
            or os.getenv("KAWAL_AGENT_REACH_BIN")
            or shutil.which("agent-reach")
            or "agent-reach"
        )
        self._runner = runner or subprocess.run
        self._timeout_seconds = timeout_seconds

    def fetch(self, query: str, limit: int = 5) -> list[SocialPost]:
        if not query.strip():
            raise AgentReachSourceError(
                "INVALID_QUERY", "Search query must not be empty"
            )
        if limit < 1:
            return []

        command = [
            self._binary,
            "twitter",
            "search",
            query,
            "--limit",
            str(limit),
        ]
        try:
            completed = self._runner(
                command,
                capture_output=True,
                text=True,
                timeout=self._timeout_seconds,
                check=False,
            )
        except FileNotFoundError as exc:
            raise AgentReachSourceError(
                "NEED_SETUP",
                "Agent-Reach CLI is not installed or not executable",
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise AgentReachSourceError(
                "TIMEOUT", f"Agent-Reach exceeded {self._timeout_seconds:.0f}s"
            ) from exc

        stdout = (completed.stdout or "").strip()
        payload = self._parse_payload(stdout)
        if isinstance(payload, Mapping) and payload.get("ok") is False:
            error = payload.get("error")
            code = "UPSTREAM_ERROR"
            message = "Agent-Reach returned an error"
            if isinstance(error, Mapping):
                code = str(error.get("code") or code)
                message = str(error.get("message") or message)
            raise AgentReachSourceError(code, message)

        items = payload.get("items") if isinstance(payload, Mapping) else payload
        if isinstance(items, Mapping):
            items = [items]
        if not isinstance(items, list):
            raise AgentReachSourceError(
                "BAD_OUTPUT", "Agent-Reach returned no items list"
            )

        collected_at = datetime.now(timezone.utc)
        posts = [
            post
            for item in items
            if isinstance(item, Mapping)
            for post in [_post_from_item(item, collected_at)]
            if post is not None
        ]
        return posts[:limit]

    @staticmethod
    def _parse_payload(stdout: str) -> Any:
        if not stdout:
            raise AgentReachSourceError(
                "BAD_OUTPUT", "Agent-Reach returned empty output"
            )
        try:
            return json.loads(stdout)
        except json.JSONDecodeError:
            for line in reversed(stdout.splitlines()):
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
            raise AgentReachSourceError(
                "BAD_OUTPUT", "Agent-Reach returned non-JSON output"
            )


def _nested_id(item: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for container in _containers(item):
        for key in keys:
            value = container.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
            if isinstance(value, Mapping):
                nested = value.get("id") or value.get("status_id") or value.get("post_id")
                if isinstance(nested, str) and nested.strip():
                    return nested.strip()
    return None


def _normalize_hashtags(item: Mapping[str, Any], text: str) -> tuple[str, ...]:
    values: list[str] = []
    for container in _containers(item):
        raw = container.get("hashtags") or container.get("tags")
        if isinstance(raw, str):
            values.extend(part.strip() for part in raw.split() if part.strip())
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            for entry in raw:
                if isinstance(entry, str) and entry.strip():
                    values.append(entry.strip())
    normalized: list[str] = []
    seen: set[str] = set()
    for value in (*values, *extract_hashtags(text)):
        tag = value if value.startswith("#") else f"#{value}"
        key = tag.casefold()
        if key not in seen:
            seen.add(key)
            normalized.append(tag)
    return tuple(normalized)


def _thread_post_from_item(
    item: Mapping[str, Any], *, index: int, root_index: int
) -> ThreadPost | None:
    text = _first_text(item, ("text", "content", "full_text", "body"))
    if not text:
        return None
    url = _first_text(item, ("url", "link", "permalink", "post_url"))
    post_id = _first_text(item, ("id", "tweet_id", "post_id", "note_id"))
    if not post_id:
        post_id = (
            _status_id_from_url(url)
            or url
            or hashlib.sha256(f"{index}:{text}".encode("utf-8")).hexdigest()
        )
    author = _first_text(
        item, ("author", "username", "user", "screen_name", "account", "author_handle")
    )
    posted_at = _parse_datetime(
        _first_value(item, ("posted_at", "created_at", "timestamp", "date"))
    )
    return ThreadPost(
        post_id=str(post_id),
        author_handle=author,
        text=text,
        url=url,
        posted_at=posted_at,
        media_urls=_media_urls(item),
        in_reply_to_id=_nested_id(
            item,
            (
                "in_reply_to_id",
                "in_reply_to",
                "in_reply_to_status_id",
                "reply_to",
                "reply_to_id",
                "parent_id",
                "parent",
            ),
        ),
        quoted_post_id=_nested_id(
            item,
            (
                "quoted_post_id",
                "quoted_id",
                "quoted_status_id",
                "quote_id",
                "quoted_status",
                "quoted_tweet",
                "quoted",
            ),
        ),
        hashtags=_normalize_hashtags(item, text),
        is_root=index == root_index,
    )


class ReplayXThreadSource:
    """Read one recorded thread snapshot for deterministic replay."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def fetch(self, target: str = "") -> SourceThread:
        del target
        if not self._path.is_file():
            raise SourceError("FIXTURE_NOT_FOUND", f"Thread fixture not found: {self._path}")
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SourceError("FIXTURE_INVALID", f"Invalid thread fixture: {self._path}") from exc
        if isinstance(payload, Mapping) and isinstance(payload.get("thread"), Mapping):
            payload = payload["thread"]
        try:
            return SourceThread.model_validate(payload)
        except Exception as exc:
            raise SourceError("FIXTURE_INVALID", f"Invalid thread fixture: {self._path}") from exc


class AgentReachXThreadSource:
    """Read one X thread through the Agent-Reach CLI.

    The CLI is read-only. The returned thread contains the root post, its
    replies, quoted references, hashtags, and media URLs.
    """

    def __init__(
        self,
        binary: str | None = None,
        runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self._binary = (
            binary
            or os.getenv("KAWAL_AGENT_REACH_BIN")
            or shutil.which("agent-reach")
            or "agent-reach"
        )
        self._runner = runner or subprocess.run
        self._timeout_seconds = timeout_seconds

    def fetch(self, target: str) -> SourceThread:
        target = target.strip()
        if not target:
            raise AgentReachSourceError("INVALID_TARGET", "Thread target must not be empty")
        command = [self._binary, "twitter", "thread", target]
        try:
            completed = self._runner(
                command,
                capture_output=True,
                text=True,
                timeout=self._timeout_seconds,
                check=False,
            )
        except FileNotFoundError as exc:
            raise AgentReachSourceError(
                "NEED_SETUP",
                "Agent-Reach CLI is not installed or not executable",
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise AgentReachSourceError(
                "TIMEOUT", f"Agent-Reach exceeded {self._timeout_seconds:.0f}s"
            ) from exc

        stdout = (completed.stdout or "").strip()
        payload = AgentReachXSource._parse_payload(stdout)
        if isinstance(payload, Mapping) and payload.get("ok") is False:
            error = payload.get("error")
            code = "UPSTREAM_ERROR"
            message = "Agent-Reach returned an error"
            if isinstance(error, Mapping):
                code = str(error.get("code") or code)
                message = str(error.get("message") or message)
            raise AgentReachSourceError(code, message)

        items = payload.get("items") if isinstance(payload, Mapping) else payload
        if isinstance(items, Mapping):
            items = [items]
        if not isinstance(items, list) or not items:
            raise AgentReachSourceError("BAD_OUTPUT", "Agent-Reach returned no thread items")

        target_id = _status_id_from_url(target) or (target if target.isdigit() else target)
        mapping_items = [item for item in items if isinstance(item, Mapping)]
        root_index = 0
        for idx, item in enumerate(mapping_items):
            item_id = _first_text(item, ("id", "tweet_id", "post_id", "note_id"))
            item_url = _first_text(item, ("url", "link", "permalink", "post_url"))
            if item_id == target_id or _status_id_from_url(item_url) == target_id:
                root_index = idx
                break

        posts: list[ThreadPost] = []
        for idx, item in enumerate(mapping_items):
            post = _thread_post_from_item(item, index=idx, root_index=root_index)
            if post is not None:
                posts.append(post)
        if not posts:
            raise AgentReachSourceError("BAD_OUTPUT", "Agent-Reach thread items contain no text")

        root = next((post for post in posts if post.is_root), posts[0])
        if not root.is_root:
            root = root.model_copy(update={"is_root": True})
            posts = [root if post.post_id == root.post_id else post for post in posts]
        thread_url = root.url or (target if target.startswith("http") else "")
        all_tags: list[str] = []
        seen: set[str] = set()
        for post in posts:
            for tag in post.hashtags:
                key = tag.casefold()
                if key not in seen:
                    seen.add(key)
                    all_tags.append(tag)
        return SourceThread(
            thread_id=root.post_id,
            platform="x",
            url=thread_url,
            root_post_id=root.post_id,
            posts=tuple(posts),
            hashtags=tuple(all_tags),
            collected_at=datetime.now(timezone.utc),
        )

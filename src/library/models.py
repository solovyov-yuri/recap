"""Metadata only. No transcript/summary bodies, raw provider errors or settings."""

from __future__ import annotations

import math
import os
import unicodedata
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath

ROLES = ("audio", "output", "transcript", "summary", "summary_json")
STATUSES = ("success", "partial_success", "cancelled", "failed")
MODES = ("full", "preprocess", "transcribe", "summarize")


class ConflictError(ValueError):
    """Stale revision, conflicting run ID or incompatible artifact."""


def key(text: str) -> str:
    return unicodedata.normalize("NFC", text.casefold())


def path_key(path: str) -> str | None:
    # Never stat, resolve links or interpret a relative legacy path against the
    # bridge's working directory. Identity for grouping is NOT authorization.
    if not Path(path).is_absolute():
        return None
    return os.path.normcase(os.path.normpath(path))


@dataclass(frozen=True)
class Run:
    id: str
    created_at: str
    status: str
    run_mode: str | None = None
    audio_name: str = ""
    audio_path: str = ""
    output_path: str | None = None
    transcript_path: str | None = None
    summary_path: str | None = None
    summary_json_path: str | None = None
    provider: str = ""
    model: str = ""
    mode: str = ""
    transcription_language: str | None = None
    summary_language: str | None = None
    duration_seconds: float | None = None

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "duration_seconds":
                if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
                    raise ValueError("Invalid duration")
                continue
            if value is None and field.default is None:
                continue
            if not isinstance(value, str) or "\0" in value:
                raise ValueError(f"Invalid {field.name}")
            value.encode("utf-8")
        if (
            not self.id.strip()
            or self.status not in STATUSES
            or (self.run_mode is not None and self.run_mode not in MODES)
        ):
            raise ValueError("Invalid run metadata")
        timestamp = datetime.fromisoformat(self.created_at)
        if timestamp.tzinfo is None:
            raise ValueError("Expected a timestamp with UTC offset")
        timestamp.astimezone(UTC)  # Reject overflow at datetime boundaries before insertion.
        for role in ROLES:
            path = getattr(self, role + "_path")
            if path is not None and not path.strip() and not (role == "audio" and path == ""):
                raise ValueError("Empty artifact path")

    @property
    def finished_at(self) -> str:
        return datetime.fromisoformat(self.created_at).astimezone(UTC).isoformat(timespec="microseconds")

    @property
    def paths(self) -> dict[str, str]:
        return {role: path for role in ROLES if (path := getattr(self, role + "_path"))}

    @property
    def title(self) -> str:
        return PureWindowsPath(self.audio_name or self.audio_path or self.transcript_path or "").stem or self.id


@dataclass(frozen=True)
class SnippetPart:
    text: str
    hit: bool


@dataclass(frozen=True)
class IndexStatus:
    available: bool
    enabled: bool
    pending: int
    unreadable: int


@dataclass(frozen=True)
class Card:
    id: str
    title: str
    tags: tuple[str, ...]
    excluded: bool
    revision: int
    source_kind: str
    last_run_id: str
    last_at: str
    latest_status: str
    current_summary_run_id: str | None
    matched_run_id: str
    matched_status: str
    matched_at: str
    field: str | None = None
    snippet: tuple[SnippetPart, ...] = ()
    version: int | None = None
    versions: int = 0


@dataclass(frozen=True)
class Item:
    card: Card
    runs: tuple[Run, ...]  # most recent first
    version_ids: tuple[str, ...]  # oldest first, excluding overwritten legacy summaries


@dataclass(frozen=True)
class Filters:
    """Run criteria must hold on ONE attempt. Bounds are aware instants, [start, end)."""

    statuses: tuple[str, ...] = ()
    run_modes: tuple[str, ...] = ()
    providers: tuple[str, ...] = ()
    source_kinds: tuple[str, ...] = ()
    start: datetime | None = None
    end: datetime | None = None

    def __post_init__(self) -> None:
        for values, allowed in (
            (self.statuses, STATUSES),
            (self.run_modes, MODES),
            (self.source_kinds, ("audio", "transcript")),
            (self.providers, None),
        ):
            if (
                not isinstance(values, tuple)
                or len(values) > 50
                or any(not isinstance(v, str) or not v or (allowed is not None and v not in allowed) for v in values)
            ):
                raise ValueError("Invalid library filter")
        if any(t is not None and t.utcoffset() is None for t in (self.start, self.end)):
            raise ValueError("Filter dates need UTC offsets")
        if self.start and self.end and self.start.astimezone(UTC) >= self.end.astimezone(UTC):
            raise ValueError("Empty date interval")


@dataclass(frozen=True)
class Cursor:
    generation: int
    last_at: str
    item_id: str
    query: str
    tags: tuple[str, ...]
    filters: Filters
    score: float | None = None
    sort: str = "relevance"


@dataclass(frozen=True)
class Page:
    items: tuple[Card, ...]
    next_cursor: Cursor | None

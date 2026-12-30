"""One-time, offline import from the desktop history. Never opens result files."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, fields
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from utils import write_text_atomic

from .indexing import refresh
from .models import Run, path_key
from .schema import transaction
from .storage import append, changed


class HistoryError(ValueError):
    """History is unreadable, inconsistent or cannot be safely migrated."""


@dataclass(frozen=True)
class ImportReport:
    imported: int = 0
    skipped_rows: tuple[int, ...] = ()
    replaced_ids: tuple[int, ...] = ()
    backup: Path | None = None
    already_imported: bool = False


@dataclass(frozen=True)
class _HistoryRun(Run):
    parent_run_id: str | None = None


def _parse(text: str, digest: str) -> tuple[list[_HistoryRun], list[int], list[int]]:
    try:
        data = json.loads(text.removeprefix("\ufeff"))
    except json.JSONDecodeError as exc:
        raise HistoryError("Invalid history JSON") from exc
    rows = data.get("items") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise HistoryError("Expected a history array or an items array")

    allowed = {f.name for f in fields(Run)} - {"id"}
    used: set[str] = set()
    runs: list[_HistoryRun] = []
    skipped: list[int] = []
    replaced: list[int] = []
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            skipped.append(number)
            continue
        original_id = row.get("id")
        if isinstance(original_id, str) and original_id.strip() and original_id not in used:
            run_id = original_id
        else:
            run_id = str(uuid5(NAMESPACE_URL, f"recap:history:{digest}:{number}"))
        # Explicit allowlist: don't copy error_message, text, secrets or future fields.
        values = {k: v for k, v in row.items() if k in allowed}
        if values.get("audio_path") is None:
            values["audio_path"] = ""
        if values.get("audio_name") is None:
            values["audio_name"] = ""
        try:
            parent = row.get("parent_run_id")
            run = _HistoryRun(id=run_id, parent_run_id=parent if isinstance(parent, str) else None, **values)
        except (TypeError, ValueError, OverflowError):
            skipped.append(number)
            continue
        if run_id != original_id:
            replaced.append(number)
        runs.append(run)
        used.add(run_id)
    if rows and not runs:
        raise HistoryError("History contains no valid runs")
    # JSON is newest first. Reverse before stable sort to preserve order on tied timestamps.
    runs.reverse()
    runs.sort(key=lambda r: r.finished_at)
    return runs, skipped, replaced


def _register(db: sqlite3.Connection, runs: list[_HistoryRun]) -> None:
    roots: dict[str, list[str]] = defaultdict(list)
    winners: dict[str, str] = {}
    for run in runs:
        transcript = path_key(run.transcript_path or "")
        if transcript and run.run_mode != "summarize":
            roots[transcript].append(run.id)
        summary = path_key(run.summary_path or "")
        if summary and run.status == "success":
            winners[summary] = run.id

    cards: dict[str, str] = {}
    transcripts: dict[str, str | None] = {}
    for run in runs:
        parent = None
        transcript = path_key(run.transcript_path or "")
        if transcript and run.run_mode == "summarize" and len(roots[transcript]) == 1:
            parent = cards.get(roots[transcript][0])
        if (
            transcript
            and run.run_mode == "summarize"
            and run.parent_run_id
            and transcripts.get(run.parent_run_id) == transcript
        ):
            parent = cards[run.parent_run_id]
        transcripts[run.id] = transcript
        summary = path_key(run.summary_path or "")
        overwritten = summary is not None and winners.get(summary) != run.id
        cards[run.id] = append(db, run, parent, legacy=True, overwritten=overwritten)


def _verify(db: sqlite3.Connection, runs: list[_HistoryRun]) -> None:
    expected = {run.id: run.paths for run in runs}
    for run_id, role, path in db.execute(
        """SELECT r.id,a.role,a.display_path FROM runs r LEFT JOIN run_artifacts a ON r.id=a.run_id"""
    ):
        if run_id not in expected or (role is not None and expected[run_id].pop(role, None) != path):
            raise HistoryError("History link mismatch")
    if any(expected.values()) or db.execute("SELECT count(*) FROM runs").fetchone()[0] != len(runs):
        raise HistoryError("Incomplete history import")
    if db.execute("PRAGMA foreign_key_check").fetchone():
        raise HistoryError("Broken catalog references")


def import_history(db: sqlite3.Connection, directory: Path) -> ImportReport:
    source = directory / "history.json"
    with transaction(db):
        if db.execute("SELECT history_digest FROM meta").fetchone()[0] is not None:
            return ImportReport(already_imported=True)
        try:
            raw = source.read_bytes()
        except FileNotFoundError:
            return ImportReport()
        if db.execute("SELECT 1 FROM runs LIMIT 1").fetchone():
            raise HistoryError("History import requires an empty catalog")
        digest = hashlib.sha256(raw).hexdigest()
        backup = directory / f"history.{digest}.json.bak"
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HistoryError("History must be UTF-8") from exc
        if not backup.exists():
            write_text_atomic(backup, text, newline="")
        if backup.read_bytes() != raw:
            raise HistoryError("History backup verification failed")
        runs, skipped, replaced = _parse(text, digest)
        _register(db, runs)
        _verify(db, runs)
        refresh(db)
        if source.read_bytes() != raw:
            raise HistoryError("History changed during import")
        db.execute("UPDATE meta SET history_digest=?", (digest,))
        changed(db)
        return ImportReport(len(runs), tuple(skipped), tuple(replaced), backup)

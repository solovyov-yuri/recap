"""Internal operations. Callers hold one transaction across each logical change."""

from __future__ import annotations

import sqlite3
from dataclasses import fields
from uuid import uuid4

from .models import ConflictError, Run, key, path_key

_COLUMNS = tuple(f.name for f in fields(Run) if not f.name.endswith("_path"))


def load_runs(db: sqlite3.Connection, *, item_id: str | None = None, run_id: str | None = None) -> tuple[Run, ...]:
    column, value = ("item_id", item_id) if item_id is not None else ("id", run_id)
    rows = db.execute(
        f"""SELECT r.*, a.role, a.display_path FROM runs r LEFT JOIN run_artifacts a ON r.id=a.run_id
            WHERE r.{column}=? ORDER BY r.finished_at DESC, r.seq DESC""",
        (value,),
    )
    records: dict[str, dict] = {}
    for row in rows:
        if row["id"] not in records:
            records[row["id"]] = {name: row[name] for name in _COLUMNS}
        if row["role"]:
            records[row["id"]][row["role"] + "_path"] = row["display_path"]
    return tuple(Run(**record) for record in records.values())


def _link(db: sqlite3.Connection, run_id: str, role: str, path: str, *, legacy: bool) -> None:
    canonical = path_key(path)
    if canonical is None and not legacy:
        raise ValueError("New artifacts require absolute paths")
    existing = db.execute("SELECT id FROM artifacts WHERE canonical_path=?", (canonical,)).fetchone()
    if existing is None:
        artifact_id = db.execute(
            "INSERT INTO artifacts(canonical_path,availability) VALUES(?,?)",
            (canonical, "unknown" if canonical else "unbound"),
        ).lastrowid
    else:
        artifact_id = existing[0]
        if not legacy and role in ("summary", "summary_json"):
            raise ConflictError("Summary path is already registered")
    db.execute(
        "INSERT INTO run_artifacts(run_id,role,artifact_id,display_path) VALUES(?,?,?,?)",
        (run_id, role, artifact_id, path),
    )


def append(
    db: sqlite3.Connection, run: Run, item_id: str | None, *, legacy: bool = False, overwritten: bool = False
) -> str:
    has_version = bool(run.status == "success" and run.summary_path and not overwritten)
    summary_id = run.id if has_version else None
    if item_id is None:
        item_id = str(uuid4())
        source = (
            "transcript"
            if not (run.audio_name or run.audio_path) and (run.transcript_path or run.run_mode == "summarize")
            else "audio"
        )
        db.execute(
            """INSERT INTO items(id,title,title_key,source_kind,created_at,last_at,last_run_id,current_summary_run_id)
               VALUES(?,?,?,?,?,?,?,?)""",
            (item_id, run.title, key(run.title), source, run.finished_at, run.finished_at, run.id, summary_id),
        )
    else:
        if not legacy:
            if not db.execute("SELECT 1 FROM items WHERE id=?", (item_id,)).fetchone():
                raise KeyError(item_id)
            if (
                run.run_mode != "summarize"
                or not run.transcript_path
                or not db.execute(
                    """SELECT 1 FROM runs r JOIN run_artifacts a ON a.run_id=r.id
                   JOIN artifacts f ON f.id=a.artifact_id
                   WHERE r.item_id=? AND a.role='transcript' AND f.canonical_path=?""",
                    (item_id, path_key(run.transcript_path)),
                ).fetchone()
            ):
                raise ConflictError("Retry requires the registered transcript")
        db.execute(
            """UPDATE items SET revision=revision+1, created_at=min(created_at,?),
               last_run_id=CASE WHEN last_at<=? THEN ? ELSE last_run_id END,
               last_at=max(last_at,?) WHERE id=?""",
            (run.finished_at, run.finished_at, run.id, run.finished_at, item_id),
        )
        if summary_id:
            db.execute(
                """UPDATE items SET current_summary_run_id=? WHERE id=? AND
                   (current_summary_run_id IS NULL OR
                    (SELECT finished_at FROM runs WHERE id=current_summary_run_id)<=?)""",
                (summary_id, item_id, run.finished_at),
            )
    db.execute(
        f"""INSERT INTO runs({",".join(_COLUMNS)},item_id,finished_at,has_version)
            VALUES({",".join("?" for _ in _COLUMNS)},?,?,?)""",
        (*(getattr(run, name) for name in _COLUMNS), item_id, run.finished_at, has_version),
    )
    for role, path in run.paths.items():
        _link(db, run.id, role, path, legacy=legacy)
    return item_id


def changed(db: sqlite3.Connection) -> None:
    db.execute("UPDATE meta SET generation=generation+1")

"""Derived search data. Only explicitly opted-in, registered plain text is read."""

from __future__ import annotations

import os
import sqlite3
import stat
import time
import unicodedata
from pathlib import Path
from uuid import uuid4

from .models import IndexStatus
from .schema import transaction
from .storage import changed


def enabled(db: sqlite3.Connection) -> bool:
    return bool(db.execute("SELECT content_search FROM meta").fetchone()[0])


def available(db: sqlite3.Connection) -> bool:
    return bool(db.execute("SELECT 1 FROM pragma_module_list WHERE name='fts5'").fetchone())


def status(db: sqlite3.Connection) -> IndexStatus:
    return IndexStatus(
        available(db),
        enabled(db),
        db.execute("SELECT count(*) FROM jobs").fetchone()[0],
        db.execute(
            """SELECT count(*) FROM artifacts WHERE availability IN ('missing','unreadable','changed')"""
        ).fetchone()[0],
    )


def configure(db: sqlite3.Connection, active: bool, *, rebuild: bool = False) -> None:
    if active and not available(db):
        raise RuntimeError("SQLite FTS5 is unavailable")
    if active == enabled(db) and not rebuild:
        return
    db.execute("DROP TRIGGER IF EXISTS remove_document")
    db.execute("DROP TABLE IF EXISTS documents_fts")
    db.execute("DELETE FROM documents")
    db.execute("DELETE FROM jobs")
    db.execute("UPDATE meta SET content_search=?", (active,))
    if active:
        db.execute("""CREATE VIRTUAL TABLE documents_fts USING fts5(
            title, tags, summary, transcript, tokenize='unicode61')""")
        db.execute("""CREATE TRIGGER remove_document AFTER DELETE ON documents
                       BEGIN DELETE FROM documents_fts WHERE rowid=OLD.id; END""")
        refresh(db)
    changed(db)


def refresh(db: sqlite3.Connection, item_id: str | None = None, *, metadata_only: bool = False) -> None:
    """Replace metadata now. Content is queued in the same transaction, never read here."""
    if not enabled(db):
        return
    args = () if item_id is None else (item_id,)
    where = "" if item_id is None else " WHERE item_id=?"
    if metadata_only:
        db.execute("DELETE FROM documents WHERE role='metadata' AND item_id=?", args)
        db.execute(
            """UPDATE jobs SET revision=(SELECT revision FROM items WHERE id=jobs.item_id),
                      lease=NULL,expires=0 WHERE item_id=?""",
            args,
        )
    else:
        db.execute("DELETE FROM documents" + where, args)
        db.execute("DELETE FROM jobs" + where, args)
    db.execute(
        "INSERT INTO documents(item_id,role) SELECT id,'metadata' FROM items"
        + ("" if item_id is None else " WHERE id=?"),
        args,
    )
    db.create_function("nfc", 1, lambda text: unicodedata.normalize("NFC", text or ""))
    db.execute(
        """INSERT INTO documents_fts(rowid,title,tags)
                  SELECT d.id,nfc(i.title),nfc((SELECT group_concat(t.name,' ') FROM item_tags it
                      JOIN tags t ON it.tag_id=t.id WHERE it.item_id=i.id))
                  FROM documents d JOIN items i ON i.id=d.item_id WHERE d.role='metadata'"""
        + ("" if item_id is None else " AND d.item_id=?"),
        args,
    )
    if metadata_only:
        return
    db.execute(
        """INSERT INTO jobs(item_id,revision)
                  SELECT id,revision FROM items WHERE excluded=0 AND EXISTS(
                      SELECT 1 FROM runs r JOIN run_artifacts ra ON ra.run_id=r.id
                      WHERE r.item_id=items.id AND (ra.role='transcript' OR (ra.role='summary' AND r.has_version=1)))"""
        + ("" if item_id is None else " AND id=?"),
        args,
    )


def enqueue_retry(db: sqlite3.Connection, item_id: str) -> None:
    """Keep earlier hits available while a new version awaits indexing."""
    if enabled(db):
        db.execute(
            """INSERT OR REPLACE INTO jobs(item_id,revision)
                      SELECT id,revision FROM items WHERE id=? AND excluded=0""",
            (item_id,),
        )


def reindex(db: sqlite3.Connection, item_id: str | None) -> None:
    if not enabled(db):
        raise ValueError("Content search is disabled")
    if item_id is None:
        configure(db, True, rebuild=True)
        return
    if not db.execute("SELECT 1 FROM items WHERE id=?", (item_id,)).fetchone():
        raise KeyError(item_id)
    # A legacy edit can affect multiple cards sharing a TXT.
    linked = db.execute(
        """SELECT DISTINCT b.item_id FROM runs a JOIN run_artifacts x ON x.run_id=a.id
        JOIN run_artifacts y ON y.artifact_id=x.artifact_id JOIN runs b ON y.run_id=b.id
        WHERE a.item_id=? AND x.role IN ('summary','transcript') AND y.role IN ('summary','transcript')""",
        (item_id,),
    )
    for owner in {item_id, *(row[0] for row in linked)}:
        refresh(db, owner)
    changed(db)


def _read(path: Path) -> tuple[str, str | None]:
    try:
        if path.suffix.lower() != ".txt" or not path.is_absolute() or path.resolve(strict=True) != path:
            return "unreadable", None
        before = path.stat()
        if not stat.S_ISREG(before.st_mode):
            return "unreadable", None
        with path.open(encoding="utf-8-sig") as file:
            if not os.path.samestat(before, os.fstat(file.fileno())):
                return "changed", None
            text = file.read()
        after = path.stat()
        if not os.path.samestat(before, after) or (before.st_mtime_ns, before.st_size) != (
            after.st_mtime_ns,
            after.st_size,
        ):
            return "changed", None
        return "present", unicodedata.normalize("NFC", text)
    except FileNotFoundError:
        return "missing", None
    except (OSError, UnicodeError, RuntimeError, ValueError):
        return "unreadable", None


def index_pending(db: sqlite3.Connection, limit: int) -> int:
    """Lease a bounded batch, then publish only if consent, lease and revision still match."""
    if not 1 <= limit <= 100:
        raise ValueError("Index batch size must be 1..100")
    lease = uuid4().hex
    with transaction(db):
        if not enabled(db):
            return 0
        now = time.time()
        ids = [
            row[0]
            for row in db.execute(
                """UPDATE jobs SET lease=?,expires=? WHERE item_id IN
                   (SELECT item_id FROM jobs WHERE expires<=? ORDER BY expires LIMIT ?) RETURNING item_id""",
                (lease, now + 300, now, limit),
            )
        ]
    completed = 0
    for item_id in ids:
        files = db.execute(
            """SELECT DISTINCT a.id,ra.role,a.canonical_path FROM jobs j
            JOIN items i ON i.id=j.item_id JOIN runs r ON r.item_id=i.id
            JOIN run_artifacts ra ON ra.run_id=r.id JOIN artifacts a ON a.id=ra.artifact_id
            WHERE j.item_id=? AND j.lease=? AND i.excluded=0 AND i.revision=j.revision
            AND NOT EXISTS(SELECT 1 FROM documents d WHERE d.item_id=j.item_id
                           AND d.role=ra.role AND d.artifact_id=a.id)
            AND a.canonical_path IS NOT NULL AND (ra.role='transcript' OR (ra.role='summary' AND r.has_version=1))""",
            (item_id, lease),
        ).fetchall()
        contents = []
        for artifact, role, path in files:
            if not db.execute(
                "SELECT 1 FROM jobs WHERE item_id=? AND lease=? AND expires>?", (item_id, lease, time.time())
            ).fetchone():
                break
            contents.append((artifact, role, *_read(Path(path))))
        with transaction(db):
            if (
                not enabled(db)
                or not db.execute(
                    """DELETE FROM jobs WHERE item_id=? AND lease=? AND expires>?
                    AND revision=(SELECT revision FROM items WHERE id=? AND excluded=0)""",
                    (item_id, lease, time.time(), item_id),
                ).rowcount
            ):
                continue
            for artifact, role, state, text in contents:
                db.execute("UPDATE artifacts SET availability=? WHERE id=?", (state, artifact))
                if text is not None:
                    doc = db.execute(
                        "INSERT INTO documents(item_id,role,artifact_id) VALUES(?,?,?)", (item_id, role, artifact)
                    ).lastrowid
                    db.execute(
                        "INSERT INTO documents_fts(rowid,summary,transcript) VALUES(?,?,?)",
                        (doc, text if role == "summary" else None, text if role == "transcript" else None),
                    )
            completed += 1
            changed(db)
    return completed

"""SQLite lifecycle. Each bridge process owns its connection."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4

APPLICATION_ID = 0x5243504C  # RCPL
VERSION = 2

_SEARCH_SCHEMA = (
    "ALTER TABLE meta ADD COLUMN content_search INTEGER NOT NULL DEFAULT 0",
    """CREATE TABLE documents (
        id INTEGER PRIMARY KEY,
        item_id TEXT NOT NULL REFERENCES items(id) ON DELETE CASCADE,
        role TEXT NOT NULL CHECK(role IN ('metadata','summary','transcript')),
        artifact_id INTEGER REFERENCES artifacts(id) ON DELETE CASCADE,
        UNIQUE(item_id, role, artifact_id)
    )""",
    "CREATE INDEX document_artifacts ON documents(artifact_id)",
    """CREATE TABLE jobs (
        item_id TEXT PRIMARY KEY REFERENCES items(id) ON DELETE CASCADE,
        revision INTEGER NOT NULL,
        lease TEXT,
        expires REAL NOT NULL DEFAULT 0
    )""",
    "CREATE INDEX ready_jobs ON jobs(expires)",
)

# Execute statements individually. executescript() can implicitly commit the migration.
_SCHEMA = (
    """CREATE TABLE meta (
        singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
        generation INTEGER NOT NULL DEFAULT 0,
        history_digest TEXT
    )""",
    "INSERT INTO meta(singleton) VALUES(1)",
    """CREATE TABLE items (
        id TEXT PRIMARY KEY NOT NULL,
        title TEXT NOT NULL,
        title_key TEXT NOT NULL,
        source_kind TEXT NOT NULL CHECK(source_kind IN ('audio','transcript')),
        created_at TEXT NOT NULL,
        last_at TEXT NOT NULL,
        last_run_id TEXT NOT NULL,
        current_summary_run_id TEXT,
        excluded INTEGER NOT NULL DEFAULT 0 CHECK(excluded IN (0,1)),
        revision INTEGER NOT NULL DEFAULT 1,
        FOREIGN KEY(id,last_run_id) REFERENCES runs(item_id,id) DEFERRABLE INITIALLY DEFERRED,
        FOREIGN KEY(id,current_summary_run_id) REFERENCES runs(item_id,id) DEFERRABLE INITIALLY DEFERRED
    )""",
    "CREATE INDEX recent_items ON items(last_at DESC,id DESC)",
    """CREATE TABLE runs (
        seq INTEGER PRIMARY KEY,
        id TEXT NOT NULL UNIQUE,
        item_id TEXT NOT NULL REFERENCES items(id) ON DELETE CASCADE,
        created_at TEXT NOT NULL,
        finished_at TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('success','partial_success','cancelled','failed')),
        run_mode TEXT CHECK(run_mode IN ('full','preprocess','transcribe','summarize')),
        audio_name TEXT NOT NULL,
        provider TEXT NOT NULL,
        model TEXT NOT NULL,
        mode TEXT NOT NULL,
        transcription_language TEXT,
        summary_language TEXT,
        duration_seconds REAL,
        has_version INTEGER NOT NULL CHECK(has_version IN (0,1)),
        UNIQUE(item_id,id)
    )""",
    "CREATE INDEX item_runs ON runs(item_id,finished_at DESC,seq DESC)",
    """CREATE TABLE artifacts (
        id INTEGER PRIMARY KEY,
        canonical_path TEXT UNIQUE,
        availability TEXT NOT NULL DEFAULT 'unknown'
    )""",
    """CREATE TABLE run_artifacts (
        run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        role TEXT NOT NULL CHECK(role IN ('audio','output','transcript','summary','summary_json')),
        artifact_id INTEGER NOT NULL REFERENCES artifacts(id),
        display_path TEXT NOT NULL,
        PRIMARY KEY(run_id,role)
    )""",
    "CREATE INDEX artifact_links ON run_artifacts(artifact_id,role)",
    """CREATE TRIGGER remove_unlinked_artifact AFTER DELETE ON run_artifacts
       WHEN NOT EXISTS(SELECT 1 FROM run_artifacts WHERE artifact_id=OLD.artifact_id)
       BEGIN DELETE FROM artifacts WHERE id=OLD.artifact_id; END""",
    "CREATE TABLE tags(id INTEGER PRIMARY KEY, name TEXT NOT NULL, name_key TEXT NOT NULL UNIQUE)",
    """CREATE TABLE item_tags (
        item_id TEXT NOT NULL REFERENCES items(id) ON DELETE CASCADE,
        tag_id INTEGER NOT NULL REFERENCES tags(id),
        PRIMARY KEY(item_id,tag_id)
    )""",
    "CREATE INDEX tag_items ON item_tags(tag_id,item_id)",
    """CREATE TRIGGER remove_unlinked_tag AFTER DELETE ON item_tags
       WHEN NOT EXISTS(SELECT 1 FROM item_tags WHERE tag_id=OLD.tag_id)
       BEGIN DELETE FROM tags WHERE id=OLD.tag_id; END""",
)


class SchemaError(RuntimeError):
    """The selected file cannot safely be used as a Recap library."""


@contextmanager
def transaction(db: sqlite3.Connection, *, write: bool = True) -> Iterator[None]:
    db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
    try:
        yield
        db.commit()
    except BaseException:
        db.rollback()
        raise


def _version(db: sqlite3.Connection) -> int:
    version = db.execute("PRAGMA user_version").fetchone()[0]
    app = db.execute("PRAGMA application_id").fetchone()[0]
    if version > VERSION:
        raise SchemaError(f"Library requires a newer Recap (schema {version})")
    if version == 0:
        if app or db.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone():
            raise SchemaError("Refusing to initialize a non-empty database")
    elif app != APPLICATION_ID or version < 1:
        raise SchemaError("Unsupported library database")
    return version


def connect(directory: Path) -> sqlite3.Connection:
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "library.sqlite3", isolation_level=None, timeout=5)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA foreign_keys=ON")
        with transaction(db, write=False):
            version = _version(db)
        if version < VERSION:
            with transaction(db):
                version = _version(db)
                if version == 0:
                    for statement in _SCHEMA:
                        db.execute(statement)
                    db.execute(f"PRAGMA application_id={APPLICATION_ID}")
                elif version == 1:
                    # BEGIN IMMEDIATE blocks writers. A separate reader includes committed WAL pages.
                    backup = directory / f"library-v1-{uuid4()}.sqlite3.bak"
                    with (
                        closing(sqlite3.connect(directory / "library.sqlite3")) as reader,
                        closing(sqlite3.connect(backup)) as snapshot,
                    ):
                        reader.backup(snapshot)
                        if snapshot.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                            raise SchemaError("Invalid migration backup")
                if version < 2:
                    for statement in _SEARCH_SCHEMA:
                        db.execute(statement)
                    db.execute(f"PRAGMA user_version={VERSION}")
        # Concurrent first opens can race on the journal change, which can return
        # SQLITE_BUSY immediately even with a busy timeout.
        for attempt in range(6):
            try:
                mode = db.execute("PRAGMA journal_mode=WAL").fetchone()[0]
                break
            except sqlite3.OperationalError as exc:
                if getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_BUSY or attempt == 5:
                    raise
                time.sleep(0.01 * 2**attempt)
        if mode != "wal":
            raise SchemaError("Library requires WAL support")
        return db
    except BaseException:
        db.close()
        raise

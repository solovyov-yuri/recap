"""Public catalog operations. Artifact reads are confined to explicit indexing jobs."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import UTC
from pathlib import Path
from types import TracebackType
from typing import Self

from . import indexing, search
from .history import ImportReport, import_history
from .models import Card, ConflictError, Cursor, Filters, IndexStatus, Item, Page, Run, key
from .schema import connect, transaction
from .storage import append, changed, load_runs


def _selection(filters: Filters, expression: str = "", sort: str = "relevance") -> tuple[str, list[str | float], str]:
    """Keep the indexed recent-items path for queries without attempt filters."""
    clauses: list[str] = []
    args: list[str | float] = []
    for column, values in (
        ("status", filters.statuses),
        ("provider", filters.providers),
        ("run_mode", filters.run_modes),
    ):
        if values:
            clauses.append(f"x.{column} IN ({','.join('?' for _ in values)})")
            args.extend(values)
    for op, bound in ((">=", filters.start), ("<", filters.end)):
        if bound is not None:
            clauses.append(f"x.finished_at {op} ?")
            args.append(bound.astimezone(UTC).isoformat(timespec="microseconds"))
    match, order, join = "r", "i.last_at", ""
    source = "items i"
    projection = "i.*,r.status AS latest_status"
    latest = "JOIN runs r ON i.last_run_id=r.id"
    prefix = extra = ""
    if expression:
        # Materialize scores before applying window functions (FTS5 auxiliary functions
        # require a MATCH cursor). Reduce to a single best matching document per card.
        prefix = """WITH hits AS MATERIALIZED (
            SELECT rowid AS doc_id, rank AS score FROM documents_fts
            WHERE documents_fts MATCH ? AND rank MATCH 'bm25(8.0,4.0,2.0,1.0)'
        ) """
        args.insert(0, expression)
        source = "hits JOIN documents d ON d.id=hits.doc_id JOIN items i ON i.id=d.item_id"
        # Carry narrow rows through the window sort. Hydrate only the requested page.
        projection, latest = "i.id", ""
        ranking = "hits.score," if sort == "relevance" else ""
        extra = f""",d.role,hits.doc_id,hits.score,m.seq AS matched_seq,
            row_number() OVER (PARTITION BY i.id ORDER BY {ranking}m.finished_at DESC,m.seq DESC,d.id) AS position"""
        clauses.append("""(d.role='metadata' OR (i.excluded=0 AND
            (d.role!='summary' OR x.has_version=1) AND EXISTS(
                SELECT 1 FROM run_artifacts ra WHERE ra.run_id=x.id
                AND ra.role=d.role AND ra.artifact_id=d.artifact_id)))""")
    if clauses:
        match, order = "m", "m.finished_at"
        join = f"""JOIN runs m ON m.seq=(
            SELECT x.seq FROM runs x WHERE x.item_id=i.id AND {" AND ".join(clauses)}
            ORDER BY x.finished_at DESC,x.seq DESC LIMIT 1)"""
    sql = f"""{prefix}SELECT {projection},{match}.id AS matched_run_id,
              {match}.status AS matched_status,{order} AS matched_at {extra}
              FROM {source} {latest} {join} WHERE 1"""
    if filters.source_kinds:
        sql += f" AND i.source_kind IN ({','.join('?' for _ in filters.source_kinds)})"
        args.extend(filters.source_kinds)
    return sql, args, order


def _tags(names: Sequence[str]) -> dict[str, str]:
    if isinstance(names, str):
        raise ValueError("Expected a sequence of tag names")
    result: dict[str, str] = {}
    for raw in names:
        name = raw.strip()
        if not name or len(name) > 80 or "\0" in name:
            raise ValueError("Invalid tag")
        result.setdefault(key(name), name)
    if len(result) > 50:
        raise ValueError("Too many tags")
    return result


class Library:
    """One connection per thread/process. Use as a context manager."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory.absolute()
        self._db = connect(self._directory)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    def import_history(self) -> ImportReport:
        """Explicit one-time cutover. Caller must have stopped legacy JSON writers."""
        return import_history(self._db, self._directory)

    def index_status(self) -> IndexStatus:
        with transaction(self._db, write=False):
            return indexing.status(self._db)

    def set_content_search(self, enabled: bool) -> None:
        if type(enabled) is not bool:
            raise ValueError("Explicit content search consent required")
        with transaction(self._db):
            indexing.configure(self._db, enabled)

    def reindex(self, item_id: str | None = None) -> None:
        """Invalidate stale text and schedule one item (including shared TXT) or all."""
        with transaction(self._db):
            indexing.reindex(self._db, item_id)

    def index_pending(self, limit: int = 20) -> int:
        return indexing.index_pending(self._db, limit)

    def record_run(self, run: Run, *, item_id: str | None = None) -> str:
        """Return the card ID. Only a retry can attach to an existing card."""
        with transaction(self._db):
            existing = self._db.execute("SELECT item_id FROM runs WHERE id=?", (run.id,)).fetchone()
            if existing:
                if (item_id is not None and item_id != existing[0]) or load_runs(self._db, run_id=run.id) != (run,):
                    raise ConflictError("Conflicting run ID")
                return existing[0]
            result = append(self._db, run, item_id)
            if item_id is None:
                indexing.refresh(self._db, result)
            else:
                indexing.enqueue_retry(self._db, result)
            changed(self._db)
            return result

    def _cards(self, rows: list[sqlite3.Row]) -> tuple[Card, ...]:
        if not rows:
            return ()
        tags: dict[str, list[str]] = {row["id"]: [] for row in rows}
        for entry in self._db.execute(
            f"""SELECT it.item_id,t.name FROM item_tags it JOIN tags t ON it.tag_id=t.id
                WHERE it.item_id IN ({",".join("?" for _ in rows)}) ORDER BY t.name_key""",
            tuple(tags),
        ):
            tags[entry[0]].append(entry[1])
        return tuple(
            Card(
                id=row["id"],
                title=row["title"],
                tags=tuple(tags[row["id"]]),
                excluded=bool(row["excluded"]),
                revision=row["revision"],
                source_kind=row["source_kind"],
                last_run_id=row["last_run_id"],
                last_at=row["last_at"],
                latest_status=row["latest_status"],
                current_summary_run_id=row["current_summary_run_id"],
                matched_run_id=row["matched_run_id"],
                matched_status=row["matched_status"],
                matched_at=row["matched_at"],
            )
            for row in rows
        )

    def _card(self, item_id: str) -> Card:
        sql, _, _ = _selection(Filters())
        rows = self._db.execute(sql + " AND i.id=?", (item_id,)).fetchall()
        if not rows:
            raise KeyError(item_id)
        return self._cards(rows)[0]

    def get_item(self, item_id: str) -> Item:
        with transaction(self._db, write=False):
            card = self._card(item_id)
            runs = load_runs(self._db, item_id=item_id)
            versions = self._db.execute(
                "SELECT id FROM runs WHERE item_id=? AND has_version=1 ORDER BY finished_at,seq", (item_id,)
            )
            return Item(card, runs, tuple(r[0] for r in versions))

    def search(
        self,
        query: str = "",
        *,
        tags: Sequence[str] = (),
        filters: Filters = Filters(),
        sort: str = "relevance",
        limit: int = 50,
        cursor: Cursor | None = None,
    ) -> Page:
        """Search indexed documents when enabled, otherwise literal title/tag substrings."""
        if not 1 <= limit <= 100 or len(query) > 256 or sort not in ("date", "relevance"):
            raise ValueError("Invalid page size or query length")
        term = key(query.strip())
        tag_keys = tuple(sorted(_tags(tags)))
        with transaction(self._db, write=False):
            generation = self._db.execute("SELECT generation FROM meta").fetchone()[0]
            expression = (
                search.expression(term) if term and indexing.enabled(self._db) and indexing.available(self._db) else ""
            )
            sql, args, order = _selection(filters, expression, sort)
            if cursor:
                if (generation, term, tag_keys, filters, sort) != (
                    cursor.generation,
                    cursor.query,
                    cursor.tags,
                    cursor.filters,
                    cursor.sort,
                ):
                    raise ConflictError("Stale cursor")
                if not expression:
                    sql += f" AND ({order},i.id)<(?,?)"
                    args.extend((cursor.last_at, cursor.item_id))
            tag_sql = """SELECT 1 FROM item_tags it JOIN tags t ON it.tag_id=t.id WHERE it.item_id=i.id AND """
            if term and not expression:
                sql += f" AND (instr(i.title_key,?) OR EXISTS({tag_sql} instr(t.name_key,?)))"
                args.extend((term, term))
            for tag in tag_keys:
                sql += f" AND EXISTS({tag_sql} t.name_key=?)"
                args.append(tag)
            if expression:
                sql = f"SELECT * FROM ({sql}) WHERE position=1"
                if cursor:
                    if sort == "relevance":
                        if cursor.score is None:
                            raise ConflictError("Missing cursor score")
                        sql += " AND (score>? OR (score=? AND (matched_at,id)<(?,?)))"
                        args.extend((cursor.score, cursor.score))
                    else:
                        sql += " AND (matched_at,id)<(?,?)"
                    args.extend((cursor.last_at, cursor.item_id))
                ordering = ("score," if sort == "relevance" else "") + "matched_at DESC"
                sql += f" ORDER BY {ordering},id DESC LIMIT ?"
                sql = f"""SELECT page.*,i.*,r.status AS latest_status FROM ({sql}) page
                          JOIN items i ON i.id=page.id JOIN runs r ON r.id=i.last_run_id
                          ORDER BY {ordering},page.id DESC"""
            else:
                sql += f" ORDER BY {order} DESC,i.id DESC LIMIT ?"
            rows = self._db.execute(sql, (*args, limit + 1)).fetchall()
            cards = self._cards(rows[:limit])
            if expression:
                cards = search.highlight(self._db, expression, cards, rows[:limit])
            next_cursor = None
            if len(rows) > limit:
                next_cursor = Cursor(
                    generation,
                    cards[-1].matched_at,
                    cards[-1].id,
                    term,
                    tag_keys,
                    filters,
                    rows[limit - 1]["score"] if expression else None,
                    sort,
                )
            return Page(cards, next_cursor)

    def _check_revision(self, item_id: str, revision: int) -> None:
        row = self._db.execute("SELECT revision FROM items WHERE id=?", (item_id,)).fetchone()
        if not row:
            raise KeyError(item_id)
        if row[0] != revision:
            raise ConflictError("Stale revision")

    def update_item(
        self,
        item_id: str,
        revision: int,
        *,
        title: str | None = None,
        tags: Sequence[str] | None = None,
        excluded: bool | None = None,
    ) -> Card:
        if title is not None:
            title = title.strip()
            if not title or len(title) > 256 or "\0" in title:
                raise ValueError("Invalid title")
        with transaction(self._db):
            self._check_revision(item_id, revision)
            if tags is not None:
                desired = _tags(tags)
                existing = dict(
                    self._db.execute(
                        """SELECT t.name_key,t.id FROM item_tags it JOIN tags t ON it.tag_id=t.id
                       WHERE it.item_id=?""",
                        (item_id,),
                    )
                )
                for name_key in existing.keys() - desired.keys():
                    self._db.execute(
                        "DELETE FROM item_tags WHERE item_id=? AND tag_id=?", (item_id, existing[name_key])
                    )
                for name_key, name in desired.items():
                    if name_key in existing:
                        continue
                    self._db.execute(
                        "INSERT INTO tags(name,name_key) VALUES(?,?) ON CONFLICT(name_key) DO NOTHING", (name, name_key)
                    )
                    self._db.execute(
                        "INSERT INTO item_tags SELECT ?,id FROM tags WHERE name_key=?", (item_id, name_key)
                    )
            self._db.execute(
                """UPDATE items SET title=coalesce(?,title),title_key=coalesce(?,title_key),
                   excluded=coalesce(?,excluded),revision=revision+1 WHERE id=?""",
                (title, key(title) if title else None, excluded, item_id),
            )
            indexing.refresh(self._db, item_id, metadata_only=excluded is None)
            changed(self._db)
            return self._card(item_id)

    def delete_from_library(self, item_id: str, revision: int) -> None:
        with transaction(self._db):
            self._check_revision(item_id, revision)
            self._db.execute("DELETE FROM items WHERE id=?", (item_id,))
            changed(self._db)

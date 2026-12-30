"""Literal FTS5 expressions and page-sized, text-only snippets."""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from dataclasses import replace
from uuid import uuid4

from .models import Card, SnippetPart


def expression(query: str) -> str:
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFC", query))
    if not 1 <= len(words) <= 12:
        raise ValueError("Enter between 1 and 12 search words")
    return " AND ".join(f'"{word}"' + ("*" if len(word) >= 3 else "") for word in words)


def highlight(db: sqlite3.Connection, query: str, cards: tuple[Card, ...], rows: list[sqlite3.Row]) -> tuple[Card, ...]:
    if not rows:
        return cards
    marker = uuid4().hex
    # FTS5 returns plain text. Split on a per-request marker; never interpolate HTML.
    ids = [row["doc_id"] for row in rows]
    # Unary + keeps SQLite from running the same prefix MATCH once per rowid.
    snippets = {
        r[0]: r
        for r in db.execute(
            f"""SELECT rowid,
        snippet(documents_fts,-1,?,?,'…',24) AS fragment,
        instr(highlight(documents_fts,0,?,?),?) AS in_title
        FROM documents_fts WHERE documents_fts MATCH ? AND +rowid IN ({",".join("?" for _ in ids)})""",
            (marker, marker, marker, marker, marker, query, *ids),
        )
    }
    result = []
    for card, row in zip(cards, rows, strict=True):
        snip = snippets[row["doc_id"]]
        field = row["role"]
        if field == "metadata":
            field = "title" if snip["in_title"] else "tags"
        parts = tuple(SnippetPart(text, bool(i % 2)) for i, text in enumerate(snip["fragment"].split(marker)) if text)
        number, total = db.execute(
            """SELECT sum((finished_at,seq)<=(?,?)),count(*) FROM runs
            WHERE item_id=? AND has_version=1""",
            (card.matched_at, row["matched_seq"], card.id),
        ).fetchone()
        result.append(
            replace(card, field=field, snippet=parts, versions=total, version=number if field == "summary" else None)
        )
    return tuple(result)

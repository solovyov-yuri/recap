from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from threading import Barrier

import pytest

from library import ConflictError, Filters, Library, Run, SchemaError

STAMP = "2026-09-10T12:00:00+03:00"


def meeting(root: Path) -> Run:
    return Run(
        "one",
        STAMP,
        "success",
        "full",
        audio_name="Запись.m4a",
        audio_path=str(root / "Запись.m4a"),
        transcript_path=str(root / "Запись.txt"),
        summary_path=str(root / "summary.txt"),
        summary_json_path=str(root / "summary.json"),
        provider="ollama",
        model="local",
        mode="medium",
        transcription_language="en",
        summary_language="ru",
        duration_seconds=12.3,
    )


def test_attempts_versions_and_idempotency(tmp_path: Path) -> None:
    first = meeting(tmp_path)
    second = replace(
        first,
        id="two",
        run_mode="summarize",
        summary_path=str(tmp_path / "v2.txt"),
        summary_json_path=str(tmp_path / "v2.json"),
        created_at="2026-09-10T09:10:00Z",
    )
    stopped = replace(
        second,
        id="three",
        status="cancelled",
        summary_path=None,
        summary_json_path=None,
        created_at="2026-09-10T09:20:00Z",
    )
    with Library(tmp_path) as lib:
        item_id = lib.record_run(first)
        assert lib.record_run(first) == item_id
        lib.record_run(stopped, item_id=item_id)
        lib.record_run(second, item_id=item_id)
        assert lib.record_run(second, item_id=item_id) == item_id
    with Library(tmp_path) as lib:
        item = lib.get_item(item_id)
        assert item.runs == (stopped, second, first)
        assert item.version_ids == ("one", "two")
        assert item.card.title == "Запись"
        assert item.card.latest_status == "cancelled"
        assert item.card.last_run_id == "three"
        assert item.card.current_summary_run_id == "two"
        assert item.card.revision == 3
        assert lib.search().items == (item.card,)
        with pytest.raises(ConflictError):
            lib.record_run(replace(first, provider="different"))
        with pytest.raises(ConflictError):
            lib.record_run(second, item_id="another")
        assert lib.get_item(item_id) == item


def test_invalid_retry_cannot_leave_partial_records(tmp_path: Path) -> None:
    first = meeting(tmp_path)
    retry = replace(first, id="retry", run_mode="summarize", summary_path=str(tmp_path / "new.txt"))
    with Library(tmp_path) as lib:
        item_id = lib.record_run(first)
        before = lib.get_item(item_id)
        for invalid in [
            retry,
            replace(retry, run_mode="full"),
            replace(retry, transcript_path=str(tmp_path / "other.txt")),
            replace(retry, summary_path=first.transcript_path),
        ]:
            with pytest.raises(ConflictError):
                lib.record_run(invalid, item_id=item_id)
            assert lib.get_item(item_id) == before
        with pytest.raises(ValueError):
            lib.record_run(replace(first, id="relative", output_path="relative.wav"))
        assert len(lib.search().items) == 1
        lib.record_run(replace(retry, summary_json_path=str(tmp_path / "new.json")), item_id=item_id)
        assert lib.get_item(item_id).version_ids == ("one", "retry")


def test_metadata_edits_tags_and_removal_preserve_shared_files(tmp_path: Path) -> None:
    text = tmp_path / "Общее.txt"
    text.write_text("hidden content", encoding="utf-8")
    initial = Run("a", STAMP, "partial_success", "transcribe", transcript_path=str(text), audio_name="one.wav")
    with Library(tmp_path) as a, Library(tmp_path) as b:
        first = a.record_run(initial)
        second = b.record_run(replace(initial, id="b", audio_name="two.wav"))
        card = a.update_item(first, 1, title="  СОВЕЩАНИЕ  ", tags=[" Е\u0308лка ", "ёлка", "план"], excluded=True)
        assert card.excluded and len(card.tags) == 2
        other = b.update_item(second, 1, tags=["ёлка"])
        assert b.search("совещание").items == (card,)
        assert b.search(tags=["Ёлка", "ПЛАН"]).items == (card,)
        assert len(a.search("ёл").items) == 2
        assert not a.search("hidden").items
        with pytest.raises(ConflictError):
            b.update_item(first, 1, title="old")
        with pytest.raises(ConflictError):
            b.delete_from_library(first, 1)
        with pytest.raises(ValueError):
            b.update_item(first, card.revision, tags=[" "])
        assert a.get_item(first).card == card
        card = a.update_item(first, card.revision, tags=["ёлка", "Новый"])
        assert not b.search(tags=["план"]).items
        assert b.search(tags=["новый"]).items == (card,)
        b.delete_from_library(first, card.revision)
        with pytest.raises(KeyError):
            a.get_item(first)
        assert a.search(tags=["ЁЛКА"]).items == (other,)
        assert a.get_item(second).runs[0].transcript_path == str(text)
        a.delete_from_library(second, other.revision)
        assert not a.search().items
    assert text.read_text(encoding="utf-8") == "hidden content"
    with closing(sqlite3.connect(tmp_path / "library.sqlite3")) as db:
        for table in ("items", "runs", "artifacts", "run_artifacts", "tags", "item_tags"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
        assert not db.execute("PRAGMA foreign_key_check").fetchall()


def test_keyset_paging_and_stale_cursor(tmp_path: Path) -> None:
    with Library(tmp_path) as lib:
        ids = {lib.record_run(Run(str(i), STAMP, "failed")) for i in range(7)}
        page = lib.search(limit=3)
        cursor = page.next_cursor
        assert cursor
        result = list(page.items)
        while page.next_cursor:
            page = lib.search(limit=3, cursor=page.next_cursor)
            result.extend(page.items)
        assert [card.id for card in result] == sorted(ids, reverse=True)
        with pytest.raises(ConflictError):
            lib.search("other", cursor=cursor)
        with pytest.raises(ConflictError):
            lib.search(tags=["other"], cursor=cursor)
        with pytest.raises(ValueError):
            lib.search(limit=101)
        lib.update_item(result[0].id, 1, tags=["%_"])
        assert len(lib.search("%_").items) == 1
        with pytest.raises(ConflictError):
            lib.search(cursor=cursor)


def test_filters_apply_to_same_attempt_and_page_by_match(tmp_path: Path) -> None:
    first = meeting(tmp_path)
    retry = replace(
        first,
        id="retry",
        status="cancelled",
        run_mode="summarize",
        provider="other",
        created_at="2026-09-10T12:15:00+03:00",
        summary_path=None,
        summary_json_path=None,
    )
    middle = Run("middle", "2026-09-10T09:10:00Z", "success", "preprocess")
    with Library(tmp_path) as lib:
        item_id = lib.record_run(first)
        lib.record_run(middle)
        lib.record_run(retry, item_id=item_id)
        assert not lib.search(filters=Filters(statuses=("success",), providers=("other",))).items
        assert not lib.search(filters=Filters(source_kinds=("transcript",))).items
        assert not lib.search(filters=Filters(providers=("x') OR 1=1 --",))).items
        interval = Filters(
            start=datetime.fromisoformat(STAMP),
            end=datetime.fromisoformat(middle.created_at),
            run_modes=("full", "preprocess"),
            providers=("ollama",),
            source_kinds=("audio",),
        )
        (card,) = lib.search(filters=interval).items
        assert card.last_run_id == "retry" and card.matched_run_id == "one"
        assert card.matched_status == "success" and card.latest_status == "cancelled"
        successes = Filters(statuses=("success",))
        page = lib.search(filters=successes, limit=1)
        assert page.items[0].matched_run_id == "middle"
        assert page.next_cursor
        assert lib.search(filters=successes, cursor=page.next_cursor).items == (card,)
        with pytest.raises(ConflictError):
            lib.search(filters=interval, cursor=page.next_cursor)
        with pytest.raises(ValueError):
            Filters(start=datetime(2026, 1, 1))


def test_concurrent_initialization_and_writers(tmp_path: Path) -> None:
    barrier = Barrier(4)

    def write(i: int) -> str:
        barrier.wait(timeout=10)
        with Library(tmp_path) as lib:
            common = lib.record_run(Run("same", STAMP, "failed"))
            for j in range(10):
                lib.record_run(Run(f"{i}/{j}", STAMP, "cancelled"))
            return common

    with ThreadPoolExecutor(4) as pool:
        assert len(set(pool.map(write, range(4)))) == 1
    with Library(tmp_path) as lib:
        assert len(lib.search().items) == 41


@pytest.mark.parametrize("sql", ["PRAGMA user_version=999", "CREATE TABLE other(x)", "PRAGMA application_id=23"])
def test_foreign_or_future_schema_is_not_modified(tmp_path: Path, sql: str) -> None:
    path = tmp_path / "library.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        db.execute(sql)
    before = path.read_bytes()
    with pytest.raises(SchemaError):
        Library(tmp_path)
    assert path.read_bytes() == before


def test_corrupt_database_not_replaced(tmp_path: Path) -> None:
    path = tmp_path / "library.sqlite3"
    path.write_bytes(b"not an sqlite database" * 100)
    before = path.read_bytes()
    with pytest.raises(sqlite3.DatabaseError):
        Library(tmp_path)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "changes",
    [
        {"id": " "},
        {"status": "ok"},
        {"run_mode": "unknown"},
        {"created_at": "2026-02-01"},
        {"duration_seconds": float("inf")},
        {"audio_path": "a\0b"},
    ],
)
def test_invalid_metadata(changes: dict) -> None:
    with pytest.raises(ValueError):
        replace(Run("x", STAMP, "success"), **changes)

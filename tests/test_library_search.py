from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from library import ConflictError, Filters, Library, Run, indexing, schema

STAMP = "2026-09-10T12:00:00+03:00"


def meeting(root: Path) -> Run:
    txt = root / "встреча.txt"
    txt.write_text("Инженеры обсуждали бюджет на серверы. <b>Planning</b>", encoding="utf-8")
    summary = root / "first.txt"
    summary.write_text("Первая версия про закупку оборудования и бюджет", encoding="utf-8")
    return Run(
        "one",
        STAMP,
        "success",
        "full",
        audio_name="Отчёт.wav",
        provider="local",
        transcript_path=str(txt),
        summary_path=str(summary),
    )


def test_consent_metadata_and_version_hits(tmp_path: Path) -> None:
    first = meeting(tmp_path)
    second = tmp_path / "second.txt"
    second.write_text("Вторая версия про аренду", encoding="utf-8")
    retry = replace(first, id="two", run_mode="summarize", provider="remote", summary_path=str(second))
    stopped = replace(retry, id="three", status="cancelled", summary_path=None)
    with Library(tmp_path) as lib:
        item = lib.record_run(first)
        lib.record_run(retry, item_id=item)
        lib.record_run(stopped, item_id=item)
        assert not lib.index_status().enabled and lib.index_pending() == 0
        assert not lib.search("закуп").items
        assert lib.search("отч").items[0].id == item
        lib.set_content_search(True)
        assert lib.index_status().pending == 1
        assert lib.search("отч").items[0].field == "title"
        assert lib.index_pending() == 1
    with Library(tmp_path) as lib:
        (hit,) = lib.search("ЗАКУП").items
        assert (hit.field, hit.version, hit.versions) == ("summary", 1, 2)
        assert hit.matched_run_id == "one" and hit.last_run_id == "three"
        assert [p.text for p in hit.snippet if p.hit] == ["закупку"]
        assert lib.search("аренд").items[0].version == 2
        assert not lib.search("закуп", filters=Filters(providers=("remote",))).items
        assert lib.search("сервер", filters=Filters(statuses=("success",))).items[0].matched_run_id == "two"
        assert len(lib.search("бюджет").items) == 1
        assert not lib.search("аренду закупку").items
        assert lib.search("бюджет сервер").items[0].field == "transcript"
        assert "Planning" in [s.text for s in lib.search("plan").items[0].snippet if s.hit]
        assert not lib.search('закуп" OR "аренд').items
        assert not lib.search("пл").items
        for bad in ["***", "бюджет " * 13, "я" * 257]:
            with pytest.raises(ValueError):
                lib.search(bad)
        lib.update_item(item, 3, title="Созвон", tags=["Снабжение"])
        assert not lib.search("отч").items
        assert lib.search("снаб").items[0].field == "tags"
        assert lib.search("перв", tags=["снабжение"]).items
        assert not lib.search("перв", tags=["прочее"]).items
        lib.update_item(item, 4, excluded=True)
        assert not lib.search("закуп").items
        assert lib.search("снаб").items and lib.index_pending() == 0
        lib.reindex()
        assert lib.index_pending() == 0
        lib.update_item(item, 5, excluded=False)
        assert lib.index_pending() == 1
        assert lib.search("закуп").items
        lib.set_content_search(False)
        assert not lib.search("закуп").items
        assert lib.search("снаб").items
        with pytest.raises(ValueError):
            lib.reindex()
    with closing(sqlite3.connect(tmp_path / "library.sqlite3")) as db:
        assert not db.execute("SELECT name FROM sqlite_schema WHERE name LIKE 'documents_fts%'").fetchall()


@pytest.mark.parametrize("sort", ["date", "relevance"])
def test_ranked_pages_and_stale_cursor(tmp_path: Path, sort: str) -> None:
    with Library(tmp_path) as lib:
        lib.set_content_search(True)
        for i in range(10):
            lib.record_run(Run(str(i), STAMP, "failed", audio_name=f"Project {i}.wav"))
        lib.record_run(meeting(tmp_path))
        lib.index_pending()
        cards = lib.search("project", sort=sort).items
        assert len(cards) == 10
        page = lib.search("project", sort=sort, limit=3)
        seen = list(page.items)
        first = page.next_cursor
        assert first
        while page.next_cursor:
            page = lib.search("project", sort=sort, limit=3, cursor=page.next_cursor)
            seen.extend(page.items)
        assert seen == list(cards)
        lib.delete_from_library(cards[0].id, cards[0].revision)
        with pytest.raises(ConflictError):
            lib.search("project", sort=sort, cursor=first)
        assert len(lib.search("project", sort=sort).items) == 9


@pytest.mark.parametrize("action", ["exclude", "disable", "delete", "rebuild"])
def test_lease_cannot_publish_after_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str) -> None:
    with Library(tmp_path) as worker, Library(tmp_path) as ui:
        item = ui.record_run(meeting(tmp_path))
        ui.set_content_search(True)
        read = indexing._read

        def invalidate(path: Path) -> tuple[str, str | None]:
            monkeypatch.setattr(indexing, "_read", read)
            assert ui.index_pending() == 0
            if action == "exclude":
                ui.update_item(item, 1, excluded=True)
            elif action == "disable":
                ui.set_content_search(False)
            elif action == "delete":
                ui.delete_from_library(item, 1)
            else:
                ui.reindex()
            return read(path)

        monkeypatch.setattr(indexing, "_read", invalidate)
        assert worker.index_pending() == 0
        assert not ui.search("оборудован").items
        if action == "rebuild":
            assert ui.index_pending() == 1
            assert ui.search("оборудован").items


def test_reindex_shared_files_missing_and_expired_lease(tmp_path: Path) -> None:
    run = meeting(tmp_path)
    assert run.transcript_path and run.summary_path
    with Library(tmp_path) as lib:
        item = lib.record_run(run)
        lib.record_run(replace(run, id="other", summary_path=None))
        lib.set_content_search(True)
        with closing(sqlite3.connect(tmp_path / "library.sqlite3", isolation_level=None)) as db:
            db.execute("UPDATE jobs SET lease='abandoned',expires=1")
        assert lib.index_pending(1) == 1 and lib.index_status().pending == 1
        assert lib.index_pending(1) == 1 and len(lib.search("сервер").items) == 2
        Path(run.transcript_path).write_text("резервирование", encoding="utf-8")
        Path(run.summary_path).unlink()
        lib.reindex(item)
        assert not lib.search("сервер").items
        assert lib.index_pending() == 2
        assert lib.index_status().unreadable == 1
        assert len(lib.search("резерв").items) == 2
        lib.delete_from_library(item, 1)
        assert len(lib.search("резерв").items) == 1
        assert not lib.search("закуп").items


def test_only_registered_txt_is_indexed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = meeting(tmp_path)
    for name in ("source.wav", "source.json", "output.wav", "unrelated.txt"):
        (tmp_path / name).write_text("private", encoding="utf-8")
    with Library(tmp_path) as lib:
        lib.record_run(
            replace(
                source,
                audio_path=str(tmp_path / "source.wav"),
                output_path=str(tmp_path / "output.wav"),
                summary_json_path=str(tmp_path / "source.json"),
            )
        )
        lib.record_run(Run("bad", STAMP, "failed", transcript_path=str(tmp_path / "source.json")))
        lib.set_content_search(True)
        assert lib.index_pending() == 2
        assert not lib.search("private").items

        def forbidden(*args: object, **kwargs: object) -> None:
            pytest.fail("search re-opened a file")

        monkeypatch.setattr(Path, "open", forbidden)
        assert lib.search("бюдж").items


def test_retry_keeps_old_hits_and_reads_only_new_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = meeting(tmp_path)
    with Library(tmp_path) as lib:
        lib.set_content_search(True)
        item = lib.record_run(run)
        assert lib.index_pending() == 1
        fresh = tmp_path / "new.txt"
        fresh.write_text("аренда", encoding="utf-8")
        lib.record_run(replace(run, id="second", run_mode="summarize", summary_path=str(fresh)), item_id=item)
        assert lib.search("закуп").items[0].version == 1
        read = indexing._read
        calls = []

        def watch(path: Path) -> tuple[str, str | None]:
            calls.append(path)
            return read(path)

        monkeypatch.setattr(indexing, "_read", watch)
        assert lib.index_pending() == 1
        assert calls == [fresh]
        assert lib.search("аренд").items[0].version == 2
        lib.record_run(
            replace(run, id="stopped", run_mode="summarize", status="cancelled", summary_path=None), item_id=item
        )
        assert lib.search("аренд").items[0].latest_status == "cancelled"
        lib.index_pending()
        assert calls == [fresh]


def test_import_while_enabled(tmp_path: Path) -> None:
    source = meeting(tmp_path)
    (tmp_path / "history.json").write_text(json.dumps([vars(source)]), encoding="utf-8")
    with Library(tmp_path) as lib:
        lib.set_content_search(True)
        assert lib.import_history().imported == 1
        assert lib.index_pending() == 1
        assert lib.search("обсужд").items


def test_unavailable_fts_keeps_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(indexing, "available", lambda db: False)
    with Library(tmp_path) as lib:
        lib.record_run(meeting(tmp_path))
        with pytest.raises(RuntimeError, match="FTS5"):
            lib.set_content_search(True)
        assert not lib.index_status().available
        assert lib.search("отч").items


def test_v1_migration_includes_wal_and_preserves_metadata(tmp_path: Path) -> None:
    path = tmp_path / "library.sqlite3"
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        for sql in schema._SCHEMA:
            db.execute(sql)
        db.execute(f"PRAGMA application_id={schema.APPLICATION_ID}")
        db.execute("PRAGMA user_version=1")
        db.execute("UPDATE meta SET history_digest='done',generation=42")
        with Library(tmp_path) as lib:
            assert not lib.index_status().enabled
            assert lib.import_history().already_imported
            lib.set_content_search(True)
        (backup,) = tmp_path.glob("library-v1-*.bak")
        with closing(sqlite3.connect(backup)) as saved:
            assert saved.execute("PRAGMA user_version").fetchone() == (1,)
            assert saved.execute("SELECT generation FROM meta").fetchone() == (42,)

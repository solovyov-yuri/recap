from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from library import HistoryError, Library, Run, history
from library import schema as library_schema

STAMP = "2026-09-10T12:00:00+03:00"


def entry(run_id: str, **kwargs: object) -> dict:
    return {"id": run_id, "created_at": STAMP, "status": "success", **kwargs}


@pytest.mark.parametrize("wrapped", [False, True])
def test_exact_backup_known_fields_and_idempotent_import(tmp_path: Path, wrapped: bool) -> None:
    src = tmp_path / "history.json"
    wav = str(tmp_path / "absent.wav")
    txt = str(tmp_path / "Стенограмма.txt")
    rows = [
        entry("pre", run_mode="preprocess", audio_path=wav, output_path=wav + ".out.wav"),
        entry(
            "old",
            audio_path=wav,
            audio_name="audio.wav",
            transcript_path=txt,
            provider="local",
            model="model",
            mode="lecture",
            duration_seconds=30,
            transcription_language="en",
            summary_language="ru",
            summary_path=txt + ".summary.txt",
            summary_json_path=txt + ".summary.json",
            error_message="secret-error",
            api_key="secret-key",
            transcript_text="secret-text",
            summary_text="secret-summary",
        ),
        entry("missing", run_mode="summarize", transcript_path="relative.txt", status="failed"),
    ]
    text = json.dumps({"items": rows} if wrapped else rows, ensure_ascii=False, indent=2)
    raw = ("\ufeff" + text.replace("\n", "\r\n")).encode()
    src.write_bytes(raw)
    with Library(tmp_path) as lib:
        report = lib.import_history()
        assert report.imported == 3 and not report.skipped_rows
        assert report.backup and report.backup.read_bytes() == src.read_bytes() == raw
        cards = {c.last_run_id: c for c in lib.search().items}
        assert len(cards) == 3
        assert lib.get_item(cards["pre"].id).runs[0].output_path == wav + ".out.wav"
        assert lib.get_item(cards["missing"].id).runs[0].transcript_path == "relative.txt"
        old = lib.get_item(cards["old"].id).runs[0]
        assert old.run_mode is None
        assert old.paths == {
            "audio": wav,
            "transcript": txt,
            "summary": txt + ".summary.txt",
            "summary_json": txt + ".summary.json",
        }
        assert (
            old.provider,
            old.model,
            old.mode,
            old.duration_seconds,
            old.transcription_language,
            old.summary_language,
        ) == ("local", "model", "lecture", 30, "en", "ru")
    assert b"secret-" not in (tmp_path / "library.sqlite3").read_bytes()
    with Library(tmp_path) as lib:
        for card in lib.search().items:
            lib.delete_from_library(card.id, card.revision)
        assert lib.import_history().already_imported
        assert not lib.search().items


def test_repeated_paths_ambiguous_origins_and_overwrites(tmp_path: Path) -> None:
    transcript = str(tmp_path / "meeting.txt")
    shared = str(tmp_path / "other.txt")
    summary = str(tmp_path / "meeting_summary.txt")
    rows = [
        entry("cancel", run_mode="summarize", transcript_path=transcript, status="cancelled"),
        entry("redo", run_mode="summarize", transcript_path=transcript, summary_path=summary),
        entry("initial", run_mode="full", transcript_path=transcript, summary_path=summary),
        entry("ambiguous", run_mode="summarize", transcript_path=shared),
        entry("root1", run_mode="transcribe", transcript_path=shared),
        entry("root2", run_mode="transcribe", transcript_path=shared),
    ]
    (tmp_path / "history.json").write_text(json.dumps(rows), encoding="utf-8")
    with Library(tmp_path) as lib:
        assert lib.import_history().imported == 6
        cards = {c.last_run_id: c for c in lib.search().items}
        assert set(cards) == {"cancel", "ambiguous", "root1", "root2"}
        item = lib.get_item(cards["cancel"].id)
        assert item.card.current_summary_run_id == "redo"
        assert item.version_ids == ("redo",)
        assert [r.id for r in item.runs] == ["cancel", "redo", "initial"]
        assert item.runs[2].summary_path == summary


def test_stable_replacements_and_bad_rows(tmp_path: Path) -> None:
    rows = [entry("same"), entry("same"), entry(""), {}, None, entry("bad", created_at="unknown")]
    ids = []
    for directory in (tmp_path / "A", tmp_path / "B"):
        with Library(directory) as lib:
            (directory / "history.json").write_text(json.dumps(rows), encoding="utf-8")
            report = lib.import_history()
            assert report.imported == 3 and report.skipped_rows == (4, 5, 6)
            assert report.replaced_ids == (2, 3)
            ids.append({c.last_run_id for c in lib.search().items})
    assert ids[0] == ids[1] and "same" in ids[0] and len(ids[0]) == 3


@pytest.mark.parametrize("raw", [b"invalid", b"{}", b'{"items":null}', b"\xff", b"[{}]"])
def test_invalid_history_can_be_corrected(tmp_path: Path, raw: bytes) -> None:
    src = tmp_path / "history.json"
    with Library(tmp_path) as lib:
        assert lib.import_history().imported == 0
        src.write_bytes(raw)
        with pytest.raises(HistoryError):
            lib.import_history()
        assert src.read_bytes() == raw
        src.write_text(json.dumps([entry("ok")]), encoding="utf-8")
        assert lib.import_history().imported == 1


def test_import_must_precede_new_runs(tmp_path: Path) -> None:
    with Library(tmp_path) as lib:
        lib.record_run(Run("existing", STAMP, "failed"))
        (tmp_path / "history.json").write_text("[]", encoding="utf-8")
        with pytest.raises(HistoryError, match="empty catalog"):
            lib.import_history()
        assert lib.search().items[0].last_run_id == "existing"


@pytest.mark.parametrize("failure", ["lost_link", "source_changed", "bad_backup"])
def test_import_failure_rolls_back_and_can_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    src = tmp_path / "history.json"
    raw = json.dumps([entry("first", transcript_path=str(tmp_path / "t.txt")), entry("second")]).encode()
    src.write_bytes(raw)
    original = history._register

    def broken(db: sqlite3.Connection, runs: list[Run]) -> None:
        original(db, runs)
        if failure == "lost_link":
            db.execute("DELETE FROM run_artifacts")
        else:
            src.write_bytes(b"[]")

    with Library(tmp_path) as lib, monkeypatch.context() as patch:
        if failure == "bad_backup":
            patch.setattr(history, "write_text_atomic", lambda path, *args, **kwargs: path.write_bytes(b"truncated"))
        else:
            patch.setattr(history, "_register", broken)
        with pytest.raises(HistoryError):
            lib.import_history()
        assert not lib.search().items
    (backup,) = tmp_path.glob("history.*.bak")
    if failure == "bad_backup":
        backup.unlink()
    else:
        assert backup.read_bytes() == raw
    src.write_bytes(raw)
    with Library(tmp_path) as lib:
        assert lib.import_history().imported == 2


def test_schema_creation_is_transactional(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(library_schema, "_SCHEMA", (*library_schema._SCHEMA, "INVALID SQL"))
        with pytest.raises(sqlite3.OperationalError):
            Library(tmp_path)
    with closing(sqlite3.connect(tmp_path / "library.sqlite3")) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 0
        assert not db.execute("SELECT name FROM sqlite_schema").fetchall()
    with Library(tmp_path) as lib:
        assert not lib.search().items

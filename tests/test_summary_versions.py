from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from summary_versions import SummaryDestination


@pytest.mark.parametrize("ext", [".txt", ".json"])
def test_collision_on_either_member(tmp_path: Path, ext: str) -> None:
    target = tmp_path / "sum.txt"
    existing = target.with_suffix(ext)
    existing.write_bytes(b"keep")
    destination = SummaryDestination()
    txt, js = destination.save(target, "fresh", "{}")
    assert txt.parent == tmp_path / "versions" / str(destination.run_id)
    assert js == txt.with_suffix(".json")
    assert existing.read_bytes() == b"keep"
    assert not target.with_suffix(".json" if ext == ".txt" else ".txt").exists()


def test_concurrent_publication(tmp_path: Path) -> None:
    def write(i: int) -> tuple[Path, Path]:
        return SummaryDestination().save(tmp_path / "summary.txt", str(i), str(i))

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(write, range(8)))
    assert len(set(results)) == 8
    for i, (txt, js) in enumerate(results):
        assert txt.read_text() == js.read_text() == str(i)


def test_failed_txt_publish_rolls_back_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import summary_versions

    publish = summary_versions.write_text_atomic

    def fail(path: Path, text: str, **kwargs: bool) -> None:
        if path.suffix == ".txt":
            raise OSError("full")
        publish(path, text, **kwargs)

    monkeypatch.setattr(summary_versions, "write_text_atomic", fail)
    with pytest.raises(OSError, match="full"):
        SummaryDestination().save(tmp_path / "summary.txt", "t", "{}")
    assert not list(tmp_path.iterdir())

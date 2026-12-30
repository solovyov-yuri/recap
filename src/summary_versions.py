"""Desktop-only, no-clobber publication of a new summary pair."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID, uuid4

from utils import write_text_atomic


def _publish(path: Path, text: str, structured: str) -> tuple[Path, Path]:
    sibling = path.with_suffix(".json")
    # Publish TXT last: it is the entry point for the editor. Only undo our own
    # newly created JSON if the TXT path was taken or publication failed.
    write_text_atomic(sibling, structured, replace_existing=False)
    try:
        write_text_atomic(path, text, replace_existing=False)
    except OSError:
        sibling.unlink(missing_ok=True)
        raise
    return path, sibling


@dataclass(frozen=True)
class SummaryDestination:
    run_id: UUID = field(default_factory=uuid4)
    version_root: Path | None = None
    force_version: bool = False

    def save(self, requested: Path, text: str, structured: str) -> tuple[Path, Path]:
        if requested.suffix.lower() != ".txt":
            raise OSError("Для саммари нужен путь с расширением .txt")
        if not self.force_version and not requested.exists():
            try:
                return _publish(requested, text, structured)
            except FileExistsError:
                pass  # A previous JSON or a simultaneous writer owns this name.
        root = self.version_root or requested.parent
        versions = root / "versions"
        versions.mkdir(parents=True, exist_ok=True)
        if versions.resolve().parent != root.resolve() or versions.is_symlink() or versions.is_junction():
            raise OSError("Не удалось проверить каталог версий")
        folder = versions / str(self.run_id)
        folder.mkdir(exist_ok=False)
        try:
            return _publish(folder / requested.name, text, structured)
        except OSError:
            with contextlib.suppress(OSError):
                folder.rmdir()
            raise

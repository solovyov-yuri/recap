from __future__ import annotations

import os
import tempfile
from pathlib import Path


def write_text_atomic(path: Path, text: str, *, newline: str | None = None, replace_existing: bool = True) -> None:
    """Write text to path atomically via a unique tmp file + rename.

    A unique filename in the same directory ensures the rename is on the same
    filesystem (required for atomic replace) and avoids collisions when multiple
    outputs are written concurrently. Use newline="" to preserve exact UTF-8 bytes.
    """
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline=newline,
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp = Path(f.name)
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if replace_existing:
            tmp.replace(path)
        elif os.name == "nt":
            tmp.rename(path)  # Windows rename fails if the destination already exists.
        else:
            os.link(tmp, path)  # POSIX rename would replace a concurrent writer.
            tmp.unlink()
    except Exception:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        raise

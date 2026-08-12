from __future__ import annotations

import os
from pathlib import Path


def data_dir() -> Path:
    raw = os.environ.get("MMEM_DATA_DIR", ".mmem-data")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def project_slug(explicit: str | None = None, cwd: Path | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    base = (cwd or Path.cwd()).name
    return base or "default"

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


def embed_model() -> str:
    return os.environ.get("MMEM_EMBED_MODEL", "BAAI/bge-small-en-v1.5").strip()


def embed_backend() -> str:
    return os.environ.get("MMEM_EMBED_BACKEND", "auto").strip().lower()


def use_openvino() -> bool:
    return os.environ.get("MMEM_USE_OPENVINO", "").strip().lower() in {"1", "true", "yes"}


def embed_enabled() -> bool:
    return os.environ.get("MMEM_EMBED_ENABLED", "1").strip().lower() not in {"0", "false", "no"}


def dense_seed_in_retrieval() -> bool:
    if os.environ.get("MMEM_DENSE_SEED", "").strip().lower() in {"1", "true", "yes"}:
        return True
    if os.environ.get("MMEM_DENSE_SEED", "").strip().lower() in {"0", "false", "no"}:
        return False
    return embed_backend() in {"sentence-transformers", "openvino"} or use_openvino()

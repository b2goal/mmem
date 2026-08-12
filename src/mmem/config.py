from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

# Characters allowed in path components derived from user input. Everything else
# (path separators, "..", drive letters, quotes, control chars) is replaced so a
# project/session value can never escape the data root.
_SAFE_COMPONENT_RE = re.compile(r"[^A-Za-z0-9._-]")


def safe_component(value: str, *, fallback: str = "default") -> str:
    """Sanitize a user-supplied value for use as a single path component."""
    cleaned = _SAFE_COMPONENT_RE.sub("_", value.strip())
    cleaned = re.sub(r"\.{2,}", "_", cleaned)
    cleaned = cleaned.strip("._")
    if not cleaned:
        return fallback
    return cleaned


def data_dir() -> Path:
    raw = os.environ.get("MMEM_DATA_DIR", ".mmem-data")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def project_slug(explicit: str | None = None, cwd: Path | None = None) -> str:
    if explicit and explicit.strip():
        return safe_component(explicit)
    base = (cwd or Path.cwd()).name
    return safe_component(base or "default")


def embed_model() -> str:
    # Default is the paper-faithful multilingual model (BAAI/bge-m3, 1024-dim).
    # intfloat/multilingual-e5-small is the documented light alternative;
    # MMEM_EMBED_MODEL overrides both.
    return os.environ.get("MMEM_EMBED_MODEL", "BAAI/bge-m3").strip()


def embed_backend() -> str:
    return os.environ.get("MMEM_EMBED_BACKEND", "auto").strip().lower()


def use_openvino() -> bool:
    return os.environ.get("MMEM_USE_OPENVINO", "").strip().lower() in {"1", "true", "yes"}


def embed_enabled() -> bool:
    return os.environ.get("MMEM_EMBED_ENABLED", "1").strip().lower() not in {"0", "false", "no"}


def auto_index_enabled() -> bool:
    return os.environ.get("MMEM_AUTO_INDEX", "1").strip().lower() not in {"0", "false", "no"}


def dense_seed_in_retrieval() -> bool:
    if os.environ.get("MMEM_DENSE_SEED", "").strip().lower() in {"1", "true", "yes"}:
        return True
    if os.environ.get("MMEM_DENSE_SEED", "").strip().lower() in {"0", "false", "no"}:
        return False
    # Design flaw #6 fix: "auto" resolves to a real embedder when
    # sentence-transformers is installed (hash only as fallback), so the dense
    # seed must be on for it too — otherwise the paper's dense channel silently
    # turns off for default users.
    return embed_backend() in {"auto", "sentence-transformers", "openvino"} or use_openvino()


@dataclass(frozen=True)
class Config:
    """Composition root: one object carrying every runtime setting."""

    root: Path = field(default_factory=data_dir)
    embed_backend: str = field(default_factory=embed_backend)
    embed_model: str = field(default_factory=embed_model)
    embed_enabled: bool = field(default_factory=embed_enabled)
    use_openvino: bool = field(default_factory=use_openvino)
    dense_seed: bool = field(default_factory=dense_seed_in_retrieval)
    auto_index: bool = field(default_factory=auto_index_enabled)

    @classmethod
    def from_env(cls) -> "Config":
        return cls()

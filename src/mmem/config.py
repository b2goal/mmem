from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

# Characters allowed in path components derived from user input. Everything else
# (path separators, "..", drive letters, quotes, control chars) is replaced so a
# project/session value can never escape the data root.
_SAFE_COMPONENT_RE = re.compile(r"[^A-Za-z0-9._-]")

DEFAULT_EMBED_MODEL = "xuanthanh318/bge-m3-int4-asym-g64-openvino"
DEFAULT_EMBED_MODEL_REVISION = "279093c2c54368c7da526d2dd79802141f8b34f6"


def safe_component(value: str, *, fallback: str = "default") -> str:
    """Sanitize a user-supplied value for use as a single path component."""
    cleaned = _SAFE_COMPONENT_RE.sub("_", value.strip())
    cleaned = re.sub(r"\.{2,}", "_", cleaned)
    cleaned = cleaned.strip("._")
    if not cleaned:
        return fallback
    return cleaned


def _ensure_hf_cache_on_project_disk() -> None:
    """Redirect HuggingFace caches to the project disk.

    The system drive (C:) ran 100% full — partly from an old HF cache — and a
    full system drive destabilizes any process (OpenVINO compile temp files,
    OS pagefile growth, allocator behavior). All mmem processes (CLI, MCP,
    tests) must resolve HF models from the project-local `.cache` on the same
    disk as the workspace, unless the user explicitly overrides HF_HOME /
    HF_HUB_CACHE.
    """
    base = Path.cwd()
    os.environ.setdefault("HF_HOME", str(base / ".cache" / "hf"))
    os.environ.setdefault("HF_HUB_CACHE", str(base / ".cache" / "hub"))


_ensure_hf_cache_on_project_disk()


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
    # The default is a pre-converted OpenVINO dense-only BGE-M3 artifact. The
    # upstream BAAI/bge-m3 model remains selectable through MMEM_EMBED_MODEL.
    return os.environ.get("MMEM_EMBED_MODEL", DEFAULT_EMBED_MODEL).strip()


def embed_model_revision(model_name: str | None = None) -> str:
    """Return the pinned model revision, when one is configured.

    The default artifact is pinned so a later Hub update cannot silently make
    existing dense indexes incompatible. Custom model IDs may opt into the
    same behavior with either revision environment variable.
    """
    explicit = (
        os.environ.get("MMEM_EMBED_MODEL_REVISION", "").strip()
        or os.environ.get("MMEM_OV_MODEL_REVISION", "").strip()
    )
    if explicit:
        return explicit
    if (model_name or embed_model()) == DEFAULT_EMBED_MODEL:
        return DEFAULT_EMBED_MODEL_REVISION
    return ""


def embed_backend() -> str:
    return os.environ.get("MMEM_EMBED_BACKEND", "openvino").strip().lower()


def use_openvino() -> bool:
    return os.environ.get("MMEM_USE_OPENVINO", "").strip().lower() in {"1", "true", "yes"}


def ov_int8_enabled() -> bool:
    """Compress the OpenVINO export to INT8 weights (default on)."""
    return os.environ.get("MMEM_OV_INT8", "1").strip().lower() not in {"0", "false", "no"}


def ov_int4_enabled() -> bool:
    """Compress the OpenVINO export to INT4 weights (INT4_SYM g128 + scale estimation, default ON).

    Measured on bge-m3 (LoCoMo, 1,978 QA): INT4_SYM g128 + scale_estimation keeps ~0.973
    cosine fidelity vs fp32 (INT8 = 0.9993), full-pipeline recall@5 48.4% vs INT8 48.8%
    (-0.4, within noise) while cutting the model cache ~26% and RAM ~270MB. Set
    MMEM_OV_INT4=0 to fall back to INT8. Takes precedence over INT8.
    """
    return os.environ.get("MMEM_OV_INT4", "1").strip().lower() not in {"0", "false", "no"}


def ov_cache_dir() -> str:
    """Directory for the persistent OpenVINO IR export cache (on D: by default)."""
    return os.environ.get("MMEM_OV_CACHE", ".cache/ov").strip()


def ov_device() -> str:
    """OpenVINO inference device: GPU (default) | CPU | AUTO | GPU.0.

    Default GPU uses the Iris Xe iGPU (~1.75x faster batched embedding on this
    laptop); `_compile` falls back to CPU when the device is unavailable or the
    model can't run there (e.g. no GPU present). Caution: the OpenVINO GPU
    plugin can native-abort (0xC0000409, uncatchable) under *sustained*
    dynamic-shape inference (observed on LoCoMo-scale batches of 5,000+
    units); set MMEM_OV_DEVICE=CPU (or AUTO) for such long batch runs.
    """
    return os.environ.get("MMEM_OV_DEVICE", "GPU").strip() or "GPU"


def evidence_weight_enabled() -> bool:
    """Legacy agentmemory-compat boost (× metadata weight). Paper-faithful default: off."""
    return os.environ.get("MMEM_EVIDENCE_WEIGHT", "0").strip().lower() in {"1", "true", "yes"}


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


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if raw in {"1", "true", "yes"}:
        return True
    if raw in {"0", "false", "no"}:
        return False
    return default


@dataclass(frozen=True)
class RetrievalConfig:
    """Retrieval hyperparameters behind env knobs (design flaw #7 fix).

    Every magic number in the dual-view pipeline lives here so tuning is
    explicit and reproducible instead of buried in call sites.
    """

    rho: float = 0.3  # primary-view routing weight (Eq. 13)
    gamma: float = 0.6  # PageRank damping (Eq. 10)
    propagation_steps: int = 2  # Eq. 9 propagation iterations
    lexical_rho_relational: float = 0.55  # fusion weight of combined seed, relational route
    lexical_rho_local: float = 0.72  # fusion weight of combined seed, local route
    combined_lexical_weight: float = 0.55  # BM25 share in the combined seed
    combined_dense_weight: float = 0.45  # dense share in the combined seed
    neighbor_factor: float = 0.35  # evidence closure graph-neighbor boost
    span_factor: float = 0.25  # evidence closure local-span boost
    temporal_filter: bool = True  # Eq. 15 Filter: drop units outside explicit date cues
    subject_bonus: float = 0.05  # Eq. 15 Rank: subject compatibility
    answer_bonus: float = 0.03  # Eq. 15 Rank: answer-type compatibility
    temporal_bonus: float = 0.05  # Eq. 15 Rank: temporal compatibility
    evidence_weight: bool = False  # legacy ×metadata-weight boost (agentmemory compat; not in paper)

    @classmethod
    def from_env(cls) -> "RetrievalConfig":
        return cls(
            rho=_env_float("MMEM_RHO", 0.3),
            gamma=_env_float("MMEM_GAMMA", 0.6),
            propagation_steps=_env_int("MMEM_PROPAGATION_STEPS", 2),
            lexical_rho_relational=_env_float("MMEM_LEXICAL_RHO_RELATIONAL", 0.55),
            lexical_rho_local=_env_float("MMEM_LEXICAL_RHO_LOCAL", 0.72),
            combined_lexical_weight=_env_float("MMEM_COMBINED_LEXICAL_WEIGHT", 0.55),
            combined_dense_weight=_env_float("MMEM_COMBINED_DENSE_WEIGHT", 0.45),
            neighbor_factor=_env_float("MMEM_NEIGHBOR_FACTOR", 0.35),
            span_factor=_env_float("MMEM_SPAN_FACTOR", 0.25),
            temporal_filter=_env_bool("MMEM_TEMPORAL_FILTER", True),
            subject_bonus=_env_float("MMEM_SUBJECT_BONUS", 0.05),
            answer_bonus=_env_float("MMEM_ANSWER_BONUS", 0.03),
            temporal_bonus=_env_float("MMEM_TEMPORAL_BONUS", 0.05),
            evidence_weight=evidence_weight_enabled(),
        )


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
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig.from_env)

    @classmethod
    def from_env(cls) -> "Config":
        return cls()

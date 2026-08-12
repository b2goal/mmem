from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from mmem.config import data_dir, embed_enabled, safe_component
from mmem.embed import cosine_similarity, get_embedder
from mmem.models import TraceUnit, unit_order_key


@dataclass
class DenseIndexMeta:
    project: str
    model: str
    backend: str
    dimension: int
    vectors: int

    def to_dict(self) -> dict:
        return {
            "project": self.project,
            "model": self.model,
            "backend": self.backend,
            "dimension": self.dimension,
            "vectors": self.vectors,
        }


class DenseStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or data_dir()

    def _project_dir(self, project: str) -> Path:
        path = self.root / "projects" / safe_component(project)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _meta_path(self, project: str) -> Path:
        return self._project_dir(project) / "dense_meta.json"

    def _vectors_path(self, project: str) -> Path:
        return self._project_dir(project) / "dense_vectors.json"

    def has_index(self, project: str) -> bool:
        return self._meta_path(project).exists() and self._vectors_path(project).exists()

    def build(self, project: str, units: list[TraceUnit]) -> DenseIndexMeta:
        if not embed_enabled():
            return DenseIndexMeta(project=project, model="disabled", backend="none", dimension=0, vectors=0)

        ordered = sorted(units, key=unit_order_key)
        texts = [unit.content for unit in ordered]
        if not texts:
            meta = DenseIndexMeta(project=project, model="empty", backend="none", dimension=0, vectors=0)
            self._meta_path(project).write_text(json.dumps(meta.to_dict(), indent=2), encoding="utf-8")
            self._vectors_path(project).write_text(json.dumps({"unit_ids": [], "vectors": []}), encoding="utf-8")
            return meta

        embedder = get_embedder()
        vectors = embedder.embed(texts)
        payload = {
            "unit_ids": [unit.id for unit in ordered],
            "vectors": vectors,
        }
        self._vectors_path(project).write_text(json.dumps(payload), encoding="utf-8")
        meta = DenseIndexMeta(
            project=project,
            model=embedder.model,
            backend=embedder.name,
            dimension=embedder.dimension,
            vectors=len(ordered),
        )
        self._meta_path(project).write_text(json.dumps(meta.to_dict(), indent=2), encoding="utf-8")
        return meta

    def load_meta(self, project: str) -> DenseIndexMeta | None:
        path = self._meta_path(project)
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return DenseIndexMeta(
            project=data["project"],
            model=data["model"],
            backend=data["backend"],
            dimension=int(data["dimension"]),
            vectors=int(data["vectors"]),
        )

    def load_vectors(self, project: str) -> tuple[list[str], list[list[float]]]:
        path = self._vectors_path(project)
        if not path.exists():
            return [], []
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("unit_ids", []), data.get("vectors", [])

    def score(self, query: str, project: str) -> dict[str, float]:
        if not self.has_index(project):
            return {}
        meta = self.load_meta(project)
        if meta is None or meta.vectors <= 0:
            return {}

        # Stale-index guard: if the index was built by a different embedder
        # (e.g. hash vectors, or another model/dimension), comparing against
        # it would silently return ~zero similarities. Skip it instead; the
        # caller should rebuild with `mmem index rebuild`.
        embedder = get_embedder()
        if meta.backend != embedder.name or meta.model != embedder.model:
            return {}

        unit_ids, vectors = self.load_vectors(project)
        if not unit_ids or not vectors:
            return {}

        query_vector = embedder.embed([query])[0]
        scores: dict[str, float] = {}
        for unit_id, vector in zip(unit_ids, vectors, strict=False):
            similarity = cosine_similarity(query_vector, vector)
            if similarity > 0:
                scores[unit_id] = similarity
        return scores

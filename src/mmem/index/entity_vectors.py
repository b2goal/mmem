from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from mmem.config import data_dir, embed_enabled, safe_component
from mmem.embed import get_embedder


@dataclass
class EntityVectorMeta:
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


class EntityVectorStore:
    """Dense representations of observed graph entities (Eq. 8 alignment target).

    Built by ProjectIndexer.rebuild alongside the entity-context graph, using
    the same embedder as the dense unit index. Only populated when a real
    embedder (non-hash) is active; hash backend keeps the lexical fallback.

    Vectors are stored as a float32 .npy matrix (ids as a small JSON list),
    same as DenseStore — JSON bloat ~5x was the scale bottleneck. Legacy
    JSON payloads (entity_vectors.json) still load and migrate on next write.
    """

    _VECTORS_EXT = ".npy"

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or data_dir()
        # Cache parsed entity vectors per index signature (avoid re-parsing
        # the JSON + rebuilding the numpy matrix on every query).
        self._cache: dict[tuple, tuple[list[str], object]] = {}

    def _cache_key(self, project: str, meta: EntityVectorMeta) -> tuple:
        path = self._vectors_path(project)
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            mtime = 0
        return (project, meta.model, meta.backend, meta.vectors, mtime)

    def _project_dir(self, project: str) -> Path:
        path = self.root / "projects" / safe_component(project)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _meta_path(self, project: str) -> Path:
        return self._project_dir(project) / "entity_meta.json"

    def _vectors_path(self, project: str) -> Path:
        return self._project_dir(project) / f"entity_vectors{self._VECTORS_EXT}"

    def _ids_path(self, project: str) -> Path:
        return self._project_dir(project) / "entity_ids.json"

    def _legacy_vectors_path(self, project: str) -> Path:
        # pre-.npy format (session <6): {"entity_ids": [...], "vectors": [...]}
        return self._project_dir(project) / "entity_vectors.json"

    def has_index(self, project: str) -> bool:
        return self._meta_path(project).exists() and self._vectors_path(project).exists()

    def _write_vectors(self, project: str, entity_ids: list[str], vectors: list) -> None:
        import os

        import numpy as np

        ids_path = self._ids_path(project)
        vec_path = self._vectors_path(project)
        tmp_ids = ids_path.with_name(ids_path.name + ".tmp")
        tmp_vec = vec_path.with_name(vec_path.name + ".tmp")
        try:
            tmp_ids.write_text(json.dumps(entity_ids), encoding="utf-8")
            with open(tmp_vec, "wb") as fh:  # np.save appends ".npy" to other names
                np.save(fh, np.asarray(vectors, dtype=np.float32))
            os.replace(tmp_vec, vec_path)
            os.replace(tmp_ids, ids_path)
        finally:
            tmp_ids.unlink(missing_ok=True)
            tmp_vec.unlink(missing_ok=True)

    def _read_vectors(self, project: str) -> tuple[list[str], list[list[float]]]:
        npy_path = self._vectors_path(project)
        ids_path = self._ids_path(project)
        legacy_path = self._legacy_vectors_path(project)
        if npy_path.exists() and ids_path.exists():
            import numpy as np

            entity_ids = json.loads(ids_path.read_text(encoding="utf-8"))
            matrix = np.load(npy_path)
            return entity_ids, matrix.tolist()
        if legacy_path.exists():
            data = json.loads(legacy_path.read_text(encoding="utf-8"))
            entity_ids = data.get("entity_ids", [])
            vectors = data.get("vectors", [])
            if entity_ids and vectors:
                self._write_vectors(project, entity_ids, vectors)  # migrate now
            return entity_ids, vectors
        return [], []

    def build(self, project: str, entity_texts: dict[str, str]) -> EntityVectorMeta | None:
        """Embed each graph entity's canonical name.

        Returns None (no index written) when embeddings are disabled or the
        resolved embedder is the hash fallback — the caller keeps the lexical
        entity match in that case.
        """
        if not embed_enabled():
            return None
        embedder = get_embedder()
        if embedder.name == "hash":
            return None

        ids = sorted(entity_texts)
        texts = [entity_texts[entity_id] for entity_id in ids]
        if not texts:
            return None
        vectors = embedder.embed(texts)
        self._write_vectors(project, ids, vectors)
        meta = EntityVectorMeta(
            project=project,
            model=embedder.model,
            backend=embedder.name,
            dimension=embedder.dimension,
            vectors=len(ids),
        )
        self._meta_path(project).write_text(json.dumps(meta.to_dict(), indent=2), encoding="utf-8")
        return meta

    def update(self, project: str, entity_texts: dict[str, str]) -> EntityVectorMeta | None:
        """Incremental entity vectors: embed only entities not yet indexed.

        Mirror of DenseStore.update — the observe path appends a handful of
        new entities instead of re-embedding the whole entity graph.
        Returns None when the index is absent or backend differs (full build).
        """
        if not embed_enabled():
            return None
        embedder = get_embedder()
        if embedder.name == "hash":
            return None
        existing = self.load_meta(project)
        if existing is None or existing.backend != embedder.name:
            return None
        existing_ids, existing_vectors = self.load(project)
        known = set(existing_ids)
        ids = sorted(entity_texts)
        new_ids = [entity_id for entity_id in ids if entity_id not in known]
        if not new_ids:
            return existing

        new_vectors = embedder.embed([entity_texts[entity_id] for entity_id in new_ids])
        all_ids = existing_ids + new_ids
        all_vectors = existing_vectors + new_vectors
        self._write_vectors(project, all_ids, all_vectors)
        meta = EntityVectorMeta(
            project=project,
            model=embedder.model,
            backend=embedder.name,
            dimension=embedder.dimension,
            vectors=len(all_ids),
        )
        self._meta_path(project).write_text(json.dumps(meta.to_dict(), indent=2), encoding="utf-8")
        return meta

    def load_meta(self, project: str) -> EntityVectorMeta | None:
        path = self._meta_path(project)
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return EntityVectorMeta(
            project=data["project"],
            model=data["model"],
            backend=data["backend"],
            dimension=int(data["dimension"]),
            vectors=int(data["vectors"]),
        )

    def load(self, project: str) -> tuple[list[str], list[list[float]]]:
        return self._read_vectors(project)

    def is_current(self, project: str) -> bool:
        """True when a usable index exists for the currently resolved embedder."""
        if not self.has_index(project):
            return False
        meta = self.load_meta(project)
        if meta is None or meta.vectors <= 0:
            return False
        embedder = get_embedder()
        return meta.backend == embedder.name and meta.model == embedder.model

    def align_mentions(
        self,
        project: str,
        mentions: list[str],
    ) -> dict[str, float]:
        """Eq. 8: align each query entity mention to its most similar graph entity.

        Returns {entity_id: cosine} with, per mention, the argmax entity and its
        similarity as activation eta0. Vectorized with numpy (matrix dot) — the
        naive Python cosine loop over thousands of 1024-dim entities dominated
        query latency.
        """
        if not mentions:
            return {}
        if not self.is_current(project):
            return {}
        meta = self.load_meta(project)
        if meta is None:
            return {}

        import numpy as np

        key = self._cache_key(project, meta)
        cached = self._cache.get(key)
        if cached is None:
            entity_ids, vectors = self.load(project)
            if not entity_ids or not vectors:
                return {}
            matrix = np.asarray(vectors, dtype=np.float32)
            self._cache[key] = (entity_ids, matrix)
            cached = (entity_ids, matrix)
        entity_ids, entity_matrix = cached

        mention_vectors = np.asarray(get_embedder().embed(mentions), dtype=np.float32)
        similarities = mention_vectors @ entity_matrix.T  # [mentions, entities]

        alignment: dict[str, float] = {}
        best_positions = similarities.argmax(axis=1)
        best_scores = similarities.max(axis=1)
        for position, score in zip(best_positions, best_scores, strict=False):
            if score <= 0:
                continue
            entity_id = entity_ids[int(position)]
            alignment[entity_id] = max(alignment.get(entity_id, 0.0), float(score))
        return alignment

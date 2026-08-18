from __future__ import annotations

import json
import hashlib
import struct
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from mmem.config import data_dir, embed_enabled, safe_component
from mmem.embed import get_embedder
from mmem.models import TraceUnit, unit_order_key


class _NativeDenseWriterLock:
    """Kernel-held lock compatible with the Rust fs4 dense writer lock."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.file = None
        self._overlapped = None
        self._kernel32 = None

    def __enter__(self) -> "_NativeDenseWriterLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("a+b")
        timeout = float(os.environ.get("MMEM_DENSE_LOCK_TIMEOUT_SECS", "180"))
        deadline = time.monotonic() + max(timeout, 1.0)
        while True:
            self.file.seek(0)
            try:
                if os.name == "nt":
                    import ctypes
                    import msvcrt
                    from ctypes import wintypes

                    class Overlapped(ctypes.Structure):
                        _fields_ = [
                            ("Internal", ctypes.c_void_p),
                            ("InternalHigh", ctypes.c_void_p),
                            ("Offset", ctypes.c_ulong),
                            ("OffsetHigh", ctypes.c_ulong),
                            ("hEvent", ctypes.c_void_p),
                        ]

                    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                    kernel32.LockFileEx.argtypes = [
                        wintypes.HANDLE,
                        wintypes.DWORD,
                        wintypes.DWORD,
                        wintypes.DWORD,
                        wintypes.DWORD,
                        ctypes.POINTER(Overlapped),
                    ]
                    kernel32.LockFileEx.restype = wintypes.BOOL
                    self._overlapped = Overlapped()
                    self._kernel32 = kernel32
                    if not kernel32.LockFileEx(
                        msvcrt.get_osfhandle(self.file.fileno()),
                        0x00000002 | 0x00000001,
                        0,
                        0xFFFFFFFF,
                        0xFFFFFFFF,
                        ctypes.byref(self._overlapped),
                    ):
                        raise ctypes.WinError()
                else:
                    import fcntl

                    fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except (BlockingIOError, OSError):
                if time.monotonic() >= deadline:
                    self.file.close()
                    self.file = None
                    raise TimeoutError(f"timed out waiting for dense writer lock: {self.path}")
                time.sleep(0.025)

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self.file is None:
            return
        try:
            self.file.seek(0)
            if os.name == "nt":
                import ctypes
                import msvcrt

                kernel32 = self._kernel32
                if kernel32 is None or self._overlapped is None:
                    raise RuntimeError("dense writer lock was not acquired")
                from ctypes import wintypes

                kernel32.UnlockFileEx.argtypes = [
                    wintypes.HANDLE,
                    wintypes.DWORD,
                    wintypes.DWORD,
                    wintypes.DWORD,
                    ctypes.POINTER(type(self._overlapped)),
                ]
                kernel32.UnlockFileEx.restype = wintypes.BOOL
                if not kernel32.UnlockFileEx(
                    msvcrt.get_osfhandle(self.file.fileno()),
                    0,
                    0xFFFFFFFF,
                    0xFFFFFFFF,
                    ctypes.byref(self._overlapped),
                ):
                    raise ctypes.WinError()
            else:
                import fcntl

                fcntl.flock(self.file.fileno(), fcntl.LOCK_UN)
        finally:
            self.file.close()
            self.file = None
            self._overlapped = None
            self._kernel32 = None


def _sync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_publish(path: Path, payload: bytes) -> None:
    temp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.part")
    try:
        with temp.open("wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if os.name == "nt":
            import ctypes

            replace = 0x1
            write_through = 0x8
            if not ctypes.windll.kernel32.MoveFileExW(
                str(temp), str(path), replace | write_through
            ):
                raise ctypes.WinError()
        else:
            os.replace(temp, path)
        _sync_directory(path.parent)
    finally:
        temp.unlink(missing_ok=True)


@dataclass
class DenseIndexMeta:
    project: str
    model: str
    backend: str
    dimension: int
    vectors: int
    revision: str = ""

    def to_dict(self) -> dict:
        return {
            "project": self.project,
            "model": self.model,
            "backend": self.backend,
            "dimension": self.dimension,
            "vectors": self.vectors,
            "revision": self.revision,
        }


class DenseStore:
    # Vectors are stored as a float32 .npy binary matrix (ids stay as a small
    # JSON list). JSON text bloat ~5x vs float32 and re-parsing megabytes per
    # load was the scale bottleneck; np.load is near-instant and memory-mappable.
    # Legacy JSON-only payloads (dense_vectors.json) are still read on load and
    # migrated on the next write.
    _VECTORS_EXT = ".npy"
    _SHARED_VERSION = 2
    _SHARED_NORMALIZATION = "l2"
    _VECTOR_MAGIC = b"MMEMVEC1"
    _IDS_MAGIC = b"MMEMIDS1"
    _BINARY_VERSION = 1
    _VECTOR_HEADER_SIZE = 24
    _IDS_HEADER_SIZE = 20

    def __init__(self, root: Path | None = None) -> None:
        self.root = root or data_dir()
        # Cache of parsed vectors per index signature, so a 14K+ unit index
        # doesn't re-parse megabytes of JSON + rebuild the numpy matrix per query.
        self._cache: dict[tuple, tuple[list[str], object]] = {}

    def _cache_key(self, project: str, meta: DenseIndexMeta) -> tuple:
        path = self._vectors_path(project)
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            mtime = 0
        return (project, meta.model, meta.revision, meta.backend, meta.vectors, mtime)

    def _project_dir(self, project: str) -> Path:
        path = self.root / "projects" / safe_component(project)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _meta_path(self, project: str) -> Path:
        return self._project_dir(project) / "dense_meta.json"

    def _vectors_path(self, project: str) -> Path:
        return self._project_dir(project) / f"dense_vectors{self._VECTORS_EXT}"

    def _ids_path(self, project: str) -> Path:
        return self._project_dir(project) / "dense_unit_ids.json"

    def _legacy_vectors_path(self, project: str) -> Path:
        # pre-.npy format (session <6): {"unit_ids": [...], "vectors": [...]}
        return self._project_dir(project) / "dense_vectors.json"

    def has_index(self, project: str) -> bool:
        return self._meta_path(project).exists() and self._vectors_path(project).exists()

    def _write_vectors(self, project: str, unit_ids: list[str], vectors: list) -> None:
        """Write ids + .npy vectors atomically (tmp + os.replace).

        Previously np.save wrote the .npy in place — a crash mid-write (e.g. the
        OpenVINO GPU plugin's uncatchable 0xC0000409 abort during a batch embed)
        would leave a truncated/corrupt vector file. Both files now land via a
        temp file on the same volume and are swapped with os.replace (atomic on
        Windows); vectors go first so the read path (which checks both files
        exist) never sees a new ids file with an old vector matrix.
        """
        import os

        import numpy as np

        ids_path = self._ids_path(project)
        vec_path = self._vectors_path(project)
        tmp_ids = ids_path.with_name(ids_path.name + ".tmp")
        tmp_vec = vec_path.with_name(vec_path.name + ".tmp")
        try:
            tmp_ids.write_text(json.dumps(unit_ids), encoding="utf-8")
            # np.save appends ".npy" when the target name doesn't end in .npy —
            # pass a binary handle so the .tmp name is written verbatim.
            with open(tmp_vec, "wb") as fh:
                np.save(fh, np.asarray(vectors, dtype=np.float32))
            os.replace(tmp_vec, vec_path)
            os.replace(tmp_ids, ids_path)
        finally:
            tmp_ids.unlink(missing_ok=True)
            tmp_vec.unlink(missing_ok=True)

    def _read_vectors(self, project: str) -> tuple[list[str], list[list[float]]]:
        """Read (unit_ids, vectors). Falls back to the legacy JSON payload and
        migrates it to .npy on the next write."""
        npy_path = self._vectors_path(project)
        ids_path = self._ids_path(project)
        legacy_path = self._legacy_vectors_path(project)
        if npy_path.exists() and ids_path.exists():
            import numpy as np

            unit_ids = json.loads(ids_path.read_text(encoding="utf-8"))
            matrix = np.load(npy_path)
            return unit_ids, matrix.tolist()
        if legacy_path.exists():
            data = json.loads(legacy_path.read_text(encoding="utf-8"))
            unit_ids = data.get("unit_ids", [])
            vectors = data.get("vectors", [])
            if unit_ids and vectors:
                self._write_vectors(project, unit_ids, vectors)  # migrate now
            return unit_ids, vectors
        return [], []

    def build(self, project: str, units: list[TraceUnit]) -> DenseIndexMeta:
        if not embed_enabled():
            return DenseIndexMeta(project=project, model="disabled", backend="none", dimension=0, vectors=0)

        ordered = sorted(units, key=unit_order_key)
        texts = [unit.content for unit in ordered]
        if not texts:
            meta = DenseIndexMeta(project=project, model="empty", backend="none", dimension=0, vectors=0)
            self._meta_path(project).write_text(json.dumps(meta.to_dict(), indent=2), encoding="utf-8")
            self._write_vectors(project, [], [])
            return meta

        embedder = get_embedder()
        vectors = embedder.embed(texts)
        self._write_vectors(project, [unit.id for unit in ordered], vectors)
        meta = DenseIndexMeta(
            project=project,
            model=embedder.model,
            backend=embedder.name,
            dimension=embedder.dimension,
            vectors=len(ordered),
            revision=getattr(embedder, "revision", ""),
        )
        self._meta_path(project).write_text(json.dumps(meta.to_dict(), indent=2), encoding="utf-8")
        return meta

    def update(self, project: str, units: list[TraceUnit]) -> DenseIndexMeta | None:
        """Incremental dense index: embed only units not yet in the index.

        Rebuild embeds the whole corpus on every observe — at 14K+ units that
        is tens of seconds of bge-m3 inference. On the observe path only the
        new units differ, so embed those and append to the existing payload.

        Returns the updated meta, or None when the index is absent (caller
        should fall back to a full build).
        """
        if not embed_enabled():
            return None
        embedder = get_embedder()
        if embedder.name == "hash":
            return None
        existing = self.load_meta(project)
        if existing is None or existing.backend != embedder.name:
            return None
        existing_ids, existing_vectors = self.load_vectors(project)
        known = set(existing_ids)
        ordered = sorted(units, key=unit_order_key)
        new_units = [unit for unit in ordered if unit.id not in known]
        if not new_units:
            return existing

        new_vectors = embedder.embed([unit.content for unit in new_units])
        all_ids = existing_ids + [unit.id for unit in new_units]
        all_vectors = existing_vectors + new_vectors
        self._write_vectors(project, all_ids, all_vectors)
        meta = DenseIndexMeta(
            project=project,
            model=embedder.model,
            backend=embedder.name,
            dimension=embedder.dimension,
            vectors=len(all_ids),
            revision=getattr(embedder, "revision", ""),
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
            revision=data.get("revision", ""),
        )

    def load_vectors(self, project: str) -> tuple[list[str], list[list[float]]]:
        return self._read_vectors(project)

    @staticmethod
    def _shared_contract_key(model_identity: str, normalization: str, dimension: int) -> str:
        value = f"{DenseStore._SHARED_VERSION}\0{model_identity}\0{normalization}\0{dimension}"
        digest = 0xCBF29CE484222325
        for byte in value.encode("utf-8"):
            digest ^= byte
            digest = (digest * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        return f"{digest:016x}"

    @staticmethod
    def _sha256_bytes(payload: bytes) -> str:
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _shared_name_is_safe(name: str) -> bool:
        return bool(name) and Path(name).name == name and "/" not in name and "\\" not in name

    @staticmethod
    def _shared_artifact_path(directory: Path, name: str) -> Path | None:
        """Resolve a manifest filename only when it stays inside directory."""
        if not DenseStore._shared_name_is_safe(name):
            return None
        try:
            root = directory.resolve()
            candidate = (root / name).resolve()
        except OSError:
            return None
        if candidate.parent != root:
            return None
        return candidate

    def _shared_manifest_paths(self, project: str) -> list[Path]:
        return sorted(
            self._project_dir(project).glob("rust_dense_index.g*.m*.a*.json"),
            reverse=True,
        )

    def read_native_artifact(
        self, project: str, manifest_path: Path | None = None
    ) -> tuple[dict, list[str], object]:
        """Read the Rust shared manifest and mmap its vector matrix.

        The returned matrix is a read-only ``numpy.memmap`` whose first 24
        bytes are the Rust vector header. This method intentionally does not
        switch Python's normal DenseStore path; callers can opt into the
        cross-runtime artifact explicitly while migration is being validated.
        """
        import numpy as np

        if manifest_path is None:
            manifests = self._shared_manifest_paths(project)
            manifest_path = manifests[0] if manifests else None
        if manifest_path is None or not manifest_path.exists():
            raise FileNotFoundError(f"no Rust dense manifest for project {project!r}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("version") != self._SHARED_VERSION
            or manifest.get("normalization") != self._SHARED_NORMALIZATION
        ):
            raise ValueError("unsupported Rust dense manifest contract")
        vector_name = manifest["vectors_file"]
        ids_name = manifest["ids_file"]
        if not self._shared_name_is_safe(vector_name) or not self._shared_name_is_safe(ids_name):
            raise ValueError("unsafe Rust dense artifact filename")
        vector_path = self._shared_artifact_path(manifest_path.parent, vector_name)
        ids_path = self._shared_artifact_path(manifest_path.parent, ids_name)
        if vector_path is None or ids_path is None:
            raise ValueError("Rust dense artifact path escapes project directory")
        ids_bytes = ids_path.read_bytes()
        if vector_path.stat().st_size != int(manifest["vectors_bytes"]) or len(ids_bytes) != int(manifest["ids_bytes"]):
            raise ValueError("Rust dense artifact size mismatch")
        if self._sha256_file(vector_path) != manifest["vectors_sha256"]:
            raise ValueError("Rust dense vector checksum mismatch")
        if self._sha256_bytes(ids_bytes) != manifest["ids_sha256"]:
            raise ValueError("Rust dense ID checksum mismatch")

        if len(ids_bytes) < self._IDS_HEADER_SIZE:
            raise ValueError("Rust dense ID header is truncated")
        ids_magic, ids_version, count = struct.unpack_from("<8sIQ", ids_bytes, 0)
        if ids_magic != self._IDS_MAGIC or ids_version != self._BINARY_VERSION:
            raise ValueError("Rust dense ID header mismatch")
        count = int(count)
        if count != int(manifest["vector_count"]):
            raise ValueError("Rust dense ID count mismatch")
        ids: list[str] = []
        cursor = self._IDS_HEADER_SIZE
        for _ in range(count):
            length = struct.unpack_from("<I", ids_bytes, cursor)[0]
            cursor += 4
            raw = ids_bytes[cursor : cursor + length]
            if len(raw) != length:
                raise ValueError("Rust dense ID table is truncated")
            ids.append(raw.decode("utf-8"))
            cursor += length
        if cursor != len(ids_bytes) or len(set(ids)) != len(ids):
            raise ValueError("Rust dense ID table is malformed")

        with vector_path.open("rb") as stream:
            vector_header = stream.read(self._VECTOR_HEADER_SIZE)
        if len(vector_header) != self._VECTOR_HEADER_SIZE:
            raise ValueError("Rust dense vector header is truncated")
        vector_magic, vector_version, dimension, vector_count = struct.unpack(
            "<8sIIQ", vector_header
        )
        dimension = int(dimension)
        vector_count = int(vector_count)
        if (
            vector_magic != self._VECTOR_MAGIC
            or vector_version != self._BINARY_VERSION
            or dimension != int(manifest["dimension"])
            or vector_count != count
            or vector_path.stat().st_size != self._VECTOR_HEADER_SIZE + count * dimension * 4
        ):
            raise ValueError("Rust dense vector header mismatch")
        matrix = np.memmap(
            vector_path,
            mode="r",
            dtype="<f4",
            offset=self._VECTOR_HEADER_SIZE,
            shape=(count, dimension),
        )
        return manifest, ids, matrix

    def write_native_artifact(
        self,
        project: str,
        *,
        model_identity: str,
        dimension: int,
        content_generation: list[list[str | int]],
        unit_ids: list[str],
        vectors: list[list[float]],
        normalization: str = "l2",
    ) -> Path:
        """Publish a Rust-compatible artifact for cross-language fixtures."""
        import numpy as np

        matrix = np.asarray(vectors, dtype="<f4")
        if matrix.ndim != 2 or matrix.shape != (len(unit_ids), dimension):
            raise ValueError("native dense vectors do not match IDs/dimension")
        if len(set(unit_ids)) != len(unit_ids):
            raise ValueError("native dense IDs must be unique")
        if normalization != self._SHARED_NORMALIZATION:
            raise ValueError("unsupported native dense normalization")
        if len(unit_ids) and (
            not np.isfinite(matrix).all()
            or not np.all(np.abs(np.linalg.norm(matrix, axis=1) - 1.0) <= 1e-3)
        ):
            raise ValueError("native dense vectors must be finite and L2-normalized")
        ids_payload = bytearray(self._IDS_MAGIC)
        ids_payload.extend(struct.pack("<IQ", self._BINARY_VERSION, len(unit_ids)))
        for unit_id in unit_ids:
            raw = unit_id.encode("utf-8")
            ids_payload.extend(struct.pack("<I", len(raw)))
            ids_payload.extend(raw)
        vector_payload = bytearray(self._VECTOR_MAGIC)
        vector_payload.extend(struct.pack("<IIQ", self._BINARY_VERSION, dimension, len(unit_ids)))
        vector_payload.extend(matrix.tobytes(order="C"))
        contract = self._shared_contract_key(model_identity, normalization, dimension)
        artifact = uuid.uuid4().hex
        directory = self._project_dir(project)
        vectors_name = f"rust_dense_vectors.g{content_generation[-1][1]}.m{contract}.a{artifact}.bin"
        ids_name = f"rust_dense_ids.g{content_generation[-1][1]}.m{contract}.a{artifact}.bin"
        manifest_name = f"rust_dense_index.g{content_generation[-1][1]}.m{contract}.a{artifact}.json"

        manifest = {
            "version": self._SHARED_VERSION,
            "model_identity": model_identity,
            "dimension": dimension,
            "normalization": normalization,
            "content_generation": content_generation,
            "vector_count": len(unit_ids),
            "vectors_file": vectors_name,
            "ids_file": ids_name,
            "vectors_bytes": len(vector_payload),
            "ids_bytes": len(ids_payload),
            "vectors_sha256": self._sha256_bytes(bytes(vector_payload)),
            "ids_sha256": self._sha256_bytes(bytes(ids_payload)),
        }
        manifest_path = directory / manifest_name
        with _NativeDenseWriterLock(directory / "rust_dense_index.lock"):
            _atomic_publish(directory / vectors_name, bytes(vector_payload))
            _atomic_publish(directory / ids_name, bytes(ids_payload))
            _atomic_publish(manifest_path, json.dumps(manifest, indent=2).encode("utf-8"))
            self._prune_native_artifacts(directory, contract, manifest_path)
        return manifest_path

    @staticmethod
    def _prune_native_artifacts(directory: Path, contract: str, keep: Path) -> None:
        marker = f".m{contract}.a"
        manifests = sorted(
            [path for path in directory.glob("rust_dense_index.g*.m*.a*.json") if marker in path.name],
            reverse=True,
        )
        retained = [keep] + [path for path in manifests if path != keep]
        retained = retained[:2]
        retained_files: set[str] = set()
        for path in retained:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            retained_files.update((data.get("vectors_file", ""), data.get("ids_file", "")))
        for path in manifests:
            if path in retained:
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = {}
            for name in (data.get("vectors_file", ""), data.get("ids_file", "")):
                if name:
                    artifact = DenseStore._shared_artifact_path(directory, name)
                    if artifact is not None:
                        try:
                            artifact.unlink(missing_ok=True)
                        except OSError:
                            pass
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        for path in directory.iterdir():
            if marker in path.name and path.suffix == ".bin" and path.name not in retained_files:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
            if path.suffix == ".part":
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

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

        import numpy as np

        key = self._cache_key(project, meta)
        cached = self._cache.get(key)
        if cached is None:
            unit_ids, vectors = self.load_vectors(project)
            if not unit_ids or not vectors:
                return {}
            matrix = np.asarray(vectors, dtype=np.float32)
            self._cache[key] = (unit_ids, matrix)
            cached = (unit_ids, matrix)
        unit_ids, matrix = cached

        query_vector = np.asarray(embedder.embed([query])[0], dtype=np.float32)
        similarities = matrix @ query_vector
        return {
            unit_id: float(similarity)
            for unit_id, similarity in zip(unit_ids, similarities, strict=False)
            if similarity > 0
        }

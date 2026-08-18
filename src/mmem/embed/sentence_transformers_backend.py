from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from mmem.config import embed_model, embed_model_revision
from mmem.embed.base import EmbeddingBackend, HashEmbeddingBackend


class SentenceTransformersBackend:
    name = "sentence-transformers"
    revision = ""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.revision = embed_model_revision(model_name)
        self.model = f"{model_name}@{self.revision}" if self.revision else model_name
        self._model = SentenceTransformer(model_name)
        sample = self._model.encode(["warmup"], normalize_embeddings=True)
        self.dimension = int(sample.shape[1])

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [vector.tolist() for vector in vectors]


class OpenVINOEmbeddingBackend:
    """OpenVINO dense embedding backend.

    Pre-converted repositories containing ``openvino/openvino_model.xml`` are
    loaded directly. This is the production path for the pinned INT4 ASYM g64
    BGE-M3 artifact. Re-export and local NNCF compression remain as a legacy
    fallback for upstream model IDs that do not ship an OpenVINO IR.
    """

    name = "openvino"
    batch_size = 32
    max_length = 8192  # bge-m3 max; matches sentence-transformers (no truncation loss)
    max_tokens_per_batch = 32000  # bound memory for long sequences

    def __init__(self, model_name: str, *, quantize: bool | None = None) -> None:
        try:
            import numpy as np  # noqa: F401
            import openvino as ov  # noqa: F401
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError("openvino backend requires openvino and transformers") from exc

        from mmem.config import ov_cache_dir, ov_int4_enabled, ov_int8_enabled, safe_component

        self.model = model_name
        # Quantization mode: "int4" (MMEM_OV_INT4) > "int8" (MMEM_OV_INT8) > None (fp32).
        # Explicit `quantize=False` forces an fp32 export (used by fidelity probes).
        if quantize is False:
            self.quant_mode: str | None = None
        elif ov_int4_enabled():
            self.quant_mode = "int4"
        else:
            self.quant_mode = "int8" if ov_int8_enabled() else None
        self._model_root = _resolve_model_root(model_name, self.revision)
        self._tokenizer = AutoTokenizer.from_pretrained(self._model_root, local_files_only=True)
        self._preconverted = (self._model_root / "openvino" / "openvino_model.xml").exists()
        self._pooling = None if self._preconverted else _pooling_mode_from_root(self._model_root)
        export_root = Path(ov_cache_dir()) / safe_component(model_name) / (self.quant_mode or "fp32")
        self._export_root = export_root
        self._compiled = self._load_or_export()
        sample = self.embed(["warmup"])
        self.dimension = len(sample[0])

    def _load_or_export(self) -> "ov.CompiledModel":
        import openvino as ov

        core = ov.Core()
        preconverted_xml = self._model_root / "openvino" / "openvino_model.xml"
        if preconverted_xml.exists():
            return self._compile(core, preconverted_xml)
        xml_path = self._export_root / "model.xml"
        if xml_path.exists():
            return self._compile(core, xml_path)
        return self._export_and_cache(core)

    def _compile(self, core: "ov.Core", xml_path: Path) -> "ov.CompiledModel":
        from mmem.config import ov_device

        device = ov_device()
        try:
            return core.compile_model(xml_path, device)
        except Exception:
            # Fall back to CPU when the requested device is unavailable or the
            # model can't run there (e.g. INT8 on an unsupported GPU).
            return core.compile_model(xml_path, "CPU")

    def _export_and_cache(self, core: "ov.Core"):
        import numpy as np
        import openvino as ov
        import torch

        from sentence_transformers import SentenceTransformer

        # One-time fp32 conversion (slow); released after caching.
        st = SentenceTransformer(self.model_name)
        hf_model = st._first_module().auto_model
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        attention = torch.ones_like(ids)
        ov_model = ov.convert_model(hf_model, example_input=(ids, attention))
        if self.quant_mode == "int8":
            import nncf

            ov_model = nncf.compress_weights(
                ov_model,
                mode=nncf.CompressWeightsMode.INT8_ASYM,
            )
        elif self.quant_mode == "int4":
            import nncf

            ov_model = nncf.compress_weights(
                ov_model,
                mode=nncf.CompressWeightsMode.INT4_SYM,
                group_size=128,
                scale_estimation=True,
                dataset=self._int4_calibration_dataset(),
            )
        self._export_root.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix="ov-export-", dir=self._export_root.parent))
        ov.save_model(ov_model, tmp_dir / "model.xml")
        shutil.rmtree(self._export_root, ignore_errors=True)
        shutil.move(str(tmp_dir), str(self._export_root))
        del hf_model, st
        return self._compile(core, self._export_root / "model.xml")

    def _int4_calibration_dataset(self):
        """Small fixed calibration corpus for INT4 scale estimation (data-aware).

        nncf scale estimation needs a representative activation sample; a short
        fixed multilingual set keeps the one-time export corpus-independent and
        deterministic (~2 min for 148 layers on this machine).
        """
        import nncf

        texts = [
            "The quick brown fox jumps over the lazy dog near the riverbank at dawn.",
            "She explained the entire procedure step by step so everyone could follow.",
            "According to the latest report, quarterly revenue grew by twelve percent.",
            "The committee will meet again next Tuesday to review the remaining proposals.",
            "We booked a flight to Berlin for the first week of June and reserved a hotel.",
            "His favorite hobby is hiking in the mountains with friends every weekend.",
            "The company announced a new product line targeting small and medium businesses.",
            "Please remember to submit the signed document before the end of the month.",
            "Tôi đã gặp bạn của mình ở quán cà phê gần nhà vào sáng thứ bảy.",
            "Báo cáo tài chính quý này cho thấy lợi nhuận tăng mười hai phần trăm.",
            "Chúng tôi sẽ họp lại vào thứ ba tuần sau để xem xét các đề xuất còn lại.",
            "Cô ấy giải thích toàn bộ quy trình từng bước để mọi người có thể theo dõi.",
            "Das Wetter wird morgen deutlich kälter und es ist mit Regen zu rechnen.",
            "Wir haben einen Flug nach Berlin gebucht und ein Hotel in der Innenstadt reserviert.",
            "彼は毎週末、友人たちと山でハイキングを楽しむのが一番の趣味だ。",
            "請記得在月底之前提交簽署的文件。",
            "def calculate_average(values):\n    return sum(values) / len(values) if values else 0",
            "class MemoryStore:\n    def recall(self, query, limit=5):\n        return self._search(query)[:limit]",
        ]
        return nncf.Dataset(
            [
                {
                    k: v.numpy()
                    for k, v in self._tokenizer(
                        t, padding=True, truncation=True, max_length=256, return_tensors="pt"
                    ).items()
                }
                for t in texts
            ]
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        if not texts:
            return []
        # Length-aware batching: process similar-length texts together so the
        # tokenizer's per-batch padding doesn't inflate short texts to the
        # longest sequence in the batch (dominated rebuild time at max_length).
        order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        vectors: list[np.ndarray | None] = [None] * len(texts)
        batch: list[int] = []
        budget = 0
        for index in order:
            batch.append(index)
            budget += max(len(texts[index]), 1)
            if len(batch) >= self.batch_size or budget >= self.max_tokens_per_batch:
                self._embed_batch(texts, batch, vectors)
                batch = []
                budget = 0
        if batch:
            self._embed_batch(texts, batch, vectors)
        return [vector.tolist() for vector in vectors]

    def _embed_batch(
        self,
        texts: list[str],
        indices: list[int],
        vectors: list,
    ) -> None:
        import numpy as np

        batch_texts = [texts[index] for index in indices]
        inputs = self._tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        if self._preconverted:
            outputs = self._compiled(
                {
                    "input_ids": inputs["input_ids"],
                    "attention_mask": inputs["attention_mask"],
                }
            )
            pooled = self._extract_preconverted_embedding(outputs)
        else:
            outputs = self._compiled([inputs["input_ids"], inputs["attention_mask"]])
            last_hidden = outputs[0]  # [batch, seq, dim]
            if self._pooling == "cls":
                pooled = last_hidden[:, 0, :]
            else:
                mask = inputs["attention_mask"][:, :, None]
                pooled = (last_hidden * mask).sum(axis=1) / mask.sum(axis=1)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = pooled / norms
        for position, index in enumerate(indices):
            vectors[index] = normalized[position]

    def _extract_preconverted_embedding(self, outputs):
        """Read the model's named sentence embedding output.

        The pinned artifact exposes ``sentence_embedding``. The fallback to the
        first output keeps the loader compatible with equivalent IR exports
        whose output port has no friendly name.
        """
        import numpy as np

        try:
            embedding = outputs[self._compiled.output("sentence_embedding")]
        except (KeyError, RuntimeError, TypeError):
            if isinstance(outputs, dict):
                embedding = next(iter(outputs.values()))
            else:
                embedding = outputs[0]
        embedding = np.asarray(embedding, dtype=np.float32)
        if embedding.ndim == 1:
            embedding = embedding[None, :]
        if embedding.ndim != 2:
            raise RuntimeError(
                f"OpenVINO embedding output must be rank 2, got shape {embedding.shape}"
            )
        return embedding


def _resolve_model_root(model_name: str, revision: str) -> Path:
    """Resolve a local model directory without duplicating Hub downloads."""
    local_root = Path(model_name).expanduser()
    if local_root.is_dir():
        return local_root.resolve()

    from huggingface_hub import snapshot_download

    kwargs = {"revision": revision} if revision else {}
    return Path(snapshot_download(model_name, **kwargs))


def _pooling_mode_from_root(root: Path) -> str:
    """Read sentence-transformers pooling metadata from a local snapshot."""
    import json

    config_path = root / "1_Pooling" / "config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "cls"
    if config.get("pooling_mode_cls_token"):
        return "cls"
    return "mean"


def _pooling_mode(model_name: str) -> str:
    """Read the model's sentence-transformers pooling config (CLS vs mean)."""
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(model_name, local_files_only=True)
        return _pooling_mode_from_root(Path(snapshot))
    except Exception:
        return "cls"  # bge family default; safe fallback


def create_sentence_transformers_backend(model_name: str | None = None) -> EmbeddingBackend:
    return SentenceTransformersBackend(model_name or embed_model())


def create_openvino_backend(model_name: str | None = None) -> EmbeddingBackend:
    return OpenVINOEmbeddingBackend(model_name or embed_model())

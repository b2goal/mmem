from __future__ import annotations

from mmem.config import embed_model
from mmem.embed.base import EmbeddingBackend, HashEmbeddingBackend


class SentenceTransformersBackend:
    name = "sentence-transformers"

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = model_name
        self._model = SentenceTransformer(model_name)
        sample = self._model.encode(["warmup"], normalize_embeddings=True)
        self.dimension = int(sample.shape[1])

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [vector.tolist() for vector in vectors]


class OpenVINOEmbeddingBackend:
    name = "openvino"

    def __init__(self, model_name: str) -> None:
        try:
            from optimum.intel import OVModelForFeatureExtraction
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError("openvino backend requires optimum-intel and transformers") from exc

        self.model = model_name
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = OVModelForFeatureExtraction.from_pretrained(model_name, export=True)
        sample = self.embed(["warmup"])
        self.dimension = len(sample[0])

    def embed(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        inputs = self._tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        outputs = self._model(**inputs)
        vectors = outputs.last_hidden_state.mean(dim=1).detach().numpy()
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized = vectors / norms
        return [row.tolist() for row in normalized]


def create_sentence_transformers_backend(model_name: str | None = None) -> EmbeddingBackend:
    return SentenceTransformersBackend(model_name or embed_model())


def create_openvino_backend(model_name: str | None = None) -> EmbeddingBackend:
    return OpenVINOEmbeddingBackend(model_name or embed_model())

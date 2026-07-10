"""Feature extraction: dense embeddings + the TF-IDF vocabulary.

The embedding model and dimension are data, not constants — the dimension is
read from the model's output and written into the embedding file header;
nothing anywhere hard-codes it (engineering rule).

Embedders are pluggable behind embed(texts) -> float32 (n, d):
- SentenceTransformerEmbedder: the real one (pretrained, local).
- HashEmbedder: DEV/TEST ONLY — deterministic, model-free, semantically
  meaningless. Exists so unit tests and CI never need a model download.
  Never use it for a real index.
"""

from __future__ import annotations

import hashlib

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        # Lazy import: keeps `python -m brain --help`, parsing, and tests fast
        # and model-free. Fails loud with the fix if the library is missing.
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise RuntimeError(
                "sentence-transformers is not installed — run "
                "`pip install -r requirements.txt`"
            ) from e
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    @property
    def dimension(self) -> int:
        return self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list) -> np.ndarray:
        vecs = self._model.encode(texts, convert_to_numpy=True,
                                  show_progress_bar=False, batch_size=64)
        return np.ascontiguousarray(vecs, dtype=np.float32)


class HashEmbedder:
    """DEV/TEST ONLY (see module docstring)."""

    model_name = "dev-hash-embedder"

    def __init__(self, dimension: int = 64):
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, texts: list) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in text.lower().split():
                h = int.from_bytes(hashlib.sha1(token.encode("utf-8")).digest()[:4], "little")
                out[i, h % self._dim] += 1.0
            norm = np.linalg.norm(out[i])
            if norm > 0:
                out[i] /= norm
        return out


def build_tfidf_vocab(texts: list) -> dict:
    """Fit a TF-IDF vectorizer and return its term→index vocabulary.

    scikit-learn is permitted machinery here (the graded from-scratch work is
    chunking/cleaning/evaluation); the persisted vocabulary is what makes
    classifier features reproducible across runs and reports (contract §3).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english")
    vectorizer.fit(texts)
    return {term: int(idx) for term, idx in vectorizer.vocabulary_.items()}

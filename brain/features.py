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
import os
import re

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CACHE_DIR = os.path.join("data", "cache", "embeddings")


class _EmbeddingDiskCache:
    """Content-addressed embedding cache (text+model → vector).

    Embedding the same chunk text twice is pure waste — tagging, ranking,
    tutoring, and evaluation all re-embed overlapping corpora. Entries are
    keyed by sha1(model_name + text) so switching models can never collide;
    vectors are stored one .npy per entry, written atomically. The cache is
    strictly best-effort: any read/write problem degrades to a miss.
    """

    def __init__(self, directory: str, model_name: str):
        self._dir = directory
        self._model_name = model_name
        try:
            os.makedirs(directory, exist_ok=True)
            self._enabled = True
        except OSError:
            self._enabled = False  # unwritable volume: run without cache

    def _path(self, text: str) -> str:
        digest = hashlib.sha1(
            f"{self._model_name}\x00{text}".encode("utf-8")).hexdigest()
        return os.path.join(self._dir, digest + ".npy")

    def get(self, text: str):
        if not self._enabled:
            return None
        path = self._path(text)
        if not os.path.exists(path):
            return None
        try:
            with open(path, "rb") as f:
                return np.load(f)
        except Exception:
            return None  # corrupt/truncated entry: treat as a miss

    def put(self, text: str, vector: np.ndarray) -> None:
        if not self._enabled:
            return
        path = self._path(text)
        tmp = path + ".tmp"
        try:
            with open(tmp, "wb") as f:
                np.save(f, vector)
            os.replace(tmp, path)
        except OSError:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL,
                 cache_dir: str | None = DEFAULT_CACHE_DIR):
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
        self._cache = (_EmbeddingDiskCache(cache_dir, model_name)
                       if cache_dir else None)

    @property
    def dimension(self) -> int:
        return self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list) -> np.ndarray:
        dim = self.dimension
        vecs = np.zeros((len(texts), dim), dtype=np.float32)
        missing = []
        if self._cache is not None:
            for i, text in enumerate(texts):
                hit = self._cache.get(text)
                if hit is not None and hit.shape == (dim,):
                    vecs[i] = hit
                else:
                    missing.append(i)
        else:
            missing = list(range(len(texts)))
        if missing:
            fresh = self._model.encode(
                [texts[i] for i in missing], convert_to_numpy=True,
                show_progress_bar=False, batch_size=64)
            fresh = np.ascontiguousarray(fresh, dtype=np.float32)
            for j, i in enumerate(missing):
                vecs[i] = fresh[j]
                if self._cache is not None:
                    self._cache.put(texts[i], fresh[j])
        return vecs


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


# English stop-word list (318 words; the classic scikit-learn/Glasgow list,
# embedded so the shipped app needs no scikit-learn at runtime).
_ENGLISH_STOP_WORDS = frozenset("""
a about above across after afterwards again against all almost alone along
already also although always am among amongst amoungst amount an and another
any anyhow anyone anything anyway anywhere are around as at back be became
because become becomes becoming been before beforehand behind being below
beside besides between beyond bill both bottom but by call can cannot cant
co con could couldnt cry de describe detail do done down due during each eg
eight either eleven else elsewhere empty enough etc even ever every everyone
everything everywhere except few fifteen fifty fill find fire first five for
former formerly forty found four from front full further get give go had has
hasnt have he hence her here hereafter hereby herein hereupon hers herself
him himself his how however hundred i ie if in inc indeed interest into is
it its itself keep last latter latterly least less ltd made many may me
meanwhile might mill mine more moreover most mostly move much must my myself
name namely neither never nevertheless next nine no nobody none noone nor
not nothing now nowhere of off often on once one only onto or other others
otherwise our ours ourselves out over own part per perhaps please put rather
re same see seem seemed seeming seems serious several she should show side
since sincere six sixty so some somehow someone something sometime sometimes
somewhere still such system take ten than that the their them themselves
then thence there thereafter thereby therefore therein thereupon these they
thick thin third this those though three through throughout thru thus to
together too top toward towards twelve twenty two un under until up upon us
very via was we well were what whatever when whence whenever where
whereafter whereas whereby wherein whereupon wherever whether which while
whither who whoever whole whom whose why will with within without would yet
you your yours yourself yourselves
""".split())
_TFIDF_TOKEN = re.compile(r"(?u)\b\w\w+\b")


def build_tfidf_vocab(texts: list) -> dict:
    """The TF-IDF vocabulary: term -> index (sorted alphabetically).

    Pure-Python equivalent of TfidfVectorizer(lowercase=True,
    stop_words="english").fit(texts).vocabulary_ (verified term-for-term and
    index-for-index against scikit-learn in the tests). Persisting it is what
    makes classifier features reproducible across runs and reports (contract §3).
    """
    terms = set()
    for text in texts:
        terms.update(_TFIDF_TOKEN.findall(text.lower()))
    terms -= _ENGLISH_STOP_WORDS
    if not terms:
        raise ValueError("empty vocabulary; perhaps the documents only contain stop words")
    return {t: i for i, t in enumerate(sorted(terms))}

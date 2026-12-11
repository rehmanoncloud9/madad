"""MiniLM sentence encoder without PyTorch or transformers.

The same pretrained weights as sentence-transformers/all-MiniLM-L6-v2, run by
onnxruntime when present and by a from-scratch NumPy forward pass otherwise, so the shipped app is hundreds of megabytes
lighter and starts faster. Verified against the original in test_nn.py.
"""

from __future__ import annotations

import glob
import json
import math
import os
import struct
import sys
import threading

import numpy as np

MAX_TOKENS = 256
_DTYPES = {"F32": np.float32, "F16": np.float16, "I64": np.int64}


class ModelMissing(RuntimeError):
    pass


def read_safetensors(path: str) -> dict:
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        if size > 10_000_000:
            raise ValueError(f"not a safetensors file: {path}")
        head = json.loads(f.read(size))
        blob = f.read()
    out = {}
    for name, t in head.items():
        if name == "__metadata__" or t["dtype"] not in _DTYPES:
            continue
        a, b = t["data_offsets"]
        out[name] = np.frombuffer(blob[a:b], _DTYPES[t["dtype"]]).reshape(t["shape"])
    return out


def find_encoder(data_dir: str = "data") -> str:
    root = os.path.dirname(os.path.abspath(data_dir))
    places = [os.path.join(data_dir, "models", "minilm"),
              os.path.join(root, "models", "minilm"),
              os.path.join(os.path.dirname(sys.executable), "models", "minilm")]
    places += sorted(glob.glob(os.path.join(
        os.path.expanduser("~"), ".cache", "huggingface", "hub",
        "models--sentence-transformers--all-MiniLM-L6-v2", "snapshots", "*")))
    for p in places:
        if (os.path.exists(os.path.join(p, "model.safetensors"))
                and os.path.exists(os.path.join(p, "tokenizer.json"))):
            return p
    raise ModelMissing("The meaning model (MiniLM) is not installed.")


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact GELU. erf by Abramowitz and Stegun 7.1.26 (error < 1.5e-7)."""
    z = x * np.float32(0.70710678)
    a = np.abs(z)
    t = 1.0 / (1.0 + np.float32(0.3275911) * a)
    p = t * (np.float32(0.254829592) + t * (np.float32(-0.284496736) + t * (
        np.float32(1.421413741) + t * (np.float32(-1.453152027)
                                       + t * np.float32(1.061405429)))))
    erf = np.copysign(1.0 - p * np.exp(-a * a), z)
    return np.float32(0.5) * x * (1.0 + erf)


class NumpyEncoder:
    model_name = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, directory: str | None = None, data_dir: str = "data",
                 threads: int | None = None):
        from tokenizers import Tokenizer
        d = directory or find_encoder(data_dir)
        with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        self.heads, self.eps = cfg["num_attention_heads"], cfg["layer_norm_eps"]
        W = read_safetensors(os.path.join(d, "model.safetensors"))
        self.w = {k.removeprefix("bert."): np.asarray(v, np.float32)
                  for k, v in W.items() if v.dtype != np.int64}
        self.layers = cfg["num_hidden_layers"]
        self.dimension = cfg["hidden_size"]
        self.session = None
        try:
            import onnxruntime as ort
            from .onnx_graph import bert
            opt = ort.SessionOptions()
            opt.log_severity_level = 3
            opt.intra_op_num_threads = threads or max(1, (os.cpu_count() or 4) - 1)
            opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.session = ort.InferenceSession(
                bert(self.w, self.layers, self.heads, self.dimension, self.eps),
                opt, providers=["CPUExecutionProvider"])
        except ImportError:
            pass                                # NumPy gives the same vectors
        self.tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        self.tok.no_padding()
        self.tok.enable_truncation(MAX_TOKENS)
        # Transposed once so every linear layer is a plain x @ W + b.
        self.lin = {k[:-7]: (v.T.copy(), self.w[k[:-7] + ".bias"])
                    for k, v in self.w.items()
                    if k.endswith(".weight") and v.ndim == 2
                    and k[:-7] + ".bias" in self.w}

    def _norm(self, x, name):
        m = x.mean(-1, keepdims=True)
        x = x - m
        s = np.sqrt((x * x).mean(-1, keepdims=True) + self.eps)
        return x / s * self.w[name + ".weight"] + self.w[name + ".bias"]

    def _linear(self, x, name):
        W, b = self.lin[name]
        n, t, _ = x.shape
        return (x.reshape(n * t, -1) @ W + b).reshape(n, t, -1)

    def forward(self, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        e = "embeddings."
        n, t = ids.shape
        x = (self.w[e + "word_embeddings.weight"][ids]
             + self.w[e + "position_embeddings.weight"][:t]
             + self.w[e + "token_type_embeddings.weight"][0])
        x = self._norm(x, e + "LayerNorm")
        hide = np.where(mask[:, None, None, :] > 0, 0.0, -1e9).astype(np.float32)
        h, hd = self.heads, self.dimension // self.heads
        for i in range(self.layers):
            p = f"encoder.layer.{i}."
            q, k, v = (self._linear(x, p + "attention.self." + s)
                       .reshape(n, t, h, hd).transpose(0, 2, 1, 3)
                       for s in ("query", "key", "value"))
            a = q @ k.transpose(0, 1, 3, 2) / np.float32(math.sqrt(hd)) + hide
            a = np.exp(a - a.max(-1, keepdims=True))
            a /= a.sum(-1, keepdims=True)
            c = (a @ v).transpose(0, 2, 1, 3).reshape(n, t, -1)
            x = self._norm(x + self._linear(c, p + "attention.output.dense"),
                           p + "attention.output.LayerNorm")
            f = self._linear(_gelu(self._linear(x, p + "intermediate.dense")),
                             p + "output.dense")
            x = self._norm(x + f, p + "output.LayerNorm")
        return x

    def pooled(self, texts: list, batch: int = 24, max_tokens: int = MAX_TOKENS):
        """Mean over real tokens, unnormalised; similar lengths share a batch."""
        out = np.zeros((len(texts), self.dimension), np.float32)
        enc = [e.ids[:max_tokens] for e in self.tok.encode_batch(list(texts))]
        order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
        for at in range(0, len(order), batch):
            idx = order[at:at + batch]
            t = max(len(enc[i]) for i in idx)
            ids = np.zeros((len(idx), t), np.int64)
            mask = np.zeros((len(idx), t), np.float32)
            for r, i in enumerate(idx):
                ids[r, :len(enc[i])] = enc[i]
                mask[r, :len(enc[i])] = 1
            if self.session is not None:
                out[idx] = self.session.run(None, {"ids": ids, "mask": mask})[0]
                continue
            x = self.forward(ids, mask)
            out[idx] = (x * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
        return out

    def embed(self, texts: list) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), np.float32)
        v = self.pooled(texts)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


_SHARED, _LOCK = None, threading.Lock()


def shared(data_dir: str = "data") -> NumpyEncoder:
    """One encoder per process: 90 MB of weights, loaded once."""
    global _SHARED
    with _LOCK:
        if _SHARED is None:
            _SHARED = NumpyEncoder(data_dir=data_dir)
        return _SHARED

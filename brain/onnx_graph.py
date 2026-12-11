"""Writes the MiniLM weights as an ONNX graph, in memory, with no onnx package.

ONNX files are protobuf messages; this is the small part of that format BERT
needs. onnxruntime then runs the same weights several times faster than NumPy.
"""

from __future__ import annotations

import struct

import numpy as np

FLOAT, INT64 = 1, 7


def _varint(n: int) -> bytes:
    n &= (1 << 64) - 1
    out = bytearray()
    while n > 0x7F:
        out.append(n & 0x7F | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _int(field: int, value: int) -> bytes:
    return _varint(field << 3) + _varint(value)


def _bytes(field: int, value) -> bytes:
    value = value.encode() if isinstance(value, str) else value
    return _varint(field << 3 | 2) + _varint(len(value)) + value


def _attr(name: str, value) -> bytes:
    head = _bytes(1, name)
    if isinstance(value, float):
        return head + _varint(2 << 3 | 5) + struct.pack("<f", value) + _int(20, 1)
    if isinstance(value, int):
        return head + _int(3, value) + _int(20, 2)
    return head + b"".join(_int(8, v) for v in value) + _int(20, 7)


def _tensor(name: str, a: np.ndarray) -> bytes:
    kind = INT64 if a.dtype == np.int64 else FLOAT
    a = np.ascontiguousarray(a, np.int64 if kind == INT64 else np.float32)
    return (b"".join(_int(1, d) for d in a.shape) + _int(2, kind)
            + _bytes(8, name) + _bytes(9, a.tobytes()))


def _value(name: str, kind: int, dims: list) -> bytes:
    shape = b"".join(_bytes(1, _bytes(2, d) if isinstance(d, str) else _int(1, d))
                     for d in dims)
    return _bytes(1, name) + _bytes(2, _bytes(1, _int(1, kind) + _bytes(2, shape)))


class _Graph:
    def __init__(self):
        self.nodes, self.inits, self.n = [], [], 0

    def const(self, a, name=None) -> str:
        if name is None:
            self.n += 1
            name = f"c{self.n}"
        self.inits.append(_bytes(5, _tensor(name, np.asarray(a))))
        return name

    def op(self, kind: str, *inputs, domain: str = "", **attrs) -> str:
        self.n += 1
        out = f"t{self.n}"
        self.nodes.append(_bytes(1, b"".join(_bytes(1, i) for i in inputs)
                                 + _bytes(2, out) + _bytes(3, out) + _bytes(4, kind)
                                 + b"".join(_bytes(5, _attr(k, v))
                                            for k, v in attrs.items())
                                 + (_bytes(7, domain) if domain else b"")))
        return out


def bert(w: dict, layers: int, heads: int, dim: int, eps: float) -> bytes:
    """ids (n,t) int64 and mask (n,t) float -> mean-pooled (n,dim)."""
    g, i64 = _Graph(), lambda v: np.asarray(v, np.int64)
    f32 = lambda v: np.asarray(v, np.float32)          # noqa: E731
    e = "embeddings."

    def norm(x, name):
        return g.op("LayerNormalization", x, g.const(w[name + ".weight"]),
                    g.const(w[name + ".bias"]), axis=-1, epsilon=float(eps))

    def dense(x, name):
        return g.op("Add", g.op("MatMul", x, g.const(w[name + ".weight"].T)),
                    g.const(w[name + ".bias"]))

    axis0, axis1 = g.const(i64([0])), g.const(i64([1]))
    t = g.op("Slice", g.op("Shape", "ids"), axis1, g.const(i64([2])))
    pos = g.op("Slice", g.const(w[e + "position_embeddings.weight"]
                                + w[e + "token_type_embeddings.weight"][0]),
               axis0, t, axis0)
    x = norm(g.op("Add", g.op("Gather", g.const(w[e + "word_embeddings.weight"]),
                              "ids"), pos), e + "LayerNorm")
    hide = g.op("Mul", g.op("Sub", g.op("Unsqueeze", "mask", g.const(i64([1, 2]))),
                            g.const(f32(1))), g.const(f32(1e9)))
    split, join = g.const(i64([0, 0, heads, dim // heads])), g.const(i64([0, 0, dim]))
    scale = g.const(f32((dim // heads) ** -0.5))
    for i in range(layers):
        p = f"encoder.layer.{i}."
        q, k, v = (g.op("Reshape", dense(x, p + "attention.self." + s), split)
                   for s in ("query", "key", "value"))
        q, v = (g.op("Transpose", y, perm=[0, 2, 1, 3]) for y in (q, v))
        k = g.op("Transpose", k, perm=[0, 2, 3, 1])
        a = g.op("Add", g.op("Mul", g.op("MatMul", q, k), scale), hide)
        c = g.op("MatMul", g.op("Softmax", a, axis=-1), v)
        c = g.op("Reshape", g.op("Transpose", c, perm=[0, 2, 1, 3]), join)
        x = norm(g.op("Add", x, dense(c, p + "attention.output.dense")),
                 p + "attention.output.LayerNorm")
        f = g.op("Gelu", dense(x, p + "intermediate.dense"), domain="com.microsoft")
        x = norm(g.op("Add", x, dense(f, p + "output.dense")), p + "output.LayerNorm")
    m = g.op("Unsqueeze", "mask", g.const(i64([2])))
    total = g.op("ReduceSum", g.op("Mul", x, m), axis1, keepdims=0)
    out = g.op("Div", total, g.op("ReduceSum", "mask", axis1, keepdims=1))
    graph = (b"".join(g.nodes) + _bytes(2, "minilm") + b"".join(g.inits)
             + _bytes(11, _value("ids", INT64, ["n", "t"]))
             + _bytes(11, _value("mask", FLOAT, ["n", "t"]))
             + _bytes(12, _value(out, FLOAT, ["n", dim])))
    return (_int(1, 8) + _bytes(7, graph) + _bytes(8, _int(2, 17))
            + _bytes(8, _bytes(1, "com.microsoft") + _int(2, 1)))

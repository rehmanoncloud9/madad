"""Text from 1997-2003 Office files (.ppt, .doc), with no Office installed.

Both are OLE2 compound files: a small FAT file system inside one file. This
reads that file system, then each format's own text records.
"""

from __future__ import annotations

import re
import struct

_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_END = 0xFFFFFFF0          # sector numbers at or above this are markers
MAX_STREAM = 200 * 1024 * 1024


class LegacyError(Exception):
    pass


class CompoundFile:
    def __init__(self, data: bytes):
        if data[:8] != _MAGIC or len(data) < 512:
            raise LegacyError("not an Office 97-2003 file")
        self.d = data
        self.size = 1 << struct.unpack_from("<H", data, 30)[0]
        self.mini = 1 << struct.unpack_from("<H", data, 32)[0]
        if self.size not in (512, 4096) or self.mini != 64:
            raise LegacyError("damaged Office file")
        first_dir, = struct.unpack_from("<I", data, 48)
        self.cutoff, mini_fat, _, difat, n_difat = struct.unpack_from("<IIIII", data, 56)
        sectors = list(struct.unpack_from("<109I", data, 76))
        hops = 0
        while difat < _END and hops <= n_difat:
            row = struct.unpack_from(f"<{self.size // 4}I", self._sector(difat))
            sectors += row[:-1]
            difat, hops = row[-1], hops + 1
        self.fat: list = []
        for s in sectors:
            if s < _END:
                self.fat += struct.unpack_from(f"<{self.size // 4}I", self._sector(s))
        raw = self._chain(mini_fat)
        self.minifat = list(struct.unpack(f"<{len(raw) // 4}I", raw[:len(raw) // 4 * 4]))
        self.entries: dict = {}
        self.root = b""
        rows = self._chain(first_dir)
        for at in range(0, len(rows) - 127, 128):
            n, kind = struct.unpack_from("<HB", rows, at + 64)
            if kind not in (2, 5) or n < 2:
                continue
            name = rows[at:at + min(n, 64) - 2].decode("utf-16-le", "replace")
            start, length = struct.unpack_from("<II", rows, at + 116)
            if kind == 5:
                self.root = self._chain(start)[:length]
            else:
                self.entries.setdefault(name, (start, length))

    def _sector(self, i: int) -> bytes:
        at = (i + 1) * self.size
        if at >= len(self.d):
            raise LegacyError("damaged Office file")
        return self.d[at:at + self.size].ljust(self.size, b"\0")

    def _chain(self, s: int) -> bytes:
        out, seen = [], 0
        while s < _END:
            if s >= len(self.fat) or seen > len(self.fat):
                raise LegacyError("damaged Office file")
            out.append(self._sector(s))
            s, seen = self.fat[s], seen + 1
            if seen * self.size > MAX_STREAM:
                raise LegacyError("file too large")
        return b"".join(out)

    def stream(self, name: str) -> bytes:
        if name not in self.entries:
            raise LegacyError(f"no {name} in this file")
        start, length = self.entries[name]
        if length >= self.cutoff:
            return self._chain(start)[:length]
        out, seen = [], 0
        while start < _END:
            if start >= len(self.minifat) or seen > len(self.minifat):
                raise LegacyError("damaged Office file")
            out.append(self.root[start * self.mini:(start + 1) * self.mini])
            start, seen = self.minifat[start], seen + 1
        return b"".join(out)[:length]


def _clean(t: str) -> str:
    t = re.sub(r"[\r\x0b\x07]+", "\n", t)
    return re.sub(r"[\x00-\x08\x0c\x0e-\x1f]", "", t).strip()


_TEXT16, _TEXT8, _SLIDE_ATOM, _SLIDE, _MASTER, _NOTES = 4000, 4008, 1011, 1006, 1016, 1008
_LIST_SLIDES, _DOCUMENT = 4080, 1000


def ppt_slides(data: bytes) -> list:
    """[text of slide 1, text of slide 2, ...]"""
    cf = CompoundFile(data)
    if "EncryptedSummary" in cf.entries:
        raise LegacyError("password-protected")
    s = cf.stream("PowerPoint Document")
    outline: list = []             # text held in the document's slide list
    drawn: list = []               # text held in each slide's own shapes

    def walk(at: int, end: int, where: str, depth: int) -> None:
        while at + 8 <= end and depth < 14:
            head, kind, n = struct.unpack_from("<HHI", s, at)
            body, stop = at + 8, at + 8 + n
            if stop > end:
                return
            if head & 0xF == 0xF:
                if kind in (_MASTER, _NOTES):
                    pass                              # templates and speaker notes
                elif kind == _SLIDE:
                    drawn.append([])
                    walk(body, stop, "slide", depth + 1)
                elif kind == _LIST_SLIDES:
                    if head >> 4 == 0:                # 0 = slides, 1 = masters, 2 = notes
                        walk(body, stop, "list", depth + 1)
                else:
                    walk(body, stop, where, depth + 1)
            elif kind == _SLIDE_ATOM and where == "list":
                outline.append([])
            elif kind in (_TEXT16, _TEXT8):
                t = _clean(s[body:stop].decode("utf-16-le" if kind == _TEXT16 else "latin-1",
                                               "replace"))
                into = outline if where == "list" else drawn if where == "slide" else None
                if t and t != "*" and into:
                    into[-1].append(t)
            at = stop

    walk(0, len(s), "", 0)
    if len(outline) >= len(drawn):
        # Slides are usually stored in order; shape text joins its own slide.
        return ["\n".join(o + (drawn[i] if i < len(drawn) else []))
                for i, o in enumerate(outline)]
    return ["\n".join(d) for d in drawn]


def doc_text(data: bytes) -> str:
    """The main text of a Word 97-2003 document, through its piece table."""
    cf = CompoundFile(data)
    w = cf.stream("WordDocument")
    if len(w) < 0x01AA or struct.unpack_from("<H", w, 0)[0] != 0xA5EC:
        raise LegacyError("not a Word 97-2003 document")
    flags, = struct.unpack_from("<H", w, 0x0A)
    if flags & 0x0100:
        raise LegacyError("password-protected")
    table = cf.stream("1Table" if flags & 0x0200 else "0Table")
    length, = struct.unpack_from("<i", w, 0x4C)           # characters of main text
    at, size = struct.unpack_from("<II", w, 0x01A2)
    clx, i = table[at:at + size], 0
    while i < len(clx) and clx[i] == 1:                   # skip formatting runs
        i += 3 + struct.unpack_from("<h", clx, i + 1)[0]
    if i >= len(clx) or clx[i] != 2:
        raise LegacyError("damaged Word file")
    n, = struct.unpack_from("<I", clx, i + 1)
    plc = clx[i + 5:i + 5 + n]
    pieces = (len(plc) - 4) // 12
    cps = struct.unpack_from(f"<{pieces + 1}I", plc, 0)
    out = []
    for k in range(pieces):
        fc, = struct.unpack_from("<I", plc, 4 * (pieces + 1) + 8 * k + 2)
        chars = cps[k + 1] - cps[k]
        if fc & 0x40000000:                               # one byte a character
            o = (fc & 0x3FFFFFFF) // 2
            out.append(w[o:o + chars].decode("cp1252", "replace"))
        else:
            out.append(w[fc:fc + 2 * chars].decode("utf-16-le", "replace"))
    text = "".join(out)[:max(length, 0) or None]
    text = re.sub(r"\x13[^\x14\x15]*\x14?", "", text).replace("\x15", "")   # field codes
    return _clean(text)

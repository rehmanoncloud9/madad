"""Per-file-type parsers. Pluggable: a new format is a new parser registered in
PARSERS, not a pipeline rewrite (handwriting OCR stays out of scope, v1).

Every parser returns ParsedUnits with provenance (page/slide) or raises
ParseFailure with a human-readable reason — unreadable files are reported by
name upstream, never silently skipped.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

# OCR below this word-level mean confidence is flagged; flagged chunks are
# excluded from ranking by default (interface contract §1).
OCR_LOW_CONFIDENCE_THRESHOLD = 60.0


class ParseFailure(Exception):
    """File could not be parsed; message says why."""


@dataclass
class ParsedUnit:
    """One provenance unit of raw text: a PDF page, a slide, a docx section, an image."""
    page_or_slide: str
    text: str
    ocr_confidence: Optional[float] = None  # set only for OCR-derived text


def parse_pdf(path: str) -> list:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ParseFailure(f"pypdf not installed: {e}") from e
    try:
        reader = PdfReader(path)
        units = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                units.append(ParsedUnit(page_or_slide=f"page {i}", text=text))
            else:
                # Image-only page (scanned pages are usually one full-page
                # image): OCR its embedded images. Text stays empty when OCR
                # is unavailable or finds nothing — the ingest report then
                # surfaces the file as "no extractable text (may need OCR)".
                units.append(_ocr_pdf_page(page, i))
        return units
    except ParseFailure:
        raise
    except Exception as e:
        raise ParseFailure(f"PDF parse error: {e}") from e


def _ocr_pdf_page(page, page_no: int) -> ParsedUnit:
    empty = ParsedUnit(page_or_slide=f"page {page_no}", text="",
                       ocr_confidence=None)
    try:
        import io
        import pytesseract
        from PIL import Image, UnidentifiedImageError
    except ImportError:
        return empty  # OCR deps missing; page reported as needing OCR
    _find_tesseract(pytesseract)
    texts, confs = [], []
    try:
        for embedded in page.images:
            try:
                img = Image.open(io.BytesIO(embedded.data))
            except UnidentifiedImageError:
                continue  # unsupported embedded object; nothing to OCR
            got = _ocr_image(pytesseract, img)
            if got:
                texts.append(got[0])
                confs.append(got[1])
    except pytesseract.TesseractNotFoundError:
        return empty  # binary missing; page reported as needing OCR
    if not texts:
        return empty
    return ParsedUnit(page_or_slide=f"page {page_no}", text=" ".join(texts),
                      ocr_confidence=sum(confs) / len(confs))


def _ocr_image(pytesseract, img) -> "Optional[tuple]":
    """OCR one PIL image; (text, mean word confidence), or None if blank."""
    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
    words, confs = [], []
    for word, conf in zip(data["text"], data["conf"]):
        conf = float(conf)
        if word.strip() and conf >= 0:
            words.append(word)
            confs.append(conf)
    if not words:
        return None
    return " ".join(words), sum(confs) / len(confs)


def parse_pptx(path: str) -> list:
    try:
        from pptx import Presentation
    except ImportError as e:
        raise ParseFailure(f"python-pptx not installed: {e}") from e
    try:
        prs = Presentation(path)
        units = []
        for i, slide in enumerate(prs.slides, start=1):
            parts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        line = "".join(run.text for run in para.runs)
                        if line.strip():
                            parts.append(line)
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
                notes = slide.notes_slide.notes_text_frame.text
                if notes.strip():
                    parts.append(notes)
            units.append(ParsedUnit(page_or_slide=f"slide {i}", text="\n".join(parts)))
        return units
    except Exception as e:
        raise ParseFailure(f"PPTX parse error: {e}") from e


def parse_docx(path: str) -> list:
    try:
        import docx
    except ImportError as e:
        raise ParseFailure(f"python-docx not installed: {e}") from e
    try:
        document = docx.Document(path)
        # DOCX has no page numbers at parse time; use heading-delimited
        # sections as provenance units instead.
        units = []
        section_no = 1
        buf = []
        for para in document.paragraphs:
            if para.style.name.startswith("Heading") and buf:
                units.append(ParsedUnit(page_or_slide=f"section {section_no}",
                                        text="\n".join(buf)))
                section_no += 1
                buf = []
            if para.text.strip():
                buf.append(para.text)
        for table in document.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    buf.append(" | ".join(cells))
        if buf:
            units.append(ParsedUnit(page_or_slide=f"section {section_no}",
                                    text="\n".join(buf)))
        return units
    except Exception as e:
        raise ParseFailure(f"DOCX parse error: {e}") from e


def _find_tesseract(pytesseract) -> None:
    """Point pytesseract at a standard Windows install when the binary is not
    on PATH (the UB-Mannheim installer does not add itself to PATH)."""
    import shutil
    if shutil.which(pytesseract.pytesseract.tesseract_cmd):
        return
    for base in (os.environ.get("ProgramFiles", r"C:\Program Files"),
                 os.environ.get("LOCALAPPDATA", "")):
        candidate = os.path.join(base, "Tesseract-OCR", "tesseract.exe")
        if base and os.path.exists(candidate):
            pytesseract.pytesseract.tesseract_cmd = candidate
            return


def parse_image(path: str) -> list:
    """OCR a standalone image (typed/printed text only). Confidence is the mean
    of Tesseract's word confidences; low values flag the chunk."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError as e:
        raise ParseFailure(f"OCR dependencies missing (pytesseract/Pillow): {e}") from e
    _find_tesseract(pytesseract)
    try:
        img = Image.open(path)
        got = _ocr_image(pytesseract, img)
    except pytesseract.TesseractNotFoundError as e:
        raise ParseFailure(
            "Tesseract binary not found — install it and ensure it is on PATH"
        ) from e
    except Exception as e:
        raise ParseFailure(f"OCR error: {e}") from e
    if got is None:
        raise ParseFailure("OCR produced no text (blank or unreadable image)")
    text, mean_conf = got
    return [ParsedUnit(page_or_slide="image", text=text,
                       ocr_confidence=mean_conf)]


def parse_txt(path: str) -> list:
    """Plain-text notes (dev convenience; also handy for exported notes)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return [ParsedUnit(page_or_slide="file", text=f.read())]
    except OSError as e:
        raise ParseFailure(f"cannot read text file: {e}") from e


PARSERS = {
    ".pdf": parse_pdf,
    ".pptx": parse_pptx,
    ".docx": parse_docx,
    ".png": parse_image,
    ".jpg": parse_image,
    ".jpeg": parse_image,
    ".txt": parse_txt,
}


def supported(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in PARSERS


def parse_file(path: str) -> list:
    """Dispatch to the right parser; raises ParseFailure for unsupported types."""
    ext = os.path.splitext(path)[1].lower()
    parser = PARSERS.get(ext)
    if parser is None:
        raise ParseFailure(f"unsupported file type {ext!r}")
    return parser(path)

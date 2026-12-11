"""Per-file-type parsers. Pluggable: a new format is a new parser registered in
PARSERS, not a pipeline rewrite (handwriting OCR stays out of scope, v1).

Every parser returns ParsedUnits with provenance (page/slide) or raises
ParseFailure with a human-readable reason — unreadable files are reported by
name upstream, never silently skipped.
"""

from __future__ import annotations

import os
import re
import struct
import sys
import zipfile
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


PDF_OCR_PAGE_CAP = 40  # image-only pages OCR'd per PDF (cost bound)


class Units(list):
    """list of ParsedUnit that also says whether it is a page SAMPLE of a big file."""
    partial = False
    total_pages = 0


def _sample_indices(n: int, k: int) -> list:
    head = min(15, k // 4)
    rest = k - head
    idx = set(range(head))
    for i in range(rest):
        idx.add(head + int(i * (n - head - 1) / max(rest - 1, 1)))
    return sorted(idx)


def parse_pdf(path: str, sample_pages: "Optional[int]" = None,
              ocr_cap: "Optional[int]" = None) -> list:
    """Extract a PDF page by page. sample_pages=N parses only ~N pages of a
    longer file (first pages + evenly spaced) and marks the result partial:
    discovery needs a taste of a 1000-page textbook, indexing needs all of it."""
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise ParseFailure(f"pypdf not installed: {e}") from e
    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            try:
                ok = reader.decrypt("")  # many "encrypted" PDFs have an empty user password
            except Exception:
                ok = 0
            if not ok:
                raise ParseFailure("password-protected PDF: remove the password "
                                   "(open it, print to PDF) and add it again")
        units, blank = Units(), []
        n_pages = len(reader.pages)
        units.total_pages = n_pages
        if sample_pages and n_pages > sample_pages * 1.3:
            picks = [i + 1 for i in _sample_indices(n_pages, sample_pages)]
            units.partial = True
        else:
            picks = range(1, n_pages + 1)
        for i in picks:
            page = reader.pages[i - 1]
            text = page.extract_text() or ""
            if text.strip():
                units.append(ParsedUnit(page_or_slide=f"page {i}", text=text))
            else:
                units.append(ParsedUnit(page_or_slide=f"page {i}", text=""))
                blank.append((len(units) - 1, i, page))
        # Image-only pages (scans): OCR their embedded images, capped per file.
        cap = ocr_cap or PDF_OCR_PAGE_CAP
        if blank and ocr_backend() is not None:
            _ocr_blank_pages(units, blank[:cap])
            if ocr_cap and len(blank) > cap:
                units.partial = True     # discovery taste only; build re-OCRs up to the full cap
        return units
    except ParseFailure:
        raise
    except Exception as e:
        raise ParseFailure(f"PDF parse error: {e}") from e


def _page_images(page) -> list:
    import io
    from PIL import Image, UnidentifiedImageError
    out = []
    try:
        for embedded in page.images:
            try:
                out.append(Image.open(io.BytesIO(embedded.data)))
            except (UnidentifiedImageError, OSError):
                continue
    except Exception:
        pass
    # Some PDFs cut one page into hundreds of strips and icons; OCR of each
    # took over a minute for nothing. Only images big enough to hold text.
    out = [im for im in out if min(im.size) >= 60 and im.size[0] * im.size[1] >= 60_000]
    return sorted(out, key=lambda im: -im.size[0] * im.size[1])[:4]


def _ocr_threads() -> int:
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    return int(os.environ.get("MADAD_OCR_THREADS") or min(4, max(1, (os.cpu_count() or 2) - 2)))


def _ocr_blank_pages(units: list, blank: list) -> None:
    backend = ocr_backend()
    if backend == "tesseract":
        import pytesseract
        from concurrent.futures import ThreadPoolExecutor

        def read(imgs):
            got = []
            try:
                for img in imgs:
                    got.append(_ocr_image(pytesseract, img))
            except RuntimeError:            # this page took too long; keep going
                pass
            return [g for g in got if g]
        # Each page is read by a program of its own, so several at a time; on one
        # core each, or they only get in each other's way.
        n = _ocr_threads()
        with ThreadPoolExecutor(n) as pool:
            for at in range(0, len(blank), 2 * n):      # a few pages' pictures in memory, not all
                part = blank[at:at + 2 * n]
                try:
                    texts = list(pool.map(read, [_page_images(page) for _, _, page in part]))
                except pytesseract.TesseractNotFoundError:
                    return
                for (idx, page_no, _), got in zip(part, texts):
                    if got:
                        units[idx] = ParsedUnit(f"page {page_no}", " ".join(t for t, _ in got),
                                                sum(c for _, c in got) / len(got))
        return
    # Windows OCR: one batch for every blank page of this file.
    jobs = []  # (unit index, page_no, [pil images])
    for idx, page_no, page in blank:
        imgs = _page_images(page)
        if imgs:
            jobs.append((idx, page_no, imgs))
    flat = [im for _, _, imgs in jobs for im in imgs]
    try:
        texts = winocr_images(flat)
    except ParseFailure:
        return  # engine unusable: pages stay blank and are reported as such
    pos = 0
    for idx, page_no, imgs in jobs:
        got = " ".join(t for t in texts[pos:pos + len(imgs)] if t)
        pos += len(imgs)
        if got.strip():
            units[idx] = ParsedUnit(f"page {page_no}", got,
                                    estimate_ocr_confidence(got))


# ---------------------------------------------------------------------------
# OCR backends: Tesseract when its binary exists, else Windows built-in OCR.
# ---------------------------------------------------------------------------

_BACKEND = [False, None]  # [resolved, name]


def ocr_backend() -> "Optional[str]":
    """'tesseract' | 'winocr' | None. MADAD_OCR_BACKEND overrides (tests)."""
    forced = os.environ.get("MADAD_OCR_BACKEND")
    if forced:
        return None if forced == "none" else forced
    if _BACKEND[0]:
        return _BACKEND[1]
    name = None
    try:
        import pytesseract
        _find_tesseract(pytesseract)
        import shutil
        if shutil.which(pytesseract.pytesseract.tesseract_cmd):
            name = "tesseract"
    except ImportError:
        pass
    if name is None and sys.platform == "win32" and _powershell() is not None:
        name = "winocr"
    _BACKEND[0], _BACKEND[1] = True, name
    return name


_WELL = re.compile(r"^[^\W\d_]{2,}$")
_VOWEL = re.compile(r"[aeiouyAEIOUY\u0600-\u06FF]")
_REPEAT = re.compile(r"(.)\1\1")


def estimate_ocr_confidence(text: str) -> float:
    """ESTIMATE of OCR quality for engines that report none (Windows OCR):
    90 x the share of tokens that look like well-formed words (letters only,
    contain a vowel, no 3x repeated character, not mixed-case noise) or
    plain numbers. Capped at 90 because it can never prove correctness. It
    is a heuristic, not a measured confidence; use it only to flag junk."""
    toks = [t.strip(".,;:!?()[]{}\"'`-") for t in text.split()]
    toks = [t for t in toks if t]
    if not toks:
        return 0.0
    good = 0
    for t in toks:
        if t.replace(".", "").replace(",", "").isdigit():
            good += 1
        elif (_WELL.match(t) and (_VOWEL.search(t) or len(t) <= 3)
              and not _REPEAT.search(t)
              and not (len(t) > 2 and t[1:].isupper() and not t.isupper())):
            good += 1
    return round(90.0 * good / len(toks), 1)


def _powershell() -> "Optional[str]":
    root = os.environ.get("SystemRoot", r"C:\Windows")
    p = os.path.join(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
    return p if os.path.exists(p) else None


# Static script: image paths arrive as DATA (a JSON file), never as code.
_WINOCR_PS = r"""
param([string]$ListFile,[string]$OutFile)
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null=[Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]
$null=[Windows.Storage.Streams.IRandomAccessStream,Windows.Storage.Streams,ContentType=WindowsRuntime]
$null=[Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null=[Windows.Graphics.Imaging.SoftwareBitmap,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null=[Windows.Media.Ocr.OcrEngine,Windows.Media.Ocr,ContentType=WindowsRuntime]
$null=[Windows.Media.Ocr.OcrResult,Windows.Media.Ocr,ContentType=WindowsRuntime]
$asTask=([System.WindowsRuntimeSystemExtensions].GetMethods()|Where-Object{$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'})[0]
function Await($op,$type){$t=$asTask.MakeGenericMethod($type).Invoke($null,@($op));$t.Wait(-1)|Out-Null;$t.Result}
$engine=[Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
$raw=Get-Content -LiteralPath $ListFile -Raw -Encoding UTF8
$paths=ConvertFrom-Json -InputObject $raw
$out=@()
foreach($p0 in $paths){$p=[string]$p0
  $text='';$err=''
  try{
    if($engine -eq $null){throw 'no OCR language installed'}
    $f=Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($p)) ([Windows.Storage.StorageFile])
    $s=Await ($f.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    $d=Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($s)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $b=Await ($d.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $r=Await ($engine.RecognizeAsync($b)) ([Windows.Media.Ocr.OcrResult])
    $text=$r.Text
  }catch{$err=$_.Exception.Message}
  $out+=[pscustomobject]@{path=$p;text=$text;error=$err}
}
$json=ConvertTo-Json -InputObject @($out) -Compress
[IO.File]::WriteAllText($OutFile,$json,(New-Object Text.UTF8Encoding $false))
"""

WINOCR_BATCH = 20
WINOCR_MAX_SIDE = 3500


def winocr_images(images: list) -> list:
    """OCR PIL images with Windows.Media.Ocr (Windows PowerShell 5.1
    subprocess, no console window). Returns one text per image ('' on any
    per-image failure). Raises ParseFailure only if the engine cannot run."""
    import json
    import subprocess
    import tempfile
    ps = _powershell()
    if ps is None:
        raise ParseFailure("Windows OCR unavailable (no Windows PowerShell)")
    results = []
    for start in range(0, len(images), WINOCR_BATCH):
        batch = images[start:start + WINOCR_BATCH]
        with tempfile.TemporaryDirectory(prefix="madad_ocr_") as tmp:
            paths = []
            for i, im in enumerate(batch):
                im = im.convert("RGB")
                side = max(im.size)
                if side > WINOCR_MAX_SIDE:
                    r = WINOCR_MAX_SIDE / side
                    im = im.resize((max(1, int(im.width * r)), max(1, int(im.height * r))))
                p = os.path.join(tmp, f"{i}.png")
                im.save(p)
                paths.append(p)
            script = os.path.join(tmp, "ocr.ps1")
            with open(script, "w", encoding="utf-8-sig") as f:
                f.write(_WINOCR_PS)
            lst, out = os.path.join(tmp, "list.json"), os.path.join(tmp, "out.json")
            with open(lst, "w", encoding="ascii") as f:
                json.dump(paths, f)  # ensure_ascii: pure-ASCII data file
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                subprocess.run(
                    [ps, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                     "-File", script, "-ListFile", lst, "-OutFile", out],
                    capture_output=True, timeout=60 + 15 * len(batch),
                    creationflags=flags, stdin=subprocess.DEVNULL, check=False)
                with open(out, encoding="utf-8") as f:
                    got = json.load(f)
            except (subprocess.TimeoutExpired, OSError, ValueError) as e:
                raise ParseFailure(f"Windows OCR failed: {e}") from e
            by_path = {g["path"]: g for g in got}
            for p in paths:
                results.append((by_path.get(p) or {}).get("text") or "")
    return results


def _ocr_image(pytesseract, img) -> "Optional[tuple]":
    """OCR one PIL image; (text, mean word confidence), or None if blank."""
    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT,
                                     timeout=45)
    words, confs = [], []
    for word, conf in zip(data["text"], data["conf"]):
        conf = float(conf)
        if word.strip() and conf >= 0:
            words.append(word)
            confs.append(conf)
    if not words:
        return None
    return " ".join(words), sum(confs) / len(confs)


# ---------------------------------------------------------------------------
# Office / OpenDocument XML helpers (lxml, entities never resolved)
# ---------------------------------------------------------------------------

_MAX_MEMBER_BYTES = 120 * 1024 * 1024


def _xml(data: bytes):
    """Parse untrusted XML: no entity resolution, no DTD loading, no network."""
    from lxml import etree
    parser = etree.XMLParser(resolve_entities=False, no_network=True,
                             load_dtd=False, dtd_validation=False,
                             huge_tree=False, recover=True)
    root = etree.fromstring(data, parser)
    if root is None:
        raise ParseFailure("empty or unreadable XML")
    return root


def _local(tag) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _zip_read(zf, name: str) -> bytes:
    info = zf.getinfo(name)
    if info.file_size > _MAX_MEMBER_BYTES:
        raise ParseFailure(f"{name} is unreasonably large inside the archive")
    return zf.read(name)


def _open_zip(path: str):
    try:
        zf = zipfile.ZipFile(path)
    except zipfile.BadZipFile as e:
        raise ParseFailure("not a valid Office/zip document (corrupt or wrong extension)") from e
    if any(i.flag_bits & 1 for i in zf.infolist()):
        zf.close()
        raise ParseFailure("password-protected document: remove the password and add it again")
    return zf


def _paragraph_texts(root, para: str, text: str) -> list:
    """Text of every <para> element, concatenating descendant <text> nodes."""
    out = []
    for p in root.iter():
        if _local(p.tag) == para:
            s = "".join((t.text or "") for t in p.iter() if _local(t.tag) == text)
            if s.strip():
                out.append(s)
    return out


def _ooxml_slides(path: str) -> list:
    zf = _open_zip(path)
    try:
        slides = sorted((n for n in zf.namelist()
                         if re.match(r"ppt/slides/slide\d+\.xml$", n)),
                        key=lambda n: int(re.findall(r"\d+", n)[-1]))
        units = []
        for i, name in enumerate(slides, start=1):
            parts = _paragraph_texts(_xml(_zip_read(zf, name)), "p", "t")
            notes = f"ppt/notesSlides/notesSlide{re.findall(r'[0-9]+', name)[-1]}.xml"
            if notes in zf.namelist():
                parts += _paragraph_texts(_xml(_zip_read(zf, notes)), "p", "t")
            units.append(ParsedUnit(f"slide {i}", "\n".join(parts)))
        return units
    finally:
        zf.close()


def _walk_shapes(shapes, parts: list) -> None:
    for shape in shapes:
        try:
            if getattr(shape, "shape_type", None) == 6 or hasattr(shape, "shapes"):
                _walk_shapes(shape.shapes, parts)  # grouped shapes
                continue
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        parts.append(" | ".join(cells))
                continue
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    line = "".join(run.text for run in para.runs)
                    if line.strip():
                        parts.append(line)
        except Exception:
            continue  # one odd shape never loses the slide


def _ocr_picture_slides(units: list, bare: list) -> None:
    """Slides that are only a picture of a page: read the picture."""
    backend = ocr_backend()
    if not bare or backend is None:
        return
    import io
    from PIL import Image
    jobs, images = [], []
    for at, slide in bare:
        for shape in slide.shapes:
            try:
                im = Image.open(io.BytesIO(shape.image.blob))
                im.load()
            except Exception:  # noqa: BLE001 - not a picture, or one Pillow cannot read
                continue
            if min(im.size) >= 120 and im.size[0] * im.size[1] >= 120_000:
                jobs.append(at)
                images.append(im)
    if backend == "tesseract":
        import pytesseract
        from concurrent.futures import ThreadPoolExecutor

        def read(im):
            try:
                return _ocr_image(pytesseract, im) or ("", 0.0)
            except Exception as e:  # noqa: BLE001 - one picture never loses the deck
                print(f"[parsers] a slide picture could not be read: {e}")
                return "", 0.0
        with ThreadPoolExecutor(_ocr_threads()) as pool:
            got = list(pool.map(read, images))
    else:
        try:
            got = [(t, estimate_ocr_confidence(t)) for t in winocr_images(images)]
        except ParseFailure as e:
            print(f"[parsers] slide pictures were not read: {e}")
            return
    for at, (text, conf) in zip(jobs, got):
        if text.strip():
            u = units[at]
            # Two pictures on a slide are only as sure as the worse one.
            units[at] = ParsedUnit(u.page_or_slide, f"{u.text}\n{text}".strip(),
                                   conf if u.ocr_confidence is None else min(conf, u.ocr_confidence))


def parse_pptx(path: str) -> list:
    try:
        from pptx import Presentation
        prs = Presentation(path)
        units, bare = [], []
        for i, slide in enumerate(prs.slides, start=1):
            parts: list = []
            _walk_shapes(slide.shapes, parts)
            if sum(len(p.split()) for p in parts) < 12:
                bare.append((i - 1, slide))
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
                notes = slide.notes_slide.notes_text_frame.text
                if notes.strip():
                    parts.append(notes)
            units.append(ParsedUnit(page_or_slide=f"slide {i}", text="\n".join(parts)))
        _ocr_picture_slides(units, bare[:PDF_OCR_PAGE_CAP])
        return units
    except ImportError:
        pass
    except Exception as e:
        # python-pptx rejects macro/show variants; fall back to the raw XML.
        try:
            return _ooxml_slides(path)
        except ParseFailure:
            raise
        except Exception:
            raise ParseFailure(f"PPTX parse error: {e}") from e
    return _ooxml_slides(path)


def parse_pptx_xml(path: str) -> list:
    """.pptm / .ppsx / .potx: straight from the OOXML."""
    try:
        return _ooxml_slides(path)
    except ParseFailure:
        raise
    except Exception as e:
        raise ParseFailure(f"PPTX-variant parse error: {e}") from e


def parse_docx_xml(path: str) -> list:
    """.docm: straight from the OOXML (python-docx rejects macro documents)."""
    try:
        zf = _open_zip(path)
        try:
            root = _xml(_zip_read(zf, "word/document.xml"))
        finally:
            zf.close()
        paras = _paragraph_texts(root, "p", "t")
        return [ParsedUnit("section 1", "\n".join(paras))]
    except ParseFailure:
        raise
    except Exception as e:
        raise ParseFailure(f"DOCM parse error: {e}") from e


def parse_odf(path: str) -> list:
    """.odt / .odp via content.xml; presentations split per slide."""
    try:
        zf = _open_zip(path)
        try:
            root = _xml(_zip_read(zf, "content.xml"))
        finally:
            zf.close()
        pages = [e for e in root.iter() if _local(e.tag) == "page"]
        def texts(node):
            out = []
            for e in node.iter():
                if _local(e.tag) in ("p", "h"):
                    s = "".join(e.itertext())
                    if s.strip():
                        out.append(s)
            return out
        if pages:
            return [ParsedUnit(f"slide {i}", "\n".join(texts(p)))
                    for i, p in enumerate(pages, start=1)]
        return [ParsedUnit("section 1", "\n".join(texts(root)))]
    except ParseFailure:
        raise
    except Exception as e:
        raise ParseFailure(f"OpenDocument parse error: {e}") from e


def parse_xlsx(path: str) -> list:
    """Cell text of every sheet (shared strings + inline strings + numbers)."""
    try:
        zf = _open_zip(path)
        try:
            names = zf.namelist()
            shared = []
            if "xl/sharedStrings.xml" in names:
                sroot = _xml(_zip_read(zf, "xl/sharedStrings.xml"))
                shared = ["".join(t.text or "" for t in si.iter() if _local(t.tag) == "t")
                          for si in sroot if _local(si.tag) == "si"]
            sheet_names = {}
            if "xl/workbook.xml" in names:
                for e in _xml(_zip_read(zf, "xl/workbook.xml")).iter():
                    if _local(e.tag) == "sheet":
                        sheet_names[len(sheet_names) + 1] = e.get("name", "")
            sheets = sorted((n for n in names if re.match(r"xl/worksheets/sheet\d+\.xml$", n)),
                            key=lambda n: int(re.findall(r"\d+", n)[-1]))
            units = []
            for n in sheets:
                idx = int(re.findall(r"\d+", n)[-1])
                rows, count = [], 0
                for row in _xml(_zip_read(zf, n)).iter():
                    if _local(row.tag) != "row":
                        continue
                    cells = []
                    for c in row:
                        if _local(c.tag) != "c":
                            continue
                        v = next((x for x in c if _local(x.tag) == "v"), None)
                        if c.get("t") == "s" and v is not None and (v.text or "").isdigit():
                            i = int(v.text)
                            cells.append(shared[i] if i < len(shared) else "")
                        elif c.get("t") == "inlineStr":
                            cells.append("".join(c.itertext()))
                        elif v is not None and v.text:
                            cells.append(v.text)
                    if any(x.strip() for x in cells):
                        rows.append(" | ".join(x.strip() for x in cells if x.strip()))
                        count += 1
                        if count >= 5000:
                            break
                label = sheet_names.get(idx) or f"sheet {idx}"
                for j in range(0, len(rows), 40):
                    units.append(ParsedUnit(f"{label} rows {j + 1}",
                                            "\n".join(rows[j:j + 40])))
            return units
        finally:
            zf.close()
    except ParseFailure:
        raise
    except Exception as e:
        raise ParseFailure(f"XLSX parse error: {e}") from e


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
            if (para.style is not None and (para.style.name or "").startswith("Heading")) and buf:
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


def _read_text(path: str) -> str:
    try:
        with open(path, "rb") as f:
            raw = f.read(60 * 1024 * 1024)
    except OSError as e:
        raise ParseFailure(f"cannot read file: {e}") from e
    for enc in ("utf-8-sig", "utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig",):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    try:
        return raw.decode("cp1252")
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace")


def parse_html(path: str) -> list:
    from html.parser import HTMLParser

    class _Text(HTMLParser):
        SKIP = {"script", "style", "noscript", "template", "svg"}
        BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
                 "section", "article", "table", "pre", "ul", "ol"}

        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.out, self.skip = [], 0

        def handle_starttag(self, tag, attrs):
            if tag in self.SKIP:
                self.skip += 1
            elif tag in self.BLOCK:
                self.out.append("\n")

        def handle_endtag(self, tag):
            if tag in self.SKIP and self.skip:
                self.skip -= 1
            elif tag in self.BLOCK:
                self.out.append("\n")

        def handle_data(self, data):
            if not self.skip:
                self.out.append(data)

    p = _Text()
    try:
        p.feed(_read_text(path))
        p.close()
    except ParseFailure:
        raise
    except Exception as e:
        raise ParseFailure(f"HTML parse error: {e}") from e
    return [ParsedUnit("file", "".join(p.out))]


def parse_ipynb(path: str) -> list:
    import json
    try:
        nb = json.loads(_read_text(path))
        units = []
        for i, cell in enumerate(nb.get("cells", []), start=1):
            src = cell.get("source", "")
            src = "".join(src) if isinstance(src, list) else str(src)
            if src.strip():
                kind = "markdown" if cell.get("cell_type") == "markdown" else "code"
                units.append(ParsedUnit(f"cell {i} ({kind})", src))
        return units
    except ParseFailure:
        raise
    except Exception as e:
        raise ParseFailure(f"notebook parse error: {e}") from e


_RTF_SKIP = {"fonttbl", "colortbl", "stylesheet", "info", "pict", "object",
             "header", "footer", "themedata", "colorschememapping", "latentstyles"}


def parse_rtf(path: str) -> list:
    """Small RTF reader: groups, \\'hh bytes, \\uN, \\par; ignorable
    destinations (fonts, pictures, ...) dropped."""
    s = _read_text(path)
    if not s.lstrip().startswith("{\\rtf"):
        raise ParseFailure("not an RTF document")
    out, stack, skip_depth, i, n, uc = [], [], 0, 0, len(s), 1
    pending = bytearray()

    def flush():
        if pending:
            out.append(pending.decode("cp1252", errors="replace"))
            pending.clear()

    while i < n:
        ch = s[i]
        if ch == "{":
            stack.append(skip_depth)
            i += 1
            if s.startswith("\\*", i):
                skip_depth = skip_depth or 1
            else:
                m = re.match(r"\\([a-z]+)", s[i:i + 20])
                if m and m.group(1) in _RTF_SKIP:
                    skip_depth = skip_depth or 1
        elif ch == "}":
            flush()
            skip_depth = stack.pop() if stack else 0
            i += 1
        elif ch == "\\":
            m = re.match(r"\\([a-zA-Z]+)(-?\d+)? ?", s[i:i + 40])
            if m:
                w, arg = m.group(1), m.group(2)
                i += m.end()
                if w in ("par", "line", "row"):
                    flush()
                    out.append("\n")
                elif w == "tab":
                    out.append(" ")
                elif w == "uc" and arg:
                    uc = int(arg)
                elif w == "u" and arg and not skip_depth:
                    flush()
                    code = int(arg) % 65536
                    out.append(chr(code))
                    i += uc  # skip fallback chars
                continue
            if s[i + 1:i + 2] == "'":
                if not skip_depth:
                    try:
                        pending.append(int(s[i + 2:i + 4], 16))
                    except ValueError:
                        pass
                i += 4
            else:
                if not skip_depth and s[i + 1:i + 2] in "\\{}":
                    flush()
                    out.append(s[i + 1])
                i += 2
        else:
            if not skip_depth and ch not in "\r\n":
                flush()
                out.append(ch)
            i += 1
    flush()
    return [ParsedUnit("file", "".join(out))]


def parse_csv(path: str) -> list:
    import csv
    import io
    try:
        rows = []
        for r, row in enumerate(csv.reader(io.StringIO(_read_text(path)))):
            if r >= 5000:
                break
            cells = [c.strip() for c in row if c.strip()]
            if cells:
                rows.append(" | ".join(cells))
        return [ParsedUnit(f"rows {j + 1}", "\n".join(rows[j:j + 40]))
                for j in range(0, len(rows), 40)]
    except ParseFailure:
        raise
    except Exception as e:
        raise ParseFailure(f"CSV parse error: {e}") from e


def parse_legacy(path: str) -> list:
    """Office 97-2003: .ppt and .doc are read directly; .xls is not."""
    from .legacy_office import LegacyError, doc_text, ppt_slides
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xls":
        raise ParseFailure("old Excel file: save it as .xlsx and add it again")
    try:
        with open(path, "rb") as f:
            data = f.read()
        if data[:4] == b"PK\x03\x04":          # a new file wearing an old name
            return parse_pptx_xml(path) if ext == ".ppt" else parse_docx_xml(path)
        if data[:5] == b"{\\rtf":
            return parse_rtf(path)
        if ext == ".ppt":
            units = [ParsedUnit(f"slide {i}", t) for i, t in enumerate(ppt_slides(data), 1) if t]
        else:
            t = doc_text(data)
            units = [ParsedUnit("document", t)] if t else []
    except LegacyError as e:
        raise ParseFailure(f"old Office file: {e}") from e
    except (struct.error, IndexError, OSError) as e:
        raise ParseFailure("old Office file is damaged") from e
    if not units:
        raise ParseFailure("old Office file holds no text (pictures only)")
    return units


def parse_image(path: str) -> list:
    """OCR a standalone image (typed/printed text only). Tesseract gives a real
    mean word confidence; Windows OCR gives none, so it is ESTIMATED from the
    share of well-formed words (see estimate_ocr_confidence)."""
    backend = ocr_backend()
    try:
        from PIL import Image
    except ImportError as e:
        raise ParseFailure(f"OCR dependencies missing (Pillow): {e}") from e
    if backend is None:
        raise ParseFailure("no OCR engine available (install Tesseract, or use Windows 10/11)")
    try:
        img = Image.open(path)
        img.load()
    except Exception as e:
        raise ParseFailure(f"OCR error: cannot open image: {e}") from e
    if backend == "tesseract":
        import pytesseract
        try:
            got = _ocr_image(pytesseract, img)
        except pytesseract.TesseractNotFoundError as e:
            raise ParseFailure(
                "Tesseract binary not found — install it and ensure it is on PATH") from e
        except Exception as e:
            raise ParseFailure(f"OCR error: {e}") from e
    else:
        text = (winocr_images([img]) or [""])[0].strip()
        got = (text, estimate_ocr_confidence(text)) if text else None
    if got is None:
        raise ParseFailure("OCR produced no text (blank or unreadable image)")
    return [ParsedUnit(page_or_slide="image", text=got[0], ocr_confidence=got[1])]


def parse_txt(path: str) -> list:
    """Plain-text / markdown notes."""
    return [ParsedUnit(page_or_slide="file", text=_read_text(path))]


PARSERS = {
    ".pdf": parse_pdf,
    ".pptx": parse_pptx,
    ".pptm": parse_pptx_xml,
    ".ppsx": parse_pptx_xml,
    ".potx": parse_pptx_xml,
    ".docx": parse_docx,
    ".docm": parse_docx_xml,
    ".odt": parse_odf,
    ".odp": parse_odf,
    ".xlsx": parse_xlsx,
    ".xlsm": parse_xlsx,
    ".csv": parse_csv,
    ".rtf": parse_rtf,
    ".html": parse_html,
    ".htm": parse_html,
    ".ipynb": parse_ipynb,
    ".md": parse_txt,
    ".markdown": parse_txt,
    ".txt": parse_txt,
    ".ppt": parse_legacy,
    ".doc": parse_legacy,
    ".xls": parse_legacy,
    ".png": parse_image,
    ".jpg": parse_image,
    ".jpeg": parse_image,
    ".bmp": parse_image,
    ".tif": parse_image,
    ".tiff": parse_image,
    ".webp": parse_image,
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

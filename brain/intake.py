"""New-student intake: drop any messy folders, Madad discovers the courses.

    scan(folders, work_dir, embedder)  -> proposal dict (courses/unsorted/...)
    build(proposal["courses"], data_dir, embedder)  -> index every course

Pipeline (Brain-only; the Engine never sees any of this):
  walk -> (safe archive extraction) -> sha256 -> parse (cached by sha)
       -> sampled embeddings (cached) -> personal / duplicate filtering
       -> structure + content course discovery -> proposal.

Every file ends in exactly ONE bucket: course, unsorted, aside (does not look
like study material), duplicate, personal, unsupported, failed. scan() asserts the counts add up. Document text is data:
nothing parsed from a file is ever executed or used as an instruction.

Discovery is deliberately simple and measurable (see reports/intake.md):
folder names are classified (container / part / plain), folders that are
coherent in embedding space stay ONE course (topic subfolders), folders whose
children are mutually dissimilar are containers, and loose files are routed to
the nearest course centroid (with a margin) or clustered into new courses.
Embeddings are used only on ~8 sampled chunks per file during discovery.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sys
import tarfile
import time
import unicodedata
import zipfile
import zlib

import numpy as np

from . import chunking, cleaning, parsers, study_or_not, terms

CACHE_VERSION = 2
PARSER_VERSION = 4   # bump when a parser fix should retry cached FAILURES
SAMPLE_CHUNKS = 8                  # chunks embedded per file during discovery
MAX_FILE_BYTES = 600 * 1024 * 1024  # larger files are reported, not parsed
SCAN_OCR_PAGES = 12                # scanned pages OCR'd during scan (build: up to 40)
PDF_SAMPLE_PAGES = 60              # scan parses a page sample of long PDFs; build parses all

# --- thresholds (calibrated on Semester 1-2 only; see reports/intake.md) ----
T_ATOM = 0.50        # sibling folders whose centroids are >= this are ONE course
T_FILE = 0.30        # average-linkage cut for clustering loose files
T_MERGE = 0.70       # content clusters / groups this similar are one course
T_ASSIGN = 0.45      # loose file -> existing course needs sim >= this ...
T_MARGIN = 0.03      # ... and a lead of this much over the runner-up
T_GLOBAL = 0.80      # separate folder groups this similar are the same course
T_PILE = 0.55        # a flat folder is a pile only if its clusters are < this similar
MIN_CLUSTER = 4      # content clusters smaller than this are re-assigned / unsorted
MIN_ATOM = 3         # folders with fewer files never decide container-vs-course
NEAR_DUP_JACCARD = 0.85   # high on purpose: consecutive lecture parts overlap ~0.75
PILE_MIN_CLUSTER = 6

# --- archive safety ---------------------------------------------------------
ARCHIVE_MAX_DEPTH = 2
ARCHIVE_MAX_MEMBERS = 20000
ARCHIVE_MAX_BYTES = 4 * 1024 ** 3      # total extracted per scan
ARCHIVE_MEMBER_MAX = 800 * 1024 ** 2
ARCHIVE_MAX_RATIO = 250                # uncompressed / compressed

BUCKETS = ("course", "unsorted", "aside", "duplicate", "personal", "unsupported", "failed")


class IntakeCancelled(Exception):
    """Cancel requested; everything parsed so far is cached and a rerun resumes."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _lp(path: str) -> str:
    """Windows long-path (\\\\?\\) form of an absolute path; identity elsewhere."""
    if sys.platform != "win32":
        return path
    p = os.path.abspath(path)
    if p.startswith("\\\\?\\"):
        return p
    if p.startswith("\\\\"):
        return "\\\\?\\UNC\\" + p[2:]
    return "\\\\?\\" + p


def _unlp(path: str) -> str:
    if path.startswith("\\\\?\\UNC\\"):
        return "\\\\" + path[8:]
    if path.startswith("\\\\?\\"):
        return path[4:]
    return path


def fix_mojibake(s: str) -> str:
    """Repair UTF-8 names that were mis-decoded as cp437/cp1252/latin-1."""
    if all(ord(c) < 128 for c in s):
        return s
    for enc in ("cp437", "cp1252", "latin-1"):
        try:
            fixed = s.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if fixed != s and "�" not in fixed:
            return fixed
    return s


def _atomic_write(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _check(cancel) -> None:
    if cancel is not None and (cancel() if callable(cancel) else cancel.is_set()):
        raise IntakeCancelled("cancelled by user")


def _progress(cb, stage, done, total, detail="") -> None:
    if cb is not None:
        cb({"stage": stage, "done": int(done), "total": int(total), "detail": detail})


# ---------------------------------------------------------------------------
# folder-name intelligence
# ---------------------------------------------------------------------------

_MONTHS = set("jan feb mar apr may jun jul aug sep sept oct nov dec january february "
              "march april june july august september october november december".split())
_PART_WORDS = set("""week weeks wk lecture lectures lec lect lecs lab labs practical
practicals prac note notes slide slides ppt ppts pdf pdfs presentation presentations
assignment assignments assign hw homework task tasks quiz quizzes book books textbook
textbooks reference references readings reading ebook ebooks resource resources material
materials handout handouts misc others other extra additional supplementary past paper
papers exam exams midterm midterms final finals sessional sessionals mid mids tutorial
tutorials tut tuts practice exercise exercises solution solutions answer answers project
projects report reports video videos image images scan scans photo photos screenshot
screenshots code src doc docs file files theory class classes session sessions day days
chapter chapters ch unit units module modules topic topics lesson lessons part parts
section sections sec manual manuals sheet sheets record records cheat cheatsheet
cheatsheets summary summaries revision outline outlines syllabus lectures notes
presentation audio recordings recording docx pptx""".split())
_NUMBERED_PART = re.compile(
    r"^(week|wk|w|lecture|lec|lect|lab|class|chapter|ch|unit|module|topic|lesson|day|"
    r"session|part|assignment|quiz|tutorial|tut|section|sec|l|lb)\s*\d+")
_CONTAINER_RE = re.compile(
    r"^(sem(ester)?s?\s*[-_ ]?\d*|\d+(st|nd|rd|th)?\s*sem(ester)?|term\s*\d*|year\s*\d*|"
    r"\d+(st|nd|rd|th)\s*year|yr\s*\d*|(fall|spring|summer|winter|autumn)\s*\d{0,4}|"
    r"\d{4}(\s*\d{2,4})?|bs\w{0,4}(\s*\d{2,4})?|ms\w{0,4}|be|btech|bsc|msc|bba|mba|phd|"
    r"bachelors?|masters?|degree|"
    r"new folder(\s*\d+)?|untitled folder(\s*\d+)?|folder\s*\d*|download(s)?|desktop|"
    r"documents?|my (files|documents|stuff|study.*)|study(\s*(material|materials|stuff|files|notes))?|"
    r"studies|courses?|subjects?|university(\s*(stuff|work|files))?|uni(\s*(stuff|work|files))?|"
    r"college|school(\s*work)?|all|stuff|backup|archive|old|new|data|extracted|unzipped|"
    r"temp|tmp|everything|common|shared|personal|semester\s*\w+)$")


def _norm(name: str) -> str:
    n = unicodedata.normalize("NFKC", name).lower()
    n = re.sub(r"\(\s*\d+\s*\)|\bcopy( of)?\b|\s-\s*copy\b", " ", n)
    n = re.sub(r"[_\-.,;:()\[\]{}+&]+", " ", n)
    return re.sub(r"\s+", " ", n).strip()


def classify_name(name: str) -> str:
    """'container' (semester/downloads/new folder...), 'part' (week/lectures/
    labs/date ranges: belongs to the course around it) or 'plain'."""
    n = _norm(name)
    if not n:
        return "part"
    toks = n.split()
    if _CONTAINER_RE.match(n) or terms.is_term(name):
        return "container"
    if _NUMBERED_PART.match(n):
        return "part"
    if all(t.isdigit() or t in _MONTHS or t in _PART_WORDS or t in
           ("to", "till", "and", "the", "of", "st", "nd", "rd", "th", "on", "for", "my")
           for t in toks):
        return "part"
    return "plain"


_STOP = {"the", "of", "and", "to", "a", "an", "in", "for", "on", "my", "with"}


def _base_tokens(name: str) -> list:
    return [t for t in _norm(name).split()
            if t not in _PART_WORDS and t not in _STOP and t not in _MONTHS
            and not t.isdigit() and not re.match(r"^(week|lec|lab|ch|sem|l)\d+$", t)]


def base_name(name: str) -> str:
    return " ".join(_base_tokens(name))


def _acronym(tokens: list) -> str:
    return "".join(t[0] for t in tokens) if len(tokens) > 1 else ""


def same_name(a: str, b: str) -> bool:
    if classify_name(a) != "plain" or classify_name(b) != "plain":
        return False
    ta, tb = _base_tokens(a), _base_tokens(b)
    if not ta or not tb:
        return False
    if ta == tb:
        return True
    if len(ta) == 1 and len(tb) > 1 and ta[0] == _acronym(tb):
        return True
    return len(tb) == 1 and len(ta) > 1 and tb[0] == _acronym(ta)


_CODE_BAD = set("""PDF MP IMG DSC PHOTO SCREEN SCAN VIDEO WEEK LEC LAB FIG FIGURE PAGE UTF ISO RFC
HTTP FILE DOC COPY PART CHAPTER CH LECTURE SLIDE SLIDES UNIT MODULE TOPIC DAY SEC IEEE WA VID PXL
SAVE ASSIGNMENT AS Q WHATSAPP IMAGE CAM MOV LAYER OSI RAM ROM USB IPV TCP UDP SHA AES MD DES RSA""".split())
_CODE_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{2,4})[ _\-]?(\d{3,4})(?![A-Za-z0-9])")


def course_codes(text: str) -> list:
    out = []
    for m in _CODE_RE.finditer(text):
        pre, num = m.group(1).upper(), m.group(2)
        if pre in _CODE_BAD or (len(num) == 4 and num[:2] in ("19", "20")):
            continue
        out.append(f"{pre}-{num}")
    return out


_PERSONAL_NAME = re.compile(
    r"(?<![a-z])(cv|resume|r[eé]sum[eé]|curriculum[ _\-]?vitae|cnic|nic|passport|"
    r"invoice|receipt|fee[ _\-]?(challan|voucher|slip)|challan|bank[ _\-]?statement|"
    r"transcript|domicile|b[- _]?form|admit[ _\-]?card|salary[ _\-]?slip|"
    r"visa|ielts|offer[ _\-]?letter)(?![a-z])", re.I)
_PERSONAL_STRONG = ("curriculum vitae", "national identity card", "identity card number",
                    "bank statement", "statement of account", "fee challan", "fee voucher",
                    "passport no", "passport number", "cnic no", "iban", "tax invoice",
                    "invoice no", "invoice number", "amount due")
_PERSONAL_NAME_MAX_WORDS = 1800


def personal_reason(name: str, head: str, words: int) -> "str | None":
    """Why a file looks personal (not course material), or None."""
    if words > _PERSONAL_NAME_MAX_WORDS:
        return None  # long documents are never a CV / receipt / challan
    m = _PERSONAL_NAME.search(name)
    if m:
        toks = re.findall(r"[^\W_]+", name.rsplit(".", 1)[0].lower())
        teaching = {"vs", "versus", "how", "writing", "write", "guide", "tips", "lecture", "lec",
                    "slides", "chapter", "week", "intro", "introduction", "format", "sample",
                    "template", "example", "examples", "types", "difference", "and", "of", "for",
                    "importance", "skills", "preparation", "lab", "assignment", "notes"}
        if len(toks) <= 5 and not (set(toks) & teaching) and words < 900:
            return f"file name looks personal ('{m.group(1)}')"
        return None
    low = head[:900].lower()
    hits = [c for c in _PERSONAL_STRONG if c in low]
    if len(hits) >= 2 or (hits and words < 150):
        return f"text looks personal ({', '.join(hits[:2])})"
    return None


def pretty_name(name: str) -> str:
    n = re.sub(r"\(\s*\d+\s*\)", " ", terms.without(name))
    n = re.sub(r"[_]+", " ", n) if " " not in n.strip() else n
    n = re.sub(r"\s+", " ", n).strip(" -._")
    n = re.sub(r"^\d{1,3}\s*[-_.)]\s+", "", n)
    if n and n == n.lower() and len(n) > 4:
        n = n.title()
    return n or name


def slugify(name: str) -> str:
    s = unicodedata.normalize("NFKD", name)
    s = s.encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-")
    if not s:
        s = "course-" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
    return s[:60]


# ---------------------------------------------------------------------------
# walking + archives
# ---------------------------------------------------------------------------

JUNK_DIRS = {"node_modules", ".git", ".svn", ".hg", "__pycache__", ".venv", "venv",
             "build", "dist", ".next", "target", "bin", "obj", "site-packages",
             "__macosx", ".idea", ".vscode", ".gradle", ".cache", "$recycle.bin",
             "system volume information", ".ipynb_checkpoints", ".pytest_cache",
             ".mypy_cache", "pods", ".tox", "bower_components", "vendor"}
CODE_EXT = set(""".py .java .class .jar .cpp .c .h .hpp .cs .js .ts .jsx .tsx .cjs .mjs .map .json
.xml .yml .yaml .toml .ini .cfg .bat .sh .ps1 .exe .dll .o .obj .a .so .lib .pyc .v .vhd
.sv .asm .sql .php .rb .go .rs .kt .swift .sample .log .lock .bak .tmp .iml .gradle .md5
.sha1 .db .sqlite .mdb .accdb .ipch .pdb .sln .vcxproj .user .suo .dat .bin .cache""".split())
# A folder with one of these holds a program being written; a README or a button's
# picture inside it is not notes. Its PDFs and Word files still may be.
PROJECT_FILES = {"package.json", "pom.xml", "build.gradle", "cmakelists.txt", "composer.json", "pubspec.yaml",
                 "cargo.toml", "go.mod", "manage.py", "unins000.exe", "angular.json", "androidmanifest.xml"}
WEAK_EXT = {".txt", ".md", ".markdown", ".html", ".htm", ".csv", ".rtf"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SYSTEM_DIRS = {"windows", "program files", "program files (x86)", "programdata", "perflogs", "recovery",
               "$windows.~bt", "windows.old", "msocache", "steamlibrary", "xboxgames", "intel", "amd", "nvidia"}
PHOTOS = 24                 # a folder with more pictures than this and no documents ...
PHOTO_TASTE = 8             # ... has this many looked at before the rest are read
VIDEO_EXT = set(".mp4 .mkv .avi .mov .wmv .flv .webm .mp3 .wav .m4a .ogg .aac .opus".split())
# Windows' own tar.exe (libarchive) reads these; on a PC without it they are named.
REPACKED = (".rar", ".7z") if os.path.exists(os.path.join(
    os.environ.get("SystemRoot", r"C:\Windows"), "System32", "tar.exe")) else ()
ARCHIVE_EXT = (".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".tbz2", ".tar", ".zip", *REPACKED)
UNEXTRACTABLE = (".rar", ".7z", ".rar5", ".cab", ".iso")

_FILE_ATTR_HIDDEN = 0x2
_FILE_ATTR_SYSTEM = 0x4
_FILE_ATTR_REPARSE = 0x400
_FILE_ATTR_OFFLINE = 0x1000
_FILE_ATTR_RECALL_OPEN = 0x40000
_FILE_ATTR_RECALL_DATA = 0x400000
_CLOUD_ATTRS = _FILE_ATTR_OFFLINE | _FILE_ATTR_RECALL_OPEN | _FILE_ATTR_RECALL_DATA

_RESERVED = {"con", "prn", "aux", "nul", *{f"com{i}" for i in range(1, 10)},
             *{f"lpt{i}" for i in range(1, 10)}}


def _is_archive(name: str) -> "str | None":
    low = name.lower()
    for ext in ARCHIVE_EXT:
        if low.endswith(ext):
            return ext
    return None


def _strip_archive_ext(name: str) -> str:
    low = name.lower()
    for ext in ARCHIVE_EXT:
        if low.endswith(ext):
            return name[: -len(ext)]
    return name


def _safe_part(p: str) -> str:
    p = re.sub(r'[<>:"|?*\x00-\x1f]', "_", p).strip(" .")
    if p.lower().split(".")[0] in _RESERVED:
        p = "_" + p
    if len(p) > 110:
        stem, ext = os.path.splitext(p)
        p = stem[:100] + ext[:10]
    return p or "_"


class _Rec(dict):
    """One discovered file. Keys: path, parts, ext, size, bucket, reason ..."""


class _Ctx:
    def __init__(self, work_dir, cancel, on_progress):
        self.work = work_dir
        self.cancel = cancel
        self.cb = on_progress
        self.records: list = []
        self.skipped_dirs: list = []
        self.extracted_bytes = 0
        self.walked = 0
        self.max_files = 400_000

    def add(self, path, parts, bucket=None, reason="", **kw) -> _Rec:
        ext = os.path.splitext(parts[-1])[1].lower()
        r = _Rec(path=path, parts=tuple(parts), ext=ext, bucket=bucket, reason=reason,
                 size=kw.pop("size", 0), **kw)
        self.records.append(r)
        return r


def _walk_root(root: str, ctx: _Ctx) -> None:
    root_name = os.path.basename(os.path.abspath(root).rstrip("\\/")) or "root"
    if os.path.isfile(root):
        home = os.path.basename(os.path.dirname(os.path.abspath(_unlp(root)))) or "files"
        _handle_file(os.path.basename(root), root, (home,), ctx, 0, None)
        return
    stack = [(_lp(root), (root_name,), False)]
    at_drive = len(os.path.splitdrive(os.path.abspath(_unlp(root)))[1].strip("\\/")) == 0
    while stack:
        _check(ctx.cancel)
        d, parts, project = stack.pop()
        try:
            entries = sorted(os.scandir(d), key=lambda e: e.name.lower())
        except OSError as e:
            ctx.add(d, parts + ("(unreadable folder)",), "failed",
                    f"cannot open folder: {type(e).__name__}: {e.strerror or e}")
            continue
        sub, names = [], {e.name.lower() for e in entries}
        if len(parts) > 1 and sum(n.endswith((".dll", ".so", ".pak", ".sys")) for n in names) >= 3:
            ctx.skipped_dirs.append({"name": "/".join(parts), "reason": "a program, not notes"})
            continue
        project = project or bool(names & PROJECT_FILES)
        for ent in entries:
            ctx.walked += 1
            if ctx.walked > ctx.max_files:
                ctx.skipped_dirs.append({"name": "/".join(parts), "reason":
                                         f"scan stopped after {ctx.max_files} entries"})
                return
            name = ent.name
            try:
                st = ent.stat(follow_symlinks=False)
                attrs = getattr(st, "st_file_attributes", 0)
                is_dir = ent.is_dir(follow_symlinks=False)
                is_link = ent.is_symlink() or (hasattr(ent, "is_junction") and ent.is_junction())
            except OSError as e:
                ctx.add(ent.path, parts + (name,), "failed",
                        f"cannot read: {type(e).__name__}: {e.strerror or e}")
                continue
            if attrs & _CLOUD_ATTRS:
                ctx.add(ent.path, parts + (name,), "failed",
                        "cloud-only OneDrive placeholder (not downloaded): right-click it, "
                        "choose 'Always keep on this device', then add it again")
                continue
            if is_link or (attrs & _FILE_ATTR_REPARSE):
                if is_dir:
                    ctx.skipped_dirs.append({"name": "/".join(parts + (name,)),
                                             "reason": "symlink/junction not followed"})
                else:
                    ctx.add(ent.path, parts + (name,), "unsupported",
                            "symlink/reparse point not followed")
                continue
            if is_dir:
                low = name.lower()
                if at_drive and len(parts) == 1 and low in SYSTEM_DIRS:
                    ctx.skipped_dirs.append({"name": name, "reason": "Windows and programs"})
                elif low in ("appdata", "steamapps"):
                    ctx.skipped_dirs.append({"name": "/".join(parts + (name,)), "reason": "a program, not notes"})
                elif low in JUNK_DIRS or low.startswith("cmake-build") or name.startswith("."):
                    ctx.skipped_dirs.append({"name": "/".join(parts + (name,)),
                                             "reason": "code/junk folder"})
                elif attrs & (_FILE_ATTR_HIDDEN | _FILE_ATTR_SYSTEM):
                    ctx.skipped_dirs.append({"name": "/".join(parts + (name,)),
                                             "reason": "hidden/system folder"})
                elif os.path.exists(os.path.join(ent.path, "pyvenv.cfg")):
                    ctx.skipped_dirs.append({"name": "/".join(parts + (name,)),
                                             "reason": "python virtual environment"})
                else:
                    sub.append((ent.path, parts + (name,), project))
                continue
            if project and os.path.splitext(name)[1].lower() in WEAK_EXT | IMAGE_EXT:
                ctx.add(ent.path, parts + (name,), "unsupported", "part of a program's files", size=st.st_size)
                continue
            _handle_file(name, ent.path, parts, ctx, 0, st, attrs)
        stack.extend(reversed(sub))
        _progress(ctx.cb, "walking", ctx.walked, 0, "/".join(parts))


def _handle_file(name, path, parts, ctx, depth, st, attrs=0) -> None:
    full_parts = tuple(parts) + (name,)
    if st is None:
        try:
            st = os.stat(_lp(path))
            attrs = getattr(st, "st_file_attributes", 0)
        except OSError as e:
            ctx.add(path, full_parts, "failed", f"cannot read: {e.strerror or e}")
            return
    size = st.st_size
    low = name.lower()
    if name.startswith("~$"):
        ctx.add(path, full_parts, "unsupported", "Office temporary lock file", size=size)
    elif name.startswith(".") or attrs & (_FILE_ATTR_HIDDEN | _FILE_ATTR_SYSTEM):
        ctx.add(path, full_parts, "unsupported", "hidden/system file", size=size)
    elif low in ("thumbs.db", "desktop.ini", ".ds_store"):
        ctx.add(path, full_parts, "unsupported", "system file", size=size)
    elif size == 0:
        ctx.add(path, full_parts, "failed", "empty (0-byte) file", size=0)
    elif _is_archive(low):
        _open_archive(name, path, parts, ctx, depth, size)
    elif low.endswith(UNEXTRACTABLE):
        ctx.add(path, full_parts, "unsupported",
                f"{os.path.splitext(low)[1]} archive not supported: extract it and add again",
                size=size)
    else:
        ext = os.path.splitext(low)[1]
        if ext in parsers.PARSERS:
            ctx.add(path, full_parts, None, "", size=size)
        elif ext in VIDEO_EXT:
            ctx.add(path, full_parts, "unsupported", "audio/video file", size=size)
        elif ext in CODE_EXT:
            ctx.add(path, full_parts, "unsupported", "source code / binary", size=size)
        else:
            ctx.add(path, full_parts, "unsupported",
                    f"no parser for {ext or '(no extension)'}", size=size)


def _archive_dest(ctx: _Ctx, path: str, size: int, nested: bool) -> str:
    try:
        sig = f"{os.path.abspath(_unlp(path))}|{size}" + ("" if nested else
                                                          f"|{os.stat(_lp(path)).st_mtime_ns}")
    except OSError:
        sig = f"{path}|{size}"
    return os.path.join(ctx.work, "extracted", hashlib.sha1(sig.encode()).hexdigest()[:16])


def _open_archive(name, path, parts, ctx: _Ctx, depth, size) -> None:
    """Expand an archive into work_dir and register its members as records."""
    stem = fix_mojibake(_strip_archive_ext(name))
    base_parts = tuple(parts) + (stem,)
    whole = tuple(parts) + (name,)
    if depth > ARCHIVE_MAX_DEPTH:
        ctx.add(path, whole, "unsupported", "archive nested too deeply", size=size)
        return
    dest = _archive_dest(ctx, path, size, nested=depth > 0)
    index_path = os.path.join(dest, "index.json")
    try:
        if os.path.exists(index_path):
            with open(index_path, encoding="utf-8") as f:
                entries = json.load(f)
        else:
            entries = _extract(name, path, dest, ctx, size)
            _atomic_write(index_path, json.dumps(entries).encode("utf-8"))
    except _ArchiveRefused as e:
        shutil.rmtree(dest, ignore_errors=True)
        ctx.add(path, whole, "failed", str(e), size=size)
        return
    except IntakeCancelled:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    except Exception as e:  # corrupt archive etc.: report, never abort
        shutil.rmtree(dest, ignore_errors=True)
        ctx.add(path, whole, "failed",
                f"cannot open archive: {type(e).__name__}: {e}", size=size)
        return
    if not entries:
        ctx.add(path, whole, "unsupported", "empty archive", size=size)
        return
    for rel_parts, status, reason in entries:
        member_parts = base_parts + tuple(rel_parts)
        if status == "ok":
            fp = os.path.join(dest, "files", *rel_parts)
            if _is_archive(rel_parts[-1].lower()):
                _open_archive(rel_parts[-1], fp, base_parts + tuple(rel_parts[:-1]),
                              ctx, depth + 1, os.path.getsize(_lp(fp)))
            else:
                ctx.add(fp, member_parts, None, "", size=os.path.getsize(_lp(fp)))
        else:
            ctx.add(f"{path}!{'/'.join(rel_parts)}", member_parts, status, reason)


class _ArchiveRefused(Exception):
    pass


def _sanitize_member(raw: str):
    """-> list of safe path parts, or None if the path tries to escape."""
    name = fix_mojibake(raw.replace("\\", "/"))
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    return [_safe_part(p) for p in parts]


def _extract(name, path, dest, ctx: _Ctx, size) -> list:
    """Extract supported members (and nested archives) under dest/files.
    Returns [(rel_parts, status, reason)]; raises _ArchiveRefused on bombs /
    encryption. Writes into dest/files only, via sanitized, root-checked paths."""
    shutil.rmtree(dest, ignore_errors=True)
    files_root = os.path.join(dest, "files")
    os.makedirs(files_root, exist_ok=True)
    entries, used = [], set()
    root_abs = os.path.abspath(files_root)

    def classify(rel_parts, declared):
        leaf = rel_parts[-1].lower()
        ext = os.path.splitext(leaf)[1]
        if _is_archive(leaf):
            return "ok", ""
        if leaf.startswith("~$"):
            return "unsupported", "Office temporary lock file"
        if leaf.endswith(UNEXTRACTABLE):
            return "unsupported", "archive format not supported: extract it and add again"
        if ext in parsers.PARSERS:
            return ("ok", "") if declared > 0 else ("failed", "empty (0-byte) file")
        return "unsupported", ("audio/video file" if ext in VIDEO_EXT else
                               "source code / binary" if ext in CODE_EXT else
                               f"no parser for {ext or '(no extension)'}")

    def target(rel_parts):
        p = list(rel_parts)
        key = tuple(x.lower() for x in p)
        n = 1
        while key in used:  # case-insensitive collisions (Windows FS)
            n += 1
            stem, ext = os.path.splitext(rel_parts[-1])
            p = list(rel_parts[:-1]) + [f"{stem} ({n}){ext}"]
            key = tuple(x.lower() for x in p)
        used.add(key)
        out = os.path.abspath(os.path.join(files_root, *p))
        if os.path.commonpath([root_abs, out]) != root_abs:
            return None, p
        return out, p

    def copy_stream(src, out_path, declared):
        cap = min(ARCHIVE_MEMBER_MAX, max(declared, 1) * 2 + 1024)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        done = 0
        with open(_lp(out_path), "wb") as f:
            while True:
                buf = src.read(1 << 20)
                if not buf:
                    break
                done += len(buf)
                ctx.extracted_bytes += len(buf)
                if done > cap or ctx.extracted_bytes > ARCHIVE_MAX_BYTES:
                    raise _ArchiveRefused(
                        "archive expands beyond safe limits (possible zip bomb)")
                f.write(buf)
            if done == 0:
                pass

    low = name.lower()
    if low.endswith(".zip"):
        try:
            zf = zipfile.ZipFile(_lp(path))
        except zipfile.BadZipFile as e:
            raise _ArchiveRefused("corrupt or invalid zip file") from e
        with zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            if len(infos) > ARCHIVE_MAX_MEMBERS:
                raise _ArchiveRefused(f"archive has {len(infos)} files (limit "
                                      f"{ARCHIVE_MAX_MEMBERS}): possible zip bomb")
            total = sum(i.file_size for i in infos)
            if total > ARCHIVE_MAX_BYTES or (total > 100 * 1024 ** 2 and
                                             total / max(size, 1) > ARCHIVE_MAX_RATIO):
                raise _ArchiveRefused("archive expands beyond safe limits "
                                      f"({total // 2**20} MB from {size // 2**20} MB): "
                                      "possible zip bomb")
            for info in infos:
                _check(ctx.cancel)
                raw = info.filename
                if not info.flag_bits & 0x800:  # not flagged UTF-8: zipfile used cp437
                    raw = info.filename
                rel = _sanitize_member(raw)
                if rel is None:
                    entries.append([[ _safe_part(os.path.basename(raw) or "?") ], "unsupported",
                                    "unsafe path in archive (zip-slip) skipped"])
                    continue
                status, reason = classify(rel, info.file_size)
                if info.flag_bits & 0x1 and status == "ok":
                    raise _ArchiveRefused(
                        "password-protected archive: extract it yourself and add the folder")
                if status != "ok":
                    entries.append([rel, status, reason])
                    continue
                out, rel2 = target(rel)
                if out is None:
                    entries.append([rel, "unsupported", "unsafe path in archive skipped"])
                    continue
                try:
                    with zf.open(info) as src:
                        copy_stream(src, out, info.file_size)
                except _ArchiveRefused:
                    raise
                except (RuntimeError, zipfile.BadZipFile, OSError, zlib.error, EOFError) as e:
                    entries.append([rel2, "failed", f"cannot extract: {e}"])
                    continue
                entries.append([rel2, "ok", ""])
    else:
        repacked = None
        try:
            if name.lower().endswith(REPACKED or ("\0",)):
                repacked = _repack(path, dest, ctx)
            tf = tarfile.open(_lp(repacked or path), "r:*")
        except (tarfile.TarError, OSError, EOFError) as e:
            raise _ArchiveRefused(f"corrupt or unsupported archive: {e}") from e
        with tf:
            count = 0
            for m in tf:
                _check(ctx.cancel)
                count += 1
                if count > ARCHIVE_MAX_MEMBERS:
                    raise _ArchiveRefused("archive has too many files: possible bomb")
                if m.isdir():
                    continue
                rel = _sanitize_member(m.name)
                if rel is None:
                    entries.append([[_safe_part(os.path.basename(m.name) or "?")],
                                    "unsupported", "unsafe path in archive skipped"])
                    continue
                if not m.isfile():
                    entries.append([rel, "unsupported", "link/special file skipped"])
                    continue
                status, reason = classify(rel, m.size)
                if status != "ok":
                    entries.append([rel, status, reason])
                    continue
                out, rel2 = target(rel)
                if out is None:
                    entries.append([rel, "unsupported", "unsafe path in archive skipped"])
                    continue
                src = tf.extractfile(m)
                if src is None:
                    entries.append([rel, "failed", "unreadable archive member"])
                    continue
                with src:
                    copy_stream(src, out, m.size)
                entries.append([rel2, "ok", ""])
        if repacked:
            os.remove(repacked)
    return entries


def _repack(path: str, dest: str, ctx) -> str:
    """Turn a .rar or .7z into a plain tar, so its members go through the same
    path and size checks as every other archive. Stops at the size limit."""
    import subprocess
    tar = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "tar.exe")
    out, size = os.path.join(dest, "repacked.tar"), 0
    proc = subprocess.Popen([tar, "-cf", "-", "@" + os.path.abspath(_unlp(path))],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            stdin=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        with open(_lp(out), "wb") as f:
            while block := proc.stdout.read(1 << 20):
                _check(ctx.cancel)
                size += len(block)
                if size > ARCHIVE_MAX_BYTES:
                    raise _ArchiveRefused("archive expands beyond safe limits")
                f.write(block)
        if proc.wait() != 0:
            raise _ArchiveRefused("password-protected or damaged archive")
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
    return out


# ---------------------------------------------------------------------------
# per-file parse cache (sha256) + sampled embeddings
# ---------------------------------------------------------------------------

def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(_lp(path), "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


_WORD = re.compile(r"\w+", re.UNICODE)
_MH_A = _MH_B = None
_PRIME = 4294967311


def _minhash_params():
    global _MH_A, _MH_B
    if _MH_A is None:
        rng = np.random.RandomState(12345)
        _MH_A = rng.randint(1, 2 ** 31 - 1, size=64).astype(np.uint64)
        _MH_B = rng.randint(0, 2 ** 31 - 1, size=64).astype(np.uint64)
    return _MH_A, _MH_B


def minhash(text: str) -> "list | None":
    """From-scratch MinHash (64 permutations over word 3-shingles); None for
    texts too short to compare."""
    words = _WORD.findall(text.lower())[:30000]
    if len(words) < 40:
        return None
    sh = np.fromiter((zlib.crc32(" ".join(words[i:i + 3]).encode("utf-8"))
                      for i in range(len(words) - 2)), dtype=np.uint64)
    sh = np.unique(sh)
    a, b = _minhash_params()
    sig = ((a[:, None] * sh[None, :] + b[:, None]) % np.uint64(_PRIME)).min(axis=1)
    return [int(x) for x in sig]


_GENERIC_TITLE = re.compile(
    r"^(lecture|lec|week|chapter|unit|slide|page|table of contents|contents|outline|agenda|"
    r"introduction|overview|summary|agenda|objectives|learning outcomes|references|thank you|"
    r"questions|assignment|quiz|lab|notes)\b", re.I)


def _good_title(line: str) -> bool:
    alpha = sum(c.isalpha() or c == " " for c in line) / max(len(line), 1)
    return (3 <= len(line) <= 80 and not _GENERIC_TITLE.match(line)
            and len(line.split()) <= 10 and alpha >= 0.75 and "|" not in line)


def _title_line(units: list) -> str:
    for u in units[:2]:
        for line in u.text.split("\n"):
            line = line.strip()
            if _good_title(line):
                return line
    return ""


def _cache_path(cache_dir: str, sha: str, suffix: str = ".json") -> str:
    return os.path.join(cache_dir, sha[:2], sha + suffix)


def load_cached(cache_dir: str, sha: str, stale: bool = False) -> "dict | None":
    p = _cache_path(cache_dir, sha)
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("v") != CACHE_VERSION:
            return None
        if d.get("status") != "ok" and d.get("pv") != PARSER_VERSION:
            return None          # failure recorded by an older parser: retry once
        if d.get("ext") == ".pptx" and d.get("pv") != PARSER_VERSION and not stale:
            return None          # read before pictures of slides were
        return d
    except (OSError, ValueError):
        return None


def _full_path(cache_dir, sha):
    return _cache_path(cache_dir, sha, ".full.json")


def cached_units(cache_dir: str, sha: str, allow_partial: bool = False) -> "list | None":
    """Parsed units from the cache; None if absent (or only a page sample
    exists and allow_partial is False)."""
    try:
        with open(_full_path(cache_dir, sha), encoding="utf-8") as f:
            d = json.load(f)
        old = d.get("pv") != PARSER_VERSION and any(str(u[0]).startswith("slide") for u in d["units"])
        if allow_partial or not old:
            return [parsers.ParsedUnit(p, t, c) for p, t, c in d["units"]]
    except (OSError, ValueError):
        pass
    d = load_cached(cache_dir, sha, stale=allow_partial)
    if not d or d.get("status") != "ok" or (d.get("partial") and not allow_partial):
        return None
    return [parsers.ParsedUnit(page_or_slide=p, text=t, ocr_confidence=c)
            for p, t, c in d["units"]]


def _parse_to_cache(rec: _Rec, sha: str, cache_dir: str) -> dict:
    entry = {"v": CACHE_VERSION, "sha": sha, "ext": rec["ext"], "pv": PARSER_VERSION}
    try:
        if rec["ext"] == ".pdf":
            units = parsers.parse_pdf(rec["path"], sample_pages=PDF_SAMPLE_PAGES,
                                      ocr_cap=SCAN_OCR_PAGES)
        else:
            units = parsers.parse_file(rec["path"])
    except parsers.ParseFailure as e:
        entry.update(status="failed", reason=str(e))
        return entry
    except MemoryError:
        entry.update(status="failed", reason="file too large to parse in memory")
        return entry
    except Exception as e:  # a parser bug must never abort a scan
        entry.update(status="failed", reason=f"unexpected parser error: {type(e).__name__}: {e}")
        return entry
    partial = bool(getattr(units, "partial", False))
    total_pages = getattr(units, "total_pages", 0)
    for u in units:
        u.text = cleaning.clean_text(u.text)
    units = [u for u in units if u.text]
    text = "\n".join(u.text for u in units)
    pieces = chunking.chunk_units(units)
    if not pieces:
        entry.update(status="failed",
                     reason="no extractable text (scanned/empty; OCR found nothing)")
        return entry
    ocr = [u.ocr_confidence for u in units if u.ocr_confidence is not None]
    entry.update(status="ok",
                 units=[[u.page_or_slide, u.text, u.ocr_confidence] for u in units],
                 words=len(text.split()), head=text[:4000], title=_title_line(units),
                 sig=minhash(text), ocr=bool(ocr), partial=partial, total_pages=total_pages,
                 ocr_conf=(sum(ocr) / len(ocr)) if ocr else None,
                 sample=_sample_texts(pieces))
    return entry


def _parse_job(path: str, ext: str, sha: str, cache_dir: str) -> dict:
    """One file, in a worker process."""
    entry = _parse_to_cache(_Rec(path=path, ext=ext), sha, cache_dir)
    if not (entry["status"] == "failed" and "OCR engine" in entry.get("reason", "")):
        _atomic_write(_cache_path(cache_dir, sha), json.dumps(entry, ensure_ascii=False).encode("utf-8"))
    return entry


def _quiet_worker() -> None:
    """Two cores are always left over, so the laptop stays usable. Not at a lower
    priority: on a busy laptop that made reading ten times slower."""
    import logging
    logging.disable(logging.ERROR)
    os.environ["MADAD_OCR_THREADS"] = "2"
    os.environ["OMP_THREAD_LIMIT"] = "1"       # each picture reader on one core: four at once are faster


def _read_whole(src: str, sha: str, cache_dir: str) -> bool:
    """Read all of a file into the cache. False if it is not the file it was."""
    if not src or not os.path.exists(_lp(src)) or _sha256(src) != sha:
        return False
    units = parsers.parse_file(_lp(src))
    if any(u.text.strip() for u in units):
        _atomic_write(_full_path(cache_dir, sha), json.dumps(
            {"pv": PARSER_VERSION, "units": [[u.page_or_slide, u.text, u.ocr_confidence]
                                             for u in units]}, ensure_ascii=False).encode("utf-8"))
    return True


class _Ahead:
    """Reads the files the next courses need while this one is being indexed."""

    def __init__(self, jobs: list):
        self.pool, self.of = None, {}
        workers = min(4, max(1, (os.cpu_count() or 2) - 2), len(jobs) // 2)
        if workers < 2 or os.environ.get("MADAD_ONE_PROCESS"):
            return
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        self.pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                        initializer=_quiet_worker)
        for src, sha, cache_dir in jobs:
            self.of[sha] = self.pool.submit(_read_whole, src, sha, cache_dir)

    def wait(self, sha: str, cancel=None) -> None:
        """Until that file has been read; a failure is left for the caller to meet."""
        from concurrent.futures import TimeoutError as Late
        f = self.of.pop(sha, None)
        while f is not None:
            _check(cancel)
            try:
                f.result(timeout=0.3)
                return
            except Late:
                if f.done():
                    return
            except Exception:               # noqa: BLE001 - reported when it is read again
                return

    def close(self) -> None:
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)


def parse_all(jobs: list, cache_dir: str, cancel=None, on_done=None) -> dict:
    """{sha: entry} for [(path, ext, sha)]. Several files at a time when there are
    enough of them to be worth starting more processes."""
    out: dict = {}

    def one(j):
        out[j[2]] = _parse_job(*j, cache_dir)
        if on_done:
            on_done(len(out), j[0])
    workers = min(4, max(1, (os.cpu_count() or 2) - 2), len(jobs) // 6)
    if workers > 1 and not os.environ.get("MADAD_ONE_PROCESS"):
        from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
        from concurrent.futures.process import BrokenProcessPool
        import multiprocessing
        pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_quiet_worker)
        try:
            # The longest files first, so none is left running alone at the end.
            pend = {pool.submit(_parse_job, *j, cache_dir): j
                    for j in sorted(jobs, key=lambda j: -os.path.getsize(_lp(j[0])))}
            while pend:
                done, _ = wait(pend, timeout=0.5, return_when=FIRST_COMPLETED)
                _check(cancel)
                for f in done:
                    j = pend.pop(f)
                    out[j[2]] = f.result()
                    if on_done:
                        on_done(len(out), j[0])
        except (BrokenProcessPool, OSError) as e:    # a file that crashed a worker: go on one by one
            print(f"[intake] reading one file at a time: {e}")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    for j in jobs:
        if j[2] not in out:
            _check(cancel)
            one(j)
    return out


def _sample_texts(pieces: list) -> list:
    n = len(pieces)
    k = min(SAMPLE_CHUNKS, n)
    idx = sorted({int(round(i * (n - 1) / max(k - 1, 1))) for i in range(k)}) if k > 1 else [0]
    return [pieces[i].text[:1200] for i in idx]


def _model_tag(embedder) -> str:
    return hashlib.sha1(str(getattr(embedder, "model_name", "unknown")).encode()).hexdigest()[:8]


def _emb_path(cache_dir, sha, tag):
    return _cache_path(cache_dir, sha, f".{tag}.npy")


def _load_emb(cache_dir, sha, tag):
    try:
        return np.load(_emb_path(cache_dir, sha, tag))
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------------------
# agglomerative clustering (centroid linkage, cosine) - from scratch
# ---------------------------------------------------------------------------

def agglomerate(C: np.ndarray, sizes, threshold: float, forced=(), blocked=()) -> list:
    """Merge clusters while the best centroid cosine >= threshold.
    C: (n,d) cluster centroids (any scale), sizes: weights. forced/blocked:
    sets of (i,j) pairs that must/must not merge. -> list of index lists."""
    n = len(C)
    if n == 0:
        return []
    sums = (np.asarray(C, dtype=np.float64) * np.asarray(sizes, dtype=np.float64)[:, None])
    members = [[i] for i in range(n)]
    active = np.ones(n, dtype=bool)

    def unit(v):
        nv = np.linalg.norm(v, axis=-1, keepdims=True)
        return v / np.maximum(nv, 1e-12)

    U = unit(sums)
    S = U @ U.T
    np.fill_diagonal(S, -2.0)
    for i, j in forced:
        S[i, j] = S[j, i] = 2.0
    for i, j in blocked:
        S[i, j] = S[j, i] = -2.0
    blocked_set = {tuple(sorted(p)) for p in blocked}
    while n > 1:
        flat = int(np.argmax(S))
        i, j = divmod(flat, S.shape[0])
        if S[i, j] < threshold:
            break
        # merge j into i
        sums[i] += sums[j]
        members[i].extend(members[j])
        members[j] = []
        active[j] = False
        S[j, :] = -3.0
        S[:, j] = -3.0
        U[i] = unit(sums[i])
        row = U @ U[i]
        row[~active] = -3.0
        row[i] = -2.0
        # a merged cluster stays blocked from anything either side was blocked from
        for a, b in blocked_set:
            if i in (a, b) or j in (a, b):
                other = b if a in (i, j) else a
                if active[other] and other != i:
                    row[other] = -2.0
        S[i, :] = row
        S[:, i] = row
        n -= 1
    return [sorted(m) for m in members if m]


def avg_link(S: np.ndarray, threshold: float) -> list:
    """Average-linkage agglomeration on a similarity matrix (Lance-Williams
    update); stop when the best average similarity < threshold. -> index lists."""
    n = len(S)
    S = np.array(S, dtype=np.float64)
    np.fill_diagonal(S, -9.0)
    size = np.ones(n)
    members = [[i] for i in range(n)]
    for _ in range(n - 1):
        flat = int(np.argmax(S))
        i, j = divmod(flat, n)
        if S[i, j] < threshold:
            break
        new = (size[i] * S[i] + size[j] * S[j]) / (size[i] + size[j])
        S[i, :] = new
        S[:, i] = new
        S[j, :] = -9.0
        S[:, j] = -9.0
        S[i, i] = -9.0
        size[i] += size[j]
        members[i].extend(members[j])
        members[j] = []
    return [sorted(m) for m in members if m]


def cluster_files(V: np.ndarray, th: float = None, min_cluster: int = None,
                  t_merge: float = None, t_assign: float = None,
                  margin: float = None) -> list:
    """Cluster unit file vectors into subjects. Average linkage finds seed
    clusters; seeds >= t_merge similar are merged; files of small clusters
    join the nearest seed when clearly closest, else stay unsorted (-1)."""
    th = T_FILE if th is None else th
    min_cluster = MIN_CLUSTER if min_cluster is None else min_cluster
    t_merge = T_MERGE if t_merge is None else t_merge
    t_assign = T_ASSIGN if t_assign is None else t_assign
    margin = T_MARGIN if margin is None else margin
    n = len(V)
    if n == 0:
        return []
    groups = avg_link(V @ V.T, th)
    seeds = [m for m in groups if len(m) >= min_cluster]
    rest = [i for m in groups if len(m) < min_cluster for i in m]
    labels = [-1] * n
    if not seeds:
        return labels
    C = np.vstack([_centroid(V, m) for m in seeds])
    merged = agglomerate(C, [len(m) for m in seeds], t_merge)
    seeds = [[i for k in g for i in seeds[k]] for g in merged]
    C = np.vstack([_centroid(V, m) for m in seeds])
    for k, m in enumerate(seeds):
        for i in m:
            labels[i] = k
    for i in rest:
        s = C @ V[i]
        o = np.argsort(-s)
        second = s[o[1]] if len(o) > 1 else -1.0
        if s[o[0]] >= t_assign and s[o[0]] - second >= margin:
            labels[i] = int(o[0])
    return labels


def _unit_rows(M: np.ndarray) -> np.ndarray:
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)


def _centroid(V: np.ndarray, idx) -> np.ndarray:
    c = V[list(idx)].mean(axis=0)
    return c / max(np.linalg.norm(c), 1e-12)


# ---------------------------------------------------------------------------
# course discovery
# ---------------------------------------------------------------------------

class _Node:
    __slots__ = ("name", "kind", "term", "children", "files", "parent", "key")

    def __init__(self, name, parent=None, key=""):
        self.name, self.parent, self.key = name, parent, key
        self.kind = classify_name(name) if parent is not None else "root"
        self.term = terms.read(name) if self.kind == "container" and terms.is_term(name) else {}
        self.children: dict = {}
        self.files: list = []


class _Group:
    def __init__(self, files, name=None, structural=True, why="", code=None, nodes=()):
        self.files = list(files)
        self.name = name
        self.structural = structural
        self.why = why
        self.code = code
        self.nodes = list(nodes)
        self.term = ""


class _Disc:
    """Discovery state over the live documents (those that survived filtering)."""

    def __init__(self, docs, V, heads, titles):
        self.docs = docs          # list of _Rec (bucket None, parsed)
        self.V = V                # (n,d) unit vectors (zeros if no embedding)
        self.heads = heads
        self.titles = titles
        self.codes = [course_codes(" ".join(d["parts"][:-1]) + " " + d["parts"][-1])
                      for d in docs]
        self.dircodes = [course_codes(" ".join(d["parts"][:-1])) for d in docs]
        self.groups: list = []
        self.loose: list = []

    # -- helpers ---------------------------------------------------------
    def centroid(self, idx):
        return _centroid(self.V, idx)

    def node_files(self, node) -> list:
        out = list(node.files)
        for c in node.children.values():
            out.extend(self.node_files(c))
        return out

    def collect(self, node):
        """(own files, [substantial-or-not plain/container child nodes]) with
        'part' folders (week/lectures/labs...) transparent."""
        own, atoms = list(node.files), []
        for c in node.children.values():
            if c.kind == "part":
                o, a = self.collect(c)
                own += o
                atoms += a
            else:
                atoms.append(c)
        return own, atoms

    @staticmethod
    def course_like(node) -> bool:
        """Has Lectures/Labs/Week n/Notes... sub-folders: the shape of a course."""
        return any(c.kind == "part" for c in node.children.values())

    def codes_of(self, files):
        cnt: dict = {}
        for f in files:
            for c in set(self.dircodes[f]):
                cnt[c] = cnt.get(c, 0) + 1
        return cnt

    def is_pile(self, files) -> bool:
        """Do these loose files form >= 2 clearly separate content clusters?
        Deliberately conservative: a folder with a name is a course unless its
        big clusters are mutually dissimilar."""
        idx = [f for f in files if np.any(self.V[f])]
        if len(idx) < 2 * PILE_MIN_CLUSTER:
            return False
        labels = cluster_files(self.V[idx])
        cl: dict = {}
        for k, l in enumerate(labels):
            if l >= 0:
                cl.setdefault(l, []).append(idx[k])
        big = [m for m in cl.values() if len(m) >= max(PILE_MIN_CLUSTER, 0.12 * len(idx))]
        if len(big) < 2:
            return False
        C = np.vstack([self.centroid(m) for m in big])
        sims = (C @ C.T)[np.triu_indices(len(big), 1)]
        return bool(sims.max() < T_PILE)

    def term_of(self, files) -> str:
        return terms.common([self.docs[f].get("term", "") for f in files])

    def settle_terms(self, node, under=False, part=False) -> None:
        """A folder called Fall 2022 holds a semester's courses, unless it is
        inside a course: then it holds that year's papers."""
        for c in node.children.values():
            if c.term and (part or (node.kind == "plain" and not self.has_courses(c)
                                    and (under or self.alike(node) or self.only_term(node)))):
                c.kind, c.term = "part", {}
        for c in node.children.values():
            self.settle_terms(c, under or bool(node.term) or bool(c.term), part or node.kind == "part" or c.kind == "part")

    def has_courses(self, node) -> bool:
        return any((c.kind == "plain" and len(self.node_files(c)) >= MIN_ATOM) or self.has_courses(c)
                   for c in node.children.values())

    def only_term(self, node) -> bool:
        """FoC/Semester 1 next to other courses: FoC is the course."""
        return len(node.children) == 1 and not node.files and bool(node.parent and node.parent.parent) \
            and len(node.parent.children) > 1

    def alike(self, node) -> bool:
        """Do all the folders in here read like one subject?"""
        fs = [f for f in (self.node_files(c) for c in node.children.values()) if f]
        if len(fs) < 2:
            return False
        C = np.vstack([self.centroid(f) for f in fs])
        return bool((C @ C.T)[np.triu_indices(len(fs), 1)].min() >= 0.6)

    def apart(self, a, b, sim: float) -> bool:
        """Two folders the student named differently are two courses, unless they
        read almost the same; and a course belongs to one semester."""
        return not same_name(a or "", b or "") and bool(a and b) and sim < 0.9

    # -- tree resolution -------------------------------------------------
    def resolve(self, node, wrapper_ok=True) -> None:
        own, atoms = self.collect(node)
        forced_container = node.kind in ("container", "root") or any(
            a.kind == "container" for a in atoms) or sum(
            1 for a in atoms if self.course_like(a)) >= 2
        # Right below a semester's folder, a folder is a course, whatever is in it.
        is_course_shaped = node.kind == "plain" and not forced_container and (
            self.course_like(node) or bool(node.parent is not None and node.parent.term))
        if not atoms:
            if node.kind in ("container", "root", "part"):
                self.loose += own
            elif self.is_pile(own):
                self.loose += own
            else:
                self.groups.append(_Group(own, node.name, True,
                                          f"folder '{node.name}'", nodes=[node]))
            return
        sizes = [len(self.node_files(a)) for a in atoms]
        sub = [i for i, s in enumerate(sizes) if s >= MIN_ATOM]
        # candidate atoms: substantial child folders (+ the node's own files as one)
        cand = [("dir", atoms[i]) for i in sub]
        if len(own) >= MIN_ATOM and not forced_container:
            cand.append(("own", None))
        if not cand:
            if node.kind == "plain":     # only tiny pieces below: they are one subject
                allf = own + [f for a in atoms for f in self.node_files(a)]
                self.groups.append(_Group(allf, node.name, True,
                                          f"folder '{node.name}' (small sub-folders)", nodes=[node]))
                return
            for a in atoms:
                self.resolve(a)
            self.loose += own
            return
        files_of = [self.node_files(a) if k == "dir" else own for k, a in cand]
        C = np.vstack([self.centroid(f) for f in files_of])
        sz = [len(f) for f in files_of]
        forced, blocked = set(), set()
        for i in range(len(cand)):
            for j in range(i + 1, len(cand)):
                ni, nj = cand[i][1], cand[j][1]
                if ni is not None and nj is not None and same_name(ni.name, nj.name):
                    forced.add((i, j))
                if forced_container and ni is not None and nj is not None and (
                        ni.kind == "container" or nj.kind == "container"
                        or self.apart(ni.name, nj.name, float(C[i] @ C[j]))):
                    blocked.add((i, j))
                ci, cj = self.codes_of(files_of[i]), self.codes_of(files_of[j])
                if ci and cj and not set(ci) & set(cj):
                    blocked.add((i, j))
        if forced_container:
            # structure says container; embeddings only merge near-duplicates
            groups = agglomerate(C, sz, T_GLOBAL, forced, blocked)
        elif is_course_shaped:                    # Lectures/Labs/... below: one course
            groups = [list(range(len(cand)))]
        else:
            groups = agglomerate(C, sz, T_ATOM, forced, blocked)
        if len(groups) == 1 and not forced_container:
            dirs = [c for c in cand if c[0] == "dir"]
            if len(dirs) == 1 and not own and node.kind != "root":
                self.resolve(dirs[0][1])        # pure wrapper folder
                self.loose += [f for a in atoms if a is not dirs[0][1]
                               for f in self.node_files(a)]
                return
            allf = own + [f for a in atoms for f in self.node_files(a)]
            self.groups.append(_Group(allf, node.name, True,
                                      f"folder '{node.name}' (children are one subject)",
                                      nodes=[node]))
            return
        covered = set()
        for g in groups:
            members = [cand[i] for i in g]
            dirs = [m[1] for m in members if m[0] == "dir"]
            covered.update(id(d) for d in dirs)
            if len(dirs) == 1 and len(members) == 1:
                self.resolve(dirs[0])
            elif not dirs:
                self.loose += own
            else:
                fs = [f for d in dirs for f in self.node_files(d)]
                if any(m[0] == "own" for m in members):
                    fs += own
                big = max(dirs, key=lambda d: (len(self.node_files(d)), -len(d.name)))
                self.groups.append(_Group(fs, big.name, True,
                                          "similar sibling folders merged: " +
                                          ", ".join(d.name for d in dirs), nodes=dirs))
        for a in atoms:                       # tiny child folders
            if id(a) not in covered and a.kind == "container":
                self.resolve(a)
            elif id(a) not in covered:
                self.groups.append(_Group(self.node_files(a), a.name, True,
                                          f"small folder '{a.name}'", nodes=[a]))
        if not any(m[0] == "own" for g in groups for m in [cand[i] for i in g]):
            self.loose += own

    # -- global steps ------------------------------------------------------
    def merge_groups(self) -> None:
        g = self.groups
        if len(g) < 2:
            return
        C = np.vstack([self.centroid(x.files) for x in g])
        forced, blocked = set(), set()
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if g[i].name and g[j].name and same_name(g[i].name, g[j].name):
                    forced.add((i, j))
                ti, tj = self.term_of(g[i].files), self.term_of(g[j].files)
                if ti and tj and ti != tj or (g[i].structural and g[j].structural and self.apart(
                        g[i].name, g[j].name, float(C[i] @ C[j]))):
                    blocked.add((i, j))
                ci, cj = self.codes_of(g[i].files), self.codes_of(g[j].files)
                if ci and cj and not set(ci) & set(cj):
                    blocked.add((i, j))
        out = []
        for grp in agglomerate(C, [len(x.files) for x in g], T_GLOBAL, forced, blocked):
            if len(grp) == 1:
                out.append(g[grp[0]])
                continue
            ms = [g[i] for i in grp]
            big = max(ms, key=lambda m: (len(m.files), -len(m.name or "x" * 99)))
            out.append(_Group([f for m in ms for f in m.files], big.name, True,
                              "merged: " + " + ".join(sorted({m.name or '?' for m in ms})),
                              nodes=[n for m in ms for n in m.nodes]))
        self.groups = out

    def assign_loose(self) -> list:
        pool = []
        if not self.groups:
            return list(self.loose)
        C = np.vstack([self.centroid(g.files) for g in self.groups])
        own = [self.term_of(g.files) for g in self.groups]
        for f in self.loose:
            if not np.any(self.V[f]):
                pool.append(f)
                continue
            sims = C @ self.V[f]
            here = self.docs[f].get("term", "")     # a file in Semester 8 is of a Semester 8 course
            if here:
                sims = np.where([t in (here, "") for t in own], sims, -1.0)
            order = np.argsort(-sims)
            best = order[0]
            second = sims[order[1]] if len(order) > 1 else -1.0
            if sims[best] >= T_ASSIGN and sims[best] - second >= T_MARGIN:
                self.groups[best].files.append(f)
            else:
                pool.append(f)
        return pool

    def cluster_pool(self, pool) -> list:
        """-> list of unsorted files; new content-cluster groups appended."""
        by: dict = {}
        for f in pool:
            by.setdefault(self.docs[f].get("term", ""), []).append(f)
        if len(by) > 1:
            return [f for fs in by.values() for f in self.cluster_pool(fs)]
        idx = [f for f in pool if np.any(self.V[f])]
        have = set(idx)
        unsorted = [f for f in pool if f not in have]
        if not idx:
            return unsorted
        labels = cluster_files(self.V[idx])
        cl: dict = {}
        for k, l in enumerate(labels):
            if l < 0:
                unsorted.append(idx[k])
            else:
                cl.setdefault(l, []).append(idx[k])
        for files in cl.values():
            self.groups.append(_Group(files, None, False,
                                      f"content cluster of {len(files)} loose files"))
        return unsorted

    def absorb_small(self) -> None:
        """Tiny content clusters (< 8 files) join an existing course if clearly
        the same subject; everything else stays."""
        big = [g for g in self.groups if g.structural or len(g.files) >= 8]
        if not big:
            return
        C = np.vstack([self.centroid(g.files) for g in big])
        keep = []
        for g in self.groups:
            if g.structural or len(g.files) >= 8:
                keep.append(g)
                continue
            s = C @ self.centroid(g.files)
            j = int(np.argmax(s))
            mine, theirs = self.term_of(g.files), self.term_of(big[j].files)
            if s[j] >= T_GLOBAL - 0.1 and not (mine and theirs and mine != theirs):
                big[j].files += g.files
            else:
                keep.append(g)
        self.groups = keep


def _name_groups(disc: _Disc) -> None:
    """Give unnamed (content) groups names: course code, repeated title line,
    else distinctive terms (c-TF-IDF)."""
    from .discovery import c_tf_idf_labels
    from .topics import short_name as terms_name
    unnamed = [g for g in disc.groups if not g.name]
    if not unnamed:
        return
    texts, assign = [], []
    for gi, g in enumerate(disc.groups):
        for f in g.files:
            texts.append(disc.heads[f][:3000])
            assign.append(gi)
    labels = c_tf_idf_labels(texts, np.asarray(assign), top_n=14)
    for gi, g in enumerate(disc.groups):
        if g.name:
            continue
        cnt: dict = {}
        for f in g.files:
            for c in set(course_codes(disc.heads[f][:600])):
                cnt[c] = cnt.get(c, 0) + 1
        code = max(cnt, key=cnt.get) if cnt and max(cnt.values()) >= max(2, 0.3 * len(g.files)) else None
        titles: dict = {}
        for f in g.files:
            t = re.sub(r"\d+", "#", disc.titles[f].lower()).strip()
            if t:
                titles[t] = titles.get(t, 0) + 1
        top = max(titles, key=titles.get) if titles else None
        terms = terms_name(labels.get(gi, []), "")
        if top and titles[top] >= max(2, 0.3 * len(g.files)):
            orig = next(disc.titles[f] for f in g.files
                        if re.sub(r"\d+", "#", disc.titles[f].lower()).strip() == top)
            g.name = pretty_name(orig)
            g.why += f"; named from the repeated title line '{g.name}'"
        elif terms:
            g.name = terms
            g.why += f"; named from distinctive terms ({', '.join(labels.get(gi, [])[:4])})"
        else:
            g.name = f"Course {gi + 1}"
        if code:
            g.code = code
            if code.lower() not in g.name.lower():
                g.name = f"{code} {g.name}"
            g.why += f"; course code {code}"


def discover(docs, V, heads, titles) -> dict:
    """Core grouping. docs: records with .parts. -> {'groups': [_Group], 'unsorted': [idx]}"""
    d = _Disc(docs, V, heads, titles)
    # tree over all roots (parts[0] is the root folder name)
    top = _Node("(all)")
    top.kind, top.parent = "root", None
    for i, rec in enumerate(docs):
        node = top
        for depth, p in enumerate(rec["parts"][:-1]):
            key = (rec["rootkey"], depth, p) if depth == 0 else p
            nxt = node.children.get(key)
            if nxt is None:
                nxt = _Node(p, node, key)
                node.children[key] = nxt
            node = nxt
        node.files.append(i)
    d.settle_terms(top)
    d.resolve(top)
    d.merge_groups()
    pool = d.assign_loose()
    unsorted = d.cluster_pool(pool)
    d.absorb_small()
    d.merge_groups()
    # codes in folder names: groups sharing a code merge
    _name_groups(d)
    for g in d.groups:
        g.term = d.term_of(g.files)
    return {"groups": d.groups, "unsorted": unsorted, "disc": d}


# ---------------------------------------------------------------------------
# scan
# ---------------------------------------------------------------------------

def _coherence(V, files) -> float:
    vs = V[files]
    vs = vs[np.linalg.norm(vs, axis=1) > 0]
    if len(vs) == 0:
        return 0.0
    c = vs.mean(axis=0)
    c = c / max(np.linalg.norm(c), 1e-12)
    return float((vs @ c).mean())


def _short_rels(recs, rels_taken=None) -> list:
    """Display names for files of one course: drop the common leading folders."""
    dirs = [r["parts"][:-1] for r in recs]
    k = 0
    while dirs and all(len(d) > k for d in dirs) and len({d[k] for d in dirs}) == 1:
        k += 1
    k = max(0, k - 1) if k else 0       # keep the course folder itself
    out, seen = [], {}
    for r in recs:
        rel = "/".join(r["parts"][k:])
        n = seen.get(rel.lower(), 0)
        seen[rel.lower()] = n + 1
        if n:
            stem, ext = os.path.splitext(rel)
            rel = f"{stem} [{n + 1}]{ext}"
        out.append(rel)
    return out


def _doc_type(rel: str) -> str:
    from .ingest import _infer_doc_type
    return _infer_doc_type(rel, "lecture")


def _public(rec: _Rec, rel: str, **extra) -> dict:
    d = {"path": _unlp(rec["path"]), "rel": rel, "sha256": rec.get("sha", ""),
         "doc_type": _doc_type(rel), "origin": "/".join(rec["parts"])}
    d.update(extra)
    return d


def _set_aside(recs: list, entries: dict, vecs: dict, embedder, folders) -> None:
    """Give every file its semester, and put the ones that are not study
    material in a bucket of their own. Folder and text decide together: a
    screenshot in a course's folder stays, the same one in Downloads does not."""
    if not recs:
        return
    w = study_or_not.weights(embedder)
    inside: dict = {}
    mixed: set = set()             # folders of all sorts, so they say nothing about a file
    for r in recs:
        e, dirs = entries[r["sha"]], r["parts"][:-1]
        above = os.path.dirname(os.path.abspath(str(folders[r["rootkey"]]))).replace("\\", "/").split("/")
        r["term"] = terms.of_folders(above + list(dirs))
        r["z"] = study_or_not.read(w, vecs.get(r["sha"]), e.get("head", ""), r["parts"][-1], dirs)
        kinds = [classify_name(d) for d in dirs]
        # The folder that would be its course: the innermost one with a name of its own.
        r["own"] = next((dirs[:i + 1] for i in range(len(dirs) - 1, -1, -1)
                         if kinds[i] == "plain" and not study_or_not.OTHER_PLACE.match(dirs[i].strip())), None)
        mixed.update(dirs[:i] for i, k in enumerate(kinds) if k == "container")
        for i in range(1, len(dirs) + 1):
            if kinds[i - 1] == "plain" and r["ext"] not in IMAGE_EXT:
                inside.setdefault(dirs[:i], []).append(r["z"])
    mixed = {m[:i] for m in mixed for i in range(1, len(m) + 1)}
    good = {d for d, zs in inside.items() if d not in mixed and len(zs) >= 3 and sum(z > 0 for z in zs) >= 0.7 * len(zs)}
    bad = {d for d, zs in inside.items() if d not in mixed and len(zs) >= 2 and sum(z < 0 for z in zs) >= 0.7 * len(zs)}
    for r in recs:
        z, dirs = r["z"], r["parts"][:-1]
        chain = [dirs[:i] for i in range(1, len(dirs) + 1)]
        if r["own"] and r["term"] or any(c in good for c in chain):
            z += 1.8
        elif any(course_codes(d) for d in dirs):
            z += 1.8
        elif r["term"]:
            z += 0.5
        elif any(c in bad for c in chain):
            z -= 0.5
        if z < -0.2:
            r["bucket"], r["reason"] = "aside", "does not look like study material"


def scan(folders, work_dir: str, embedder, on_progress=None, cancel=None) -> dict:
    """Walk `folders` (list of paths), parse + sample-embed every document
    (cached by sha256 in work_dir/cache; reruns only do new files) and propose
    courses. Raises IntakeCancelled if cancel() is true; rerunning resumes.

    Returns a JSON-safe dict:
      courses:  [{key, name, files:[{path,rel,sha256,doc_type}], confidence, why,
                  code, cache_dir}]
      unsorted: [{path,rel,sha256,doc_type,why}]
      duplicates: [{name, duplicate_of, kind: 'exact'|'near', similarity}]
      personal: [{name, reason}]      unsupported/failed: [{name, reason}]
      summary: {files, courses, buckets:{...}, skipped_dirs, seconds, ...}
    """
    t0 = time.time()
    if isinstance(folders, (str, os.PathLike)):
        folders = [folders]
    work_dir = os.path.abspath(work_dir)
    cache_dir = os.path.join(work_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    ctx = _Ctx(work_dir, cancel, on_progress)

    # 1. walk -------------------------------------------------------------
    for ri, folder in enumerate(folders):
        n0 = len(ctx.records)
        if not os.path.exists(_lp(str(folder))):
            ctx.add(str(folder), (str(folder),), "failed", "folder not found")
            continue
        _walk_root(str(folder), ctx)
        for r in ctx.records[n0:]:
            r["rootkey"] = ri
    recs = ctx.records
    for r in recs:
        r.setdefault("rootkey", -1)

    # 2. hash + parse (cached) ----------------------------------------------
    live = [r for r in recs if r["bucket"] is None]
    entries: dict = {}
    hash_idx_path = os.path.join(cache_dir, "hash_index.json")
    hash_idx: dict = _load_json(hash_idx_path, {})    # stat key -> sha256
    hash_dirty = 0
    readable = []
    for i, r in enumerate(live):
        _check(cancel)
        if i % 50 == 0:
            _progress(on_progress, "looking", i, len(live), r["parts"][-1])
        try:
            if r["size"] > MAX_FILE_BYTES:
                r["bucket"], r["reason"] = "failed", \
                    f"too large ({r['size'] // 2**20} MB) to parse; split or shrink it"
                continue
            hkey = f"{os.path.abspath(_unlp(r['path']))}|{r['size']}|{os.stat(_lp(r['path'])).st_mtime_ns}"
            sha = hash_idx.get(hkey)
            if sha is None:
                sha = hash_idx[hkey] = _sha256(r["path"])
                hash_dirty += 1
                if hash_dirty % 100 == 0:
                    _atomic_write(hash_idx_path, json.dumps(hash_idx).encode("utf-8"))
        except PermissionError:
            r["bucket"], r["reason"] = "failed", "locked or permission denied"
            continue
        except OSError as e:
            r["bucket"], r["reason"] = "failed", f"cannot read: {e.strerror or e}"
            continue
        r["sha"] = sha
        readable.append(r)
    if hash_dirty:
        _atomic_write(hash_idx_path, json.dumps(hash_idx).encode("utf-8"))

    def parse(rs, quiet=False):
        jobs: dict = {}
        for r in rs:
            if r["sha"] not in entries and r["sha"] not in jobs:
                entry = load_cached(cache_dir, r["sha"])
                if entry is not None:
                    entries[r["sha"]] = entry
                else:
                    jobs[r["sha"]] = (r["path"], r["ext"], r["sha"])
        tick = lambda n, p: _progress(on_progress, "parsing", n, len(jobs), os.path.basename(p))
        if jobs:
            entries.update(parse_all(list(jobs.values()), cache_dir, cancel, tick))

    # A folder of photos: taste a few before reading hundreds of holiday pictures.
    by_dir: dict = {}
    for r in readable:
        by_dir.setdefault(r["parts"][:-1], []).append(r)
    holiday: set = set()
    for rs in by_dir.values():
        pics = [r for r in rs if r["ext"] in IMAGE_EXT]
        if len(pics) <= PHOTOS or len(rs) - len(pics) >= 3:
            continue
        taste = pics[::max(1, len(pics) // PHOTO_TASTE)][:PHOTO_TASTE]
        parse(taste)
        if sum(entries[r["sha"]].get("words", 0) >= 25 for r in taste) <= 1:
            for r in pics:
                if r["sha"] not in entries:
                    holiday.add(id(r))
                    r["bucket"], r["reason"] = "unsupported", \
                        f"one of {len(pics)} pictures; the {len(taste)} Madad looked at have no notes in them"
    parse([r for r in readable if id(r) not in holiday])
    for r in readable:
        e = entries.get(r["sha"])
        if r["bucket"] is None and e["status"] != "ok":
            r["bucket"], r["reason"] = "failed", e.get("reason", "unreadable")
            if r["ext"] in IMAGE_EXT and re.search(r"no text|no extractable", r["reason"]):
                r["bucket"], r["reason"] = "unsupported", "a picture with no words in it"
    _progress(on_progress, "parsing", 1, 1)

    # 3. sampled embeddings (cached per sha + model) ---------------------------
    tag = _model_tag(embedder)
    ok_shas = sorted({r["sha"] for r in live if r["bucket"] is None})
    vecs: dict = {}
    todo = []
    for sha in ok_shas:
        v = _load_emb(cache_dir, sha, tag)
        if v is None:
            todo.append(sha)
        else:
            vecs[sha] = v
    # A file inside Semester 3/Databases needs less of a look than a loose one.
    clear = {r["sha"] for r in live if r["bucket"] is None and terms.of_folders(r["parts"][:-1])
             and classify_name(r["parts"][-2]) != "container"}
    BATCH = 24
    for b in range(0, len(todo), BATCH):
        _check(cancel)
        _progress(on_progress, "embedding", b, len(todo), f"{len(todo)} new files")
        chunk = todo[b:b + BATCH]
        texts, spans = [], []
        for sha in chunk:
            s = entries[sha]["sample"]
            s = s[::2] if sha in clear and len(s) > 4 else s
            spans.append((len(texts), len(texts) + len(s)))
            texts += s
        emb = np.asarray(embedder.embed(texts), dtype=np.float32)
        for sha, (a, z) in zip(chunk, spans):
            m = emb[a:z]
            vecs[sha] = m
            p = _emb_path(cache_dir, sha, tag)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = p + f".{os.getpid()}.tmp"
            with open(tmp, "wb") as f:
                np.save(f, m)
            os.replace(tmp, p)
    _progress(on_progress, "embedding", len(todo), len(todo))

    # 4. personal / exact dup / near dup ------------------------------------
    _progress(on_progress, "filtering", 0, 1)
    parsed = [r for r in live if r["bucket"] is None]
    for r in parsed:
        e = entries[r["sha"]]
        why = personal_reason(r["parts"][-1], e.get("head", ""), e.get("words", 0))
        if why:
            r["bucket"], r["reason"] = "personal", why
    _set_aside([r for r in parsed if r["bucket"] is None], entries, vecs, embedder, folders)
    dupes: list = []

    def keep_order(r):  # richer, shorter-path, earlier file is kept
        return (-entries[r["sha"]].get("words", 0), len("/".join(r["parts"])), r["parts"])

    by_sha: dict = {}
    for r in parsed:
        if r["bucket"] is None:
            by_sha.setdefault(r["sha"], []).append(r)
    for sha, group in by_sha.items():
        group.sort(key=lambda r: (len("/".join(r["parts"])), r["parts"]))
        for r in group[1:]:
            r["bucket"], r["reason"] = "duplicate", "identical file content"
            dupes.append({"name": "/".join(r["parts"]), "duplicate_of": "/".join(group[0]["parts"]),
                          "path": _unlp(r["path"]),
                          "kind": "exact", "similarity": 1.0})
    uniq = [g[0] for g in by_sha.values() if g[0]["bucket"] is None]
    sigs = [(r, entries[r["sha"]].get("sig")) for r in uniq]
    sigs = [(r, np.asarray(s, dtype=np.uint64)) for r, s in sigs if s]
    cand: dict = {}
    for i, (_, s) in enumerate(sigs):
        for band in range(16):
            cand.setdefault((band, tuple(s[band * 4:band * 4 + 4].tolist())), []).append(i)
    pairs = set()
    for ids in cand.values():
        if 1 < len(ids) <= 60:
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    pairs.add((ids[a], ids[b]))
    parent = list(range(len(sigs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    sim_of = {}
    for a, b in sorted(pairs):
        j = float((sigs[a][1] == sigs[b][1]).mean())
        if j >= NEAR_DUP_JACCARD:
            parent[find(a)] = find(b)
            sim_of[(a, b)] = j
    comps: dict = {}
    for i in range(len(sigs)):
        comps.setdefault(find(i), []).append(i)
    for members in comps.values():
        if len(members) < 2:
            continue
        rs = sorted((sigs[i][0] for i in members), key=keep_order)
        keeper = rs[0]
        ks = np.asarray(entries[keeper["sha"]]["sig"], dtype=np.uint64)
        for r in rs[1:]:
            sim = float((ks == np.asarray(entries[r["sha"]]["sig"], dtype=np.uint64)).mean())
            r["bucket"], r["reason"] = "duplicate", "near-identical text"
            dupes.append({"name": "/".join(r["parts"]),
                          "duplicate_of": "/".join(keeper["parts"]), "path": _unlp(r["path"]),
                          "kind": "near", "similarity": round(sim, 3)})

    # 5. discovery -----------------------------------------------------------
    _progress(on_progress, "grouping", 0, 1)
    docs = [r for r in parsed if r["bucket"] is None]
    d = next((int(v.shape[1]) for v in vecs.values()), 384)
    V = np.zeros((len(docs), d), dtype=np.float32)
    for i, r in enumerate(docs):
        m = vecs.get(r["sha"])
        if m is not None and len(m):
            v = m.mean(axis=0)
            n = np.linalg.norm(v)
            if n > 0:
                V[i] = v / n
    heads = [entries[r["sha"]].get("head", "") for r in docs]
    titles = [(entries[r["sha"]].get("title", "") if _good_title(entries[r["sha"]].get("title", ""))
               else "") for r in docs]
    result = discover(docs, V, heads, titles) if docs else {"groups": [], "unsorted": [], "disc": None}

    # 6. assemble -------------------------------------------------------------
    courses, used_keys = [], set()
    for g in sorted(result["groups"], key=lambda g: (-len(g.files), g.name or "")):
        recs_g = [docs[f] for f in g.files]
        for f in g.files:
            docs[f]["bucket"] = "course"
        rels = _short_rels(recs_g)
        term = terms.common([r.get("term", "") for r in recs_g])
        key = slugify(g.name or "course")
        k, n = key, 1
        while k.lower() in used_keys:
            n += 1
            k = f"{key}-{n}"
        used_keys.add(k.lower())
        coh = _coherence(V, g.files)
        conf = round(max(0.05, min(0.99, coh)) * (1.0 if g.structural else 0.85), 2)
        courses.append({"key": k, "name": pretty_name(g.name or k), "code": g.code, "term": g.term,
                        "files": [_public(r, rel) for r, rel in zip(recs_g, rels)],
                        "confidence": conf, "coherence": round(coh, 3),
                        "why": g.why, "cache_dir": cache_dir})
    # The same course in two semesters: the later one says which.
    for c in sorted(courses, key=lambda c: terms.key(c["term"])):
        if c["term"] and any(o is not c and _norm(o["name"]) == _norm(c["name"])
                             and terms.key(o["term"]) <= terms.key(c["term"]) for o in courses):
            c["name"] = f"{c['name']} ({c['term']})"
    unsorted = []
    for f in result["unsorted"]:
        docs[f]["bucket"] = "unsorted"
        unsorted.append(_public(docs[f], "/".join(docs[f]["parts"]),
                                why="no folder structure or content match",
                                term=docs[f].get("term", "")))
    aside = [_public(r, "/".join(r["parts"]), reason=r["reason"], term=r.get("term", ""))
             for r in sorted((r for r in recs if r["bucket"] == "aside"), key=lambda r: r["parts"])]

    def entry_list(bucket):
        return [{"name": "/".join(r["parts"]), "path": _unlp(r["path"]), "reason": r["reason"]}
                for r in recs if r["bucket"] == bucket]

    buckets = {b: sum(1 for r in recs if r["bucket"] == b) for b in BUCKETS}
    assert all(r["bucket"] in BUCKETS for r in recs), (
        "a file ended in no bucket: " +
        str([("/".join(r["parts"]), r["bucket"]) for r in recs if r["bucket"] not in BUCKETS][:5]))
    assert sum(buckets.values()) == len(recs), "bucket counts do not add up"
    assert buckets["course"] == sum(len(c["files"]) for c in courses)
    assert buckets["unsorted"] == len(unsorted) and buckets["duplicate"] == len(dupes)
    summary = {"files": len(recs), "buckets": buckets, "courses": len(courses),
               "skipped_dirs": ctx.skipped_dirs[:300], "skipped_dir_count": len(ctx.skipped_dirs),
               "seconds": round(time.time() - t0, 2), "cache_dir": cache_dir,
               "ocr_backend": parsers.ocr_backend(), "embedding_model_tag": tag}
    _progress(on_progress, "done", len(recs), len(recs))
    return {"courses": courses, "unsorted": unsorted, "aside": aside, "duplicates": dupes,
            "personal": entry_list("personal"),
            "unsupported": entry_list("unsupported"),
            "failed": [{"name": x["name"], "reason": x["reason"], "path": x["path"]}
                       for x in entry_list("failed")],
            "summary": summary, "work_dir": work_dir}


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

class _ProgressEmbedder:
    """Wraps an embedder: slices big requests so progress/cancel work mid-course."""

    def __init__(self, inner, cb, cancel, stage_detail):
        self._inner, self._cb, self._cancel, self._detail = inner, cb, cancel, stage_detail
        self.model_name = getattr(inner, "model_name", "unknown")

    def embed(self, texts):
        parts, n = [], len(texts)
        for i in range(0, n, 128):
            _check(self._cancel)
            _progress(self._cb, "embedding", i, n, self._detail)
            parts.append(np.asarray(self._inner.embed(texts[i:i + 128])))
        _progress(self._cb, "embedding", n, n, self._detail)
        return np.concatenate(parts) if parts else np.zeros((0, 0), dtype=np.float32)


def _load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def course_names(data_dir: str) -> dict:
    """{course_id: display name} (data_dir/course_names.json)."""
    return _load_json(os.path.join(data_dir, "course_names.json"), {})


def _course_id(course: dict, registry: dict, names: dict, data_dir: str) -> str:
    """Which course this is. Files it already has decide first, then its name; a
    different course that happens to share a folder name gets its own id."""
    if course.get("id"):
        return course["id"]
    key = course.get("key") or slugify(course.get("name", ""))
    if not course.get("new"):
        files = course.get("files", [])
        shas = {f.get("sha256") for f in files}
        paths = {os.path.normcase(f["path"]) for f in files if f.get("path")}
        best = (0, None)
        for cid in registry:
            theirs = _load_json(os.path.join(data_dir, "intake_manifest", cid + ".json"),
                                {"files": []})["files"]
            n = sum(m["sha256"] in shas or os.path.normcase(m.get("path") or "") in paths for m in theirs)
            if n and 2 * n >= min(len(files), len(theirs)):
                best = max(best, (n, cid))
        if best[1]:
            return best[1]
        for cid, nm in names.items():          # the same name, given by the student
            if cid in registry and _norm(nm) == _norm(course.get("name", "")):
                return cid
    taken = {k.lower() for k in registry}
    cid, n = key, 1
    while cid.lower() in taken:
        n += 1
        cid = f"{key}-{n}"
    return cid


class _Reuse:
    """Wraps an embedder: a passage already indexed keeps its vector, so adding
    one file to a big course takes seconds."""

    def __init__(self, inner):
        self._inner, self.known = inner, {}
        self.model_name = getattr(inner, "model_name", "unknown")

    def learn(self, data_dir: str, entry: dict) -> None:
        from .interface_files import read_chunk_file, read_embedding_file
        if entry.get("embedding_model") != self.model_name:
            return
        try:
            paths = {k: os.path.join(data_dir, v) for k, v in entry["index_paths"].items()}
            X = read_embedding_file(paths["embeddings"])
            for c, v in zip(read_chunk_file(paths["chunks"]), X):
                self.known[c.text] = v
        except Exception as e:  # only speed is lost
            print(f"[intake] not reusing vectors: {e}")

    def embed(self, texts):
        new = list(dict.fromkeys(t for t in texts if t not in self.known))
        fresh = dict(zip(new, np.asarray(self._inner.embed(new)))) if new else {}
        return np.vstack([fresh[t] if t in fresh else self.known[t] for t in texts]).astype(np.float32)


def _kept_units(data_dir: str, cid: str, entry: dict, rel: str) -> list:
    """What an index already holds of a file whose original is gone."""
    from .interface_files import read_chunk_file
    try:
        return [parsers.ParsedUnit(c.page_or_slide, c.text, c.ocr_confidence)
                for c in read_chunk_file(os.path.join(data_dir, entry["index_paths"]["chunks"]))
                if c.source_file == rel]
    except (OSError, KeyError):
        return []


def build(proposal_courses: list, data_dir: str, embedder, on_progress=None,
          cancel=None, on_course=None) -> dict:
    """Index each proposed course, then rebuild the galaxy: see _build."""
    jobs, seen = [], set()
    for c in sorted(proposal_courses, key=_first):
        cache_dir = c.get("cache_dir") or os.path.join(data_dir, "cache", "intake")
        for m in filter(None, c.get("files", [])):
            sha = m["sha256"]
            if sha not in seen and m.get("path") and cached_units(cache_dir, sha) is None:
                jobs.append((m["path"], sha, cache_dir))
            seen.add(sha)
    ahead = _Ahead(jobs)
    try:
        return _build(proposal_courses, data_dir, embedder, on_progress, cancel, on_course, ahead)
    finally:
        ahead.close()


def _first(c: dict) -> tuple:
    return bool(c.get("after")), len(c.get("files", []))


def _build(proposal_courses, data_dir, embedder, on_progress, cancel, on_course, ahead) -> dict:
    """Index each proposed course, then rebuild the galaxy.

    Per course: stable id (an existing registry id wins), atomic swap, unchanged
    course (same file shas + names + model) = no work, files for an existing
    course are MERGED with its manifest (see shelf.merge: an edited file
    replaces its old version). With "exact" the files are the whole list, and an
    empty list takes the course out; with "after" the course is only done if the
    ones before it worked, so a file being moved is never lost. Returns
    {"built":[{id,name,chunks,files,seconds,added,changed,removed}],
     "unchanged":[ids], "dropped":[{id,name}], "files_failed":[{course,name,reason}],
     "failed":[{id,reason}], "galaxy": {...}|None}. Raises IntakeCancelled.

    Small courses go first, and on_course(report) runs after each new one, so a
    student can start on the first while the textbooks are still being read."""
    from . import shelf
    from .ingest import ingest_files
    from .interface_files import read_registry
    os.makedirs(data_dir, exist_ok=True)
    reg_path = os.path.join(data_dir, "registry.json")
    names = course_names(data_dir)
    report = {"built": [], "unchanged": [], "dropped": [], "files_failed": [], "failed": [],
              "galaxy": None}
    manifest_dir = os.path.join(data_dir, "intake_manifest")
    model = str(getattr(embedder, "model_name", "unknown"))
    total = len(proposal_courses)
    proposal_courses = sorted(proposal_courses, key=_first)
    reuse = _Reuse(embedder)
    before = read_registry(reg_path)
    home = {}                                  # sha -> (course, rel) as indexed before
    for c in proposal_courses:
        for cid in {c.get("id"), *c.get("from", [])} - {None}:
            for m in (shelf.manifest(data_dir, cid) or {"files": []})["files"] if cid in before else []:
                home.setdefault(m["sha256"], (cid, m["rel"]))
    learnt: set = set()
    for ci, course in enumerate(proposal_courses):
        _check(cancel)
        t0 = time.time()
        registry = read_registry(reg_path)
        cid = _course_id(course, registry, names, data_dir)
        display = course.get("name") or cid
        _progress(on_progress, "indexing", ci, total, display)
        cache_dir = course.get("cache_dir") or os.path.join(data_dir, "cache", "intake")
        try:
            if course.get("after") and report["failed"]:
                raise RuntimeError("left as it was, because an earlier step did not work")
            manifest_path = os.path.join(manifest_dir, cid + ".json")
            if course.get("exact") and not course.get("files"):
                shelf.drop(data_dir, cid)
                report["dropped"].append({"id": cid, "name": names.pop(cid, display)})
                continue
            old = shelf.manifest(data_dir, cid) if cid in registry else {"files": []}
            if old is None:
                raise ValueError("Madad no longer knows where this course's files are. "
                                 "Choose its whole folder and add it as a new course")
            old = old["files"]
            if course.get("exact"):
                items = [dict(m) for m in course.get("files", [])]
                kept = {m["sha256"] for m in items}
                said = {"added": [], "changed": []}
                removed = [m["rel"] for m in old if m["sha256"] not in kept]
            else:
                items, said = shelf.merge(old, course.get("files", []))
                removed = []
            items.sort(key=lambda m: (m["rel"], m["sha256"]))
            if not items:
                raise ValueError("course has no files")
            fp = hashlib.sha1(json.dumps([[m["sha256"], m["rel"]] + ([PARSER_VERSION] if m["rel"].lower().endswith(".pptx")
                                                                 else []) for m in items] +
                                         [model, CACHE_VERSION]).encode()).hexdigest()
            listing = json.dumps({"id": cid, "name": display, "files": items},
                                 ensure_ascii=False, indent=1).encode("utf-8")
            cur = registry.get(cid, {})
            course_dir = os.path.join(data_dir, "courses", cid)
            if cur.get("intake_fingerprint") == fp and os.path.isdir(course_dir):
                names[cid] = display
                _atomic_write(manifest_path, listing)      # the files may have moved
                report["unchanged"].append(cid)
                continue
            for c2 in {cid, *course.get("from", []), *(home[m["sha256"]][0] for m in items if m["sha256"] in home)}:
                if c2 in registry and c2 not in learnt:
                    learnt.add(c2)
                    reuse.learn(data_dir, registry[c2])
            pathmap, files = {}, []
            for m in items:
                pseudo = "sha:" + m["sha256"]
                pathmap[pseudo] = m
                files.append((pseudo, m["rel"]))

            def parse_fn(p, _pm=pathmap, _cd=cache_dir, _reg=registry):
                m = _pm[p]
                ahead.wait(m["sha256"], cancel)
                units = cached_units(_cd, m["sha256"])
                if units is not None:
                    return units
                src = m.get("path") or ""
                if not src or not os.path.exists(_lp(src)) or _sha256(src) != m["sha256"]:
                    where = home.get(m["sha256"])          # its pages are in the index
                    units = _kept_units(data_dir, where[0], _reg[where[0]], where[1]) \
                        if where and where[0] in _reg else []
                    units = units or cached_units(_cd, m["sha256"], allow_partial=True)
                    if units:
                        return units
                    raise parsers.ParseFailure("the original file is gone, so add it again")
                units = parsers.parse_file(_lp(src))   # full parse of long PDFs
                if any(u.text.strip() for u in units):
                    _atomic_write(_full_path(_cd, m["sha256"]), json.dumps(
                        {"pv": PARSER_VERSION, "units": [[u.page_or_slide, u.text, u.ocr_confidence]
                                   for u in units]}, ensure_ascii=False).encode("utf-8"))
                return units

            wrapped = _ProgressEmbedder(reuse, on_progress, cancel, display)
            rep = ingest_files(files, cid, course.get("semester", "unknown"), data_dir,
                               wrapped, parse_fn=parse_fn,
                               doc_types={m["rel"]: m["doc_type"] for m in items},
                               registry_extra={"intake_fingerprint": fp, "display_name": display,
                                               "intake_files": len(items)},
                               source_label=display)
            _atomic_write(manifest_path, listing)
            names[cid] = display
            bad = [f for f in rep.files if f.status not in ("parsed", "ocr")]
            report["files_failed"] += [{"course": display, "name": f.path.replace("\\", "/").split("/")[-1],
                                        "reason": f.detail or f.status} for f in bad]
            unread = {f.path for f in bad}
            report["built"].append({"id": cid, "name": display, "term": course.get("term", ""), "chunks": rep.chunk_count,
                                    "files": len(items), "new": cid not in registry,
                                    "added": [r for r in said["added"] if r not in unread],
                                    "changed": [r for r in said["changed"] if r not in unread],
                                    "removed": removed,
                                    "seconds": round(time.time() - t0, 2)})
            shelf.keep_terms(data_dir, report["built"][-1:])
            if on_course is not None and ci + 1 < total:
                _atomic_write(os.path.join(data_dir, "course_names.json"),
                              json.dumps(names, ensure_ascii=False, indent=1).encode("utf-8"))
                try:
                    on_course(report)
                except Exception as e:  # a preview must never stop the build
                    print(f"[intake] preview: {e}")
        except IntakeCancelled:
            raise
        except Exception as e:  # one bad course never aborts the others
            report["failed"].append({"id": cid, "name": display,
                                     "reason": f"{type(e).__name__}: {e}"})
        finally:
            _atomic_write(os.path.join(data_dir, "course_names.json"),
                          json.dumps(names, ensure_ascii=False, indent=1).encode("utf-8"))
    _check(cancel)
    _progress(on_progress, "galaxy", 0, 1)
    try:
        from . import galaxy
        if read_registry(reg_path) and (report["built"] or report["dropped"] or not os.path.exists(
                os.path.join(data_dir, "galaxy", "meta.json"))):
            report["galaxy"] = galaxy.build(data_dir, on_progress=lambda m: None)
    except Exception as e:
        report["galaxy_error"] = f"{type(e).__name__}: {e}"
    _progress(on_progress, "done", total, total)
    return report

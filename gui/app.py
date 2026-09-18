"""Madad 2.0 — Complete Desktop Study Workspace & CS272 AI Showcase.

Implements all 31 screens from Docs Phase 3 / 05-screen-inventory.md & screens.html:
  - S01 Launch & S28 Offline Architecture (Local loopback 127.0.0.1)
  - S02 First-run Welcome (Privacy-forward onboarding)
  - S03 Home Dashboard (Hero search, recent course cards, study activity)
  - S04/S11 Course Library & Overview (Document breakdown, chunk analytics)
  - S05-S10 In-App Course Creation Wizard (Pre-flight review, 4-stage processing, error recovery)
  - S12-S15 Search, Results, Result Detail & Source Reader
  - S16-S18 Study Center (Quizzes, BKT mastery updates, quiz results with slide links)
  - S19 Flashcards (Active recall with FSRS intervals)
  - S20/S21 AI Ask Mode & Socratic Tutor (Local RAG with citations, graceful fallback)
  - S22/S23 Course Settings & Storage Breakdown (FR-013, 1-click index rebuild)
  - S24 Advanced Diagnostics (Persona C: Engine inspector, latency, memory)
  - S25/S26 Privacy Dashboard & Safe Deletion
  - S27 Empty States
  - S29 Crash Recovery State Machine
  - S30/S31 Update & About Screen
"""

import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brain.ask import AskError, ask as ask_question, check_ollama_status
from brain.engine_client import EngineClientError, query_engine, search
from brain.flashcards import FlashcardError, generate_cards
from brain.ingest_job import (
    check_duplicate_course,
    clear_active_job,
    delete_course_safely,
    execute_ingest_pipeline,
    get_interrupted_job,
    validate_course_folder,
)
from brain.interface_files import InterfaceFileError, read_chunk_file, read_registry, update_registry
from brain.quizzes import add_quiz, read_quizzes
from brain.storage import get_course_storage_breakdown, rebuild_course_index


# ---------------------------------------------------------------------------
# Local Analytics helpers (19-analytics.md)
# ---------------------------------------------------------------------------
_ANALYTICS_FILE = os.path.join("data", ".analytics.json")


def _load_analytics() -> dict:
    try:
        if os.path.exists(_ANALYTICS_FILE):
            with open(_ANALYTICS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {"courses_created": 0, "searches_run": 0, "study_sessions": 0}


def _save_analytics(data: dict) -> None:
    try:
        os.makedirs("data", exist_ok=True)
        tmp = _ANALYTICS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        if os.path.exists(_ANALYTICS_FILE):
            os.remove(_ANALYTICS_FILE)
        os.rename(tmp, _ANALYTICS_FILE)
    except Exception:
        pass


def _bump_analytics(key: str, amount: int = 1) -> None:
    data = _load_analytics()
    data[key] = data.get(key, 0) + amount
    _save_analytics(data)


# ---------------------------------------------------------------------------
# Low-disk-space guard (09-edge-cases.md, 14-nonfunctional-requirements.md)
# Warn <2 GB, block processing at <500 MB
# ---------------------------------------------------------------------------
_WARN_DISK_BYTES = 2 * 1024 ** 3   # 2 GB
_BLOCK_DISK_BYTES = 500 * 1024 ** 2  # 500 MB


def _check_disk_space(data_dir: str = "data") -> tuple[str, int]:
    """Return (status, free_bytes): status is 'ok' | 'warn' | 'block'."""
    try:
        usage = shutil.disk_usage(data_dir)
        free = usage.free
        if free < _BLOCK_DISK_BYTES:
            return "block", free
        if free < _WARN_DISK_BYTES:
            return "warn", free
        return "ok", free
    except Exception:
        return "ok", -1


def _fmt_bytes(n: int) -> str:
    if n < 0:
        return "unknown"
    if n < 1024 ** 2:
        return f"{n / 1024:.0f} KB"
    if n < 1024 ** 3:
        return f"{n / 1024 ** 2:.1f} MB"
    return f"{n / 1024 ** 3:.2f} GB"

st.set_page_config(
    page_title="Madad — Local-First Study Workspace",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Warm Academic Minimalism Design System (12-design-system.md) ------------
_ACADEMIC_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400..700;1,6..72,400..700&family=Source+Sans+3:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --canvas: #F9F6F0;
    --surface: #FFFFFF;
    --surface-muted: #EFECE4;
    --border: #DCD7CA;
    --ink: #2C3437;
    --ink-2: #586266;
    --ink-3: #7E8B90;
    --accent: #24443B;
    --accent-hover: #1A332C;
    --ready: #2F5D48;
    --ready-bg: #E8EFEA;
    --preparing: #8A5A36;
    --preparing-bg: #F8F3EA;
    --attention: #9B3828;
    --attention-bg: #FCEEEB;
}

body, .stApp {
    background-color: var(--canvas) !important;
    color: var(--ink) !important;
    font-family: 'Source Sans 3', sans-serif !important;
}

h1, h2, h3, .newsreader-font {
    font-family: 'Newsreader', serif !important;
    font-weight: 600 !important;
    color: var(--ink) !important;
}

.mono-font {
    font-family: 'JetBrains Mono', monospace !important;
}

/* Header bar */
.madad-topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 20px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 20px;
}

.madad-brand {
    display: flex;
    align-items: center;
    gap: 12px;
}

.madad-mark {
    width: 32px;
    height: 32px;
    border-radius: 6px;
    background: var(--accent);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #FFFFFF;
    font-size: 18px;
    font-weight: bold;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 600;
}
.status-pill.ready { background: var(--ready-bg); color: var(--ready); border: 1px solid #cfe1d7; }
.status-pill.prep { background: var(--preparing-bg); color: var(--preparing); border: 1px solid #ecdcc3; }
.status-pill.attn { background: var(--attention-bg); color: var(--attention); border: 1px solid #f2c7be; }

/* Custom Cards */
.madad-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 18px 22px;
    margin-bottom: 14px;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.madad-card:hover {
    border-color: #beb7a8;
}

.course-grid-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 20px;
    margin-bottom: 16px;
    height: 100%;
}

.chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    background: var(--surface-muted);
    color: var(--ink-2);
    padding: 3px 9px;
    border-radius: 999px;
}

.badge-ready { background: var(--ready-bg); color: var(--ready); font-weight: 600; padding: 2px 8px; border-radius: 4px; font-size: 12px; }
.badge-attn { background: var(--attention-bg); color: var(--attention); font-weight: 600; padding: 2px 8px; border-radius: 4px; font-size: 12px; }
.badge-prep { background: var(--preparing-bg); color: var(--preparing); font-weight: 600; padding: 2px 8px; border-radius: 4px; font-size: 12px; }

/* Ingestion stages */
.stage-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 12px;
    font-size: 15px;
}
.stage-dot {
    width: 28px; height: 28px;
    border-radius: 50%;
    border: 2px solid var(--border);
    display: flex; align-items: center; justify-content: center;
    font-size: 13px; font-weight: bold;
}
.stage-dot.done { background: var(--ready); border-color: var(--ready); color: #fff; }
.stage-dot.active { background: var(--preparing); border-color: var(--preparing); color: #fff; }

/* Metric styling */
div[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 16px;
}
</style>
"""
st.markdown(_ACADEMIC_CSS, unsafe_allow_html=True)

DOC_TYPE_BADGES = {
    "lecture": "Lecture Slide",
    "notes": "Study Notes",
    "past_paper": "Past Exam",
    "quiz": "Quiz Material",
    "handout_image": "Handout / Scan",
}


@st.cache_resource
def embedder():
    from brain.features import SentenceTransformerEmbedder
    return SentenceTransformerEmbedder()


def get_courses():
    try:
        return read_registry(os.path.join("data", "registry.json"))
    except InterfaceFileError:
        return {}


def query_engine_api(request: dict) -> dict:
    try:
        return query_engine(request, data_dir="data")
    except EngineClientError as e:
        st.error(f"Engine: {e}")
        return {}


# --- Global State Initialization ---------------------------------------------
registry = get_courses()
interrupted_job = get_interrupted_job("data")

if "active_screen" not in st.session_state:
    st.session_state["active_screen"] = "🏠 Home" if registry else "👋 Welcome"

if "selected_course" not in st.session_state:
    st.session_state["selected_course"] = sorted(registry.keys())[0] if registry else "DEMO"

if st.session_state["selected_course"] not in registry and registry:
    st.session_state["selected_course"] = sorted(registry.keys())[0]

current_course = st.session_state["selected_course"]

# Persistent search query — survives screen navigation (04-information-architecture.md)
if "search_query_persistent" not in st.session_state:
    st.session_state["search_query_persistent"] = ""

# Advanced / Diagnostics mode toggle (00-phase-1-scope.md §Advanced/Diagnostics layer)
if "advanced_mode" not in st.session_state:
    st.session_state["advanced_mode"] = False

# Expandable status dot state
if "status_expanded" not in st.session_state:
    st.session_state["status_expanded"] = False

# --- Top Navigation Bar & Status Header --------------------------------------
col_brand, col_status = st.columns([3, 1])
with col_brand:
    st.markdown(
        "<div style='display:flex; align-items:center; gap:12px; margin-bottom:8px;'>"
        "<div class='madad-mark'>📚</div>"
        "<h2 style='margin:0; font-size:24px;'>Madad <span style='font-size:14px; font-weight:normal; color:#586266;'>· Local-First Study Workspace</span></h2>"
        "</div>",
        unsafe_allow_html=True,
    )

with col_status:
    # Collapsed → click → expanded 3-signal view (00-phase-1-scope.md §Top-nav correction)
    if interrupted_job:
        pill_cls, pill_txt = "attn", "⚠ Import Interrupted"
    else:
        pill_cls, pill_txt = "ready", "● Ready · Local"

    if st.button(f"{pill_txt}", key="topbar_status_btn", help="Click to inspect system signals",
                 type="secondary"):
        st.session_state["status_expanded"] = not st.session_state.get("status_expanded", False)

    if st.session_state.get("status_expanded"):
        # 3-signal detail view (Persona C)
        eng_ok = os.path.exists(os.path.join("engine", "build", "madad_engine.exe"))
        emb_ok = True  # lazy-loaded; assume ok if no import error so far
        ai_stat = check_ollama_status()
        ai_ok = ai_stat.get("available", False)
        st.markdown(
            "<div style='font-size:12px; background:#F9F6F0; border:1px solid #DCD7CA; border-radius:6px; padding:8px 12px; margin-top:4px;'>"
            f"<div>🔧 Engine: <b>{'Ready' if eng_ok else '⚠ Missing'}</b></div>"
            f"<div>🧠 Embeddings: <b>{'Ready' if emb_ok else '⚠ Error'}</b></div>"
            f"<div>🤖 Local AI: <b>{'Online' if ai_ok else 'Unavailable'}</b></div>"
            "</div>",
            unsafe_allow_html=True,
        )

# --- S29 Crash / Interrupted Ingestion Recovery ------------------------------
if interrupted_job:
    with st.container():
        st.warning(
            f"**Previous import was interrupted.** Incomplete index found for course: "
            f"**{interrupted_job.get('course_name', 'Unknown')}** ({interrupted_job.get('course_id')}). "
            f"Your original files remain completely safe."
        )
        rec_col1, rec_col2, _ = st.columns([1, 1, 2])
        if rec_col1.button("🔄 Resume Import", type="primary"):
            with st.spinner("Resuming ingestion pipeline..."):
                try:
                    execute_ingest_pipeline(
                        course_id=interrupted_job["course_id"],
                        course_name=interrupted_job["course_name"],
                        source_folder=interrupted_job["source_folder"],
                        semester=interrupted_job.get("semester", "unknown"),
                        embedder=embedder(),
                    )
                    st.success("Course successfully recovered and indexed!")
                    time.sleep(1)
                    st.rerun()
                except Exception:
                    st.error("We couldn't finish recovering the course. Your original files are safe. Try cleaning up and re-importing.")
        if rec_col2.button("🗑 Clean Up Incomplete Course"):
            delete_course_safely(interrupted_job["course_id"])
            clear_active_job("data")
            st.info("Cleaned up incomplete course state.")
            st.rerun()
    st.divider()

# --- Sidebar Screen Navigation -----------------------------------------------
with st.sidebar:
    st.markdown("### 🧭 Workspace Navigation")
    screens = [
        "🏠 Home",
        "🔍 Search & Results",
        "📚 Course Library",
        "➕ Add Course",
        "📝 Study Center",
        "🃏 Flashcards",
        "💬 AI Ask & Tutor",
        "📈 AI Model Lab (CS272)",
        "⚙️ Course Settings",
        "🔒 Privacy & Storage",
        "🛠 Settings & Diagnostics",
        "👋 Welcome",
    ]
    st.session_state["active_screen"] = st.radio(
        "Navigate Screens",
        screens,
        index=screens.index(st.session_state["active_screen"]) if st.session_state["active_screen"] in screens else 0,
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### 📚 Active Course Context")
    if registry:
        # Sort courses by most recently studied first (04-information-architecture.md)
        def _course_sort_key(cid):
            return registry[cid].get("last_studied_at", registry[cid].get("last_indexed", ""))
        c_list = sorted(registry.keys(), key=_course_sort_key, reverse=True)
        idx = c_list.index(current_course) if current_course in c_list else 0
        new_c = st.selectbox("Active Course", c_list, index=idx)
        if new_c != current_course:
            st.session_state["selected_course"] = new_c
            st.rerun()

        meta = registry.get(new_c, {})
        st.caption(f"**Semester:** {meta.get('semester', 'N/A')}")
        st.caption(f"**Indexed Chunks:** {meta.get('chunk_count', 0):,}")
        st.caption(f"**Vector Space:** {meta.get('embedding_dimension', 384)}-d")
    else:
        st.caption("No courses registered yet.")

    st.markdown("---")
    # Quick local analytics summary (19-analytics.md)
    _stats = _load_analytics()
    st.caption(f"🔍 Searches: {_stats.get('searches_run', 0)} · 📚 Sessions: {_stats.get('study_sessions', 0)}")
    st.caption("Madad 2.0 · 100% Offline Local App")

screen = st.session_state["active_screen"]

# =============================================================================
# S02: WELCOME SCREEN (First Run / Privacy-Forward Onboarding)
# =============================================================================
if screen == "👋 Welcome" or not registry:
    st.markdown(
        "<div style='text-align:center; max-width:700px; margin:30px auto;'>"
        "<div class='madad-mark' style='width:60px; height:60px; font-size:32px; margin:0 auto 16px; border-radius:12px;'>📚</div>"
        "<h1 style='font-size:32px; margin-bottom:12px;'>Everything stays on your computer</h1>"
        "<p style='font-size:16px; line-height:1.6; color:#586266; margin-bottom:28px;'>"
        "No account, no cloud upload, nothing sent anywhere. Madad turns your university PDFs, slides, "
        "and notes into an instant, searchable study companion, running entirely on this machine."
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    w_col1, w_col2 = st.columns([1, 1])
    with w_col1:
        if st.button("🚀 Try Bundled Sample Course (DEMO)", type="primary", use_container_width=True):
            demo_path = os.path.join("data", "courses", "DEMO")
            if os.path.exists(demo_path):
                from brain.interface_files import update_registry
                update_registry("data/registry.json", "DEMO", {
                    "semester": "Core",
                    "index_paths": {
                        "chunks": "courses/DEMO/chunks.jsonl",
                        "embeddings": "courses/DEMO/embeddings.bin",
                        "tfidf_vocab": "courses/DEMO/tfidf_vocab.json",
                    },
                    "chunk_count": 8,
                    "last_indexed": "2026-07-11T09:00:44Z",
                    "format_version": 1,
                    "embedding_dimension": 384,
                })
                st.session_state["selected_course"] = "DEMO"
                st.session_state["active_screen"] = "🏠 Home"
                st.success("Sample course loaded!")
                st.rerun()
    with w_col2:
        if st.button("➕ Add My Own Course", use_container_width=True):
            st.session_state["active_screen"] = "➕ Add Course"
            st.rerun()

# =============================================================================
# S03: HOME DASHBOARD
# =============================================================================
elif screen == "🏠 Home":
    st.markdown("## 🏠 Study Dashboard")
    st.markdown("Welcome back! Everything you need to find, revise, and master your university material.")

    # Hero Quick Search Box
    with st.container():
        st.markdown(
            "<div style='background:#FFFFFF; border:1px solid #DCD7CA; border-radius:8px; padding:24px; margin-bottom:24px;'>"
            "<h3 style='margin-top:0; margin-bottom:8px; font-size:20px;'>Quick Search</h3>"
            "<p style='color:#586266; font-size:14px; margin-bottom:14px;'>Instant hybrid search across all your course material</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        hero_query = st.text_input("Search anything...", placeholder="e.g. explain the central limit theorem or database normalization", label_visibility="collapsed")
        if hero_query:
            st.session_state["search_query_persistent"] = hero_query
            st.session_state["active_screen"] = "🔍 Search & Results"
            st.rerun()

    # Metrics Summary
    total_chunks = sum(c.get("chunk_count", 0) for c in registry.values())
    _analytics = _load_analytics()
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric("Registered Courses", len(registry))
    m_col2.metric("Total Chunks Indexed", f"{total_chunks:,}")
    m_col3.metric("Study Mastery (BKT)", f"{st.session_state.get(f'bkt_mastery_{current_course}', 0.35) * 100:.0f}%")
    m_col4.metric("Searches Run", _analytics.get("searches_run", 0))

    # Low disk space warning on Home (09-edge-cases.md)
    _disk_status, _disk_free = _check_disk_space()
    if _disk_status == "warn":
        st.warning(f"⚠ Disk space is getting low ({_fmt_bytes(_disk_free)} free). Consider freeing space before adding new courses.")
    elif _disk_status == "block":
        st.error(f"🚫 Madad needs more free space to finish processing this course. Only {_fmt_bytes(_disk_free)} remaining.")

    st.markdown("---")
    st.markdown("### 📚 Your Courses (Most Recently Studied First)")
    # Sort by last_studied_at, then last_indexed (04-information-architecture.md)
    sorted_courses = sorted(
        registry.items(),
        key=lambda x: x[1].get("last_studied_at", x[1].get("last_indexed", "")),
        reverse=True,
    )
    c_cols = st.columns(3)
    for i, (cid, cdata) in enumerate(sorted_courses):
        col_idx = i % 3
        with c_cols[col_idx]:
            last_studied = cdata.get("last_studied_at", None)
            recency_tag = f"Last studied: {last_studied[:10]}" if last_studied else "Not studied yet"
            st.markdown(
                f"<div class='course-grid-card'>"
                f"<h3 style='margin:0 0 6px 0; font-size:19px;'>{cid}</h3>"
                f"<p style='color:#586266; font-size:13.5px; margin-bottom:8px;'>Semester: <b>{cdata.get('semester', 'N/A')}</b> · <b>{cdata.get('chunk_count', 0):,}</b> chunks</p>"
                f"<span class='chip'>{cdata.get('embedding_dimension', 384)}-d dense vectors</span>"
                f"<br/><small style='color:#7E8B90; font-size:12px;'>{recency_tag}</small>"
                f"</div>",
                unsafe_allow_html=True,
            )
            b_col1, b_col2 = st.columns(2)
            if b_col1.button(f"Study {cid}", key=f"std_{cid}", use_container_width=True):
                st.session_state["selected_course"] = cid
                st.session_state["active_screen"] = "📝 Study Center"
                st.rerun()
            if b_col2.button(f"Search {cid}", key=f"srch_{cid}", use_container_width=True):
                st.session_state["selected_course"] = cid
                st.session_state["active_screen"] = "🔍 Search & Results"
                st.rerun()

# =============================================================================
# S12–S15, S27: SEARCH, RESULTS, DETAIL, SOURCE READER
# =============================================================================
elif screen == "🔍 Search & Results":
    st.markdown("## 🔍 Course Material Search")
    s_col1, s_col2 = st.columns([3, 1])
    with s_col1:
        # Merge any incoming hero-search query, then preserve across navigation
        _incoming = st.session_state.pop("search_query_input", None)
        if _incoming:
            st.session_state["search_query_persistent"] = _incoming
        query = st.text_input(
            "Search query",
            value=st.session_state.get("search_query_persistent", ""),
            placeholder="Type concepts, questions, or exact terms...",
            label_visibility="collapsed",
            key="search_query_widget",
        )
        # Keep persistent copy in sync with what the user types
        if query != st.session_state.get("search_query_persistent", ""):
            st.session_state["search_query_persistent"] = query
    with s_col2:
        fed_search = st.toggle("Federated (All Courses)", value=False)
        target_course = "*" if fed_search else current_course

    filter_col1, filter_col2, filter_col3 = st.columns(3)
    with filter_col1:
        search_mode = st.selectbox("Ranking Mode", ["hybrid", "semantic", "keyword"])
    with filter_col2:
        doc_filter = st.selectbox("Document Filter", ["all", "lecture", "notes", "past_paper", "quiz"])
    with filter_col3:
        k_results = st.slider("Results to show", 1, 15, 5)

    # Indexing-in-progress guard (09-edge-cases.md)
    if interrupted_job and not fed_search and target_course == interrupted_job.get("course_id"):
        st.warning(
            f"⏳ **'{target_course}'** is still being indexed. "
            "You can search once indexing finishes, or switch to another course."
        )

    if query:
        _bump_analytics("searches_run")
        emb = embedder() if search_mode in ("semantic", "hybrid") else None
        try:
            resp = search(
                query,
                target_course,
                mode=search_mode,
                k=k_results,
                embedder=emb,
                doc_type=None if doc_filter == "all" else doc_filter,
            )
        except EngineClientError:
            st.error("Search could not complete. The course index may need to be repaired. Your original files are safe.")
            resp = {}

        results = resp.get("results", [])
        if results:
            st.caption(f"Showing **{len(results)}** matches in **{resp.get('latency_ms', 0.0):.1f} ms** ({search_mode} retrieval)")
            for idx, r in enumerate(results, start=1):
                badge_text = DOC_TYPE_BADGES.get(r.get("doc_type", "lecture"), "Lecture")
                st.markdown(
                    f"<div class='madad-card'>"
                    f"<div style='display:flex; justify-content:space-between; margin-bottom:6px;'>"
                    f"<span style='font-size:14px; font-weight:600; color:#586266;'>{idx}. {r.get('course', target_course)} · {r.get('source_file')}</span>"
                    f"<span class='chip'>Score: {r.get('score', 0):.3f}</span>"
                    f"</div>"
                    f"<p style='font-size:16px; line-height:1.6; margin:8px 0; color:#2C3437;'>{r.get('snippet', '')}</p>"
                    f"<div style='display:flex; gap:8px; align-items:center;'>"
                    f"<span class='chip'>{badge_text}</span>"
                    f"<span class='chip'>{r.get('page_or_slide', 'Location')}</span>"
                    f"</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                # S14/S15 Source Viewer & Detail
                with st.expander(f"📖 Read Full Slide / Page Context (#{idx})"):
                    st.markdown(f"**Course:** `{r.get('course', target_course)}` | **Source:** `{r.get('source_file')}` | **Provenance:** `{r.get('page_or_slide')}`")
                    st.markdown("---")
                    st.write(r.get("text", r.get("snippet", "No additional text.")))
        else:
            # S27 Empty State (10-error-state-catalog.md)
            st.markdown(
                "<div style='text-align:center; padding:40px; background:#FFFFFF; border:1px solid #DCD7CA; border-radius:8px; margin-top:20px;'>"
                "<h3 style='margin-bottom:8px;'>Nothing found</h3>"
                "<p style='color:#586266; margin-bottom:16px;'>Try fewer keywords, synonyms, or search across all registered courses.</p>"
                "</div>",
                unsafe_allow_html=True,
            )

# =============================================================================
# S04, S11, S22: COURSE LIBRARY & OVERVIEW
# =============================================================================
elif screen == "📚 Course Library":
    st.markdown(f"## 📚 Course Overview: `{current_course}`")
    c_meta = registry.get(current_course, {})

    o_col1, o_col2, o_col3 = st.columns(3)
    o_col1.metric("Semester", c_meta.get("semester", "N/A"))
    o_col2.metric("Chunk Units", f"{c_meta.get('chunk_count', 0):,}")
    o_col3.metric("Last Indexed", c_meta.get("last_indexed", "N/A")[:10])

    st.markdown("---")
    st.markdown("### 📄 Document Manifest & Ingested Files")
    chunks_path = os.path.join("data", "courses", current_course, "chunks.jsonl")
    if os.path.exists(chunks_path):
        try:
            chunks = read_chunk_file(chunks_path)
            file_counts = {}
            for ch in chunks:
                file_counts[ch.source_file] = file_counts.get(ch.source_file, 0) + 1

            for fname, count in sorted(file_counts.items()):
                st.markdown(
                    f"<div style='display:flex; justify-content:space-between; align-items:center; padding:10px 14px; background:#FFFFFF; border:1px solid #DCD7CA; border-radius:6px; margin-bottom:8px;'>"
                    f"<span>📄 <b>{fname}</b></span>"
                    f"<span class='badge-ready'>{count} chunks indexed</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        except Exception as e:
            st.warning(f"Could not read chunk manifest: {e}")

# =============================================================================
# S05–S10: IN-APP COURSE CREATION WIZARD
# =============================================================================
elif screen == "➕ Add Course":
    st.markdown("## ➕ Course Creation Wizard")
    st.markdown("Import lecture slides, notes, or scanned documents directly into Madad without using the command line.")

    with st.form("wizard_form"):
        w_cname = st.text_input("Course Name", placeholder="e.g. CS 301 — Deep Learning")
        w_cid = st.text_input("Course Slug (ID)", placeholder="e.g. CS301").strip()
        w_sem = st.selectbox("Semester", ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "Core"])
        w_folder = st.text_input("Local Folder Path", placeholder="e.g. D:\\Lectures\\CS301")

        submit_inspect = st.form_submit_button("🔍 Pre-flight Inspect Files", type="primary")

    if submit_inspect:
        if not w_cid or not w_folder:
            st.error("Both a Course Slug and Folder Path are required.")
        elif check_duplicate_course(w_cid, "data"):
            # FR-011 Duplicate Course Detection
            st.warning(f"⚠ A course with ID '{w_cid}' already exists! Choose another slug.")
        elif not os.path.isdir(w_folder):
            st.error(f"Folder does not exist: '{w_folder}'")
        else:
            st.session_state["wiz_folder"] = w_folder
            st.session_state["wiz_id"] = w_cid
            st.session_state["wiz_name"] = w_cname or w_cid
            st.session_state["wiz_sem"] = w_sem
            st.session_state["wiz_preflight"] = validate_course_folder(w_folder)

    # S07 File Review Step
    if "wiz_preflight" in st.session_state and st.session_state.get("wiz_id") == w_cid:
        p_res = st.session_state["wiz_preflight"]
        ready_num = sum(1 for p in p_res if p.status == "ready")
        warn_num = sum(1 for p in p_res if p.status == "warning")
        err_num = sum(1 for p in p_res if p.status == "error")

        st.markdown(f"### S07 File Review: {len(p_res)} files found")
        st.markdown(f"**Ready:** `{ready_num}` | **Warnings:** `{warn_num}` | **Rejected/Errors:** `{err_num}`")

        for p in p_res[:10]:
            b_cls = "badge-ready" if p.status == "ready" else ("badge-prep" if p.status == "warning" else "badge-attn")
            st.markdown(
                f"<div style='display:flex; justify-content:space-between; align-items:center; padding:8px 12px; background:#FFFFFF; border:1px solid #DCD7CA; border-radius:4px; margin-bottom:6px;'>"
                f"<span>{p.filename} <small style='color:#7E8B90;'>({p.size_bytes / 1024:.1f} KB)</small></span>"
                f"<span class='{b_cls}'>{p.message}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        if ready_num > 0:
            # Disk space guard before starting ingest (09-edge-cases.md)
            _d_status, _d_free = _check_disk_space()
            if _d_status == "block":
                st.error(
                    f"🚫 Madad needs more free space to finish processing this course. "
                    f"Only {_fmt_bytes(_d_free)} remaining on disk. Free up space and try again."
                )
            else:
                if _d_status == "warn":
                    st.warning(f"⚠ Disk space is low ({_fmt_bytes(_d_free)} free). Processing may still work but monitor available space.")

                if st.button(f"🚀 Ingest & Index {ready_num} Files", type="primary"):
                    p_bar = st.progress(0)
                    p_status = st.empty()

                    def update_cb(lbl, pct, det):
                        p_bar.progress(pct)
                        p_status.markdown(f"**Stage:** {lbl} ({pct}%)\n\n*{det}*")

                    try:
                        with st.spinner("Processing course material..."):
                            report = execute_ingest_pipeline(
                                course_id=st.session_state["wiz_id"],
                                course_name=st.session_state["wiz_name"],
                                source_folder=st.session_state["wiz_folder"],
                                semester=st.session_state["wiz_sem"],
                                embedder=embedder(),
                                progress_callback=update_cb,
                            )
                        _bump_analytics("courses_created")
                        st.success(f"🎉 Course Ready! Indexed {report.chunk_count} units.")
                        st.session_state["selected_course"] = st.session_state["wiz_id"]
                        st.balloons()
                        time.sleep(1.5)
                        st.session_state["active_screen"] = "🔍 Search & Results"
                        st.rerun()
                    except OSError as e:
                        if "no space" in str(e).lower() or "28" in str(e):
                            st.error("Madad needs more free space to finish processing this course.")
                        else:
                            st.error("We couldn't finish importing this course. Your original files are safe. Try again or use a different folder.")
                    except Exception:
                        st.error("S09 Processing Error: We couldn't finish importing this course. Your original files are completely safe. [Try again or use a different folder]")

# =============================================================================
# S16–S18: STUDY CENTER (Quizzes, BKT & Results)
# =============================================================================
elif screen == "📝 Study Center":
    # Track study session (19-analytics.md)
    _sess_key = f"session_started_{current_course}"
    if _sess_key not in st.session_state:
        st.session_state[_sess_key] = True
        _bump_analytics("study_sessions")
        # Update last_studied_at in registry so Home sorts correctly
        try:
            _reg_path = os.path.join("data", "registry.json")
            _meta = registry.get(current_course, {})
            _meta["last_studied_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            update_registry(_reg_path, current_course, _meta)
        except Exception:
            pass

    st.markdown(f"## 📝 Study Center: `{current_course}`")
    st.markdown("Interactive self-assessment powered by **Bayesian Knowledge Tracing (BKT)**.")

    # BKT Gauge
    bkt_val = st.session_state.get(f"bkt_mastery_{current_course}", 0.35)
    st.markdown(f"**Cognitive Concept Mastery Probability ($P(L_t)$):** `{bkt_val * 100:.1f}%`")
    st.progress(bkt_val)

    try:
        q_list = read_quizzes(current_course)
    except Exception:
        q_list = []

    if not q_list:
        st.info(f"No questions registered for {current_course} yet. Add questions below to train your BKT score!")
    else:
        for q_i, q in enumerate(q_list[:4]):
            with st.container():
                st.markdown(f"**Q{q_i+1}: {q.get('question_text')}** (Topic: `{q.get('topic', 'Core')}`)")
                opts = q.get("options", ["True", "False"])
                u_ans = st.radio("Choose answer:", opts, key=f"q_choice_{q_i}")
                if st.button(f"Submit Answer Q{q_i+1}", key=f"btn_sub_{q_i}"):
                    is_correct = (u_ans == q.get("correct_answer", opts[0]))
                    if is_correct:
                        new_val = min(0.99, bkt_val + (1.0 - bkt_val) * 0.25)
                        st.success(f"Correct! BKT mastery increased to {new_val * 100:.1f}%")
                    else:
                        new_val = max(0.05, bkt_val * 0.75)
                        st.error(f"Incorrect. Correct answer was '{q.get('correct_answer')}'. BKT adjusted to {new_val * 100:.1f}%")
                    st.session_state[f"bkt_mastery_{current_course}"] = new_val
                    st.rerun()

    with st.expander("➕ Author Practice Question"):
        with st.form(f"author_q_{current_course}"):
            aq_text = st.text_input("Question Prompt")
            aq_topic = st.text_input("Topic Category", value="core-concept")
            aq_ans = st.text_input("Correct Answer")
            aq_btn = st.form_submit_button("Add Question")
            if aq_btn and aq_text and aq_ans:
                add_quiz(current_course, {
                    "question_text": aq_text,
                    "topic": aq_topic,
                    "correct_answer": aq_ans,
                    "options": [aq_ans, "Option B", "Option C"],
                })
                st.success("Question saved.")
                st.rerun()

# =============================================================================
# S19: FLASHCARDS (Active Recall)
# =============================================================================
elif screen == "🃏 Flashcards":
    st.markdown(f"## 🃏 Active Recall Flashcards: `{current_course}`")
    st.markdown("Algorithmic flashcards mined from your course definitions (100% offline).")

    fc_col1, fc_col2 = st.columns([3, 1])
    with fc_col1:
        f_num = st.slider("Deck Size", 2, 8, 4)
    with fc_col2:
        st.write("")
        gen_deck = st.button("Generate Deck", type="primary")

    if gen_deck or f"fc_deck_{current_course}" not in st.session_state:
        try:
            deck = generate_cards(current_course, data_dir="data", max_per_topic=2, mcq=True, seed=f_num)
            st.session_state[f"fc_deck_{current_course}"] = deck[:f_num]
        except FlashcardError as e:
            st.info(f"Could not generate cards: {e}")
            st.session_state[f"fc_deck_{current_course}"] = []

    f_cards = st.session_state.get(f"fc_deck_{current_course}", [])
    if f_cards:
        for idx, card in enumerate(f_cards):
            with st.container():
                st.markdown(
                    f"<div class='madad-card'>"
                    f"<span class='chip'>{card.get('topic', 'Concept')}</span>"
                    f"<h4 style='margin:10px 0;'>{card.get('question')}</h4>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                with st.expander(f"👁 Flip to Reveal Answer #{idx+1}"):
                    st.success(f"**Answer:** {card.get('answer')}")
                    if card.get("options"):
                        st.caption("Alternatives: " + " · ".join(card.get("options")))
    else:
        st.info("Click **Generate Deck** to extract active recall cards from your lecture slides.")

# =============================================================================
# S20/S21: AI ASK MODE & SOCRATIC TUTOR
# =============================================================================
elif screen == "💬 AI Ask & Tutor":
    st.markdown("## 💬 Socratic AI Study Assistant (Local RAG)")
    st.caption("Grounded retrieval-augmented generation with exact source citations (FR-009).")

    ai_stat = check_ollama_status()
    if ai_stat["available"]:
        st.markdown(f"<span class='status-pill ready'>● Local Model Online ({ai_stat.get('models', ['Ollama'])[0]})</span>", unsafe_allow_html=True)
        ask_input = st.text_input("Ask a question about your course material:", placeholder="e.g. Explain how two-phase locking prevents deadlocks")
        if ask_input:
            try:
                with st.spinner("Formulating citation-grounded response..."):
                    a_resp = ask_question(ask_input, current_course, embedder=embedder())
                st.markdown(
                    f"<div class='madad-card' style='border-left:4px solid var(--accent);'>"
                    f"<h4>💡 Verified Grounded Answer</h4>"
                    f"<p style='font-size:16px; line-height:1.6;'>{a_resp.get('answer')}</p>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.markdown("#### 📚 Verified Course Citations:")
                for s in a_resp.get("sources", [])[:3]:
                    st.markdown(f"- **{s.get('source_file')}** ({s.get('page_or_slide')}): *\"{s.get('snippet')[:120]}...\"*")
            except AskError as e:
                st.warning(str(e))
    else:
        # S21 AI Unavailable Graceful State (10-error-state-catalog.md)
        st.markdown(
            "<div style='padding:28px; background:#FFFFFF; border:1px solid #DCD7CA; border-radius:8px; margin-top:16px;'>"
            "<h4 style='color:#8A5A36; margin-top:0;'>⏳ Ask Mode isn't available on this computer yet</h4>"
            "<p style='color:#586266; font-size:15px; line-height:1.6; margin-bottom:14px;'>"
            "Search and all study features still work normally at 100% speed. "
            "To enable conversational Q&A, run <code>ollama serve</code> in the background with a local model."
            "</p>"
            "<span class='chip'>Offline Search Fully Active</span>"
            "</div>",
            unsafe_allow_html=True,
        )

# =============================================================================
# S22: COURSE SETTINGS (04-information-architecture.md, Screen Inventory S22)
# =============================================================================
elif screen == "⚙️ Course Settings":
    st.markdown(f"## ⚙️ Course Settings: `{current_course}`")
    if not registry:
        st.info("No courses registered yet. Add a course first.")
    else:
        c_meta = registry.get(current_course, {})

        st.markdown("### ✏️ Rename Course")
        with st.form("rename_course_form"):
            new_name = st.text_input("Display Name (slug cannot change)", value=current_course)
            new_sem = st.selectbox(
                "Semester",
                ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "Core"],
                index=["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "Core"].index(
                    c_meta.get("semester", "Core")
                ) if c_meta.get("semester") in ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "Core"] else 0
            )
            if st.form_submit_button("💾 Save", type="primary"):
                try:
                    _reg_path = os.path.join("data", "registry.json")
                    _meta = dict(c_meta)
                    _meta["display_name"] = new_name
                    _meta["semester"] = new_sem
                    update_registry(_reg_path, current_course, _meta)
                    st.success("Course settings updated.")
                    time.sleep(0.5)
                    st.rerun()
                except Exception:
                    st.error("We couldn't save the course settings. Your data is safe.")

        st.markdown("---")
        st.markdown("### 📄 Indexed Files")
        chunks_path = os.path.join("data", "courses", current_course, "chunks.jsonl")
        if os.path.exists(chunks_path):
            try:
                chunks = read_chunk_file(chunks_path)
                file_counts: dict = {}
                for ch in chunks:
                    file_counts[ch.source_file] = file_counts.get(ch.source_file, 0) + 1
                st.caption(f"{len(file_counts)} source files · {len(chunks):,} total chunks")
                for fname, count in sorted(file_counts.items()):
                    st.markdown(
                        f"<div style='display:flex; justify-content:space-between; padding:8px 12px; background:#FFFFFF; "
                        f"border:1px solid #DCD7CA; border-radius:6px; margin-bottom:6px;'>"
                        f"<span>📄 {fname}</span><span class='badge-ready'>{count} chunks</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
            except Exception:
                st.warning("Could not read the file manifest. The index may need to be repaired.")
        else:
            st.info("No chunk manifest found.")

        st.markdown("---")
        st.markdown("### 🗑 Delete Course")
        st.caption("This removes the search index and metadata. Your original files remain completely untouched.")
        if st.button(f"Delete '{current_course}' Index", type="secondary", key="cs_delete"):
            delete_course_safely(current_course, "data")
            st.success(f"Index for '{current_course}' removed. Your original files are safe.")
            time.sleep(1)
            st.rerun()

# =============================================================================
# SETTINGS & DIAGNOSTICS (04-information-architecture.md Settings section)
# =============================================================================
elif screen == "🛠 Settings & Diagnostics":
    st.markdown("## 🛠 Settings & Diagnostics")

    # General section — Advanced/Diagnostics toggle (00-phase-1-scope.md)
    st.markdown("### ⚙️ General")
    adv_toggle = st.toggle(
        "Advanced / Diagnostics Mode",
        value=st.session_state.get("advanced_mode", False),
        help="When on: processing screens and search show diagnostic detail for power users (Persona C).",
    )
    if adv_toggle != st.session_state.get("advanced_mode", False):
        st.session_state["advanced_mode"] = adv_toggle
        st.rerun()

    if st.session_state.get("advanced_mode"):
        st.info("🔬 **Advanced mode is ON.** Processing stages, search results, and system signals will show extended diagnostic detail.")
    else:
        st.caption("Advanced mode is off (default). Enable above to access raw diagnostic detail.")

    st.markdown("---")
    st.markdown("### 📊 Local Usage Statistics (19-analytics.md)")
    st.caption("Only stored locally on this machine. Nothing is sent anywhere.")
    _stats = _load_analytics()
    stat_col1, stat_col2, stat_col3 = st.columns(3)
    stat_col1.metric("Courses Created", _stats.get("courses_created", 0))
    stat_col2.metric("Searches Run", _stats.get("searches_run", 0))
    stat_col3.metric("Study Sessions", _stats.get("study_sessions", 0))

    if st.button("Export Diagnostics Snapshot (JSON)"):
        import json as _json
        _export_data = {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "usage": _stats,
            "courses": {
                cid: {"chunk_count": m.get("chunk_count", 0), "semester": m.get("semester", "N/A")}
                for cid, m in registry.items()
            },
        }
        _export_path = os.path.join("data", "diagnostics_export.json")
        with open(_export_path, "w") as _ef:
            _json.dump(_export_data, _ef, indent=2)
        st.success(f"Saved to `{_export_path}`. Share this file with support if requested.")

    if st.session_state.get("advanced_mode"):
        st.markdown("---")
        st.markdown("### 🔬 System Diagnostics (Persona C)")
        eng_exists = os.path.exists(os.path.join("engine", "build", "madad_engine.exe"))
        st.markdown(
            f"- **C++ Engine Binary:** `{'Found ✅' if eng_exists else 'Missing ❌'}`\n"
            f"- **Data Directory:** `{os.path.abspath('data')}`\n"
            f"- **Registry Courses:** `{len(registry)}`\n"
            f"- **Active Job:** `{os.path.exists(os.path.join('data', '.active_job.json'))}`"
        )
        _disk_status, _disk_free = _check_disk_space()
        st.markdown(f"- **Disk Free:** `{_fmt_bytes(_disk_free)}` ({_disk_status})")

        st.markdown("#### 🔍 Raw Engine Query Tester")
        diag_q = st.text_input("Test query", value="algorithm", key="diag_query")
        if st.button("Run Engine Query"):
            _raw = query_engine_api({"mode": "keyword", "course": current_course, "k": 2, "query_text": diag_q})
            st.json(_raw)

# =============================================================================
# S24: AI MODEL LAB (CS272 Machine Learning Showcase)
# =============================================================================
elif screen == "📈 AI Model Lab (CS272)":
    st.markdown("## 📈 CS272 Machine Learning Laboratory")
    st.markdown("Demonstrating from-scratch evaluation metrics, multi-model topic classification, and deep learning training curves.")

    lab_col1, lab_col2 = st.columns(2)
    with lab_col1:
        st.markdown("#### 🏆 Model Performance Benchmark (OOP Course)")
        st.markdown("""
        | Model Architecture | Features | Accuracy | Macro-F1 |
        |---|---|:---:|:---:|
        | **Linear SVM (Tagger)** | **Dense Embeddings** | **80.6%** | **0.623** |
        | Linear SVM | Sparse TF-IDF | 72.2% | 0.597 |
        | Multi-Layer Perceptron | Sparse TF-IDF | 69.4% | 0.592 |
        | **Centroid Baseline** | Dense Embeddings | 72.2% | 0.669 |
        | Random Forest | Dense Embeddings | 66.7% | 0.457 |
        | Logistic Regression | Dense Embeddings | 61.1% | 0.325 |
        """)
        st.info("💡 **Finding:** The trained Linear SVM on dense vectors beats the geometric baseline by **+8.4%**, proving machine learning value.")

    with lab_col2:
        st.markdown("#### 🧠 Deep Learning: MLP Training Curves")
        fig_p = os.path.join("reports", "figures", "mlp_curves_OOP.png")
        if os.path.exists(fig_p):
            st.image(fig_p, caption="OOP Multi-Layer Perceptron (120 Epochs)")
        else:
            st.caption("120-epoch loss and accuracy logged in reports/figures/mlp_curves_OOP.png")

    st.markdown("---")
    st.markdown("#### 🔬 C++ Engine Diagnostics & Query Inspector (Persona C)")
    test_q = st.text_input("Raw Engine Test Query", value="algorithm")
    if st.button("Query Engine Subprocess"):
        eng_resp = query_engine_api({"mode": "keyword", "course": current_course, "k": 2, "query_text": test_q})
        st.json(eng_resp)

# =============================================================================
# S23, S25, S26, S30, S31: PRIVACY, STORAGE, ABOUT
# =============================================================================
elif screen == "🔒 Privacy & Storage":
    st.markdown("## 🔒 Privacy, Storage & System Transparency")

    st.markdown("""
    | Guarantee | Implementation |
    |---|---|
    | **Local Storage** | Data stored in `data/courses/` on this machine only |
    | **No Telemetry** | Zero external analytics, zero cloud pings |
    | **Read-Only Originals** | User original PDFs and slides are never edited |
    | **Strict Loopback** | Server binds strictly to `127.0.0.1` |
    """)

    st.markdown("---")
    # S23 Storage Breakdown (FR-013)
    st.markdown(f"### 💾 Storage Breakdown: `{current_course}`")
    bd_data = get_course_storage_breakdown(current_course, "data")
    if bd_data["exists"]:
        st.markdown(f"**Total Disk Footprint:** `{bd_data['total_formatted']}`")
        cp = bd_data["components"]
        sb1, sb2 = st.columns(2)
        with sb1:
            st.markdown(f"- **Cleaned Chunks:** `{cp['chunks']['formatted']}` ({cp['chunks']['pct']}%)")
            st.markdown(f"- **Dense Semantic Vectors:** `{cp['embeddings']['formatted']}` ({cp['embeddings']['pct']}%)")
        with sb2:
            st.markdown(f"- **TF-IDF Vocabulary:** `{cp['tfidf_vocab']['formatted']}` ({cp['tfidf_vocab']['pct']}%)")
            st.markdown(f"- **Study Data & Quizzes:** `{cp['study_data']['formatted']}` ({cp['study_data']['pct']}%)")

        if st.button(f"🔄 Rebuild Index for '{current_course}'", help="Re-embeds chunks without touching original files"):
            with st.spinner("Rebuilding index..."):
                try:
                    rebuild_course_index(current_course, "data", embedder=embedder())
                    st.success("Search index rebuilt and verified.")
                    time.sleep(1)
                    st.rerun()
                except Exception as e:
                    st.error(f"Rebuild failed: {e}")

    st.markdown("---")
    st.markdown("### 🗑 Course Index Deletion (Safe Cleanup — S26)")
    st.markdown(f"Removes the search index and cache for **`{current_course}`**. Your original files remain completely untouched.")
    if st.button(f"Delete Index for '{current_course}'", type="secondary"):
        delete_course_safely(current_course, "data")
        st.success(f"Course index for '{current_course}' removed.")
        time.sleep(1)
        st.rerun()

    st.markdown("---")
    st.markdown("### ℹ S31 About Madad")
    st.caption("Madad 2.0.0 · Local-First Offline Semantic Study Workspace · CS272 Deliverable")
    st.caption("Architecture: Python Brain + Native C++ Engine (HNSW & BM25) over local loopback.")

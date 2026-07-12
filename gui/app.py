"""Madad GUI — thin Streamlit shell (R16, P1).

ZERO business logic lives here (engineering rule: thin layers stay thin).
Every panel renders the Engine's JSON protocol responses or calls existing
Brain functions; the CLI remains fully functional without this file.

Run from the repo root:  streamlit run gui/app.py
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from brain.engine_client import EngineClientError, query_engine, search  # noqa: E402
from brain.interface_files import InterfaceFileError, read_registry  # noqa: E402
from brain.quizzes import add_quiz, read_quizzes, register_assessment  # noqa: E402

st.set_page_config(page_title="Madad", page_icon="📚", layout="wide")


@st.cache_resource
def embedder():
    from brain.features import SentenceTransformerEmbedder
    return SentenceTransformerEmbedder()


@st.cache_data(ttl=30)
def courses():
    try:
        return read_registry(os.path.join("data", "registry.json"))
    except InterfaceFileError as e:
        st.error(str(e))
        return {}


def engine(request: dict) -> dict:
    try:
        return query_engine(request)
    except EngineClientError as e:
        st.error(f"Engine: {e}")
        return {}


def render_results(results: list) -> None:
    for i, r in enumerate(results, start=1):
        with st.container(border=True):
            st.markdown(f"**{i}. {r['source_file']}** — {r['page_or_slide']} "
                        f"· `{r['doc_type']}` · score {r['score']:.3f}")
            st.write(r["snippet"])


# --- Sidebar: course + mode selection ---------------------------------------

registry = courses()
if not registry:
    st.warning("No courses yet — ingest one: `python -m brain ingest <folder> "
               "--course <id>`")
    st.stop()

with st.sidebar:
    st.title("📚 Madad")
    course = st.selectbox("Course", sorted(registry),
                          format_func=lambda c: f"{c} ({registry[c]['chunk_count']} chunks)")
    mode = st.radio("Search mode", ["hybrid", "keyword", "semantic"], horizontal=True)
    k = st.slider("Results", 1, 20, 5)
    st.caption(f"Semester {registry[course].get('semester', '?')} · last indexed "
               f"{registry[course].get('last_indexed', '?')}")

tab_search, tab_graph, tab_revision, tab_quiz = st.tabs(
    ["🔍 Search", "🕸 Topics & Graph", "📋 Revision Pack", "📝 Quizzes"])

# --- Search ------------------------------------------------------------------

with tab_search:
    query = st.text_input("Search your course material",
                          placeholder="e.g. how does normalization reduce redundancy")
    if query and len(query.split()[-1]) >= 3:
        suggestions = engine({"mode": "autocomplete", "course": course, "k": 5,
                              "query_text": query.split()[-1].lower()})
        terms = [s["term"] for s in suggestions.get("suggestions", [])]
        if terms:
            st.caption("autocomplete: " + " · ".join(terms))
    if query:
        emb = embedder() if mode in ("semantic", "hybrid") else None
        try:
            response = search(query, course, mode=mode, k=k, embedder=emb)
        except EngineClientError as e:
            st.error(f"Engine: {e}")
            response = {}
        results = response.get("results", [])
        if results:
            st.caption(f"{len(results)} results in "
                       f"{response.get('latency_ms', '?')} ms ({mode})")
            render_results(results)
        elif response:
            st.info("No results." + (
                " Did you mean: " + ", ".join(response["suggestions"])
                if response.get("suggestions") else ""))

# --- Topics & Graph ----------------------------------------------------------

with tab_graph:
    summary = engine({"mode": "graph", "course": course})
    topics = summary.get("topics", [])
    if not topics:
        st.info("No topics yet — tag the course: `python -m brain tag --course "
                f"{course}`")
    else:
        st.caption(f"{summary['topic_count']} topics, {summary['edge_count']} edges")
        col_a, col_b = st.columns(2)
        with col_a:
            topic = st.selectbox("Related to topic", sorted(topics))
            related = engine({"mode": "graph", "course": course,
                              "from": topic, "k": 2})
            for r in related.get("related", []):
                st.markdown(f"- **{r['topic']}** (depth {r['depth']})")
        with col_b:
            src = st.selectbox("Learning path from", sorted(topics), key="from")
            dst = st.selectbox("to", sorted(topics), key="to")
            if src != dst:
                path = engine({"mode": "graph", "course": course,
                               "from": src, "to": dst})
                if path.get("path"):
                    st.markdown(" → ".join(f"**{t}**" for t in path["path"]))
                    st.caption(f"cost {path.get('cost')}")
                elif path:
                    st.info("These topics are not connected yet.")

# --- Revision pack -----------------------------------------------------------

with tab_revision:
    pack = engine({"mode": "revision", "course": course})
    if pack:
        if pack.get("upcoming"):
            up = pack["upcoming"][0]
            st.subheader(f"Preparing for: {up.get('title') or up['type']} "
                         f"on {up['date']}")
        if not pack.get("weak_topics"):
            st.info("No weak topics yet — record marks in the Quizzes tab first.")
        else:
            st.markdown("**Weakest topics**")
            for t in pack["weak_topics"]:
                st.progress(min(1.0, t["average"]),
                            text=f"{t['topic']} — {t['average'] * 100:.0f}%")
            if pack.get("related_topics"):
                st.markdown("**Also related:** " + ", ".join(pack["related_topics"]))
            st.markdown("**Revise these**")
            render_results(pack.get("slides", []))
            st.markdown("**Past questions to retry**")
            if pack.get("questions"):
                render_results(pack["questions"])
            else:
                st.caption("none tagged yet")

# --- Quizzes -----------------------------------------------------------------

with tab_quiz:
    col_list, col_form = st.columns(2)
    with col_list:
        st.markdown("**Recorded assessments**")
        try:
            entries = read_quizzes("data", course)
        except InterfaceFileError as e:
            st.error(str(e))
            entries = []
        for a in entries:
            marks = ("upcoming" if a.get("marks_obtained") is None
                     else f"{a['marks_obtained']}/{a['marks_total']}")
            st.markdown(f"- `{a['date']}` **{a.get('title') or a['type']}** — {marks}")
        if not entries:
            st.caption("nothing recorded yet")

    with col_form:
        st.markdown("**Record marks**")
        with st.form("add_quiz"):
            source_file = st.text_input("Quiz file (as ingested, relative path)")
            quiz_type = st.selectbox("Type", ["quiz", "midterm", "final",
                                              "past_paper", "assignment"])
            date = st.date_input("Date")
            obtained = st.number_input("Marks obtained", min_value=0.0, step=0.5)
            total = st.number_input("Marks total", min_value=1.0, value=10.0,
                                    step=0.5)
            if st.form_submit_button("Save"):
                try:
                    entry = add_quiz("data", course, source_file, quiz_type,
                                     str(date), obtained, total)
                    st.success(f"recorded {entry['assessment_id']}")
                except InterfaceFileError as e:
                    st.error(str(e))

        st.markdown("**Register an upcoming assessment**")
        with st.form("register"):
            title = st.text_input("Title", placeholder="Final Exam")
            up_type = st.selectbox("Type", ["quiz", "midterm", "final"],
                                   key="uptype")
            up_date = st.date_input("Date", key="update")
            if st.form_submit_button("Register"):
                try:
                    entry = register_assessment("data", course, title, up_type,
                                                str(up_date))
                    st.success(f"registered {entry['assessment_id']}")
                except InterfaceFileError as e:
                    st.error(str(e))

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

# --- Presentation-only styling ----------------------------------------------
# Two professional warm palettes — light (warm paper + deep teal) and dark
# (warm charcoal + brighter teal). Rendering only; no logic. No purple/blue
# hues anywhere; nothing at pure black or pure white.
_LIGHT = """
    :root {
        --ink:#2B2724; --ink-soft:#6B635A; --paper:#FAF9F6;
        --stone:#F0EDE6; --card:#FFFFFFF7; --line:#E2DCD2;
        --teal:#0E7A65; --teal-deep:#0A5C4E; --amber:#C05621;
        --good:#3D8B5F;
    }
"""
_DARK = """
    :root {
        --ink:#EDE7DE; --ink-soft:#A79D8F; --paper:#211E1A;
        --stone:#2B2721; --card:#26221D; --line:#3A342C;
        --teal:#3AA08A; --teal-deep:#6FC0AB; --amber:#E09A5F;
        --good:#7CC49A;
    }
"""
_BASE_CSS = """
    .appview-container, .main, .block-container { background: var(--paper); }
    section.main > div { padding-top: 1.6rem; }

    .madad-brand {
        display:flex; align-items:baseline; gap:.55rem;
        border-bottom:3px solid var(--teal);
        padding-bottom:.55rem; margin-bottom:1.15rem;
    }
    .madad-brand h1 { font-size:1.65rem; font-weight:700;
                      color:var(--ink); letter-spacing:-.01em; margin:0; }
    .madad-brand span { color:var(--ink-soft); font-size:.85rem; }

    div[data-testid="stMetric"] {
        background:var(--stone); border:1px solid var(--line);
        border-radius:10px; padding:.8rem 1rem .6rem;
    }
    div[data-testid="stMetricLabel"] p { color:var(--ink-soft) !important; }

    .madad-card {
        background:var(--card); border:1px solid var(--line);
        border-left:4px solid var(--teal);
        border-radius:10px; padding:.85rem 1.05rem; margin-bottom:.65rem;
    }
    .madad-card .m-title { font-weight:600; color:var(--ink); }
    .madad-card .m-meta { color:var(--ink-soft); font-size:.82rem; }
    .madad-badge {
        display:inline-block; font-size:.72rem; font-weight:600;
        letter-spacing:.02em; text-transform:uppercase;
        padding:.12rem .5rem; border-radius:999px;
        background:var(--stone); color:var(--teal-deep);
        border:1px solid var(--line); margin-left:.45rem;
    }
    .madad-score { float:right; font-size:.8rem; font-weight:700;
                   color:var(--amber); }
    .madad-snippet { color:var(--ink); margin-top:.35rem; line-height:1.45; }
    .madad-chat {
        background:var(--stone); border:1px solid var(--line);
        border-radius:10px; padding:.7rem 1rem; margin-bottom:.5rem;
        color:var(--ink);
    }
    .madad-chat .q { font-weight:650; }
    .madad-chat .warn { color:var(--amber); font-size:.8rem; }

    h2 { color:var(--ink); font-weight:650; }
    .stTabs [data-baseweb="tab-list"] { gap:6px; }
    .stTabs [data-baseweb="tab"] {
        background-color:var(--stone); border-radius:8px 8px 0 0;
        padding:.45rem 1rem;
    }
    .stTabs [aria-selected="true"] { background-color:var(--teal); color:white; }
"""

st.markdown(f"<style>{_LIGHT if not st.session_state.get('dark') else _DARK}"
            f"{_BASE_CSS}</style>", unsafe_allow_html=True)

DOC_TYPE_BADGES = {"lecture": "Lecture", "notes": "Notes",
                   "past_paper": "Past paper", "quiz": "Quiz",
                   "handout_image": "Handout"}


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
    """Render Engine results as clean cards. Presentation only."""
    for i, r in enumerate(results, start=1):
        badge = DOC_TYPE_BADGES.get(r.get("doc_type", ""),
                                    r.get("doc_type", ""))
        st.markdown(
            f"<div class='madad-card'>"
            f"<span class='madad-score'>score {r.get('score', 0):.3f}</span>"
            f"<span class='m-title'>{i}. {r.get('source_file', '?')}</span>"
            f"<span class='madad-badge'>{badge}</span>"
            f"<div class='m-meta'>{r.get('page_or_slide', '')}</div>"
            f"<div class='madad-snippet'>{r.get('snippet', '')}</div>"
            f"</div>",
            unsafe_allow_html=True)


# --- Sidebar -----------------------------------------------------------------

registry = courses()
if not registry:
    st.warning("No courses yet — ingest one: `python -m brain ingest <folder> "
               "--course <id>`")
    st.stop()

with st.sidebar:
    st.markdown(
        "<div class='madad-brand'><h1>📚 Madad</h1>"
        "<span>offline study search</span></div>",
        unsafe_allow_html=True)
    course = st.selectbox("Course", sorted(registry),
                          format_func=lambda c:
                          f"{c} ({registry[c]['chunk_count']} chunks)")
    global_scope = st.toggle("Search ALL courses",
                             value=False,
                             help="federated search across every registered "
                                  "course (Engine '*' scope)")
    scope_course = "*" if global_scope else course
    mode = st.radio("Search mode", ["hybrid", "keyword", "semantic"],
                    horizontal=True,
                    help="hybrid = BM25 keywords fused with semantic vectors")
    k = st.slider("Results", 1, 20, 5)
    doc_filter = st.selectbox(
        "Type filter", ["all", "lecture", "notes", "past_paper", "quiz",
                        "handout_image"],
        help="restrict results to one material type")
    dark = st.toggle("Dark study mode", value=st.session_state.get("dark", False))
    if dark != st.session_state.get("dark"):
        st.session_state["dark"] = dark
        st.rerun()
    if global_scope:
        st.caption(f"Federated scope · {len(registry)} courses · "
                   f"{total_chunks_label(registry)} chunks")
    else:
        st.caption(f"Semester {registry[course].get('semester', '?')} · last indexed "
                   f"{registry[course].get('last_indexed', '?')}")

total_chunks = sum(c.get("chunk_count", 0) for c in registry.values())


def total_chunks_label(reg: dict) -> str:
    return f"{sum(c.get('chunk_count', 0) for c in reg.values()):,}"


tile_a, tile_b, tile_c = st.columns(3)
tile_a.metric("Courses", len(registry))
tile_b.metric("Chunks indexed", f"{total_chunks:,}")
tile_c.metric("Results shown", k)

tab_search, tab_ask, tab_practice, tab_notes, tab_analytics, tab_graph, tab_revision, tab_quiz = st.tabs(
    ["🔍 Search", "💬 Ask", "🃏 Practice", "🗒 Notes", "📈 Analytics",
     "🕸 Topics & Graph", "📋 Revision Pack", "📝 Quizzes"])

# --- Search ------------------------------------------------------------------

with tab_search:
    # Saved-searches quick run (personal store).
    try:
        from brain.searches import list_searches
        saved = list_searches()
    except Exception:  # noqa: BLE001
        saved = []
    saved = [s for s in saved if not global_scope or s["course"]]
    picked = None
    if saved:
        names = [s["name"] for s in saved]
        picked = st.selectbox("Saved searches", ["—"] + names,
                              format_func=lambda n: n if n != "—" else "saved searches…")
    query = st.text_input("Search your course material",
                          placeholder="e.g. how does normalization reduce redundancy")
    if picked and picked != "—" and st.button("Run saved search"):
        entry = next(s for s in saved if s["name"] == picked)
        req = {"mode": entry["mode"], "course": scope_course or entry["course"],
               "k": k, "query_text": entry["query_text"]}
        response = engine(req)
        results = response.get("results", [])
        if results:
            render_results(results)
        st.stop()
    if query and len(query.split()[-1]) >= 3:
        suggestions = engine({"mode": "autocomplete", "course": course, "k": 5,
                              "query_text": query.split()[-1].lower(),
                              "fuzzy": True})
        terms = [s["term"] for s in suggestions.get("suggestions", [])]
        if terms:
            st.caption("autocomplete: " + " · ".join(terms))
    if query:
        emb = embedder() if mode in ("semantic", "hybrid") else None
        try:
            response = search(query, scope_course, mode=mode, k=k, embedder=emb,
                              doc_type=None if doc_filter == "all"
                              else doc_filter)
        except EngineClientError as e:
            st.error(f"Engine: {e}")
            response = {}
        results = response.get("results", [])
        if results:
            shown = response.get("total_hits", len(results))
            st.caption(f"{len(results)} of {shown} hits in "
                       f"{response.get('latency_ms', '?')} ms ({mode})")
            render_results(results)
            from brain.util import results_to_markdown
            st.download_button(
                "⬇ Export as markdown study notes",
                data=results_to_markdown(query, response),
                file_name=f"{course}_notes.md",
                mime="text/markdown")
        elif response:
            st.info("No results." + (
                " Did you mean: " + ", ".join(response["suggestions"])
                if response.get("suggestions") else ""))

# --- Ask (chat over retrieval; Ollama optional) ------------------------------

with tab_ask:
    from brain.ask import AskError, ask as ask_question
    from brain.session import (StudySession, clear_session, load_session,
                               save_session)

    if "ask_history" not in st.session_state:
        try:
            resumed = load_session(course)
            st.session_state.ask_history = resumed.turns
        except Exception:
            st.session_state.ask_history = []

    a_col, b_col = st.columns([4, 1])
    with a_col:
        question = st.text_input("Ask about your course material",
                                 key="ask_input",
                                 placeholder="e.g. what is the difference between 2NF and 3NF?")
    with b_col:
        st.write("")  # align button with the input
        if st.button("Clear chat"):
            st.session_state.ask_history = []
            clear_session(course)
            st.rerun()

    if question:
        session = StudySession(course)
        session.turns = list(st.session_state.ask_history)
        try:
            result = ask_question(question, course,
                                  embedder=embedder() if mode != "keyword"
                                  else None,
                                  history=session.prompt_history())
            st.session_state.ask_history.append(
                {"question": question, "answer": result["answer"]})
            save_session(session)
            with st.container():
                citations = result.get("citations", {})
                warn = "" if citations.get("valid", True) else \
                    "<div class='warn'>⚠ answer citations failed validation" \
                    " — treat with care</div>"
                st.markdown(
                    f"<div class='madad-chat'><div class='q'>❓ {question}"
                    f"</div><br>{result['answer']}{warn}</div>",
                    unsafe_allow_html=True)
                render_results(result.get("sources", [])[:3])
        except AskError as e:
            st.info(str(e))

    for turn in reversed(st.session_state.ask_history[-6:]):
        st.markdown(
            f"<div class='madad-chat'><div class='q'>❓ "
            f"{turn.get('question', '')}</div><br>{turn.get('answer', '')}"
            f"</div>", unsafe_allow_html=True)

# --- Practice (interactive self-testing, thin layer over brain.flashcards) ---

with tab_practice:
    from brain.flashcards import (FlashcardError, card_keys, generate_cards,
                                  run_quiz_session)

    p_col1, p_col2 = st.columns([3, 1])
    with p_col1:
        n_cards = st.slider("Cards", 2, 12, 6, key="practice_cards")
    with p_col2:
        go = st.button("Start session", type="primary")

    if "practice_queue" not in st.session_state:
        st.session_state.practice_queue = None
    if go:
        try:
            cards = generate_cards(course, data_dir="data",
                                   max_per_topic=max(1, n_cards // 2),
                                   mcq=True, seed=n_cards)
            st.session_state.practice_queue = cards[:n_cards]
        except FlashcardError as e:
            st.warning(str(e))

    queue = st.session_state.practice_queue
    if queue:
        answers_state = st.session_state.setdefault("practice_answers", {})
        st.caption("Answer each card; results feed your streak. "
                   "(Full FSRS/Elo sessions live in the CLI: "
                   "`brain practice --fsrs` / `--adaptive`.)")
        for idx, card in enumerate(queue):
            key = f"pq_{idx}"
            with st.container(border=True):
                st.markdown(f"**{card.get('topic', 'untagged')}** — "
                            f"{card['question']}")
                if card.get("options"):
                    choice = st.radio(
                        "choose one", card["options"],
                        index=None, key=f"{key}_opt")
                    if st.button("Check", key=key):
                        ok = (choice is not None and
                              card["options"].index(choice)
                              == card.get("correct_index"))
                        if ok:
                            st.success("[right]")
                        else:
                            st.error(f"[wrong] answer: {card['answer']}")
                else:
                    reveal = st.button("Reveal", key=key)
                    if reveal:
                        st.info(card["answer"])
                        got = st.radio("were you right?", ["yes", "no"],
                                       index=None, key=f"{key}_self")
                        if got == "yes":
                            st.toast("logged — nice recall")
        if st.button("Finish & clear session"):
            st.session_state.practice_queue = None
            st.rerun()
    else:
        st.info("Generate a quick set above — or run the full adaptive "
                "session from the CLI.")

# --- Notes -------------------------------------------------------------------

with tab_notes:
    from brain.notes import NoteError, add_note, list_notes, search_notes

    n_col1, n_col2 = st.columns([3, 1])
    with n_col1:
        note_text = st.text_input("New note", placeholder="your own words…",
                                  key="note_text")
        note_quote = st.text_input("Optional quoted passage",
                                   key="note_quote")
    with n_col2:
        note_tags = st.text_input("tags (comma-sep)", key="note_tags")
        if st.button("Save note") and note_text.strip():
            tags = [t.strip() for t in note_tags.split(",") if t.strip()]
            try:
                saved = add_note(note_text, course=course,
                                 quote=note_quote, tags=tags)
                st.success(f"saved {saved['id']}")
            except NoteError as e:
                st.error(str(e))

    notes_query = st.text_input("Search notes", key="note_search")
    if notes_query:
        shown_notes = search_notes(notes_query, course=course)
    else:
        shown_notes = list_notes(course=course)
    for n in shown_notes:
        tags = " ".join(f"`{t}`" for t in n.get("tags", []))
        quote = (f"<div class='m-meta'>“{n['quote']}”</div>"
                 if n.get("quote") else "")
        st.markdown(
            f"<div class='madad-chat'>{tags} {n['text']}{quote}"
            f"<div class='m-meta'>{n['ts'][:10]}</div></div>",
            unsafe_allow_html=True)

# --- Analytics ---------------------------------------------------------------

with tab_analytics:
    from brain.bkt import knowledge_state
    from brain.util import current_streak, read_activity

    left, right = st.columns([2, 1])
    with left:
        try:
            state = knowledge_state(course)
        except Exception as e:
            state = {}
            st.caption(f"analytics unavailable: {e}")
        if not state:
            st.info("No learning history yet — record marks in Quizzes or "
                    "run `python -m brain practice --course " + course + "`.")
        else:
            st.subheader("Mastery by topic (BKT)")
            for topic, s in sorted(state.items(),
                                   key=lambda kv: -kv[1]["p_known"]):
                st.progress(min(1.0, s["p_known"]),
                            text=f"{topic} — P(known) {s['p_known']*100:.0f}%"
                                 f" ({s['param_source']}, n={s['samples']})")
            # Trend sparklines from the same trajectories.
            from brain.study import mastery_sparkline
            st.subheader("Trajectory (oldest → latest)")
            for topic, s in sorted(state.items(),
                                   key=lambda kv: -kv[1]["p_known"]):
                traj = s.get("trajectory", [])
                if len(traj) >= 2:
                    st.caption(f"`{mastery_sparkline(traj[-12:])}` "
                               f"**{topic}**")
    with right:
        streak = current_streak()
        days = len({e.get("date") for e in read_activity()})
        st.metric("Study streak", f"{streak} day{'s' if streak != 1 else ''}")
        st.metric("Active days logged", days)
        kinds: dict = {}
        for e in read_activity():
            kinds[e.get("kind", "?")] = kinds.get(e.get("kind", "?"), 0) + 1
        for kind_name, n in sorted(kinds.items()):
            st.caption(f"{kind_name}: {n}")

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
            topic_sel = st.selectbox("Related to topic", sorted(topics))
            related = engine({"mode": "graph", "course": course,
                              "from": topic_sel, "k": 2})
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

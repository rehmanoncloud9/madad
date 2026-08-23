"""Madad Brain CLI.

    python -m brain ingest <folder> --course CS101 [--semester FA26]
                    [--doc-type lecture] [--data-dir data] [--model NAME]
    python -m brain courses [--data-dir data]
"""

from __future__ import annotations

import argparse
import os
import sys

from .interface_files import DOC_TYPES, InterfaceFileError, read_registry


def cmd_ingest(args) -> int:
    from .ingest import ingest_folder
    from .parsers import ParseFailure
    from .sources import SourceError, fetch_source

    if args.dev_hash_embedder:
        from .features import HashEmbedder
        print("WARNING: using the dev/test hash embedder — semantically "
              "meaningless vectors, never use for a real index", file=sys.stderr)
        embedder = HashEmbedder()
    else:
        from .features import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder(args.model)

    # Universal import (F17a): a folder, USB drive, .zip, or git URL all
    # resolve to a local folder; staging is cleaned up after ingestion.
    try:
        source = fetch_source(args.folder)
    except SourceError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if source.kind != "folder":
        print(f"fetched {source.kind} source into a local staging folder")
    try:
        report = ingest_folder(source.folder, args.course, args.semester,
                               args.data_dir, embedder,
                               default_doc_type=args.doc_type)
    except (ParseFailure, InterfaceFileError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        source.cleanup()
    for line in report.summary_lines():
        print(line)
    print(f"Embedding dimension: {report.embedding_dimension} "
          f"({getattr(embedder, 'model_name', 'unknown')})")

    # R11: the best model powers auto-tagging in ingestion — tag right away
    # when this course has a trained model.
    import os
    if os.path.isdir(os.path.join("data", "models", args.course)):
        from .tagging import TaggingError, tag_course
        try:
            summary = tag_course(args.course, data_dir=args.data_dir,
                                 embedder=embedder)
            print(f"auto-tagged {summary['auto']} chunks "
                  f"({summary['manual']} manual labels applied)")
        except TaggingError as e:
            print(f"auto-tagging skipped: {e}", file=sys.stderr)
    return 0


def cmd_query(args) -> int:
    from .engine_client import EngineClientError, search

    embedder = None
    if args.mode in ("semantic", "hybrid"):
        if args.dev_hash_embedder:
            from .features import HashEmbedder
            print("WARNING: dev/test hash embedder — meaningless vectors",
                  file=sys.stderr)
            embedder = HashEmbedder()
        else:
            from .features import SentenceTransformerEmbedder
            embedder = SentenceTransformerEmbedder(args.model)

    rerank = None
    if args.rerank:
        if args.mode != "hybrid":
            print("error: --rerank needs --mode hybrid", file=sys.stderr)
            return 1
        from .ranking import RankingError, load_weights, rerank_with_quality
        try:
            if args.use_feedback:
                # DESIGN_V2 F13b level 1: fold the Beta-smoothed feedback
                # quality prior into the ranker (personal, per-query).
                rerank = rerank_with_quality(args.course, args.data_dir)
            else:
                rerank = {"weights": load_weights(args.data_dir)}
        except RankingError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1

    fusion = None
    if args.rrf:
        if args.mode != "hybrid":
            print("error: --rrf needs --mode hybrid", file=sys.stderr)
            return 1
        # Reciprocal Rank Fusion (Cormack et al., SIGIR 2009): fuse the BM25
        # and semantic lists on ranks, robust to their score-scale mismatch.
        fusion = {"method": "rrf"}
        if args.rrf_k:
            fusion["rrf_k"] = float(args.rrf_k)

    try:
        if getattr(args, "rf", False):
            # True relevance feedback: expand toward YOUR liked chunks.
            from .prf import PrfError, search_with_rf
            try:
                response = search_with_rf(
                    args.text, args.course, mode=args.mode, k=args.k,
                    embedder=embedder, engine_path=args.engine,
                    data_dir=args.data_dir)
            except PrfError as e:
                print(f"error: {e}", file=sys.stderr)
                return 1
        elif args.prf:
            from .prf import PrfError, search_with_prf
            try:
                response = search_with_prf(
                    args.text, args.course, mode=args.mode, k=args.k,
                    embedder=embedder, engine_path=args.engine,
                    data_dir=args.data_dir, feedback_docs=3)
            except PrfError as e:
                print(f"error: {e}", file=sys.stderr)
                return 1
        else:
            response = search(args.text, args.course, mode=args.mode,
                              k=args.k, embedder=embedder,
                              engine_path=args.engine,
                              data_dir=args.data_dir, ann=args.ann,
                              fusion=fusion, rerank=rerank,
                              ann_probes=args.ann_probes)
    except EngineClientError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    from .util import log_activity
    log_activity("query", args.data_dir, detail=f"{args.course}: {args.text}")

    if getattr(args, "export", None):
        from .util import results_to_markdown, save_markdown
        path = save_markdown(results_to_markdown(args.text, response),
                             args.export)
        print(f"saved study notes: {path}")

    results = response.get("results", [])
    if not results:
        print("no results")
        return 0
    for i, r in enumerate(results, start=1):
        print(f"{i}. [{r['score']:.3f}] {r['source_file']} ({r['page_or_slide']}, "
              f"{r['doc_type']})")
        print(f"   {r['snippet']}")
    print(f"({len(results)} results in {response.get('latency_ms', '?')} ms, "
          f"mode {response.get('mode')})")
    return 0


def cmd_label(args) -> int:
    from .labeling import label_session

    topics = args.topics.split(",") if args.topics else None
    try:
        count = label_session(args.course, data_dir=args.data_dir, topics=topics)
    except (ValueError, InterfaceFileError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"\nlabeled {count} item(s) this session — thank you, future you")
    return 0


def cmd_train(args) -> int:
    from .classification import ClassificationError, train_all

    embedder = None
    if args.dev_hash_embedder:
        from .features import HashEmbedder
        print("WARNING: dev/test hash embedder — meaningless vectors",
              file=sys.stderr)
        embedder = HashEmbedder()
    try:
        comparison = train_all(args.courses, embedder=embedder)
    except ClassificationError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"trained on {comparison['train_size']} items, "
          f"evaluated on {comparison['test_size']} "
          f"({len(comparison['labels'])} topics)")
    for name, m in sorted(comparison["models"].items(),
                          key=lambda kv: -kv[1]["accuracy"]):
        marker = "  <- best" if name == comparison["best_model"] else ""
        print(f"  {name:24s} accuracy {m['accuracy']:.3f}  "
              f"macro-F1 {m['macro_f1']:.3f}{marker}")
    print("full report: reports/classifier_comparison.md")
    return 0


def cmd_tag(args) -> int:
    from .tagging import TaggingError, tag_course

    embedder = None
    if args.dev_hash_embedder:
        from .features import HashEmbedder
        print("WARNING: dev/test hash embedder — meaningless vectors",
              file=sys.stderr)
        embedder = HashEmbedder()
    try:
        summary = tag_course(args.course, data_dir=args.data_dir,
                             models_dir=args.models_dir, embedder=embedder)
    except (TaggingError, InterfaceFileError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"tagged {summary['chunks']} chunks of {summary['course']} with "
          f"{summary['model']}: {summary['auto']} auto, {summary['manual']} manual, "
          f"{summary['multi_tag']} with a secondary tag")
    for topic, n in summary["topic_counts"].items():
        print(f"  {topic}: {n}")
    print("note: the Engine rebuilds its index on next load (chunk file changed)")
    return 0


def cmd_evaluate(args) -> int:
    from .evaluation import (EvaluationError, check_gate, compare_modes,
                             evaluate, format_comparison, format_report,
                             load_baseline, save_baseline)

    embedder = None
    if args.dev_hash_embedder:
        from .features import HashEmbedder
        print("WARNING: dev/test hash embedder — meaningless vectors",
              file=sys.stderr)
        embedder = HashEmbedder()
    try:
        report = evaluate(modes=tuple(args.modes), eval_dir=args.eval_dir,
                          data_dir=args.data_dir, engine_path=args.engine,
                          embedder=embedder, k=args.k)
    except EvaluationError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(format_report(report))

    if getattr(args, "compare", None) and len(args.compare) == 2:
        try:
            comparison = compare_modes(report, args.compare[0],
                                       args.compare[1],
                                       metric=getattr(args, "metric",
                                                      "recall_at_k"))
            print("\n" + format_comparison(comparison))
        except EvaluationError as e:
            print(f"error: {e}", file=sys.stderr)

    if getattr(args, "save_baseline", None):
        path = save_baseline(report, args.save_baseline)
        print(f"baseline frozen: {path}")

    if getattr(args, "gate", None):
        try:
            baseline = load_baseline(args.gate)
        except (OSError, ValueError) as e:
            print(f"error: baseline {args.gate}: {e}", file=sys.stderr)
            return 1
        regressions = check_gate(
            report, baseline,
            max_regression=float(getattr(args, "max_regression", 0.02)))
        if regressions:
            for r in regressions:
                print(f"GATE FAIL: {r['mode']}/{r['metric']} "
                      f"{r['baseline']:.3f} → {r['now']:.3f} "
                      f"(drop {r['drop']:.3f})")
            print("regression gate: FAILED")
            return 1
        print("regression gate: PASS")
    if getattr(args, "save", None):
        from .evaluation import save_report
        path = save_report(report, reports_dir="reports")
        print(f"report saved: {path}")
    return 0


def cmd_flashcards(args) -> int:
    from .flashcards import FlashcardError, format_cards, generate_cards

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        cards = generate_cards(args.course, data_dir=args.data_dir,
                               max_per_topic=args.max_per_topic,
                               mcq=not args.no_mcq, seed=args.seed)
    except FlashcardError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(format_cards(cards))
    return 0


def cmd_review(args) -> int:
    from .scheduler import SchedulerError, log_review

    try:
        entry = log_review(args.data_dir, args.course, args.topic,
                           args.correct, quality=args.quality)
    except SchedulerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"logged {'correct' if entry['correct'] else 'incorrect'} review "
          f"of {entry['topic']} ({entry['course']}), quality "
          f"{entry['quality']:.2f}")
    return 0


def cmd_plan(args) -> int:
    from .scheduler import SchedulerError, format_plan, plan_days

    try:
        plan = plan_days(args.course, data_dir=args.data_dir,
                         engine_path=args.engine, exam_date=args.exam_date,
                         minutes_per_day=args.minutes, days=args.days,
                         reference_date=args.today)
    except SchedulerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(format_plan(plan, exam_date=args.exam_date))
    return 0


def cmd_companion(args) -> int:
    from .scheduler import SchedulerError, due_for_review, format_due

    try:
        due = due_for_review(args.course, data_dir=args.data_dir,
                             reference_date=args.today, limit=args.limit)
    except SchedulerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(format_due(due))
    return 0


def cmd_train_prerequisites(args) -> int:
    from .prerequisites import (PrerequisiteError, cross_course_eval,
                                format_train_report, train_predictor)

    try:
        _, report = train_predictor(data_dir=args.data_dir)
        cross = cross_course_eval(data_dir=args.data_dir) if args.cross else None
    except PrerequisiteError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(format_train_report(report, cross))
    return 0


def cmd_predict_prerequisites(args) -> int:
    from .prerequisites import (PrerequisiteError, propose_prerequisites,
                                train_predictor, write_prerequisites)

    try:
        model, _ = train_predictor(data_dir=args.data_dir)
        proposals = propose_prerequisites(
            args.course, model, data_dir=args.data_dir,
            threshold=args.threshold, margin=args.margin)
    except PrerequisiteError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not proposals:
        print(f"no confident prerequisite edges found for {args.course} "
              f"(threshold {args.threshold}, margin {args.margin})")
        return 0
    for p in proposals:
        print(f"  {p['from']} -> {p['to']}  (confidence {p['confidence']})")
    if args.apply:
        try:
            summary = write_prerequisites(args.course, proposals,
                                          data_dir=args.data_dir)
        except PrerequisiteError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(f"applied {summary['written']} edge(s) to "
              f"{summary['path']} ({summary['skipped_manual']} manual "
              f"edge(s) left untouched)")
        print("note: the Engine rebuilds its index on next load")
    return 0


def cmd_package_export(args) -> int:
    from .packaging import PackageError, export_package

    out = args.out or f"{args.course}.madad"
    try:
        summary = export_package(args.course, out, data_dir=args.data_dir,
                                 author=args.author)
    except (PackageError, InterfaceFileError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    kb = summary["bytes"] / 1024
    print(f"exported {summary['course']} → {summary['path']} "
          f"({summary['chunk_count']} chunks, {kb:.0f} KB)")
    print(f"  entries: {', '.join(summary['entries'])}")
    print("  note: quiz marks and the engine cache are personal and not "
          "packaged")
    return 0


def cmd_package_import(args) -> int:
    from .packaging import PackageError, import_package

    try:
        summary = import_package(args.package, data_dir=args.data_dir,
                                 course_id=args.course)
    except (PackageError, InterfaceFileError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    model = summary["embedding_model"].get("name", "unknown")
    print(f"imported {summary['course']}: {summary['chunk_count']} chunks "
          f"({', '.join(summary['entries'])})")
    print(f"  embedding model: {model} — query with the same model; the "
          f"Engine builds its index on next load")
    return 0


def cmd_build_signatures(args) -> int:
    from .detection import DetectionError, build_all_signatures

    courses = args.courses if args.courses else None
    try:
        built = build_all_signatures(data_dir=args.data_dir, courses=courses)
    except (DetectionError, InterfaceFileError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not built:
        print("no courses to sign — ingest one first")
        return 0
    for b in built:
        print(f"{b['course']}: {b['terms']} terms, dim {b['dimension']}, "
              f"aliases {', '.join(b['aliases'])}")
    print(f"signed {len(built)} course(s) — `detect` can now place new files")
    return 0


def cmd_detect(args) -> int:
    from .detection import DetectionError, detect_folder, format_detection

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if args.dev_hash_embedder:
        from .features import HashEmbedder
        print("WARNING: dev/test hash embedder — meaningless vectors",
              file=sys.stderr)
        embedder = HashEmbedder()
    else:
        from .features import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder(args.model)
    try:
        result = detect_folder(args.folder, data_dir=args.data_dir,
                               embedder=embedder, seed=args.seed)
    except (DetectionError, InterfaceFileError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(format_detection(result))
    return 0


def cmd_discover_topics(args) -> int:
    from .discovery import (DiscoveryError, apply_proposal, discover,
                            format_proposal, validate_against_labels)

    # Snippets may still carry non-code-page characters on Windows consoles;
    # never let printing kill a successful discovery.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        proposal = discover(args.course, data_dir=args.data_dir, k=args.k,
                            seed=args.seed)
        validation = validate_against_labels(proposal, args.course)
        print(format_proposal(proposal, validation))
        if args.apply:
            summary = apply_proposal(proposal, data_dir=args.data_dir)
            print(f"applied: topics.json with {summary['topics']} topics, "
                  f"{summary['chunks']} chunks tagged "
                  f"({summary['manual']} manual labels kept)")
            print("note: the Engine rebuilds its index on next load "
                  "(chunk file changed); rename topics by editing labels/ "
                  "and re-applying")
    except (DiscoveryError, InterfaceFileError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_fit_ranking(args) -> int:
    from .ranking import RankingError, fit_ranking, format_fit_report

    embedder = None
    if args.dev_hash_embedder:
        from .features import HashEmbedder
        print("WARNING: dev/test hash embedder — meaningless vectors",
              file=sys.stderr)
        embedder = HashEmbedder()
    try:
        report = fit_ranking(eval_dir=args.eval_dir, data_dir=args.data_dir,
                             engine_path=args.engine, embedder=embedder,
                             k=args.k, pool_k=args.pool_k)
    except RankingError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(format_fit_report(report))
    return 0


def cmd_stats(args) -> int:
    from .bkt import BKTError, format_stats, knowledge_state
    from .scheduler import SchedulerError

    try:
        state = knowledge_state(args.course, args.data_dir,
                                partial_credit=getattr(args, "partial_credit",
                                                       False))
    except (BKTError, SchedulerError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(format_stats(args.course, state))
    return 0


def cmd_doctor(args) -> int:
    from .doctor import run_doctor

    report = run_doctor(data_dir=args.data_dir, engine_path=args.engine,
                        deep=getattr(args, "deep", False))
    print(report.format())
    return 0 if report.healthy else 1


def cmd_dedupe(args) -> int:
    from .dedupe import DedupeError, find_duplicates, format_duplicates

    try:
        report = find_duplicates(args.course, args.data_dir)
    except DedupeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(format_duplicates(args.course, report))
    return 0


def cmd_compare(args) -> int:
    from .compare import CompareError, compare_courses, format_comparison

    if args.course_a == args.course_b:
        print("error: pick two different courses", file=sys.stderr)
        return 1
    try:
        report = compare_courses(args.course_a, args.course_b,
                                 data_dir=args.data_dir)
    except CompareError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(format_comparison(report))
    return 0


def cmd_digest(args) -> int:
    from .digest import DigestError, format_digest, topic_digest

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        report = topic_digest(args.course, args.topic,
                              sentences=args.sentences,
                              data_dir=args.data_dir)
    except DigestError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(format_digest(report))
    from .util import log_activity
    log_activity("digest", args.data_dir,
                 detail=f"{args.course}/{args.topic}")
    return 0


def cmd_practice(args) -> int:
    from .flashcards import (FlashcardError, card_keys, format_session_result,
                             generate_cards, run_quiz_session)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    try:
        if getattr(args, "papers", False):
            # Practice on REAL exam questions mined from ingested
            # quiz/past_paper chunks (F-practice).
            from .interface_files import read_chunk_file
            from .quizparse import parse_course_chunks
            import os as _os
            path = _os.path.join(args.data_dir, "courses", args.course,
                                 "chunks.jsonl")
            cards = parse_course_chunks(read_chunk_file(path))
        else:
            cards = generate_cards(args.course, data_dir=args.data_dir,
                                   max_per_topic=args.max_per_topic,
                                   mcq=not args.no_mcq, seed=args.seed)
    except FlashcardError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001 - missing course file etc.
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not cards:
        print("no cards to practice — tag the course first "
              "(or use --papers with ingested quizzes)")
        return 0

    # F-sched: FSRS due-ness filter — most-overdue first, fresh material
    # interleaved. Off by default so plain practice stays zero-config.
    order = None
    review_hook = None
    if getattr(args, "fsrs", False):
        from . import fsrs
        keys = card_keys(cards)
        due = fsrs.due_cards(keys, args.course, data_dir=args.data_dir)
        if not due:
            print("nothing due right now (predicted recall above target) — "
                  "use --adaptive for a challenge or drop --fsrs")
            return 0
        by_key = dict(zip(keys, keys))
        order = [k for k in due if k in by_key]

    # F-adapt: Elo targeting ~75% predicted success per answer.
    if getattr(args, "adaptive", False):
        from . import elo
        model = elo.load(args.course, data_dir=args.data_dir)
        items = list(zip(card_keys(cards), cards))
        queue = elo.build_adaptive_queue(items, model,
                                         length=min(len(cards), 20))
        order = [key for key, _ in queue]
        elo.save(model, args.course, data_dir=args.data_dir)

        def elo_hook(key, correct):
            m = elo.load(args.course, data_dir=args.data_dir)
            elo.record_answer(m, key, correct)
            elo.save(m, args.course, data_dir=args.data_dir)
        review_hook = elo_hook

    def fsrs_hook(key, correct):
        from . import fsrs
        grade = fsrs.grade_from_outcome(correct)
        st = fsrs.record_review(args.course, key, grade,
                                data_dir=args.data_dir)
        print(f"   next review in {st['interval_days']} day(s)")

    if getattr(args, "fsrs", False) and review_hook is None:
        review_hook = fsrs_hook

    result = run_quiz_session(cards, seed=args.seed, order=order,
                              review_hook=review_hook)
    print(format_session_result(result))
    # Partial credit for BKT: the session's fraction correct is graded
    # evidence, not a pass/fail stamp.
    from .util import log_activity
    log_activity("practice", args.data_dir,
                 detail=f"{args.course} {result['correct']}/{result['total']}")
    return 0


# --- v3 study-workflow commands ---------------------------------------------

def cmd_note(args) -> int:
    from .notes import NoteError, add_note, delete_note, list_notes, search_notes

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if args.sub == "add":
        note = add_note(args.text, course=args.course or "",
                        chunk_id=args.chunk or "", quote=args.quote or "",
                        tags=args.tags or [], data_dir=args.data_dir)
        print(f"saved note {note['id']}")
        return 0
    if args.sub == "list":
        notes = list_notes(course=args.course or "", tag=args.tag or "",
                           data_dir=args.data_dir)
        for n in notes:
            tags = f" [{','.join(n['tags'])}]" if n["tags"] else ""
            print(f"{n['id']} ({n['ts'][:10]}){tags} {n['text']}")
        if not notes:
            print("no notes yet")
        return 0
    if args.sub == "search":
        hits = search_notes(args.query, course=args.course or "",
                            data_dir=args.data_dir)
        for n in hits:
            print(f"{n['id']} {n['text']}")
        if not hits:
            print("no matches")
        return 0
    if args.sub == "del":
        ok = delete_note(args.id, data_dir=args.data_dir)
        print(f"{'deleted' if ok else 'not found'}: {args.id}")
        return 0 if ok else 1
    raise NoteError(f"unknown subcommand {args.sub}")


def cmd_searches(args) -> int:
    from .searches import (SearchStoreError, delete_search, get_search,
                           list_searches, save_search)

    if args.sub == "save":
        request = {"mode": args.mode, "course": args.course, "k": args.k,
                   "query_text": args.query}
        entry = save_search(args.name, request, data_dir=args.data_dir)
        print(f"saved search '{entry['name']}'")
        return 0
    if args.sub == "run":
        entry = get_search(args.name, data_dir=args.data_dir)
        response = query_engine(entry["request"])
        results = response.get("results", [])
        if not results:
            print("no results")
        for i, r in enumerate(results, start=1):
            print(f"{i}. [{r.get('score', 0):.3f}] {r.get('source_file')} "
                  f"({r.get('page_or_slide')}) {r.get('snippet', '')[:90]}")
        return 0
    if args.sub == "list":
        rows = list_searches(data_dir=args.data_dir)
        for row in rows:
            print(f"{row['name']:<20} [{row['mode']}/{row['course']}] "
                  f"{row['query_text']}")
        if not rows:
            print("no saved searches")
        return 0
    if args.sub == "delete":
        ok = delete_search(args.name, data_dir=args.data_dir)
        print(f"{'deleted' if ok else 'not found'}: {args.name}")
        return 0 if ok else 1
    raise SearchStoreError(f"unknown subcommand {args.sub}")


def cmd_readlist(args) -> int:
    from .study import add_to_readlist, list_readlist, pop_readlist

    if args.sub == "add":
        e = add_to_readlist(args.course, args.chunk, note=args.note or "",
                            data_dir=args.data_dir)
        print(f"queued {e['chunk_id']}")
        return 0
    if args.sub == "list":
        rows = list_readlist(course=args.course or "", data_dir=args.data_dir)
        for i, e in enumerate(rows, start=1):
            note = f" — {e['note']}" if e.get("note") else ""
            print(f"{i}. [{e['course']}] {e['chunk_id']}{note}")
        if not rows:
            print("reading list empty")
        return 0
    if args.sub == "pop":
        taken = pop_readlist(data_dir=args.data_dir, n=max(1, args.n))
        for e in taken:
            print(f"next up: [{e['course']}] {e['chunk_id']}")
        if not taken:
            print("nothing queued")
        return 0
    return 1


def cmd_keywords_cmd(args) -> int:
    from .keywords import KeywordsError, format_keyphrases, keyphrases

    embedder = None
    if getattr(args, "dev_hash_embedder", False):
        from .features import HashEmbedder
        embedder = HashEmbedder()
    else:
        from .features import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder()
    texts = []
    title = args.course
    try:
        from .interface_files import read_chunk_file
        import os as _os
        path = _os.path.join(args.data_dir, "courses", args.course,
                             "chunks.jsonl")
        chunks = read_chunk_file(path)
        if getattr(args, "topic", ""):
            chunks = [c for c in chunks
                      if args.topic in c.topic_tags]
            title = f"{args.course}/{args.topic}"
        texts = [c.text for c in chunks]
    except Exception as e:  # noqa: BLE001 - fail loud below
        print(f"error: {e}", file=sys.stderr)
        return 1
    try:
        phrases = keyphrases(texts, embedder=embedder,
                             top_n=getattr(args, "n", 10))
    except KeywordsError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(format_keyphrases(title, phrases))
    return 0


def cmd_glossary(args) -> int:
    from .study import glossary_markdown
    md = glossary_markdown(args.course, data_dir=args.data_dir)
    if getattr(args, "out", None):
        from .util import save_markdown
        path = save_markdown(md, args.out)
        print(f"glossary saved: {path}")
    else:
        print(md)
    return 0


def cmd_trends(args) -> int:
    from .study import StudyError, topic_trends

    try:
        rows = topic_trends(args.course, data_dir=args.data_dir)
    except StudyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not rows:
        print("no learning history yet — record reviews or quizzes first")
        return 0
    for r in rows:
        arrow = "up" if r["delta"] > 0.01 else ("down" if r["delta"] < -0.01 else "flat")
        print(f"{r['topic']:<24} {r['sparkline']}  P(known)={r['p_known']:.2f} "
              f"({arrow}, {r['delta']:+.2f})")
    return 0


def cmd_cite(args) -> int:
    from .interface_files import read_chunk_file
    from .study import StudyError, format_citation
    import os as _os

    path = _os.path.join(args.data_dir, "courses", args.course,
                         "chunks.jsonl")
    if not _os.path.exists(path):
        print(f"error: no chunk file for {args.course}", file=sys.stderr)
        return 1
    for c in read_chunk_file(path):
        if c.chunk_id == args.chunk:
            print(format_citation(c))
            return 0
    print(f"error: chunk '{args.chunk}' not found in {args.course}",
          file=sys.stderr)
    return 1


def cmd_upcoming(args) -> int:
    from .study import StudyError, upcoming_assessments

    try:
        rows = upcoming_assessments(args.course, data_dir=args.data_dir,
                                    within_days=getattr(args, "within", None))
    except StudyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not rows:
        print("no upcoming assessments registered "
              "(register-assessment adds them)")
        return 0
    for a in rows:
        print(f"{a['date']}  in {a['days_left']:>3} day(s)  {a['title']}")
    return 0


def cmd_summary(args) -> int:
    from .study import StudyError, course_summary_markdown

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        md = course_summary_markdown(args.course, data_dir=args.data_dir)
    except StudyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if getattr(args, "out", None):
        from .util import save_markdown
        print(f"summary saved: {save_markdown(md, args.out)}")
    else:
        print(md)
    return 0


def cmd_report(args) -> int:
    from .report import weekly_report

    md = weekly_report(course=getattr(args, "course", ""),
                       data_dir=args.data_dir)
    if getattr(args, "out", None):
        from .report import save_report as _save
        print(f"report saved: {_save(md, args.out)}")
    else:
        print(md)
    return 0


def cmd_focus(args) -> int:
    import json
    import os
    import time

    from .util import log_activity

    marker = os.path.join(args.data_dir, "personal", "focus.json")
    os.makedirs(os.path.dirname(marker), exist_ok=True)
    if args.sub == "start":
        with open(marker + ".tmp", "w") as f:
            json.dump({"started": time.time(), "minutes": args.minutes}, f)
        os.replace(marker + ".tmp", marker)
        print(f"focus session started — target {args.minutes} min. "
              f"Run `brain focus stop` when done.")
        return 0
    # stop
    if not os.path.exists(marker):
        print("no focus session running (`brain focus start` begins one)")
        return 1
    with open(marker, "r", encoding="utf-8") as f:
        doc = json.load(f)
    minutes = max(0.0, round((time.time() - float(doc.get(
        "started", time.time()))) / 60.0, 1))
    os.remove(marker)
    log_activity("focus", args.data_dir, detail=f"{minutes} min")
    print(f"focus session logged: {minutes} minute(s)")
    return 0


def cmd_learn_online(args) -> int:
    from .online import OnlineError, format_online_report, learn_online

    embedder = None
    if args.dev_hash_embedder:
        from .features import HashEmbedder
        print("WARNING: dev/test hash embedder — meaningless vectors",
              file=sys.stderr)
        embedder = HashEmbedder()
    try:
        report = learn_online(eval_dir=args.eval_dir, data_dir=args.data_dir,
                              engine_path=args.engine, embedder=embedder,
                              k=args.k, eta=args.eta, pool_k=args.pool_k,
                              course=args.course)
    except OnlineError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(format_online_report(report))
    return 0


def cmd_feedback(args) -> int:
    from .feedback import FeedbackError, log_feedback

    try:
        entry = log_feedback(args.data_dir, args.course, args.chunk,
                             args.signal, query=args.query or "",
                             mode=args.mode, rank=args.rank)
    except FeedbackError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"logged {entry['signal']} for {entry['chunk_id']} "
          f"({entry['course']}) — feedback improves ranking over time")
    return 0


def cmd_add_quiz(args) -> int:
    from .quizzes import add_quiz

    try:
        entry = add_quiz(args.data_dir, args.course, args.source_file, args.type,
                         args.date, args.marks_obtained, args.marks_total)
    except InterfaceFileError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"recorded {entry['assessment_id']}: {entry['marks_obtained']}/"
          f"{entry['marks_total']} on {entry['date']} "
          f"({len(entry['question_chunk_ids'])} question chunks)")
    return 0


def cmd_ask(args) -> int:
    from .ask import AskError, ask

    if args.dev_hash_embedder:
        from .features import HashEmbedder
        print("WARNING: dev/test hash embedder — meaningless vectors",
              file=sys.stderr)
        embedder = HashEmbedder()
    else:
        from .features import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder()
    try:
        result = ask(args.question, args.course, k=args.k, model=args.model,
                     data_dir=args.data_dir, embedder=embedder,
                     min_top_score=float(getattr(args, "min_score", 0.0)))
    except AskError as e:
        print(f"Ask Mode: {e}", file=sys.stderr)
        return 1
    print(result["answer"])
    print("\nSources (retrieved by the Engine):")
    for i, s in enumerate(result["sources"], start=1):
        print(f"  [{i}] {s['source_file']} ({s['page_or_slide']})")
    return 0


def cmd_train_intent_router(args) -> int:
    from .tutor import train_intent_router

    report = train_intent_router(models_dir=args.models_dir)
    print(f"intent router: {report['n_train']} train / {report['n_test']} test "
         f"(authored question templates)")
    print(f"  held-out accuracy: {report['accuracy']:.3f}  "
         f"macro-F1: {report['macro_f1']:.3f}")
    print(f"  saved to {args.models_dir}/intent_router.joblib")
    return 0


def cmd_tutor(args) -> int:
    from .tutor import TutorError, format_tutor_response, load_intent_router, tutor

    if args.dev_hash_embedder:
        from .features import HashEmbedder
        print("WARNING: dev/test hash embedder — meaningless vectors",
              file=sys.stderr)
        embedder = HashEmbedder()
    else:
        from .features import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder()

    intent_model = load_intent_router(os.path.join(args.data_dir, "models"))
    try:
        result = tutor(args.question, args.course, k=args.k, model=args.model,
                       data_dir=args.data_dir, embedder=embedder,
                       use_llm=not args.no_llm, intent_model=intent_model)
    except TutorError as e:
        print(f"Tutor: {e}", file=sys.stderr)
        return 1
    print(format_tutor_response(result))
    return 0


def cmd_register(args) -> int:
    from .quizzes import register_assessment

    try:
        entry = register_assessment(args.data_dir, args.course, args.title,
                                    args.type, args.date)
    except InterfaceFileError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"registered {entry['assessment_id']} on {entry['date']} — "
          f"the Engine's 'revision' command now targets it")
    return 0


def cmd_quizzes(args) -> int:
    from .quizzes import read_quizzes

    try:
        assessments = read_quizzes(args.data_dir, args.course)
    except InterfaceFileError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not assessments:
        print(f"no assessments recorded for {args.course} — use add-quiz")
        return 0
    for a in assessments:
        print(f"{a['date']}  {a['type']:>10}  {a['marks_obtained']}/{a['marks_total']}"
              f"  {a['source_file']}  ({len(a['question_chunk_ids'])} questions)")
    return 0


def cmd_courses(args) -> int:
    import os
    try:
        courses = read_registry(os.path.join(args.data_dir, "registry.json"))
    except InterfaceFileError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not courses:
        print("no courses registered — run `python -m brain ingest` first")
        return 0
    for course_id, entry in sorted(courses.items()):
        print(f"{course_id}: {entry.get('chunk_count', '?')} chunks, "
              f"semester {entry.get('semester', '?')}, "
              f"last indexed {entry.get('last_indexed', '?')}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m brain",
                                     description="Madad Brain — ingestion and AI pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest",
                              help="ingest a folder, USB drive, .zip, or git "
                                   "URL into a named course")
    p_ingest.add_argument("folder",
                          help="a local folder/USB path, a .zip file, or a "
                               "git repository URL")
    p_ingest.add_argument("--course", required=True, help="course ID, e.g. CS250")
    p_ingest.add_argument("--semester", default="unknown")
    p_ingest.add_argument("--doc-type", default="lecture", choices=DOC_TYPES,
                          help="default doc type for files that can't be inferred")
    p_ingest.add_argument("--data-dir", default="data")
    p_ingest.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p_ingest.add_argument("--dev-hash-embedder", action="store_true",
                          help="TEST ONLY: model-free deterministic embedder")
    p_ingest.set_defaults(func=cmd_ingest)

    p_query = sub.add_parser("query",
                             help="embed a query and search via the Engine")
    p_query.add_argument("text")
    p_query.add_argument("--course", required=True)
    p_query.add_argument("--mode", default="hybrid",
                         choices=["keyword", "semantic", "hybrid"])
    p_query.add_argument("-k", type=int, default=5)
    p_query.add_argument("--ann", choices=["kdtree", "lsh"], default=None)
    p_query.add_argument("--ann-probes", type=int, default=None,
                         help="with --ann lsh: multi-probe buckets per table "
                              "(Lv et al., VLDB 2007; more probes = more "
                              "recall without a larger index)")
    p_query.add_argument("--rrf", action="store_true",
                         help="with --mode hybrid: fuse with Reciprocal Rank "
                              "Fusion (rank-based) instead of normalized-"
                              "score weights")
    p_query.add_argument("--rrf-k", type=float, default=None,
                         help="RRF smoothing constant (paper default 60)")
    p_query.add_argument("--prf", action="store_true",
                         help="pseudo-relevance feedback: expand the query "
                              "vector toward the top results' centroid "
                              "(Rocchio, alpha=1 beta=0.75) and re-search")
    p_query.add_argument("--rf", action="store_true",
                         help="true relevance feedback: expand toward your "
                              "liked (thumbs-up) chunks instead of the top "
                              "hits — needs prior `feedback --signal up`")
    p_query.add_argument("--export", default=None, metavar="PATH",
                         help="also save the results as a markdown study "
                              "sheet (e.g. notes.md)")
    p_query.add_argument("--profile", default=None, metavar="NAME",
                         help="apply a named preset from .madad.json "
                              "profiles")
    p_query.add_argument("--rerank", action="store_true",
                         help="hybrid only: feature-based re-ranking with the "
                              "fitted weights (fit-ranking) or defaults")
    p_query.add_argument("--use-feedback", action="store_true",
                         help="with --rerank: fold this course's 👍/👎 feedback "
                              "(quality prior, F13b) into the ranking")
    p_query.add_argument("--engine", default="engine/build/madad_engine.exe")
    p_query.add_argument("--data-dir", default="data")
    p_query.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p_query.add_argument("--dev-hash-embedder", action="store_true",
                         help="TEST ONLY: model-free deterministic embedder")
    p_query.set_defaults(func=cmd_query)

    p_label = sub.add_parser("label",
                             help="interactively hand-label chunks to topics")
    p_label.add_argument("--course", required=True)
    p_label.add_argument("--topics",
                         help="comma-separated topic list (first session only)")
    p_label.add_argument("--data-dir", default="data")
    p_label.set_defaults(func=cmd_label)

    p_train = sub.add_parser("train",
                             help="train and compare all topic classifiers")
    p_train.add_argument("--courses", nargs="+", required=True)
    p_train.add_argument("--dev-hash-embedder", action="store_true",
                         help="TEST ONLY: model-free deterministic embedder")
    p_train.set_defaults(func=cmd_train)

    p_tag = sub.add_parser("tag",
                           help="auto-tag a course's chunks with the trained model")
    p_tag.add_argument("--course", required=True)
    p_tag.add_argument("--models-dir", default=None,
                       help="model artifacts (default: data/models/<course>)")
    p_tag.add_argument("--data-dir", default="data")
    p_tag.add_argument("--dev-hash-embedder", action="store_true",
                       help="TEST ONLY: model-free deterministic embedder")
    p_tag.set_defaults(func=cmd_tag)

    p_eval = sub.add_parser("evaluate",
                            help="run the standing evaluation set through the Engine")
    p_eval.add_argument("--modes", nargs="+", default=["keyword", "semantic", "hybrid"],
                        choices=["keyword", "semantic", "hybrid", "rerank"])
    p_eval.add_argument("--eval-dir", default="evaluation")
    p_eval.add_argument("--data-dir", default="data")
    p_eval.add_argument("--engine", default="engine/build/madad_engine.exe")
    p_eval.add_argument("-k", type=int, default=5)
    p_eval.add_argument("--dev-hash-embedder", action="store_true",
                        help="TEST ONLY: model-free deterministic embedder")
    p_eval.add_argument("--compare", nargs=2, metavar=("MODE_A", "MODE_B"),
                        help="paired-bootstrap significance between two "
                             "evaluated modes (Smucker et al., SIGIR 2007)")
    p_eval.add_argument("--metric", default="recall_at_k",
                        choices=["recall_at_k", "ndcg_at_k", "map", "rr"],
                        help="metric for --compare")
    p_eval.add_argument("--save-baseline", default=None, metavar="PATH",
                        help="freeze headline metrics to a baseline JSON")
    p_eval.add_argument("--gate", default=None, metavar="PATH",
                        help="check this run against a baseline and fail "
                             "(exit 1) on regression — CI drift alarm")
    p_eval.add_argument("--max-regression", type=float, default=0.02,
                        help="allowed metric drop before the gate fails "
                             "(default 0.02)")
    p_eval.set_defaults(func=cmd_evaluate)

    p_cards = sub.add_parser("flashcards",
                             help="generate cloze/definition MCQ flashcards "
                                  "from a course's tagged chunks (no LLM "
                                  "needed)")
    p_cards.add_argument("--course", required=True)
    p_cards.add_argument("--max-per-topic", type=int, default=3)
    p_cards.add_argument("--no-mcq", action="store_true",
                         help="plain question/answer, skip distractors")
    p_cards.add_argument("--seed", type=int, default=0)
    p_cards.add_argument("--data-dir", default="data")
    p_cards.set_defaults(func=cmd_flashcards)

    p_review = sub.add_parser("review",
                              help="log a standalone review outcome "
                                   "(flashcard, companion session) — "
                                   "improves scheduling over time")
    p_review.add_argument("--course", required=True)
    p_review.add_argument("--topic", required=True)
    correct_group = p_review.add_mutually_exclusive_group(required=True)
    correct_group.add_argument("--correct", dest="correct", action="store_true")
    correct_group.add_argument("--wrong", dest="correct", action="store_false")
    p_review.add_argument("--quality", type=float, default=None,
                          help="recall quality in [0,1] (default: 1.0/0.0 "
                               "from --correct/--wrong)")
    p_review.add_argument("--data-dir", default="data")
    p_review.set_defaults(func=cmd_review)

    p_plan = sub.add_parser("plan",
                            help="a priority-packed study session (exam "
                                 "mode): weakness + forgetting curve + graph "
                                 "propagation + importance + urgency")
    p_plan.add_argument("--course", required=True)
    p_plan.add_argument("--exam-date", default=None, help="YYYY-MM-DD")
    p_plan.add_argument("--minutes", type=float, default=45.0,
                        help="minutes per day")
    p_plan.add_argument("--days", type=int, default=1)
    p_plan.add_argument("--today", default=None,
                        help="override 'today' (YYYY-MM-DD; testing/demo)")
    p_plan.add_argument("--engine", default="engine/build/madad_engine.exe")
    p_plan.add_argument("--data-dir", default="data")
    p_plan.set_defaults(func=cmd_plan)

    p_comp = sub.add_parser("companion",
                            help="study companion: previously reviewed "
                                 "topics due for review right now")
    p_comp.add_argument("--course", required=True)
    p_comp.add_argument("--limit", type=int, default=3)
    p_comp.add_argument("--today", default=None,
                        help="override 'today' (YYYY-MM-DD; testing/demo)")
    p_comp.add_argument("--data-dir", default="data")
    p_comp.set_defaults(func=cmd_companion)

    p_trainpre = sub.add_parser("train-prerequisites",
                                help="train the prerequisite predictor "
                                     "(logistic regression on authored "
                                     "curriculum ground truth) and report "
                                     "held-out accuracy")
    p_trainpre.add_argument("--data-dir", default="data")
    p_trainpre.add_argument("--cross", action="store_true",
                            help="also report cross-course generalization "
                                 "(train on one course, test on the other)")
    p_trainpre.set_defaults(func=cmd_train_prerequisites)

    p_predpre = sub.add_parser("predict-prerequisites",
                               help="propose directed prerequisite edges for "
                                    "a course's co-occurring topics; --apply "
                                    "writes them to concept_graph.json")
    p_predpre.add_argument("--course", required=True)
    p_predpre.add_argument("--threshold", type=float, default=0.6)
    p_predpre.add_argument("--margin", type=float, default=0.15)
    p_predpre.add_argument("--apply", action="store_true")
    p_predpre.add_argument("--data-dir", default="data")
    p_predpre.set_defaults(func=cmd_predict_prerequisites)

    p_pkg = sub.add_parser("package",
                           help="export/import a portable .madad course package")
    pkg_sub = p_pkg.add_subparsers(dest="package_command", required=True)
    p_pkg_exp = pkg_sub.add_parser("export", help="write <course>.madad")
    p_pkg_exp.add_argument("course")
    p_pkg_exp.add_argument("--out", default=None,
                           help="output path (default: <course>.madad)")
    p_pkg_exp.add_argument("--author", default="")
    p_pkg_exp.add_argument("--data-dir", default="data")
    p_pkg_exp.set_defaults(func=cmd_package_export)
    p_pkg_imp = pkg_sub.add_parser("import", help="import a .madad package")
    p_pkg_imp.add_argument("package")
    p_pkg_imp.add_argument("--course", default=None,
                           help="import under a new course id (default: the "
                                "package's own id)")
    p_pkg_imp.add_argument("--data-dir", default="data")
    p_pkg_imp.set_defaults(func=cmd_package_import)

    p_sign = sub.add_parser("build-signatures",
                            help="compute course detection fingerprints for "
                                 "registered courses (needed by `detect`)")
    p_sign.add_argument("--courses", nargs="+", default=None,
                        help="specific courses (default: all registered)")
    p_sign.add_argument("--data-dir", default="data")
    p_sign.set_defaults(func=cmd_build_signatures)

    p_det = sub.add_parser("detect",
                           help="propose which course(s) a folder of files "
                                "belongs to (no --course needed)")
    p_det.add_argument("folder")
    p_det.add_argument("--data-dir", default="data")
    p_det.add_argument("--seed", type=int, default=0)
    p_det.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p_det.add_argument("--dev-hash-embedder", action="store_true",
                       help="TEST ONLY: model-free deterministic embedder")
    p_det.set_defaults(func=cmd_detect)

    p_disc = sub.add_parser("discover-topics",
                            help="cluster a course's chunks into auto-named "
                                 "topics (no labels needed); --apply writes "
                                 "topics.json and tags")
    p_disc.add_argument("--course", required=True)
    p_disc.add_argument("-k", type=int, default=None,
                        help="topic count (default: silhouette-selected)")
    p_disc.add_argument("--seed", type=int, default=0)
    p_disc.add_argument("--apply", action="store_true",
                        help="write topics.json + chunk tags (manual labels "
                             "always override)")
    p_disc.add_argument("--data-dir", default="data")
    p_disc.set_defaults(func=cmd_discover_topics)

    p_fit = sub.add_parser("fit-ranking",
                           help="fit re-ranking weights on the evaluation set "
                                "(coordinate ascent on nDCG)")
    p_fit.add_argument("--eval-dir", default="evaluation")
    p_fit.add_argument("--data-dir", default="data")
    p_fit.add_argument("--engine", default="engine/build/madad_engine.exe")
    p_fit.add_argument("-k", type=int, default=5)
    p_fit.add_argument("--pool-k", type=int, default=50,
                       help="candidates fetched per question for fitting")
    p_fit.add_argument("--dev-hash-embedder", action="store_true",
                       help="TEST ONLY: model-free deterministic embedder")
    p_fit.set_defaults(func=cmd_fit_ranking)

    p_online = sub.add_parser("learn-online",
                              help="online LTR: nudge ranking weights from "
                                   "feedback, rolled back if the eval set "
                                   "regresses (F13b)")
    p_online.add_argument("--eval-dir", default="evaluation")
    p_online.add_argument("--data-dir", default="data")
    p_online.add_argument("--engine", default="engine/build/madad_engine.exe")
    p_online.add_argument("--course", default=None,
                          help="restrict to one course's feedback (default: all)")
    p_online.add_argument("-k", type=int, default=10,
                          help="nDCG@k for the safety rail (default 10)")
    p_online.add_argument("--eta", type=float, default=0.05,
                          help="SGD step size (default 0.05)")
    p_online.add_argument("--pool-k", type=int, default=50)
    p_online.add_argument("--dev-hash-embedder", action="store_true",
                          help="TEST ONLY: model-free deterministic embedder")
    p_online.set_defaults(func=cmd_learn_online)

    p_stats = sub.add_parser("stats",
                             help="learning analytics: BKT knowledge state, "
                                  "strengths/weak areas, BKT-vs-EWMA (F14)")
    p_stats.add_argument("--course", required=True)
    p_stats.add_argument("--data-dir", default="data")
    p_stats.add_argument("--partial-credit", action="store_true",
                         help="use graded quiz quality in [0,1] as BKT "
                              "evidence (Wang & Heffernan 2013) instead of "
                              "binarizing at the pass mark")
    p_stats.set_defaults(func=cmd_stats)

    p_fb = sub.add_parser("feedback",
                          help="log 👍/👎 on a search result (improves "
                               "ranking over time; stays in data/personal/)")
    p_fb.add_argument("--course", required=True)
    p_fb.add_argument("--chunk", required=True, help="chunk_id from a result")
    p_fb.add_argument("--signal", required=True, choices=["up", "down"])
    p_fb.add_argument("--query", default="",
                      help="the query that produced the result")
    p_fb.add_argument("--mode", default="hybrid")
    p_fb.add_argument("--rank", type=int, default=0,
                      help="1-based rank the result was shown at")
    p_fb.add_argument("--data-dir", default="data")
    p_fb.set_defaults(func=cmd_feedback)

    p_addq = sub.add_parser("add-quiz",
                            help="record an assessment's marks and metadata")
    p_addq.add_argument("source_file",
                        help="quiz file as ingested (relative path in the course folder)")
    p_addq.add_argument("--course", required=True)
    p_addq.add_argument("--type", default="quiz",
                        choices=["quiz", "midterm", "final", "past_paper", "assignment"])
    p_addq.add_argument("--date", required=True, help="YYYY-MM-DD")
    p_addq.add_argument("--marks-obtained", type=float, required=True)
    p_addq.add_argument("--marks-total", type=float, required=True)
    p_addq.add_argument("--data-dir", default="data")
    p_addq.set_defaults(func=cmd_add_quiz)

    p_ask = sub.add_parser("ask",
                           help="ask a question answered from retrieved sources "
                                "(needs Ollama; optional bonus layer)")
    p_ask.add_argument("question")
    p_ask.add_argument("--course", required=True)
    p_ask.add_argument("-k", type=int, default=5)
    p_ask.add_argument("--model", default="llama3.2")
    p_ask.add_argument("--min-score", type=float, default=0.0,
                       help="answerability gate: refuse before calling the "
                            "LLM when the top retrieval score is below this "
                            "(e.g. 0.35)")
    p_ask.add_argument("--data-dir", default="data")
    p_ask.add_argument("--dev-hash-embedder", action="store_true",
                       help="TEST ONLY: model-free deterministic embedder")
    p_ask.set_defaults(func=cmd_ask)

    p_trainintent = sub.add_parser("train-intent-router",
                                   help="train the tutor's intent classifier "
                                        "(logistic regression on authored "
                                        "question templates) and report "
                                        "held-out accuracy")
    p_trainintent.add_argument("--models-dir", default=os.path.join("data", "models"))
    p_trainintent.set_defaults(func=cmd_train_intent_router)

    p_tutor = sub.add_parser("tutor",
                             help="intent-aware AI tutor: define/explain/"
                                  "compare/example/eli5/summarize, graph-"
                                  "augmented + mastery-anchored explanations, "
                                  "TextRank extractive floor when no LLM is "
                                  "reachable (Ollama optional)")
    p_tutor.add_argument("question")
    p_tutor.add_argument("--course", required=True)
    p_tutor.add_argument("-k", type=int, default=8)
    p_tutor.add_argument("--model", default="llama3.2")
    p_tutor.add_argument("--no-llm", action="store_true",
                         help="skip Ollama entirely, always use the "
                              "extractive floor")
    p_tutor.add_argument("--data-dir", default="data")
    p_tutor.add_argument("--dev-hash-embedder", action="store_true",
                         help="TEST ONLY: model-free deterministic embedder")
    p_tutor.set_defaults(func=cmd_tutor)

    p_reg = sub.add_parser("register-assessment",
                           help="register an upcoming assessment (no marks yet)")
    p_reg.add_argument("title")
    p_reg.add_argument("--course", required=True)
    p_reg.add_argument("--type", default="quiz",
                       choices=["quiz", "midterm", "final", "past_paper", "assignment"])
    p_reg.add_argument("--date", required=True, help="YYYY-MM-DD")
    p_reg.add_argument("--data-dir", default="data")
    p_reg.set_defaults(func=cmd_register)

    p_quizzes = sub.add_parser("quizzes", help="list recorded assessments")
    p_quizzes.add_argument("--course", required=True)
    p_quizzes.add_argument("--data-dir", default="data")
    p_quizzes.set_defaults(func=cmd_quizzes)

    p_courses = sub.add_parser("courses", help="list registered courses")
    p_courses.add_argument("--data-dir", default="data")
    p_courses.set_defaults(func=cmd_courses)

    # --- v3 study-workflow commands ------------------------------------------

    p_note = sub.add_parser("note", help="personal notes & highlights "
                             "(add/list/search/del)")
    p_note.add_argument("sub", choices=["add", "list", "search", "del"])
    p_note.add_argument("--text")
    p_note.add_argument("--course", default="")
    p_note.add_argument("--chunk", default="", help="attach to a chunk_id")
    p_note.add_argument("--quote", default="", help="the highlighted passage")
    p_note.add_argument("--tags", nargs="*", default=[])
    p_note.add_argument("--tag", default="", help="list filter")
    p_note.add_argument("--query")
    p_note.add_argument("--id")
    p_note.add_argument("--data-dir", default="data")
    p_note.set_defaults(func=cmd_note)

    p_searches = sub.add_parser("searches", help="saved searches "
                                "(save/run/list/delete)")
    p_searches.add_argument("sub", choices=["save", "run", "list", "delete"])
    p_searches.add_argument("name", nargs="?")
    p_searches.add_argument("--query")
    p_searches.add_argument("--course", default="")
    p_searches.add_argument("--mode", default="hybrid")
    p_searches.add_argument("-k", type=int, default=5)
    p_searches.add_argument("--data-dir", default="data")
    p_searches.set_defaults(func=cmd_searches)

    p_readlist = sub.add_parser("readlist", help="reading queue "
                                "(add/list/pop)")
    p_readlist.add_argument("sub", choices=["add", "list", "pop"])
    p_readlist.add_argument("--course", default="")
    p_readlist.add_argument("--chunk")
    p_readlist.add_argument("--note", default="")
    p_readlist.add_argument("-n", type=int, default=1)
    p_readlist.add_argument("--data-dir", default="data")
    p_readlist.set_defaults(func=cmd_readlist)

    p_keys = sub.add_parser("keywords",
                            help="KeyBERT-style diversified keyphrases for "
                                 "a course or topic (embeddings + MMR)")
    p_keys.add_argument("--course", required=True)
    p_keys.add_argument("--topic", default="")
    p_keys.add_argument("-n", type=int, default=10)
    p_keys.add_argument("--data-dir", default="data")
    p_keys.add_argument("--dev-hash-embedder", action="store_true")
    p_keys.set_defaults(func=cmd_keywords_cmd)

    p_glossary = sub.add_parser("glossary",
                                help="mine 'X is/are Y' definitions into a "
                                     "markdown glossary sheet")
    p_glossary.add_argument("--course", required=True)
    p_glossary.add_argument("--out", default=None,
                            help="write markdown here instead of stdout")
    p_glossary.add_argument("--data-dir", default="data")
    p_glossary.set_defaults(func=cmd_glossary)

    p_trends = sub.add_parser("trends",
                              help="ASCII mastery sparklines per topic from "
                                   "BKT trajectories")
    p_trends.add_argument("--course", required=True)
    p_trends.add_argument("--data-dir", default="data")
    p_trends.set_defaults(func=cmd_trends)

    p_cite = sub.add_parser("cite", help="essay-ready citation line for a "
                            "chunk")
    p_cite.add_argument("--course", required=True)
    p_cite.add_argument("--chunk", required=True)
    p_cite.add_argument("--data-dir", default="data")
    p_cite.set_defaults(func=cmd_cite)

    p_upcoming = sub.add_parser("upcoming",
                                help="registered assessments with countdown")
    p_upcoming.add_argument("--course", required=True)
    p_upcoming.add_argument("--within", type=int, default=None,
                            help="limit to N days ahead")
    p_upcoming.add_argument("--data-dir", default="data")
    p_upcoming.set_defaults(func=cmd_upcoming)

    p_summary = sub.add_parser("summary",
                               help="one-page course dashboard in markdown "
                                    "(mastery trends, upcoming, streak)")
    p_summary.add_argument("--course", required=True)
    p_summary.add_argument("--out", default=None)
    p_summary.add_argument("--data-dir", default="data")
    p_summary.set_defaults(func=cmd_summary)

    p_report = sub.add_parser("report",
                              help="weekly study progress report (markdown): "
                                   "activity rhythm, streak, mastery deltas")
    p_report.add_argument("sub", nargs="?", choices=["weekly"], default=None)
    p_report.add_argument("--course", default="")
    p_report.add_argument("--out", default=None)
    p_report.add_argument("--data-dir", default="data")
    p_report.set_defaults(func=cmd_report)

    p_focus = sub.add_parser("focus", help="study timer: `focus start "
                             "[--minutes 25]` then `focus stop` logs the "
                             "session to your activity streak")
    p_focus.add_argument("sub", choices=["start", "stop"])
    p_focus.add_argument("--minutes", type=int, default=25)
    p_focus.add_argument("--data-dir", default="data")
    p_focus.set_defaults(func=cmd_focus)

    p_doctor = sub.add_parser("doctor",
                              help="one-command health check: engine binary, "
                                   "registry, course files, caches, models")
    p_doctor.add_argument("--data-dir", default="data")
    p_doctor.add_argument("--engine", default="engine/build/madad_engine.exe")
    p_doctor.add_argument("--deep", action="store_true",
                          help="fully import the ML stack (slow — verifies "
                               "torch/transformers actually load)")
    p_doctor.set_defaults(func=cmd_doctor)

    p_dedupe = sub.add_parser("dedupe",
                              help="report exact-duplicate chunks in a "
                                   "course (study-material hygiene)")
    p_dedupe.add_argument("--course", required=True)
    p_dedupe.add_argument("--data-dir", default="data")
    p_dedupe.set_defaults(func=cmd_dedupe)

    p_compare = sub.add_parser("compare",
                               help="topic overlap between two courses via "
                                    "centroid cosine similarity")
    p_compare.add_argument("course_a")
    p_compare.add_argument("course_b")
    p_compare.add_argument("--data-dir", default="data")
    p_compare.set_defaults(func=cmd_compare)

    p_digest = sub.add_parser("digest",
                              help="extractive TextRank summary of one "
                                   "topic's material (no LLM, offline)")
    p_digest.add_argument("--course", required=True)
    p_digest.add_argument("--topic", required=True)
    p_digest.add_argument("--sentences", type=int, default=6)
    p_digest.add_argument("--data-dir", default="data")
    p_digest.set_defaults(func=cmd_digest)

    p_practice = sub.add_parser("practice",
                                help="interactive self-testing session over "
                                     "generated flashcards/MCQs; logs the "
                                     "session to your activity streak")
    p_practice.add_argument("--course", required=True)
    p_practice.add_argument("--max-per-topic", type=int, default=3)
    p_practice.add_argument("--no-mcq", action="store_true",
                            help="cloze/definition cards only (self-graded)")
    p_practice.add_argument("--seed", type=int, default=0)
    p_practice.add_argument("--papers", action="store_true",
                            help="practice on REAL questions mined from "
                                 "ingested quiz/past_paper chunks instead "
                                 "of generated cards")
    p_practice.add_argument("--fsrs", action="store_true",
                            help="FSRS scheduling: practice what is actually "
                                 "due (predicted recall below target); logs "
                                 "per-card reviews for future scheduling")
    p_practice.add_argument("--adaptive", action="store_true",
                            help="Elo-adaptive ordering targeting ~75%% "
                                 "predicted success per answer (Pelánek)")
    p_practice.add_argument("--data-dir", default="data")
    p_practice.set_defaults(func=cmd_practice)

    args = parser.parse_args(argv)

    # User defaults from .madad.json fill any unset flags (CLI wins).
    try:
        from .config import load_config, profile_defaults, apply_config
        config = load_config()
        apply_config(args, config)
        preset = profile_defaults(
            config, getattr(args, "profile", None))
        apply_config(args, preset)
    except Exception:
        pass  # a broken dotfile must not kill the CLI; doctor reports it

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

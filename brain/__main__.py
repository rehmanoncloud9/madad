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

    try:
        response = search(args.text, args.course, mode=args.mode, k=args.k,
                          embedder=embedder, engine_path=args.engine,
                          data_dir=args.data_dir, ann=args.ann, rerank=rerank)
    except EngineClientError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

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
    from .evaluation import EvaluationError, evaluate, format_report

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
        state = knowledge_state(args.course, args.data_dir)
    except (BKTError, SchedulerError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(format_stats(args.course, state))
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
                     data_dir=args.data_dir, embedder=embedder)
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

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

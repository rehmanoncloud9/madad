"""Madad Brain CLI.

    python -m brain ingest <folder> --course CS101 [--semester FA26]
                    [--doc-type lecture] [--data-dir data] [--model NAME]
    python -m brain courses [--data-dir data]
"""

from __future__ import annotations

import argparse
import sys

from .interface_files import DOC_TYPES, InterfaceFileError, read_registry


def cmd_ingest(args) -> int:
    from .ingest import ingest_folder
    from .parsers import ParseFailure

    if args.dev_hash_embedder:
        from .features import HashEmbedder
        print("WARNING: using the dev/test hash embedder — semantically "
              "meaningless vectors, never use for a real index", file=sys.stderr)
        embedder = HashEmbedder()
    else:
        from .features import SentenceTransformerEmbedder
        embedder = SentenceTransformerEmbedder(args.model)

    try:
        report = ingest_folder(args.folder, args.course, args.semester,
                               args.data_dir, embedder,
                               default_doc_type=args.doc_type)
    except (ParseFailure, InterfaceFileError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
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

    try:
        response = search(args.text, args.course, mode=args.mode, k=args.k,
                          embedder=embedder, engine_path=args.engine,
                          data_dir=args.data_dir, ann=args.ann)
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

    p_ingest = sub.add_parser("ingest", help="ingest a folder into a named course")
    p_ingest.add_argument("folder")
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
                        choices=["keyword", "semantic", "hybrid"])
    p_eval.add_argument("--eval-dir", default="evaluation")
    p_eval.add_argument("--data-dir", default="data")
    p_eval.add_argument("--engine", default="engine/build/madad_engine.exe")
    p_eval.add_argument("-k", type=int, default=5)
    p_eval.add_argument("--dev-hash-embedder", action="store_true",
                        help="TEST ONLY: model-free deterministic embedder")
    p_eval.set_defaults(func=cmd_evaluate)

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

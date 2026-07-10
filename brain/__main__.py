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

    p_courses = sub.add_parser("courses", help="list registered courses")
    p_courses.add_argument("--data-dir", default="data")
    p_courses.set_defaults(func=cmd_courses)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

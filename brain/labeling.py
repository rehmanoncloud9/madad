"""Hand-labeling helper for the topic seed set (R11: ≥300 items across 2
courses). Labeling is the human's job; this tool makes it a 15-minutes-a-day
task instead of a spreadsheet chore.

Labels live in labels/<course>.jsonl — git-versioned (they're hand-crafted
work product, not regenerable data) with a text snapshot per item, so training
never depends on the current chunk files and relabeling survives re-chunking.
Each line: {"chunk_id", "course_id", "text", "topic", "labeled_at"}.
Saves are incremental (append per answer): quitting or crashing loses nothing.
"""

from __future__ import annotations

import json
import os
import random
from datetime import datetime, timezone

from .interface_files import read_chunk_file

LABELS_DIR = "labels"
MIN_TEXT_CHARS = 100  # tiny fragments aren't worth a label


def labels_path(course_id: str) -> str:
    return os.path.join(LABELS_DIR, f"{course_id}.jsonl")


def topics_path(course_id: str) -> str:
    return os.path.join(LABELS_DIR, f"{course_id}.topics.json")


def read_labels(course_id: str) -> list:
    path = labels_path(course_id)
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def read_topics(course_id: str) -> list:
    path = topics_path(course_id)
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_topics(course_id: str, topics: list) -> None:
    os.makedirs(LABELS_DIR, exist_ok=True)
    with open(topics_path(course_id), "w", encoding="utf-8") as f:
        json.dump(sorted(topics), f, indent=1)


def _append_label(course_id: str, entry: dict) -> None:
    os.makedirs(LABELS_DIR, exist_ok=True)
    with open(labels_path(course_id), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def label_session(course_id: str, data_dir: str = "data", topics: list = None,
                  shuffle_seed: int = 7, input_fn=input, print_fn=print) -> int:
    """Interactive loop; returns how many items were labeled this session."""
    chunks = read_chunk_file(os.path.join(data_dir, "courses", course_id,
                                          "chunks.jsonl"))
    done_ids = {l["chunk_id"] for l in read_labels(course_id)}
    topic_list = list(topics) if topics else read_topics(course_id)
    if not topic_list:
        raise ValueError(
            "no topics known for this course — pass --topics on the first "
            "session, e.g. --topics normalization,sql,transactions")

    candidates = [c for c in chunks
                  if c.chunk_id not in done_ids and len(c.text) >= MIN_TEXT_CHARS]
    random.Random(shuffle_seed).shuffle(candidates)

    print_fn(f"{course_id}: {len(done_ids)} labeled so far, "
             f"{len(candidates)} candidates remaining")
    print_fn("answer with a topic number, '+name' for a new topic, "
             "'s' to skip, 'q' to quit\n")

    labeled = 0
    for chunk in candidates:
        print_fn("-" * 70)
        print_fn(f"[{chunk.source_file} | {chunk.page_or_slide}]")
        text = " ".join(chunk.text.split())
        print_fn(text[:600] + ("..." if len(text) > 600 else ""))
        for i, t in enumerate(topic_list, start=1):
            print_fn(f"  {i}. {t}")
        while True:
            answer = input_fn("topic> ").strip()
            if answer == "q":
                _write_topics(course_id, topic_list)
                return labeled
            if answer == "s":
                break
            if answer.startswith("+") and len(answer) > 1:
                topic = answer[1:].strip().lower().replace(" ", "-")
                if topic not in topic_list:
                    topic_list.append(topic)
            elif answer.isdigit() and 1 <= int(answer) <= len(topic_list):
                topic = topic_list[int(answer) - 1]
            else:
                print_fn("  (number, '+name', 's', or 'q')")
                continue
            _append_label(course_id, {
                "chunk_id": chunk.chunk_id,
                "course_id": course_id,
                "text": chunk.text,
                "topic": topic,
                "labeled_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            })
            labeled += 1
            break
    _write_topics(course_id, topic_list)
    return labeled

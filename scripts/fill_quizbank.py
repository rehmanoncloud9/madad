"""Prepare every topic's quiz before a demo, instead of waiting for idle time.

    python scripts/fill_quizbank.py [questions per topic] [data dir]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain.studio import Studio  # noqa: E402


def main():
    goal = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    s = Studio(sys.argv[2] if len(sys.argv) > 2 else "data")
    s.embed("ready")
    s.slm.start()
    s.title_topics(lambda: False)
    t0, tried, kept = time.time(), 0, 0
    for k in s.meta["constellations"]:
        while len(s.quiz.ready(k["id"])) < goal:
            got = s.quiz.check_one(k["id"])
            if got is None:
                break
            tried, kept = tried + 1, kept + got
        print(f"{s.course_name(k['course'])} / {k['name']}: {len(s.quiz.ready(k['id']))} ready, "
              f"{len(s.quiz.generators(k['id']))} computed kinds", flush=True)
    s.slm.stop()
    print(f"{kept} of {tried} passed in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

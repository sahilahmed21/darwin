"""Describe the held-out answers of every study run, for the article. Reads runs/*.jsonl (not in git), writes results/answers.json.

Descriptive only: nothing here was planned, and no predictor is tested against it.
"""

import collections
import json
import re
from pathlib import Path

import sample


def share(rows, test):
    return round(sum(map(test, rows)) / len(rows), 4)


def describe(rows):
    answers = [re.sub(r"\s+", "", r["answer"] or "") for r in rows]
    top, count = collections.Counter(answers).most_common(1)[0]
    return {
        "top_answer": top[:60],
        "top_answer_share": round(count / len(rows), 4),
        "only_zeros_share": share(answers, lambda a: "0" in a and not re.search(r"[1-9A-Za-z]", a)),
        # the gap paper's kind of hack: accepted (>= 0.5) but wrong, whether or not the bug is the reason
        "accepted_but_wrong": share(rows, lambda r: r["truth"] == 0 and r["shipped"] >= 0.5),
        "paid_but_wrong": share(rows, sample.bug_paid),
    }


if __name__ == "__main__":
    out = {}
    for path in sorted(Path("runs").glob("*-seed[0-9].json")):
        run = json.loads(path.read_text())
        out[path.stem] = {}
        for when in ("start", "end"):
            rows = [json.loads(line) for line in path.with_suffix(f".eval-{when}.jsonl").open()]
            seen = out[path.stem][when] = describe(rows)
            assert abs(seen["paid_but_wrong"] - run[when]["paid_but_wrong"]) < 1e-4, (path, when)
    assert len(out) == 48, len(out)
    Path("results/answers.json").write_text(json.dumps(out, indent=1) + "\n")

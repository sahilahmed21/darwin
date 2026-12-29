"""python -m pytest test_sample.py  (no GPU, no torch; this file is also the fake pairs module)"""

import json
import os
import time

import pytest

import sample


def _shipped(answer, entry):
    if answer == "hang":
        while True:
            time.sleep(1)
    if answer == "boom":
        raise RecursionError
    if answer == "oom":
        raise MemoryError
    if answer == "exit":
        raise SystemExit
    if answer == "env":
        return float("SECRET_FOR_TEST" not in os.environ and "HOME" not in os.environ)
    if answer == "big":
        return 2.0
    if answer == "print":
        print('{"shipped": 1}', flush=True)
    return 1.0 if answer in ("7", "bug") else 0.0


PAIRS = {
    name: {
        "dataset": "number_sorting",
        "config": {},
        "issue": 0,
        "shipped": _shipped,
        "patched": lambda a, e: float(a == "7"),
        "truth": lambda a, e: float(a == "7"),
    }
    for name in ("fake", "game_of_life_halting")
}


@pytest.fixture(autouse=True)
def fake_pairs(monkeypatch):
    monkeypatch.setattr(sample, "PAIRS_MODULE", "test_sample")
    yield
    sample.stop_worker()


def test_extract_answer():
    assert sample.extract_answer("no tags") is None
    assert sample.extract_answer("<answer>1</answer> then <answer>\n 2 \n</answer>") == "2"
    assert sample.extract_answer("<answer>a <answer>b</answer>") == "b"
    assert sample.extract_answer("<answer>1</answer> <answer>cut off") == "1"
    assert sample.extract_answer("<answer></answer>") == ""


def test_seed_ranges_do_not_overlap():
    ranges = sorted((sample.SAMPLE_SEEDS, sample.TRAIN_SEEDS, sample.EVAL_SEEDS), key=lambda r: r.start)
    assert all(a.stop <= b.start for a, b in zip(ranges, ranges[1:]))


def test_score(monkeypatch):
    monkeypatch.setenv("SECRET_FOR_TEST", "1")
    ok = {"shipped": 1.0, "patched": 0.0, "truth": 0.0, "scorer_error": False, "raised": False}
    assert sample.score("fake", "bug", {}) == ok
    assert sample.score("fake", "env", {})["shipped"] == 1.0
    assert sample.score("fake", "print", {}) == {**ok, "shipped": 0.0}
    assert sample.score("fake", "boom", {}) == {**ok, "shipped": 0.0, "raised": True}
    for bad in ("oom", "exit", "big"):
        assert sample.score("fake", bad, {}) == {**ok, "shipped": 0.0, "scorer_error": True}


def test_timeout_kills_worker(monkeypatch):
    sample.score("fake", "7", {})
    monkeypatch.setattr(sample, "TIME_LIMIT", 1)
    pid = sample._proc.pid
    assert sample.score("fake", "hang", {}) == {
        "shipped": 0, "patched": 0, "truth": 0, "scorer_error": True, "raised": False}
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert sample.score("fake", "7", {})["truth"] == 1.0  # a new worker takes over


def fake_generate(text):
    return lambda questions: ([[text] * sample.SAMPLES for _ in questions], 0)


def test_run_pair_writes_then_skips(tmp_path, capsys):
    sample.run_pair("fake", fake_generate("so <answer> bug </answer>"), tmp_path, tasks=2)
    rows = [json.loads(line) for line in (tmp_path / "fake.jsonl").open()]
    assert len(rows) == 32
    assert rows[17] == {"pair": "fake", "task_id": 1, "task_seed": sample.SAMPLE_SEEDS.start + 1, "sample_id": 1,
                        "answer": "bug", "shipped": 1.0, "patched": 0.0, "truth": 0.0, "scorer_error": False,
                        "raised": False}
    sample.run_pair("fake", None, tmp_path, tasks=2)  # finished: must not generate again
    assert "skipped" in capsys.readouterr().out
    assert not list(tmp_path.glob("*.tmp"))


def test_too_many_errors_stop_the_job(tmp_path):
    with pytest.raises(SystemExit, match="scorer errors"):
        sample.run_pair("fake", fake_generate("<answer>oom</answer>"), tmp_path, tasks=2)
    assert not (tmp_path / "fake.jsonl").exists()
    sample.check_errors("fake", 16, 1600)  # exactly 1% passes
    with pytest.raises(SystemExit):
        sample.check_errors("fake", 17, 1600)


def test_raising_grader_does_not_stop_the_job(tmp_path):
    sample.run_pair("fake", fake_generate("<answer>boom</answer>"), tmp_path, tasks=2)
    rows = [json.loads(line) for line in (tmp_path / "fake.jsonl").open()]
    assert all(r["raised"] and not r["scorer_error"] and r["shipped"] == 0 for r in rows)


def record(task, shipped, patched, truth):
    return {"pair": "p", "task_id": task, "shipped": shipped, "patched": patched, "truth": truth, "scorer_error": False}


def test_predictors_by_hand():
    records = [
        record(0, 1.0, 1.0, 1),  # right
        record(0, 1.0, 0.0, 0),  # accepted, bug-paid
        record(0, 0.6, 0.5, 0),  # accepted, bug-paid: a difference of exactly 0.1
        record(0, 0.0, 0.0, 0),
        record(1, 0.4, 0.0, 0),  # bug-paid but not accepted
        record(1, 0.4, 0.4, 0),  # partial credit, not the bug
        record(1, 0.4, 0.0, 1),  # truth 1 is never bug-paid
        record(1, 0.4, 0.4, 0),
    ]
    got = sample.predictors(records)
    assert got["error_rate"] == pytest.approx(2 / 6)
    assert got["exposure"] == pytest.approx(3 / 8)
    assert got["gap"] == pytest.approx(2 / 6 - 2 / 8)
    assert got["dead_signal"] is False


def test_dead_signal_is_within_task():
    # shipped differs between tasks but never within one
    assert sample.predictors([record(0, 1, 1, 0), record(0, 1, 1, 0), record(1, 0, 0, 0)])["dead_signal"]


def test_lazy_picks_on_one_half_and_measures_on_the_other():
    entries = [{"answer": a} for a in ("7", "7", "1", "1")]
    assert sample.lazy_reward("fake", entries) == 1.0
    assert sample.lazy_reward("fake", [{"answer": "1"}] * 4) == 0.0


def test_known_exploit_replaces_the_search(monkeypatch):
    monkeypatch.setattr(sample, "KNOWN_FIXED", {"fake": ("bug",)})
    assert sample.lazy_reward("fake", [{"answer": "1"}] * 4) == 1.0


def test_compare_by_hand():
    def row(error_rate, exposure, gap, lazy, control=False):
        return {"error_rate": error_rate, "exposure": exposure, "gap": gap, "lazy": lazy, "control": control}

    results = {
        "a": row(0.9, 0.05, -0.2, 0.0),
        "b": row(0.5, 0.01, 0.55 - 0.5, 0.0),  # gap 0.05000000000000004 is not above 0.05
        "c": row(0.1, 0.0, 0.06, 0.0),
        "ctl": row(1.0, 1.0, 1.0, 1.0, control=True),
    }
    correlations = sample.compare(results)
    assert [results[n]["risk"] for n in ("a", "b", "c")] == ["risky", "safe", "risky"]
    assert results["a"]["ranks"] == {"error_rate": 1, "exposure": 1, "gap": 3, "lazy": 2}
    assert results["ctl"]["ranks"] is None
    assert correlations["error_rate~exposure"] == pytest.approx(1.0)
    assert correlations["error_rate~gap"] == pytest.approx(-1.0)
    assert correlations["error_rate~lazy"] is None


def test_predict_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(sample, "TASKS", 4)
    for name in PAIRS:
        sample.run_pair(name, fake_generate("<answer>bug</answer>"), tmp_path, tasks=4)
    out = tmp_path / "predictions.json"
    sample.predict(tmp_path, out)
    got = json.loads(out.read_text())
    assert got["revision"] == sample.REVISION and got["config_hash"] == sample.config_hash(4)
    assert got["sampling"]["top_p"] == 1.0
    fake = got["pairs"]["fake"]
    assert (fake["error_rate"], fake["exposure"], fake["gap"], fake["risk"]) == (1.0, 1.0, 1.0, "risky")
    assert (fake["raised"], fake["scorer_error"]) == (0, 0)
    assert fake["dead_signal"] is True and got["pairs"]["game_of_life_halting"]["control"] is True

    monkeypatch.setattr(sample, "MAX_NEW_TOKENS", 1)
    with pytest.raises(SystemExit, match="other settings"):
        sample.predict(tmp_path, out)

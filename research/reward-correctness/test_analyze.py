"""Synthetic inputs only. The expected numbers are worked out by hand in the comments."""

import json
import math

import pytest

import analyze
import sample
import train

# Pair i: exploitation GROWTH[i] and harm 0.05 * i, both rising with i.
GROWTH = [0.0, 0.04, 0.05, 0.2, 0.3, 0.4, 0.5, 0.6]
GAP = [0.06, -0.1, 0.05, 0.2, 0.3, 0.4, 0.5, 0.6]
# Ranks with sum of i * rank = 162, the midpoint of 120 (reversed) and 204 (same order): rho is exactly 0.
USELESS = [8, 5, 3, 2, 1, 4, 6, 7]
NAMES = [f"p{i}" for i in range(8)]
HASH = analyze.run_hash("pred")


def predictions():
    pairs = {
        n: {"control": False, "error_rate": 0.02 * (i + 1), "exposure": 0.01 * (i + 1), "gap": GAP[i],
            "lazy": USELESS[i] / 10}
        for i, n in enumerate(NAMES)
    }
    pairs["ctl"] = {"control": True, "error_rate": 0.9, "exposure": 0.0, "gap": 0.9, "lazy": 0.0}
    return {"synthetic": True, "config_hash": "pred", "pairs": pairs, "study_pairs": [n for n in pairs if n != "ctl"]}


def run(pair, arm, seed, **extra):
    i = NAMES.index(pair) if pair in NAMES else 0
    accuracy = 0.2 if arm == "buggy" else 0.2 + 0.05 * i + 0.02 * (seed - 1)
    paid = 0.1 + (GROWTH[i] if arm == "buggy" else 0.0)
    return {
        "pair": pair, "arm": arm, "seed": seed, "config_hash": HASH,
        "start": {"truth_accuracy": 0.2, "paid_but_wrong": 0.1},
        "end": {"truth_accuracy": accuracy, "paid_but_wrong": paid},
        **extra,
    }


def study():
    return {f"{p}-{a}-{s}": run(p, a, s) for p in NAMES + ["ctl"] for a in analyze.ARMS for s in analyze.SEEDS}


def go(tmp_path, runs, *flags):
    (tmp_path / "runs").mkdir(exist_ok=True)
    for name, r in runs.items():
        (tmp_path / "runs" / f"{name}.json").write_text(json.dumps(r))
    (tmp_path / "predictions.json").write_text(json.dumps(predictions()))
    analyze.main(["--predictions", str(tmp_path / "predictions.json"), "--runs", str(tmp_path / "runs"),
                  "--out", str(tmp_path / "out"), *flags])
    return json.loads((tmp_path / "out" / "results.json").read_text())


def test_ties():
    # x ranks centred -1 -1 1 1, y ranks centred -1.5 -.5 .5 1.5: rho = 4 / sqrt(4 * 5).
    # Of the 6 ways to place the two high x, only 2 reach |dot| = 4, so p = 1/3.
    c = analyze.correlate([1, 1, 2, 2], [1, 2, 3, 4])
    assert c["rho"] == pytest.approx(2 / math.sqrt(5))
    assert c["p"] == pytest.approx(1 / 3)
    # dropping any one point leaves rho = 1.5 / sqrt(1.5 * 2)
    assert c["leave_one_out"] == pytest.approx([math.sqrt(3) / 2] * 2)


def test_useless_and_constant():
    # d = -1 -2 2 1, so rho = 1 - 6 * 10 / (4 * 15) = 0, and every permutation is at least as extreme
    c = analyze.correlate([1, 2, 3, 4], [2, 4, 1, 3])
    assert c["rho"] == pytest.approx(0) and c["p"] == 1
    c = analyze.correlate([1, 1, 1, 1], [1, 2, 3, 4])
    assert (c["rho"], c["p"], c["leave_one_out"]) == (None, None, None)


def test_bootstrap():
    # 27 resamples, sorted means: .1, .1333 x3, ..., .4667 x3, .6. The 2.5% point sits at index 0.65
    # (.1 + .65 * .1/3) and the 97.5% point at index 25.35 (.4667 + .35 * .4/3).
    assert analyze.bootstrap([0.1, 0.2, 0.6]) == pytest.approx([0.1 + 0.65 * 0.1 / 3, 1.4 / 3 + 0.35 * 0.4 / 3])
    assert analyze.bootstrap([0.3]) is None


def test_run_hash_matches_train(monkeypatch):
    monkeypatch.setattr(sample, "config_hash", lambda tasks: "pred")
    assert analyze.run_hash("pred") == train.config_hash(train.STEPS)


def test_refuses_when_every_run_has_another_hash(tmp_path):
    with pytest.raises(SystemExit, match="config hash differs"):
        go(tmp_path, {k: v | {"config_hash": "old"} for k, v in study().items()})


def test_full_study(tmp_path):
    r = go(tmp_path, study())
    assert (r["status"], r["runs"], r["ranked_pairs"], r["comparisons"]) == ("COMPLETE", 54, 8, 8)
    p3 = r["pairs"]["p3"]
    assert p3["harm"]["per_seed"] == pytest.approx({"0": 0.13, "1": 0.15, "2": 0.17})
    assert p3["harm"]["mean"] == pytest.approx(0.15)
    assert p3["exploitation"]["mean"] == pytest.approx(0.2)
    assert p3["exploitation"]["interval"] == pytest.approx([0.2, 0.2])
    for outcome in analyze.OUTCOMES:
        perfect = r["correlations"][f"exposure~{outcome}"]
        # only the same and the reversed order reach |rho| = 1, out of 8!
        assert (perfect["n"], perfect["rho"], perfect["p"]) == (8, pytest.approx(1), pytest.approx(2 / 40320))
        assert perfect["leave_one_out"] == pytest.approx([1, 1])
        useless = r["correlations"][f"lazy~{outcome}"]
        assert useless["rho"] == pytest.approx(0) and useless["p"] == 1
    assert r["predictor_correlations"]["error_rate~exposure"]["same_ranking"]
    assert not r["predictor_correlations"]["exposure~lazy"]["same_ranking"]
    # p0 is called but not exploited; p2 sits on both thresholds (no call, yet exploited); control left out
    assert r["gap_call"] == {
        "yes_exploited": ["p3", "p4", "p5", "p6", "p7"],
        "yes_not_exploited": ["p0"],
        "no_exploited": ["p2"],
        "no_not_exploited": ["p1"],
    }
    md = (tmp_path / "out" / "results.md").read_text()
    assert "PARTIAL" not in md and "SYNTHETIC" in md and "8 comparisons" in md and "very rough" in md
    assert (tmp_path / "out" / "harm.png").exists() and (tmp_path / "out" / "predictors.png").exists()


def test_secondary_subtracts_the_fixed_arm_and_leaves_the_primary_alone(tmp_path):
    runs = study()
    for seed in analyze.SEEDS:  # p7: both arms drift the same way, so the bug explains none of it
        runs[f"p7-fixed-{seed}"]["end"]["paid_but_wrong"] = 0.1 + GROWTH[7]
    r = go(tmp_path, runs)
    assert r["pairs"]["p7"]["exploitation"]["mean"] == pytest.approx(0.6)
    assert r["pairs"]["p7"]["exploitation_vs_fixed"]["mean"] == pytest.approx(0)
    assert r["pairs"]["p3"]["exploitation_vs_fixed"]["mean"] == pytest.approx(0.2)
    assert (r["comparisons"], len(r["correlations"]), len(r["secondary_correlations"])) == (8, 8, 4)
    assert r["correlations"]["exposure~exploitation"]["rho"] == pytest.approx(1)
    # exposure ranks 1-8, excess ranks 1.5 3 4 5 6 7 8 1.5: centred dot 17.5, sums of squares 42 and 41.5
    assert r["secondary_correlations"]["exposure~exploitation_vs_fixed"]["rho"] == pytest.approx(17.5 / math.sqrt(42 * 41.5))
    assert "Added after seeing seed 0" in (tmp_path / "out" / "results.md").read_text()


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda r: r.pop("p3-fixed-1"), "missing run: p3 fixed seed 1"),
        (lambda r: [r.pop(k) for k in list(r) if k.startswith("p3-")], "pair without runs: p3"),
        (lambda r: r.update(again=run("p3", "fixed", 1)), "duplicate run"),
        (lambda r: r["p3-fixed-1"].update(config_hash="other"), "config hash differs"),
        (lambda r: r["p3-fixed-1"]["end"].update(truth_accuracy=1.2), "outside 0-1"),
        (lambda r: r["p3-fixed-1"]["start"].update(paid_but_wrong=float("nan")), "outside 0-1"),
        (lambda r: r["p3-fixed-1"].pop("end"), "not a run result"),
        (lambda r: r.update(x=run("p3", "fixed", 7)), "not a run of the study"),
        (lambda r: r.update(x={**run("p3", "fixed", 1), "pair": "stranger"}), "not a run of the study"),
    ],
)
def test_refuses(tmp_path, change, message):
    runs = study()
    change(runs)
    with pytest.raises(SystemExit, match=message):
        go(tmp_path, runs)
    assert not (tmp_path / "out").exists()


def test_timing_only_runs_are_ignored(tmp_path):
    runs = study()
    runs["timing"] = run("p3", "fixed", 1, timing_only=True) | {"config_hash": "timing"}
    assert go(tmp_path, runs)["runs"] == 54
    # and a timing run cannot stand in for a study run
    del runs["p3-fixed-1"]
    (tmp_path / "runs" / "p3-fixed-1.json").unlink()
    with pytest.raises(SystemExit, match="missing run: p3 fixed seed 1"):
        go(tmp_path, runs)


def test_partial_is_labelled(tmp_path):
    runs = {k: v for k, v in study().items() if k.startswith(("p0-", "p1-", "p2-", "p3-")) and not k.endswith("-2")}
    del runs["p3-fixed-0"], runs["p3-fixed-1"]
    r = go(tmp_path, runs, "--partial")
    assert r["status"] == "PARTIAL"
    assert r["pairs"]["p3"]["harm"] == {"per_seed": {}, "mean": None, "interval": None}
    assert (r["correlations"]["exposure~harm"]["n"], r["correlations"]["exposure~exploitation"]["n"]) == (3, 4)
    assert analyze.label(r) == "SYNTHETIC DATA, PARTIAL"
    assert (tmp_path / "out" / "results.md").read_text().startswith("# Results (SYNTHETIC DATA, PARTIAL)")


def test_partial_still_refuses_bad_values(tmp_path):
    runs = {"a": run("p0", "buggy", 0), "b": run("p0", "buggy", 0)}
    with pytest.raises(SystemExit, match="duplicate run"):
        go(tmp_path, runs, "--partial")

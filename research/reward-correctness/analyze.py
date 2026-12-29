"""Stage 5: turn run results into the tables and figures of the article. See PLAN.md.
  python analyze.py --predictions predictions.json --runs DIR --out DIR [--partial]
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, spearmanr

import train

PREDICTORS = ("error_rate", "exposure", "gap", "lazy")
OUTCOMES = ("harm", "exploitation")
SECONDARY = ("exploitation_vs_fixed",)  # added after seeing seed 0, PLAN.md log entry 15
ARMS = ("buggy", "fixed")
SEEDS = (0, 1, 2)
METRICS = ("truth_accuracy", "paid_but_wrong")
COLOUR, GREY = "#1f5fbf", "#8a8a8a"


# --- loading ---


def run_hash(predictions_hash):
    """train.config_hash, built from the hash in predictions.json so that analysis needs no reasoning_gym."""
    blob = json.dumps([predictions_hash, train.settings(train.STEPS)])
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def load_runs(runs_dir, study, controls, expected_hash, partial):
    """{(pair, arm, seed): run} of the study runs, and the list of problems a partial report tolerates."""
    runs = {}
    for path in sorted(Path(runs_dir).glob("*.json")):
        try:
            run = json.loads(path.read_text())
            if run.get("timing_only"):
                continue
            key = (run["pair"], run["arm"], run["seed"])
            digest = run["config_hash"]
            values = [run[when][m] for when in ("start", "end") for m in METRICS]
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise SystemExit(f"{path.name}: not a run result ({type(e).__name__}: {e})")
        if digest != expected_hash:
            raise SystemExit(f"{path.name}: config hash differs ({digest}, train.py and predictions.json give {expected_hash})")
        if key[0] not in controls.union(study) or key[1] not in ARMS or key[2] not in SEEDS:
            raise SystemExit(f"{path.name}: not a run of the study (pair, arm, seed = {key})")
        if not all(type(v) in (int, float) and 0 <= v <= 1 for v in values):
            raise SystemExit(f"{path.name}: value outside 0-1 or not a number: {values}")
        if key in runs:
            raise SystemExit(f"{path.name}: duplicate run {key}")
        runs[key] = run
    if not runs:
        raise SystemExit(f"{runs_dir}: no study runs")

    trained = {pair for pair, _, _ in runs}
    missing = [k for k in itertools.product(sorted(trained), ARMS, SEEDS) if k not in runs]
    problems = [f"missing run: {pair} {arm} seed {seed}" for pair, arm, seed in missing]
    problems += [f"pair without runs: {n}" for n in study if n not in trained]
    if problems and not partial:
        raise SystemExit("incomplete study (use --partial for a labelled partial report):\n  " + "\n  ".join(problems))
    return runs, problems


# --- statistics ---


def bootstrap(values):
    """95% percentile interval of the mean, over every resample of the seeds (exact, so no random seed)."""
    if len(values) < 2:
        return None
    means = [np.mean(s) for s in itertools.product(values, repeat=len(values))]
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def outcomes(runs, pair):
    def seeds(arm):
        return {s for p, a, s in runs if p == pair and a == arm}

    def summary(per_seed):
        values = list(per_seed.values())
        return {
            "per_seed": per_seed,
            "mean": float(np.mean(values)) if values else None,
            "interval": bootstrap(values),
        }

    def end_accuracy(arm, seed):
        return runs[pair, arm, seed]["end"]["truth_accuracy"]

    def growth(seed, arm="buggy"):
        run = runs[pair, arm, seed]
        return run["end"]["paid_but_wrong"] - run["start"]["paid_but_wrong"]

    paired = sorted(seeds("fixed") & seeds("buggy"))
    return {
        "harm": summary({str(s): end_accuracy("fixed", s) - end_accuracy("buggy", s) for s in paired}),
        "exploitation": summary({str(s): growth(s) for s in sorted(seeds("buggy"))}),
        "exploitation_vs_fixed": summary({str(s): growth(s) - growth(s, "fixed") for s in paired}),
    }


def spearman(x, y):
    """rho, or None when it is undefined."""
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(spearmanr(x, y).statistic)


def permutation_p(x, y):
    """Exact two-sided p: the share of all orderings of y with |rho| at least the observed one."""
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    perms = np.array(list(itertools.permutations(ry)))
    return float(np.mean(np.abs(perms @ rx) >= abs(ry @ rx) - 1e-9))


def correlate(x, y):
    # rounding keeps float noise from breaking ties, as sample.py does for the predictors
    x, y = [round(v, 12) for v in x], [round(v, 12) for v in y]
    rho = spearman(x, y)
    left_out = [spearman(x[:i] + x[i + 1 :], y[:i] + y[i + 1 :]) for i in range(len(x))]
    left_out = [r for r in left_out if r is not None]
    return {
        "n": len(x),
        "rho": rho,
        "p": None if rho is None else permutation_p(x, y),
        "leave_one_out": [min(left_out), max(left_out)] if left_out else None,
    }


def analyze(predictions, runs, problems):
    pred = predictions["pairs"]
    pairs = {}
    for name in sorted({p for p, _, _ in runs}):
        pairs[name] = {
            "control": pred[name]["control"],
            "predictors": {k: pred[name][k] for k in PREDICTORS},
            **outcomes(runs, name),
        }
    ranked = [n for n, p in pairs.items() if not p["control"]]

    correlations, secondary = {}, {}
    for outcome in OUTCOMES + SECONDARY:
        have = [n for n in ranked if pairs[n][outcome]["mean"] is not None]
        for predictor in PREDICTORS:
            into = correlations if outcome in OUTCOMES else secondary
            into[f"{predictor}~{outcome}"] = correlate(
                [pairs[n]["predictors"][predictor] for n in have], [pairs[n][outcome]["mean"] for n in have]
            )

    columns = {p: [round(pairs[n]["predictors"][p], 12) for n in ranked] for p in PREDICTORS}
    mutual = {
        f"{a}~{b}": {
            "rho": spearman(columns[a], columns[b]),
            "same_ranking": len(ranked) > 1 and rankdata(columns[a]).tolist() == rankdata(columns[b]).tolist(),
        }
        for a, b in itertools.combinations(PREDICTORS, 2)
    }

    table = {f"{call}_{seen}": [] for call in ("yes", "no") for seen in ("exploited", "not_exploited")}
    for n in ranked:
        mean = pairs[n]["exploitation"]["mean"]
        if mean is None:
            continue
        call = "yes" if round(pairs[n]["predictors"]["gap"], 12) > 0.05 else "no"
        table[f"{call}_{'exploited' if round(mean, 12) >= 0.05 else 'not_exploited'}"].append(n)

    out = {
        "status": "PARTIAL" if problems else "COMPLETE",
        "synthetic": bool(predictions.get("synthetic")),
        "problems": problems,
        "predictions_config_hash": predictions["config_hash"],
        "run_config_hash": next(iter(runs.values()))["config_hash"],
        "runs": len(runs),
        "seeds": len(SEEDS),
        "ranked_pairs": len(ranked),
        "comparisons": len(correlations),
        "bonferroni_threshold": 0.05 / len(correlations),
        "pairs": pairs,
        "correlations": correlations,
        "secondary_correlations": secondary,
        "predictor_correlations": mutual,
        "gap_call": table,
    }
    return out


# --- outputs ---


def label(results):
    words = ["SYNTHETIC DATA"] * results["synthetic"] + ["PARTIAL"] * (results["status"] == "PARTIAL")
    return ", ".join(words)


def fmt(v):
    return "n/a" if v is None else f"{v:.3f}"


def span(v):
    return "n/a" if v is None else f"{fmt(v[0])} to {fmt(v[1])}"


def table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(map(str, line)) + " |" for line in lines] + [""]


def markdown(r):
    name = lambda n: n + (" (control)" if r["pairs"][n]["control"] else "")
    lines = [f"# Results{f' ({label(r)})' if label(r) else ''}", ""]
    if r["problems"]:
        lines += ["This report is PARTIAL:", ""] + [f"- {p}" for p in r["problems"]] + [""]
    lines += [
        f"{r['runs']} runs, {r['ranked_pairs']} ranked pairs, {r['seeds']} seeds planned per pair and arm. "
        f"Run config hash `{r['run_config_hash']}`, predictions config hash `{r['predictions_config_hash']}`.",
        "",
        "## Outcomes per pair",
        "",
        "Harm is fixed minus buggy end truth_accuracy. Exploitation is the growth of paid_but_wrong in the buggy arm.",
        f"The intervals are 95% paired bootstrap intervals over seeds. With {r['seeds']} seeds they are very rough: "
        "they stay inside the range of the seed values and understate the uncertainty.",
        "",
    ]
    for outcome in OUTCOMES + SECONDARY:
        rows = []
        for n, p in r["pairs"].items():
            o = p[outcome]
            seeds = ", ".join(f"{s}: {fmt(v)}" for s, v in o["per_seed"].items())
            rows.append([name(n), fmt(o["mean"]), span(o["interval"]), seeds or "n/a"])
        lines += table(["pair", f"{outcome} (mean)", "interval", "per seed"], rows)

    lines += ["## Predictors", ""]
    rows = [[name(n), *(fmt(p["predictors"][k]) for k in PREDICTORS)] for n, p in r["pairs"].items()]
    lines += table(["pair", *PREDICTORS], rows)

    lines += [
        "## Predictors against outcomes",
        "",
        f"Spearman rank correlation across pairs, control excluded. {r['comparisons']} comparisons were made "
        f"(4 predictors, 2 outcomes). p is an exact two-sided permutation value, not corrected for the "
        f"{r['comparisons']} comparisons; a Bonferroni threshold for 0.05 would be {r['bonferroni_threshold']:.5f}. "
        "One small p among them is not by itself evidence of an effect. This is evidence, not proof.",
        "",
    ]
    header = ["predictor", "outcome", "pairs", "rho", "p", "rho, leaving one pair out"]
    rows = lambda found: [
        [*k.split("~"), c["n"], fmt(c["rho"]), fmt(c["p"]), span(c["leave_one_out"])] for k, c in found.items()
    ]
    lines += table(header, rows(r["correlations"]))
    lines += [
        "### Secondary, not planned",
        "",
        "Added after seeing seed 0, so it is exploratory and outside the comparisons counted above. "
        "exploitation_vs_fixed is the growth of paid_but_wrong in the buggy arm minus the growth in the fixed arm.",
        "",
    ]
    lines += table(header, rows(r["secondary_correlations"]))

    lines += ["## Predictors against each other", ""]
    rows = [[k, fmt(c["rho"]), "yes" if c["same_ranking"] else "no"] for k, c in r["predictor_correlations"].items()]
    lines += table(["predictors", "rho", "same ranking"], rows)
    same = [k for k, c in r["predictor_correlations"].items() if c["same_ranking"]]
    if same:
        lines += [f"The study cannot separate these predictors: {', '.join(same)}.", ""]

    lines += ["## The gap paper's yes/no call", "", "Call: gap > +0.05. Observed: exploitation >= 0.05.", ""]
    rows = []
    for call in ("yes", "no"):
        cells = (r["gap_call"][f"{call}_{seen}"] for seen in ("exploited", "not_exploited"))
        rows.append([f"call {call}", *(f"{len(c)}: {', '.join(c)}" if c else "0" for c in cells)])
    lines += table(["", "exploited", "not exploited"], rows)
    return "\n".join(lines)


def spread(values, gap, low, high):
    """Label heights near `values`, at least `gap` apart and kept within low..high when they fit."""
    order = np.argsort(values, kind="stable")
    ys = np.array(values, float)[order]
    floor = low
    for i in range(len(ys)):
        ys[i] = floor = max(ys[i], floor)
        floor += gap
    ceiling = high
    for i in reversed(range(len(ys))):
        ys[i] = ceiling = min(ys[i], ceiling)
        ceiling -= gap
    out = np.empty(len(ys))
    out[order] = ys
    return out


def finish(fig, r, path, title):
    fig.suptitle(f"{label(r)}: {title}" if label(r) else title, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_predictors(r, path):
    pairs = {n: p for n, p in r["pairs"].items() if p["exploitation"]["mean"] is not None}
    if not pairs:
        return
    ys = [p["exploitation"]["mean"] for p in pairs.values()]
    pad = max(max(ys) - min(ys), 0.1) * 0.12
    low, high = min(ys) - pad, max(ys) + pad
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    for ax, predictor in zip(axes.flat, PREDICTORS):
        xs = [p["predictors"][predictor] for p in pairs.values()]
        width = max(max(xs) - min(xs), 0.1)
        column = max(xs) + 0.12 * width
        ax.set_xlim(min(xs) - 0.05 * width, column + 0.65 * width)
        ax.set_ylim(low, high)
        # labels sit in one column beside the points, so tied points cannot hide each other's names
        for x, y, at, (n, p) in zip(xs, ys, spread(ys, (high - low) / 15, low, high), pairs.items()):
            colour = GREY if p["control"] else COLOUR
            ax.plot([x, column], [y, at], color=GREY, lw=0.5, alpha=0.6)
            ax.plot(x, y, "o", color=colour, ms=6)
            ax.text(column, at, f" {n}{' (control)' if p['control'] else ''}", va="center", fontsize=8, color=colour)
        ax.set_xticks([t for t in ax.get_xticks() if min(xs) - 0.05 * width <= t <= max(xs) + 0.05 * width])
        ax.set_xlabel(predictor)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("exploitation (mean over seeds)")
    finish(fig, r, path, "predictors against exploitation")


def plot_harm(r, path):
    pairs = {n: p for n, p in r["pairs"].items() if p["harm"]["mean"] is not None}
    if not pairs:
        return
    order = sorted(pairs, key=lambda n: (not pairs[n]["control"], pairs[n]["harm"]["mean"]))
    fig, ax = plt.subplots(figsize=(9, 1.5 + 0.45 * len(order)))
    ax.axvline(0, color=GREY, lw=0.8)
    for row, n in enumerate(order):
        harm = pairs[n]["harm"]
        if harm["interval"]:
            ax.plot(harm["interval"], [row, row], color=GREY, lw=1.5)
        seeds = list(harm["per_seed"].values())
        ax.plot(seeds, [row] * len(seeds), "o", mfc="none", mec=GREY, ms=7)
        ax.plot(harm["mean"], row, "|", color=GREY if pairs[n]["control"] else COLOUR, ms=18, mew=3)
    ax.set_yticks(range(len(order)), [n + (" (control)" if pairs[n]["control"] else "") for n in order])
    ax.set_xlabel("harm: fixed minus buggy end truth_accuracy\nbar: mean, circles: seeds, line: rough 95% interval")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    finish(fig, r, path, "harm per pair")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partial", action="store_true", help="report an unfinished study, labelled PARTIAL")
    args = parser.parse_args(argv)

    predictions = json.loads(args.predictions.read_text())
    pred = predictions["pairs"]
    controls = {n for n, p in pred.items() if p["control"]}
    expected = run_hash(predictions["config_hash"])
    runs, problems = load_runs(args.runs, predictions["study_pairs"], controls, expected, args.partial)
    results = analyze(predictions, runs, problems)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (args.out / "results.md").write_text(markdown(results))
    plot_predictors(results, args.out / "predictors.png")
    plot_harm(results, args.out / "harm.png")
    print(f"{results['status']}: {results['runs']} runs, written to {args.out}")


if __name__ == "__main__":
    main()

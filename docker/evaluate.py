#!/usr/bin/env python3
"""Compare paper_experiments results with Table II of the ICRA 2026 paper.

Metric, as in the authors' examples/tables.py (branch "robust", commit 14934a50):
the target is the median final cost of "ours" (Implicit); for every run take the
first iteration, and its time, with cost <= 1.01 * target; report medians over the
runs that get there. A formulation that never gets there is "-".

Criteria (written before the first run):
 C1 median final cost of ours within 0.1 % of the authors' own results, in >= 95 % of
    the data sets that reach the optimum within the limits
 C2 iterations of ours within max(3, 20 %) of Table II in >= 87 % of the data sets
 C3 iterations of the two baselines within max(3, 30 %) in >= 80 % of the cells
 C4 ours is the fastest of the three in >= 90 % of the data sets; speed-up over the
    baselines divided by the paper's: median in [0.67, 1.5] and >= 75 % within [0.5, 2]
 C5 where the paper has "-" for a baseline it does not get there here, in >= 80 %
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORMS = ["Implicit", "Explicit", "ExplicitVarPro"]  # ours, original, original + VarPro
CODES = {2: "Implicit", 0: "Explicit", 1: "ExplicitVarPro"}
# optimum is zero, or not reached within 250 iterations in the authors' own results
NO_COST_CHECK = {"pgo/parking-garage", "snl/parking-garage_snl",
                 "snl/city10000_snl", "snl/sphere2500_snl"}


def load_table():
    """Table II as a dictionary."""
    table = json.loads((HERE / "table2.json").read_text(encoding="utf-8"))
    table.pop("_comment")
    return table


def load_runs(out, key):
    """Collect the runs of a data set over all repetitions."""
    runs = []
    for path in sorted(Path(out).glob(f"rep*/{key.replace('/', '__')}/*/*/results.json")):
        runs += json.loads(path.read_text(encoding="utf-8"))
    return runs


def measure(runs):
    """Return (target, final costs, {formulation: (iters, time, reached, total)})."""
    runs = [r for r in runs if r["costs"] and "rank5_" in r["init_file"]]
    final = [r["costs"][-1] for r in runs if CODES.get(r["formulation"]) == "Implicit"]
    target = statistics.median(final)
    result = {}
    for form in FORMS:
        iters, times, total = [], [], 0
        for r in runs:
            if CODES.get(r["formulation"]) != form:
                continue
            total += 1
            hit = next((i for i, c in enumerate(r["costs"]) if c <= 1.01 * target), None)
            if hit is not None:
                iters.append(hit)
                times.append(r["times"][hit])
        result[form] = (int(statistics.median(iters)) if iters else None,
                        statistics.median(times) if times else None, len(iters), total)
    return target, result


def share(flags):
    """Share of true values (1 when the list is empty)."""
    return sum(flags) / len(flags) if flags else 1.0


def text(value, digits=None):
    """Format a table cell."""
    if value is None:
        return "-"
    return str(value) if digits is None else f"{value:.{digits}f}"


def report(out, keys):
    """Print the comparison and the criteria; return the exit code."""
    table = load_table()
    costs = json.loads((HERE / "reference_costs.json").read_text(encoding="utf-8"))
    c1, c2, c3, fastest, ratios, c5 = [], [], [], [], [], []
    print("\ndata set | final cost ours / authors | iterations ours, orig, orig+VP (paper) | "
          "runs that got there | time s (paper) | speed-up over orig, orig+VP (paper)")
    for key in keys:
        runs = load_runs(out, key)
        if not runs:
            print(f"{key} | no results")
            c2.append(False)
            continue
        target, res = measure(runs)
        iters = [res[f][0] for f in FORMS]
        times = [res[f][1] for f in FORMS]
        p_it, p_t = table[key]["iters"], table[key]["time"]
        if key not in NO_COST_CHECK:
            c1.append(abs(target / costs[key] - 1) <= 1e-3)
        c2.append(iters[0] is not None and abs(iters[0] - p_it[0]) <= max(3, 0.2 * p_it[0]))
        speed = []
        for j in (1, 2):
            speed.append((times[j] / max(times[0], 1e-3) if times[j] is not None else None,
                          p_t[j] / p_t[0] if p_t[j] is not None else None))
            if p_it[j] is None:
                c5.append(iters[j] is None)
                continue
            c3.append(iters[j] is not None and abs(iters[j] - p_it[j]) <= max(3, 0.3 * p_it[j]))
            if speed[-1][0] is not None:
                ratios.append(speed[-1][0] / speed[-1][1])
        fastest.append(all(t is None or times[0] <= t for t in times[1:]))
        print(f"{key} | {target:.6g} / {costs[key]:.6g} | "
              f"{', '.join(text(v) for v in iters)} ({', '.join(text(v) for v in p_it[:3])}) | "
              f"{', '.join(f'{res[f][2]}/{res[f][3]}' for f in FORMS)} | "
              f"{', '.join(text(v, 3) for v in times)} ({', '.join(text(v, 2) for v in p_t[:3])}) | "
              f"{', '.join(f'{text(a, 2)} ({text(b, 2)})' for a, b in speed)}")
    middle = statistics.median(ratios) if ratios else float("nan")
    near = share([0.5 <= r <= 2 for r in ratios])
    checks = [
        ("C1 final cost", share(c1) >= 0.95, f"{sum(c1)}/{len(c1)} within 0.1 %"),
        ("C2 iterations of ours", share(c2) >= 0.87, f"{sum(c2)}/{len(c2)}"),
        ("C3 iterations of the baselines", share(c3) >= 0.80, f"{sum(c3)}/{len(c3)}"),
        ("C4 speed", share(fastest) >= 0.9 and 0.67 <= middle <= 1.5 and near >= 0.75,
         f"ours fastest {sum(fastest)}/{len(fastest)}; speed-up / paper's: median {middle:.2f}, "
         f"{sum(0.5 <= r <= 2 for r in ratios)}/{len(ratios)} within a factor of 2"),
        ("C5 baselines that fail", share(c5) >= 0.80, f"{sum(c5)}/{len(c5)}"),
    ]
    print()
    for name, passed, detail in checks:
        print(f"[check] {name}: {'pass' if passed else 'FAIL'} ({detail})")
    passed = all(c[1] for c in checks)
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", help="output folder of run_benchmark.py")
    ap.add_argument("--keys", default=None, help="comma-separated data sets (default: all found)")
    opts = ap.parse_args()
    found = {p.name.replace("__", "/") for p in Path(opts.out).glob("rep*/*")}
    chosen = opts.keys.split(",") if opts.keys else [k for k in load_table() if k in found]
    sys.exit(report(opts.out, chosen))

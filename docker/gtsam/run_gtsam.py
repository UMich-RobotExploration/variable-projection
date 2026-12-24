#!/usr/bin/env python3
"""Run the authors' GTSAM baseline and compare with the GTSAM column of Table II.

The iteration count is the first one within 1 % of the target cost; the target and the
time of "ours" come from a run of run_benchmark.py (--compare), or from
reference_costs.json when there is none. GTSAM times are per iteration and are summed.
"""
import argparse
import itertools
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

DOCKER = Path("/opt/varpro/docker")
sys.path.insert(0, str(DOCKER))
import evaluate  # noqa: E402
import run_benchmark  # noqa: E402

KEYS = ["pgo/MIT", "pgo/intel", "pgo/M3500", "pgo/sphere2500", "pgo/torus3D", "pgo/city10000",
        "pgo/parking-garage", "raslam/single_drone", "raslam/plaza2", "raslam/plaza1",
        "raslam/mrclam/mrclam4", "raslam/mrclam/mrclam6", "snl/MIT_snl", "sfm/bal-93",
        "sfm/Replica-REPoffice0_100", "sfm/Replica-REPoffice1_100", "sfm/Replica-REProom0_100"]
PLANAR = {"MIT", "intel", "M3500", "city10000", "plaza1", "plaza2",
          "mrclam4", "mrclam6", "MIT_snl"}
PROGRAMS = {"pgo": "RASLAM_example", "raslam": "RASLAM_example",
            "snl": "SNL_example", "sfm": "BA_example"}


def main():
    """Run the selected data sets and print the comparison."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sets", default=",".join(KEYS))
    ap.add_argument("--inits", type=int, default=3)
    ap.add_argument("--compare", default=None,
                    help="output folders of run_benchmark.py, the first one with the data set counts")
    ap.add_argument("--sfm-dir", default="/sfm")
    ap.add_argument("--out", default="/opt/gtsam_results/copy")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = evaluate.load_table()
    costs = json.loads((DOCKER / "reference_costs.json").read_text(encoding="utf-8"))
    good, ratios = [], []
    for key in args.sets.split(","):
        kind, name = key.split("/")[0], key.split("/")[-1]
        pyfg = run_benchmark.pyfg_of(key, Path(args.sfm_dir))
        inits = Path("/opt/paper_inits") / key / "inits"
        if not inits.is_dir():
            inits = run_benchmark.DATA / key / "inits"
        dim = "2" if name in PLANAR else "3"
        with open(out / f"{name}.log", "w", encoding="utf-8") as log:
            for i in range(1, args.inits + 1):
                subprocess.run([f"/opt/varProj-gtsam/build/bin/{PROGRAMS[kind]}", dim, "5",
                                str(pyfg), str(inits / f"rank5_init{i}.txt")],
                               stdout=log, stderr=subprocess.STDOUT, check=False)
        folder = "raslam" if kind == "pgo" else kind
        result = Path("/opt/gtsam_results") / folder / pyfg.stem / "results.json"
        p_it, p_t = table[key]["iters"], table[key]["time"]
        if not result.exists():
            print(f"[gtsam] {key}: no result (paper {p_it[3]} iterations)", flush=True)
            good.append(False)
            continue
        shutil.copy(result, out / f"{name}.json")
        target, ours = costs[key], None
        runs = []
        for folder in args.compare.split(",") if args.compare else []:
            runs = runs or evaluate.load_runs(folder, key)
        if runs:
            target, res = evaluate.measure(runs)
            ours = res["Implicit"][1]
        iters, times, final = [], [], []
        for run in json.loads(result.read_text(encoding="utf-8")):
            total = list(itertools.accumulate(run["times"]))
            final.append(run["costs"][-1])
            hit = next((i for i, c in enumerate(run["costs"]) if c <= 1.01 * target), None)
            if hit is not None:
                # tables.py puts the initial cost twice in front: index + 1
                iters.append(hit + 1)
                times.append(total[hit])
        med = int(statistics.median(iters)) if iters else None
        sec = statistics.median(times) if times else None
        good.append(med is not None and abs(med - p_it[3]) <= max(3, 0.3 * p_it[3]))
        speed = sec / max(ours, 1e-3) if sec is not None and ours is not None else None
        if speed is not None:
            ratios.append(speed / (p_t[3] / p_t[0]))
        print(f"[gtsam] {key}: final cost {statistics.median(final):.6g} (target {target:.6g}); "
              f"iterations {evaluate.text(med)} (paper {p_it[3]}), {len(iters)}/{len(final)} runs; "
              f"time {evaluate.text(sec, 2)} s (paper {p_t[3]}); GTSAM / ours "
              f"{evaluate.text(speed, 2)} (paper {p_t[3] / p_t[0]:.2f})", flush=True)
    middle = statistics.median(ratios) if ratios else float("nan")
    passed = evaluate.share(good) >= 0.8
    print(f"[gtsam] iterations within max(3, 30 %): {sum(good)}/{len(good)}; "
          f"(GTSAM / ours) / paper's: median {middle:.2f}")
    print(f"[gtsam] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

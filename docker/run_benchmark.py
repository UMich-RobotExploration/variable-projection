#!/usr/bin/env python3
"""Run bin/paper_experiments on data sets of Table II and compare with the paper.

Every data set gets its own scratch folder with links to the .pyfg file and the
initialisations, because the program skips folders that already hold results.json
(the repository ships those files) and writes its results next to the data.
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import evaluate

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "examples" / "data"
FORMS = ["Explicit", "ExplicitVarPro", "Implicit"]

QUICK = ["pgo/MIT", "pgo/intel", "pgo/M3500", "pgo/torus3D", "pgo/sphere2500",
         "raslam/single_drone", "raslam/plaza2", "snl/MIT_snl", "snl/intel_snl"]
SMALL_SFM = ["sfm/bal-93", "sfm/Replica-REPoffice0_100", "sfm/Replica-REPoffice1_100",
             "sfm/Replica-REProom0_100", "sfm/Replica-REProom1_100", "sfm/MipNerf-garden"]


def select(name):
    """Return the data sets of a named selection or of a comma-separated list."""
    table = evaluate.load_table()
    bundled = [k for k in table if not k.startswith("sfm/")]
    large = [k for k in table if k.startswith("sfm/") and k not in SMALL_SFM]
    sets = {"quick": QUICK, "bundled": bundled, "small": bundled + SMALL_SFM,
            "large": large, "all": list(table), "timing": QUICK + SMALL_SFM}
    return sets[name] if name in sets else name.split(",")


def pyfg_of(key, sfm_dir):
    """Locate the .pyfg file of a data set (the SfM ones are not in the repository)."""
    folder = sfm_dir / key.split("/", 1)[1] if key.startswith("sfm/") else DATA / key
    return sorted(folder.glob("*.pyfg"))[0]


def run_one(key, form, rep, args):
    """Run one formulation on one data set and return its wall time."""
    inits = Path(args.paper_inits) / key / "inits"
    if args.master_inits or not inits.is_dir():
        inits = DATA / key / "inits"
    name = key.split("/")[-1]
    work = Path(args.out) / f"rep{rep}" / key.replace("/", "__") / form / name
    if (work / "results.json").exists():
        return key, form, rep, 0.0
    work.mkdir(parents=True, exist_ok=True)
    source = pyfg_of(key, Path(args.sfm_dir))
    for link, target in ((work / source.name, source), (work / "inits", inits)):
        if not link.is_symlink():
            link.symlink_to(target)
    config = work.parent / "config.json"
    config.write_text(json.dumps({
        "verbose": False, "min_rank": 5, "max_rank": 5, "num_inits": args.inits,
        "abs_data_path": str(work), "scale_reg_weight": 0.01,
        "formulations": [form], "sfm_use_scaled_stiefel": False}))
    env = dict(os.environ, VARPRO_MAX_ITERATIONS=str(args.max_iterations),
               VARPRO_MAX_COMPUTATION_TIME=str(args.max_time))
    start = time.time()
    with open(work.parent / "run.log", "w", encoding="utf-8") as log:
        subprocess.run([str(ROOT / "build" / "bin" / "paper_experiments"), str(config)],
                       stdout=log, stderr=subprocess.STDOUT, env=env, check=True)
    return key, form, rep, time.time() - start


def main():
    """Parse the options, run the sweep and evaluate it."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", default="quick",
                    help="quick, bundled, small, large, all, timing or a list a,b,c")
    ap.add_argument("--inits", type=int, default=5)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=1, help="data sets run in parallel")
    ap.add_argument("--max-iterations", type=int, default=250,
                    help="limit in the code of the ICRA paper (master: 500)")
    ap.add_argument("--max-time", type=float, default=100,
                    help="seconds per solve in the code of the ICRA paper (master: 500)")
    ap.add_argument("--formulations", default=",".join(FORMS))
    ap.add_argument("--sfm-dir", default="/sfm")
    ap.add_argument("--paper-inits", default="/opt/paper_inits")
    ap.add_argument("--master-inits", action="store_true",
                    help="use the initialisations now on master for RA-SLAM too")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.out = args.out or tempfile.mkdtemp(prefix="varpro_")
    keys = select(args.set)

    def dataset_job(key, rep):
        # formulations of one data set run one after the other on the same worker,
        # so that their time ratio sees the same machine load
        return [run_one(key, form, rep, args) for form in args.formulations.split(",")]

    for rep in range(1, args.reps + 1):
        with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
            jobs = [pool.submit(dataset_job, key, rep) for key in keys]
            for job in concurrent.futures.as_completed(jobs):
                done = job.result()
                walls = " ".join(f"{form}={wall:.1f}s" for _, form, _, wall in done)
                print(f"[run] rep {rep} {done[0][0]}: {walls}", flush=True)
    return evaluate.report(args.out, keys)


if __name__ == "__main__":
    sys.exit(main())

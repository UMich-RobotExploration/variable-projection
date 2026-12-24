---
venue: ICRA
year: 2026
repo: UMich-RobotExploration__variable-projection
url: https://github.com/UMich-RobotExploration/variable-projection
commit: "ac8f1ae"
paper: "Sparse Variable Projection in Robotic Perception: Exploiting Separable Structure for Efficient Nonlinear Optimization"
languages: C++, Python
ros: none
upstream_docker: none
replication_files: Dockerfile, Dockerfile.dockerignore, docker/run_benchmark.py, docker/evaluate.py, docker/table2.json, docker/reference_costs.json, docker/fetch_paper_inits.sh, docker/run_tests.sh, docker/gtsam/Dockerfile, docker/gtsam/run_gtsam.py
base_image: ubuntu:22.04
gpu_required: "no"
data: "bundled (PGO, range-aided SLAM, SNL); downloaded: the authors' sfm.zip (252 MB, public Google Drive folder) and 40 initialisations of an earlier commit"
demo: "runs bin/paper_experiments on data sets of Table II (three formulations, five initialisations) and compares final cost, iterations and speed-up with the paper; default: nine bundled data sets"
run_command: "docker build -t varpro:demo . && docker run --rm varpro:demo"
result: partial
result_detail: "all 41 data sets of Table II: iterations of ours within 20 % (at least 3) in 40/41, ours fastest of the three formulations in 41/41, speed-ups within a factor of 2 of the paper in 28/28 timed cells (median 1.32 x the paper's), GTSAM iterations 17/17; preset criterion FAIL on final cost: 34/37 within 0.1 % (95 % needed), the three largest SfM problems stop at the 100 s limit and agree with 600 s"
fixes: "submodules fetched over https (declared with ssh URLs); own config per data set (the default config path is the authors' home folder, and folders with the shipped results.json are skipped); limits set back to the 250 iterations / 100 s of the paper's code; range-aided SLAM initialisations of commit 14934a50; GTSAM baseline: output path, 20 s limit raised to 100 s, -Werror off, same -march as GTSAM"
image_size: 1.07 GB
build_minutes: 5
work_minutes: 240
date: "2026-12-24"
---

## Summary

The paper eliminates translations and landmarks from pose-graph optimisation (PGO), range-aided SLAM, sensor network
localisation (SNL) and structure from motion (SfM) with a matrix-free Schur complement, and compares this ("Ours") with the
full problem ("Original"), an earlier variable projection ("Orig. + VP") and GTSAM in Table II (41 data sets). All 41 were run
with the authors' data. The iterations of "Ours" agree with Table II in 40 of 41 rows, "Ours" is the fastest of the three
formulations in 41 of 41, and the speed-ups in the timing runs are all within a factor of 2 of the paper's (median 1.32 times the
paper's). GTSAM was built too and run on 17 data sets: its iterations agree in 17 of 17.

The result is **partial** because the criterion written before the first run failed in one of its five points and was not
changed: the final cost agrees within 0.1 % in 34 of 37 data sets and 95 % were needed. The three misses are the largest SfM
problems, which hit the 100 s limit on this slower, shared host. Run again with the 600 s that the paper's text gives, they agree
too (3 of 3, one initialisation each), but this is a run added afterwards.

## Repository

- `src/`, `include/`: C++17 library (Riemannian trust region from the submodule `libs/Optimization`);
  `examples/cpp/paper_experiments.cpp`: the standard benchmark; formulations `Explicit` (Original), `ExplicitVarPro`
  (Orig. + VP), `Implicit` (Ours), `Dense` (follow-up paper only).
- **Which paper.** The README cites two. arXiv 2512.07969 has the title and authors of the ICRA paper, and the other one,
  arXiv 2609.24708 (SPARSER), says in Section 1.1 that it extends the ICRA 2026 paper (Papalia et al. 2026). All numbers
  here are compared with Table II of 2512.07969. The dense formulation, GPU solver, sphere sweep and robust-loss experiments
  (CosmoBench, Nebula) are only in the follow-up.
- Branches: `master` (one commit) and `robust`, which has the history back to the ICRA submission. No issues (checked 2026-12-24).
- No Git LFS pointers. A `.venv` folder with 2985 files is committed; it was not used. Its `python3` is a link into the authors' home
  folder, and README step 8 (`python3 -m venv .venv`) fails because of it (tested; works after the folder is deleted).
- No licence file in the repository (checked 2026-12-24).

## Steps

1. **Metric.** The authors' `examples/tables.py` (branch `robust`, commit 14934a50) defines it: the target is the median final
   cost of "Ours"; for each run take the first iteration, and its time, within 1 % of the target; medians over the runs that
   get there. My version of it applied to the authors' own result files of September 2025 gives the iterations of Table II for the three
   formulations in 40 of 41 rows (Plaza2: 34 instead of 37) and the times in 39 of 41 (Plaza1, Plaza2). The GTSAM column was
   checked in the same way with the result files in varProj-gtsam: equal in every row that has a file and a number.
2. **Settings of the paper.** The code of September 2025 stops a solve after 250 iterations or 100 s (`src/Solver.cpp`), master after
   500 and 500. The environment variables `VARPRO_MAX_ITERATIONS` and `VARPRO_MAX_COMPUTATION_TIME` set the old limits.
   Initialisations: PGO and SNL are unchanged on master. The range-aided ones were replaced in May 2026, so the old ones are
   fetched from commit 14934a50. With them the starting costs agree with the authors' result files to 14 digits or more
   (first initialisation of ten data sets, three formulations; exception in step 6). The SfM initialisations of the paper
   were not found (master has others since May 2026, and the BAL-1934 ones in varProj-gtsam give other starting costs too); those on master were used.
3. **Criterion**, written before the first run (`docker/evaluate.py`) and not changed:
   C1 final cost of "Ours" within 0.1 % of the authors' results in >= 95 % of the data sets (37; four are left out whose
   optimum is zero or is not reached in 250 iterations); C2 iterations of "Ours" within max(3, 20 %) of Table II in >= 87 %;
   C3 iterations of the two baselines within max(3, 30 %) in >= 80 % of the cells; C4 "Ours" fastest in >= 90 % and
   speed-up / paper's speed-up with median in [0.67, 1.5] and >= 75 % within a factor of 2; C5 baselines marked "-" also
   fail here in >= 80 %. C1, C2, C3 and C5 come from the main pass, C4 from the timing pass.
4. **Build.** Ubuntu 22.04 packages of the README (reference BLAS, one thread), `-march=native` as upstream, two jobs.
   Unit tests: 5 of 5 programs pass; `test_dense_vs_implicit` needs `bal-93.pyfg` from sfm.zip and aborts without it.
   README step 7 (`./bin/paper_experiments`) stops on any other computer with `Config file does not exist`, because the default
   path is `/home/nikolas/variable-projection/examples/config.json`; with that path provided it skips the data sets, whose
   `results.json` is in the repository. The runner therefore gives each data set its own folder and config.
5. **Runs** (`--cpus=3`, no GPU). Main pass, three data sets in parallel, 1 h 52 min: 30 data sets with five
   initialisations, the 11 large SfM ones with three. Timing pass, nothing in parallel, 35 min: 15 small data sets, three
   repetitions, the formulations one after the other within each repetition. Then the three largest again with 600 s, and GTSAM.
6. **Where the baselines differ.** Nine of 56 cells miss C3. Five (BAL-392, MipNeRF Kitchen and TUM Room with Orig. + VP,
   IMC Temple and TUM Comp-R with Original) reach the target in the paper after 83 to 93 s and do not here within 100 s.
   Three are Original on MR.CLAM4/6/7: 67, 88 and 92 iterations against 178, 219 and 224. There the starting cost differs
   from the authors' files although data and initialisations are the same. The code of September 2025 (commit 08e1aed), built in
   the same image, starts at the authors' value and needs 182 and 210 iterations on MR.CLAM4 and MR.CLAM6 (paper: 178, 219).
   The cause is one change of March 2026 (commit e045858): `readInitializationFile` leaves the initial translations and points at zero
   for Original when `isSfmProblem()` is true, that is for every problem with pose-landmark measurements, and MR.CLAM has them
   too. Master with only this condition switched off starts at the authors' value (13 digits or more) and needs 183, 210 and 214 iterations on
   MR.CLAM4/6/7. So the baseline became better after the paper, and the authors' own result files on master show the same
   (62, 95 and 90 iterations with new initialisations). It also explains the one miss of C5: Original on MR.CLAM2 now converges
   (88 iterations; "-" in Table II; 2 of 5 runs, after 237 and 243, with the condition switched off). The last one is Original on BAL-93 (137 against
   213): the same change, since it needs 198 without it (3 of 5 runs, initialisations of master).
7. **GTSAM** (`docker/gtsam`, GTSAM 4.3a0 and varProj-gtsam 64381e7). The first image crashed with `double free or corruption`: my build
   used different `-march` options for the two projects. 17 data sets, three initialisations, own criterion written
   before its build: iterations within max(3, 30 %) in >= 80 %.

## Result

Main pass, all 41 data sets (log `eval_main_all41`):

```
[check] C1 final cost: FAIL (34/37 within 0.1 %)
[check] C2 iterations of ours: pass (40/41)
[check] C3 iterations of the baselines: pass (47/56)
[check] C4 speed: pass (ours fastest 41/41; speed-up / paper's: median 1.19, 45/51 within a factor of 2)
[check] C5 baselines that fail: pass (25/26)
[demo] RESULT: FAIL
```

Timing pass, 15 data sets, 15 runs per cell (log `timing`):

```
[check] C1 final cost: pass (15/15 within 0.1 %)
[check] C2 iterations of ours: pass (15/15)
[check] C3 iterations of the baselines: pass (27/28)
[check] C4 speed: pass (ours fastest 15/15; speed-up / paper's: median 1.32, 28/28 within a factor of 2)
[check] C5 baselines that fail: pass (2/2)
[demo] RESULT: PASS
```

| Data set | Final cost, here / authors | Iterations here: ours, orig, orig+VP | Table II | Speed-up here over orig, orig+VP (Table II) |
| --- | --- | --- | --- | --- |
| pgo/intel | 24.2233 / 24.2233 | 21, 70, 40 | 21, 69, 40 | 6.04 (4.37), 3.38 (2.63) † |
| pgo/parking-garage | 0.633263 / 0.63197 | 227, -, - | 219, -, - | - (-), - (-) |
| pgo/grid3D | 42159.5 / 42159.5 | 14, 22, 13 | 14, 22, 13 | 3.21 (2.84), 1.63 (1.18) |
| pgo/MIT | 30.5771 / 30.5771 | 20, 39, 31 | 20, 39, 31 | 3.49 (2.78), 2.10 (1.78) † |
| pgo/M3500 | 96.9311 / 96.9311 | 31, 179, 120 | 31, 183, 120 | 16.35 (15.94), 12.55 (11.19) † |
| pgo/city10000 | 319.312 / 319.312 | 31, 91, 54 | 31, 88, 54 | 4.26 (6.38), 2.68 (2.47) |
| pgo/torus3D | 12113.5 / 12113.5 | 12, 16, 13 | 12, 16, 13 | 1.68 (1.22), 1.30 (1.27) † |
| pgo/sphere2500 | 843.503 / 843.503 | 20, 30, 26 | 20, 30, 26 | 2.62 (1.94), 1.86 (1.73) † |
| raslam/tiers | 1918.96 / 1918.96 | 69, 131, 74 | 67, 133, 74 | 1.56 (4.59), 2.35 (2.00) |
| raslam/single_drone | 7.23326 / 7.23326 | 32, 132, 79 | 32, 130, 79 | 8.53 (5.37), 6.09 (3.51) † |
| raslam/plaza2 | 723.966 / 723.966 | 34, 82, 32 | 37, 85, 34 | 2.09 (3.81), 1.13 (1.46) † |
| raslam/plaza1 | 1280.1 / 1279.99 | 62, 140, 70 | 62, 140, 74 | 1.97 (1.73), 1.67 (1.32) |
| raslam/mrclam/mrclam2 | 7032.89 / 7032.94 | 28, 88, 34 | 28, -, 34 | 4.10 (-), 2.13 (2.20) |
| raslam/mrclam/mrclam4 | 4173.09 / 4173.08 | 26, 67, 30 | 26, 178, 30 | 3.61 (7.30), 3.24 (2.60) |
| raslam/mrclam/mrclam6 | 3123.62 / 3123.61 | 31, 88, 34 | 31, 219, 34 | 4.49 (5.55), 2.27 (1.70) |
| raslam/mrclam/mrclam7 | 3036.3 / 3036.3 | 32, 92, 32 | 32, 224, 32 | 7.06 (7.36), 2.75 (2.41) |
| snl/intel_snl | 0.414992 / 0.414992 | 31, -, 119 | 32, -, 121 | - (-), 6.05 (6.00) † |
| snl/parking-garage_snl | 0.391039 / 0.370683 | 235, -, 247 | 245, -, 249 | - (-), 1.41 (3.88) |
| snl/grid3D_snl | 0.274666 / 0.274666 | 58, -, 76 | 63, -, 83 | - (-), 1.62 (1.60) |
| snl/MIT_snl | 0.0990595 / 0.0990595 | 13, -, 60 | 13, -, 60 | - (-), 6.42 (8.00) † |
| snl/M3500_snl | 0.807692 / 0.807689 | 62, -, - | 61, -, - | - (-), - (-) |
| snl/city10000_snl | 7.60702 / 7.61904 | 206, -, - | 208, -, - | - (-), - (-) |
| snl/torus3D_snl | 9.86079 / 9.8608 | 43, -, 128 | 40, -, 137 | - (-), 5.68 (10.47) |
| snl/sphere2500_snl | 2.43263e-11 / 8.44238e-12 | 73, -, - | 70, -, - | - (-), - (-) |
| sfm/bal-93 | 0.0042696 / 0.0042696 | 19, 137, 45 | 17, 213, 63 | 16.33 (11.54), 7.18 (3.72) † |
| sfm/bal-392 | 0.509253 / 0.509253 | 20, -, - | 21, -, 149 | - (-), - (9.72) |
| sfm/bal-1934 | 22.063 / 20.5433 | 22, -, - | 23, -, - | - (-), - (-) |
| sfm/IMC-gate | 3.82502e+06 / 3.78648e+06 | 31, -, - | 33, -, - | - (-), - (-) |
| sfm/IMC-temple | 7.22009e+07 / 7.22009e+07 | 21, -, 49 | 20, 86, 48 | - (7.24), 3.22 (3.43) |
| sfm/IMC-rome | 2.08212e+07 / 2.00131e+07 | 27, -, - | 41, -, - | - (-), - (-) |
| sfm/Replica-REPoffice0_100 | 24.9548 / 24.9548 | 12, 40, 24 | 11, 40, 20 | 9.78 (6.27), 4.93 (2.79) † |
| sfm/Replica-REPoffice1_100 | 8.30368 / 8.30368 | 11, 89, 27 | 11, 114, 30 | 15.75 (13.65), 6.84 (4.18) † |
| sfm/Replica-REProom0_100 | 795.58 / 795.58 | 14, 41, 20 | 13, 38, 19 | 7.25 (5.78), 3.12 (2.59) † |
| sfm/Replica-REProom1_100 | 28.8239 / 28.8239 | 13, 54, 31 | 12, 62, 37 | 18.53 (10.00), 6.46 (3.54) † |
| sfm/MipNerf-garden | 4115.35 / 4115.35 | 11, 45, 24 | 11, 48, 25 | 8.73 (6.44), 5.34 (2.69) † |
| sfm/MipNerf-room | 536.44 / 536.44 | 21, -, 49 | 20, -, 48 | - (-), 4.25 (3.07) |
| sfm/MipNerf-kitchen | 946.805 / 946.805 | 13, -, - | 14, -, 47 | - (-), - (6.42) |
| sfm/TUM-room | 1139.29 / 1139.29 | 20, -, - | 23, -, 60 | - (-), - (5.79) |
| sfm/TUM-desk | 269.431 / 269.431 | 12, -, 51 | 14, -, 51 | - (-), 6.46 (4.10) |
| sfm/TUM-computer-R | 749.907 / 749.907 | 17, -, 48 | 16, 249, 47 | - (15.44), 4.96 (3.73) |
| sfm/TUM-computer-T | 151.915 / 151.915 | 18, -, 53 | 17, -, 62 | - (-), 6.64 (5.37) |

"-": did not get within 1 % of the target. † from the timing pass; the other speed-ups come from the main pass with three data
sets in parallel.

The three misses of C1 again with a limit of 600 s, "Ours", one initialisation (added after the main pass, not part of the
criterion, log `long_limit`): BAL-1934 20.5432 (authors 20.5433), IMC Gate 3.7865e+06 (3.78648e+06), IMC Rome 2.00079e+07
(2.00131e+07); 30, 39 and 39 iterations (Table II: 23, 33, 41).

GTSAM (log `gtsam`; GTSAM / ours is only indicative: GTSAM uses several threads, three CPUs here and 20 threads in the paper):

| Data set | Iterations (Table II) | Time s (Table II) | GTSAM / ours (Table II) |
| --- | --- | --- | --- |
| pgo/MIT | 11 (11) | 0.20 (0.28) | 3.89 (3.11) |
| pgo/intel | 11 (12) | 0.55 (0.63) | 4.91 (3.32) |
| pgo/M3500 | 22 (22) | 2.69 (2.85) | 4.42 (3.96) |
| pgo/sphere2500 | 41 (39) | 20.03 (14.68) | 23.94 (13.85) |
| pgo/torus3D | 36 (36) | 54.93 (37.24) | 86.65 (41.84) |
| pgo/city10000 | 28 (29) | 24.48 (18.43) | 4.15 (4.51) |
| pgo/parking-garage | 46 (63) | 5.83 (7.51) | 0.26 (0.60) |
| raslam/single_drone | 57 (57) | 12.25 (4.91) | 31.41 (4.77) |
| raslam/plaza2 | 40 (57) | 7.15 (4.73) | 7.36 (3.26) |
| raslam/plaza1 | 64 (63) | 21.49 (10.91) | 1.41 (0.86) |
| raslam/mrclam/mrclam4 | 16 (15) | 16.78 (8.02) | 1.87 (1.77) |
| raslam/mrclam/mrclam6 | 25 (25) | 11.92 (5.89) | 2.53 (1.92) |
| snl/MIT_snl | 11 (12) | 0.12 (0.21) | 10.10 (21.00) |
| sfm/bal-93 | 66 (52) | 31.79 (10.09) | 121.35 (25.87) |
| sfm/Replica-REPoffice0_100 | 9 (10) | 24.34 (8.39) | 98.94 (25.42) |
| sfm/Replica-REPoffice1_100 | 9 (9) | 9.26 (3.14) | 77.80 (18.47) |
| sfm/Replica-REProom0_100 | 10 (9) | 41.57 (12.0) | 77.13 (22.22) |

GTSAM is faster than "Ours" on Garage, as in the paper. The other exception of the paper, Plaza1, is not reproduced (1.41 against 0.86).
Reaching the target: 2 of 3 runs on Single Drone and Plaza2, 3 of 3 elsewhere.

Default demo (nine bundled data sets, one run at a time, log `demo_final`):

```
[check] C1 final cost: pass (9/9 within 0.1 %)
[check] C2 iterations of ours: pass (9/9)
[check] C3 iterations of the baselines: pass (16/16)
[check] C4 speed: pass (ours fastest 9/9; speed-up / paper's: median 1.06, 15/16 within a factor of 2)
[check] C5 baselines that fail: pass (2/2)
[demo] RESULT: PASS
```

An earlier default ran three data sets in parallel and printed FAIL: on Plaza2 Orig. + VP was faster (1.99 s against 2.12 s), so
"Ours" was fastest in 8 of 9 (log `demo_jobs3`). The default was then set to one run at a time, as the criterion says for C4;
the thresholds are the same. On Plaza2 the two are close in the other runs too (1.13 to 1.22, paper 1.46). A second run of the default demo, from a fresh clone of the
pull-request branch, passed in 5.5 minutes with the same counts (16/16 within a factor of 2, median 1.15), but with only 1.00 on Plaza2
(0.936 s against 0.940 s). So that row is almost a tie on this machine, and the default demo can still print FAIL because of it.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/UMich-RobotExploration__variable-projection.git
cd UMich-RobotExploration__variable-projection
docker build -t varpro:demo .
docker run --rm varpro:demo            # nine bundled data sets, 5 to 10 minutes
```

All 41 data sets: download `sfm.zip` from the folder in `examples/data/sfm_data_link.txt` and unzip it in `<data>`; `<out>`
must be writable for the container user.

```
R="docker run --rm -v <data>/sfm:/sfm:ro -v <out>:/out varpro:demo python3 /opt/varpro/docker/run_benchmark.py"
$R --set small --jobs 3 --out /out/main                       # 50 min
$R --set large --inits 3 --jobs 3 --out /out/main             # 62 min
docker run --rm -v <out>:/out varpro:demo python3 /opt/varpro/docker/evaluate.py /out/main
$R --set timing --reps 3 --jobs 1 --out /out/timing           # 35 min
$R --set sfm/bal-1934,sfm/IMC-gate,sfm/IMC-rome --formulations Implicit --inits 1 --jobs 3 --max-time 600 --out /out/long600
docker build -t varpro:gtsam --build-arg BASE=varpro:demo docker/gtsam
docker run --rm -v <data>/sfm:/sfm:ro -v <out>:/out varpro:gtsam \
  python3 /opt/gtsam_baseline/run_gtsam.py --compare /out/timing,/out/main --out /out/gtsam
```

## Limitations / notes

- **Not run:** the experiments of the follow-up paper (dense formulation, GPU, sphere sweep, robust loss on CosmoBench and
  Nebula), GTSAM on the other 24 data sets, and the memory claim ("✗", out of memory). The optimal costs were not checked
  with a convex relaxation; the reference is the authors' own final cost.
- Absolute times are indicative (shared host, load 5 to 16 on 16 threads; reference BLAS). For most small data sets they are close to
  the paper's; the large SfM ones took about twice as long or more with three solves in parallel.
- Questions for the authors, from their files and code, not from our runs alone:
  - The paper says (Section "Experimental setup", for all solvers) that they run until convergence or 600 s, and that "-" means no
    convergence within 600 s. The code of September 2025 has 250 iterations and 100 s. In the authors' result files of that time, all
    130 runs behind the 26 "-" cells of Original and Orig. + VP end at 250 iterations (73) or at 100 s (57). In their files on
    master (500 iterations, 500 s) 12 of the 26 cells get there, 10 of them in all five runs; part of this is the change of step 6.
    The released GTSAM programs for range-aided SLAM, SNL and SfM stop after 20 s; the files of TIERS, MipNeRF Room and Kitchen and BAL-392 end after 19 to
    39 s, those of Grid3D after more than 600 s and several SNL ones after 200 s, so these limits were not the same everywhere.
  - SNL Sphere is "-" for GTSAM, but its result file ends at a cost of 1e-26 after 16 to 27 iterations. The optimum is zero, so
    "within 1 %" has no scale there, and the "-" may be a choice of the authors. Not raised with them.
  - The paper says that a solver that fails in one trial fails in all five. In the files some cells rest on fewer runs, for example "Ours"
    on Garage 4 of 5, SNL Garage 3 of 5 (Orig. + VP 1 of 5), GTSAM on Single Drone 3 of 5.
  - SNL Garage is not at its optimum: the target is 0.371, and the results on master (500 iterations) have a median of 0.176.
  - `tables.py` puts one extra entry in front of the GTSAM costs, so its GTSAM iterations are one too high.
- Smaller points in the repository, tested on 2026-12-24: `git submodule update` fails without a GitHub key because of the ssh URLs in
  `.gitmodules`, both submodules are public over https; README step 7 aborts also with `../examples/config.json` as argument,
  because the data path in it is absolute. With a default path set by CMake and a data path relative to the config file it runs, and
  30 of 31 bundled data sets have a complete `results.json`, which must be deleted to compute them again.
- `-march=native` ties the image to the CPU type on which it is built.

## Reviewer note (2026-12-24)

All 1098 runs of the main pass and 1350 of the timing pass were evaluated again with a separate script; every count of C1 to C5 agrees with the log
(cost 34/37, iterations 40/41, baselines 47/56, fastest 41/41, speed-up ratio 1.19 and 1.32, "-" cells 25/26). Of the four data sets left out of C1,
Garage is 0.2 % above the authors' cost, SNL Garage 5.5 % above and SNL City10000 0.16 % below; the optimum of SNL Sphere is zero.
The result stays **partial**: the criterion fixed before the first run failed on the cost, and the rerun with a limit of 600 s was added afterwards.

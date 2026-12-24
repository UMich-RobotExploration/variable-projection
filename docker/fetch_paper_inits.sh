#!/usr/bin/env bash
# Fetch the 40 range-aided SLAM initialisations of the ICRA-era revision.
set -euo pipefail
out="${1:?usage: fetch_paper_inits.sh <output folder>}"
rev=14934a50
base="https://raw.githubusercontent.com/UMich-RobotExploration/variable-projection/${rev}/examples/data"
for ds in tiers single_drone plaza1 plaza2 mrclam/mrclam2 mrclam/mrclam4 mrclam/mrclam6 mrclam/mrclam7; do
  dir="${out}/raslam/${ds}/inits"
  mkdir -p "${dir}"
  for i in 1 2 3 4 5; do
    curl -fsSL --retry 8 --retry-all-errors --retry-delay 5 \
      -o "${dir}/rank5_init${i}.txt" "${base}/raslam/${ds}/inits/rank5_init${i}.txt"
  done
done
echo "paper-era initialisations: $(find "${out}" -name '*.txt' | wc -l) files"

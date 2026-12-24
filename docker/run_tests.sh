#!/usr/bin/env bash
# Run the CPU unit tests of the repository.
set -uo pipefail
bin=/opt/varpro/build/bin
work="$(mktemp -d)"
cd "${work}" || exit 1
fail=0
for t in test_schur_vs_explicit test_fd_gradient test_convergence test_gauge_handling test_dense_vs_implicit; do
  if "${bin}/${t}" > "${t}.log" 2>&1; then
    echo "[tests] ${t}: exit 0"
  else
    echo "[tests] ${t}: exit $?"
    fail=1
  fi
  tail -n 8 "${t}.log"
done
exit "${fail}"

#!/usr/bin/env bash
# The whole study. One run per (experiment, budget), each in its own
# results/<experiment>_<N>m/ directory:
#
#   E1-E5, E7, E8   PPO grids at 30 M and 100 M steps per training run
#   E9              eval-only robustness on the 100 M E1 and E3 policies
#   classical rows  the non-learned controller on E2-E5 (eval-only)
#   E6              SAC and TD3 at 30 M and 100 M -- last, because it is long
#
# Each stage is retried up to three times, and run_sweep resumes from the
# first unfinished cell, so a retry -- or running this script again -- redoes
# only what is missing. To retrain something, delete its run directory first.
#
#   scripts/run_all.sh > results/run_all.log 2>&1
#
# About 3.5 h for the 30 M PPO stage, 8.5 h for the 100 M one, 3 h for E9,
# then 12 h and 41 h for E6 at the two budgets (RTX 4070 SUPER). Keep the GPU
# otherwise idle. Commit first: each cell records the revision it ran at.
set -u
cd "$(dirname "$0")/.."
[ -x .venv/bin/python ] && PATH="$PWD/.venv/bin:$PATH"
mkdir -p results
run() {
  local attempt rc
  for attempt in 1 2 3; do
    echo "=== $(date '+%F %T') attempt $attempt: $*"
    "$@"
    rc=$?
    echo "=== $(date '+%F %T') exit $rc"
    [ "$rc" -eq 0 ] && return 0
    sleep 30
  done
  echo "=== $(date '+%F %T') GAVE UP after 3 attempts: $*"
  return 1
}
PPO="e1 e2 e3 e4 e5 e7 e8"
run python -u scripts/run_full_sweeps.py --sweeps $PPO --budget 30 --out results
run python -u scripts/run_full_sweeps.py --sweeps $PPO --budget 100 --out results
run python -u scripts/run_full_sweeps.py --e9 --out results
run python -u scripts/classical_rows.py --out results
run python -u scripts/run_full_sweeps.py --sweeps e6 --budget 30 --out results
run python -u scripts/run_full_sweeps.py --sweeps e6 --budget 100 --out results
echo "=== $(date '+%F %T') queue done"

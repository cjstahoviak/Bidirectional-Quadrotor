#!/usr/bin/env bash
# The 100 M budget pass: every PPO sweep at a uniform 100 M steps into its
# own <name>_100m directory (the registry-budget results are the paired
# budget), E4 on the E1a and E6 policies, E5 at 100 M, then E1b at 3.33x its
# registry budgets. Each stage is retried up to three times; run_sweep resumes
# from the first unfinished cell, so a retry redoes only the cell that died.
# Keep the GPU otherwise idle while this runs. Log: results/queue_100m.log.
set -u
cd "$(dirname "$0")/.."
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
run python -u scripts/run_full_sweeps.py --steps 100000000 --sweeps e1a e6 e7 e8 e2 e3 --out results
run python -u scripts/run_full_sweeps.py --e4 --e4-dirs results/e1a_alpha_sweep_100m results/e6_upset_100m --e4-envs 2048 --out results
run python -u scripts/run_full_sweeps.py --steps 100000000 --sweeps e5 --out results
run python -u scripts/run_full_sweeps.py --scale 3.3333 --sweeps e1b --out results
echo "=== $(date '+%F %T') queue done"

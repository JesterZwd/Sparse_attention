#!/usr/bin/env bash
set -euo pipefail

run=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$run/../.." && pwd)
archive="$repo/.cache/comrad-paper-a800-20261203"
shortlist="$repo/.cache/comrad-alg-opt-gate-20261204/results/llama_32k_shortlist2"
python="$repo/.cache/round13-cloud/image-venv/bin/python"
runner="$run/run_comrad_reinvestment.py"
extensions=(0 4 8)

show_job() {
    local job=$1 expected=$2 state=queued
    local -a receipts
    if [[ -f $run/status/$job.tsv ]]; then
        IFS=$'\t' read -r state _ < "$run/status/$job.tsv"
    fi
    receipts=("$run/results/$job/bundles/"[0-9][0-9][0-9][0-9].json.gz)
    printf '%-19s %-12s %s/%s\n' "$job" "$state" "${#receipts[@]}" "$expected"
}

if [[ ${1:-} == --status ]]; then
    shopt -s nullglob
    printf '%-19s %-12s %s\n' JOB STATE RECEIPTS
    for extra in "${extensions[@]}"; do
        show_job "cal_plus$extra" 16
    done
    show_job test_selected 64
    if [[ -f $run/status/choice.tsv ]]; then
        printf 'Selected reuse extension: +'
        cat "$run/status/choice.tsv"
    fi
    if [[ -f $run/status/queue.tsv ]]; then
        printf 'Queue: '
        cat "$run/status/queue.tsv"
    fi
    exit 0
fi

cd "$repo"
export PYTHONPATH="$run:$archive/tools:$repo" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
test_args=(--split test --full-quest "$archive/references/llama_32k.json" --archived-shortlist "$shortlist")
if [[ ${1:-} == --preflight ]]; then
    "$python" "$runner" --check
    "$python" "$runner" --extra 0 --split calibration --preflight
    "$python" "$runner" --extra 0 "${test_args[@]}" --preflight
    exit 0
fi
if (( $# )); then
    printf 'Usage: bash %s [--status | --preflight]\n' "$0" >&2
    exit 2
fi

mkdir -p "$run/status" "$run/logs"
exec 9>"$run/queue.lock"
flock -n 9 || exit 0
printf '%s\n' "$$" > "$run/queue.pid"

mark() {
    printf '%s\t%s\n' "$2" "$(TZ=Asia/Shanghai date -Is)" > "$run/status/$1.tmp"
    mv "$run/status/$1.tmp" "$run/status/$1.tsv"
    if [[ $1 == queue ]]; then
        queue_state=$2
    fi
}

execute() {
    local job=$1
    shift
    if [[ -f $run/status/$job.tsv && $(<"$run/status/$job.tsv") == complete$'\t'* &&
            -f $run/results/$job/summary.json ]]; then
        return 0
    fi
    mark "$job" running
    if "$python" "$runner" --output "$run/results/$job" "$@" >> "$run/logs/$job.log" 2>&1; then
        mark "$job" complete
    else
        mark "$job" failed
        tail -n 18 -- "$run/logs/$job.log" >&2
        return 1
    fi
}

mark queue running
trap 'if [[ $queue_state == running ]]; then mark queue interrupted; fi' EXIT
trap 'exit 143' TERM HUP
trap 'exit 130' INT
failed=0
for extra in "${extensions[@]}"; do
    execute "cal_plus$extra" --extra "$extra" --split calibration || failed=1
done
if (( failed )); then
    mark test_selected blocked
    mark queue calibration_failed
    exit 1
fi
if ! extra=$("$python" "$runner" --select "$run"); then
    mark test_selected blocked
    mark queue selection_failed
    exit 1
fi
printf '%s\n' "$extra" > "$run/status/choice.tmp"
mv "$run/status/choice.tmp" "$run/status/choice.tsv"
if execute test_selected --extra "$extra" "${test_args[@]}"; then
    mark queue complete
else
    mark queue test_failed
    exit 1
fi

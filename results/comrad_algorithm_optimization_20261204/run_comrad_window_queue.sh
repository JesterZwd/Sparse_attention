#!/usr/bin/env bash
set -euo pipefail

run=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$run/../.." && pwd)
archive="$repo/.cache/comrad-paper-a800-20261203"
python="$repo/.cache/round13-cloud/image-venv/bin/python"

if [[ ${1:-} == --status ]]; then
    bash "$run/run_comrad_optimization_queue.sh" --status
    shopt -s nullglob
    printf '\n%-25s %-11s %s\n' OBSERVATION_WINDOW STATE RECEIPTS
    for split in calibration test; do
        job="llama32_window_$split"
        state=queued
        if [[ -f $run/status/$job.tsv ]]; then
            IFS=$'\t' read -r state _ < "$run/status/$job.tsv"
        fi
        receipts=("$run/results/$job/bundles/"[0-9][0-9][0-9][0-9].json.gz)
        expected=2
        if [[ $split == test ]]; then expected=64; fi
        printf '%-25s %-11s %s/%s\n' "$job" "$state" "${#receipts[@]}" "$expected"
    done
    if [[ -f $run/status/window.tsv ]]; then
        printf 'Observation-window queue: '
        cat "$run/status/window.tsv"
    fi
    exit 0
fi
if (( $# )); then
    printf 'Usage: bash %s [--status]\n' "$0" >&2
    exit 2
fi

mkdir -p "$run/status" "$run/logs"
exec 7>"$run/window.lock"
flock -n 7 || exit 0

mark() {
    printf '%s\t%s\n' "$2" "$(date -Is)" > "$run/status/$1.tmp"
    mv "$run/status/$1.tmp" "$run/status/$1.tsv"
}

mark window waiting
exec 8>"$run/followup.lock"
flock 8
exec 9>"$run/queue.lock"
flock 9
cd "$repo"
export PYTHONPATH="$archive/tools:$repo" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mark window running

for split in calibration test; do
    job="llama32_window_$split"
    if [[ -f $run/status/$job.tsv && $(<"$run/status/$job.tsv") == complete$'\t'* ]]; then
        continue
    fi
    mark "$job" running
    if "$python" "$run/run_comrad_window_prior.py" --split "$split" \
        --full-quest "$archive/references/llama_32k.json" --output "$run/results/$job" \
        >> "$run/logs/$job.log" 2>&1; then
        mark "$job" complete
    else
        mark "$job" failed
        mark window "failed_$split"
        tail -n 20 -- "$run/logs/$job.log" >&2
        exit 1
    fi
done
mark window complete

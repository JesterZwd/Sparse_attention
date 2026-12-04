#!/usr/bin/env bash
set -euo pipefail

run=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$run/../.." && pwd)
archive="$repo/.cache/comrad-paper-a800-20261203"
python="$repo/.cache/round13-cloud/image-venv/bin/python"

jobs=(llama32_cal_full llama32_cal_hist64 llama32_test_full qwen64_test_full)
panels=(llama_32k llama_32k llama_32k qwen3_64k_multivalue)
splits=(calibration calibration test test)
gates=(full hist64 full full)
expected=(2 2 64 64)

status() {
    printf '%-21s %-11s %s\n' JOB STATE RECEIPTS
    local i job state
    local -a receipts
    shopt -s nullglob
    for i in "${!jobs[@]}"; do
        job=${jobs[i]}
        state=queued
        if [[ -f $run/status/$job.tsv ]]; then
            IFS=$'\t' read -r state _ < "$run/status/$job.tsv"
        fi
        receipts=("$run/results/$job/bundles/"[0-9][0-9][0-9][0-9].json.gz)
        printf '%-21s %-11s %s/%s\n' "$job" "$state" "${#receipts[@]}" "${expected[i]}"
    done
    if [[ -f $run/status/queue.tsv ]]; then
        printf 'Queue: '
        cat "$run/status/queue.tsv"
    fi
}

if [[ ${1:-} == --status ]]; then
    status
    exit 0
fi
if (( $# )); then
    printf 'Usage: bash %s [--status]\n' "$0" >&2
    exit 2
fi

mkdir -p "$run/status" "$run/logs"
exec 9>"$run/queue.lock"
flock -n 9 || exit 0

cd "$repo"
export PYTHONPATH="$archive/tools:$repo" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

mark() {
    printf '%s\t%s\n' "$2" "$(date -Is)" > "$run/status/$1.tmp"
    mv "$run/status/$1.tmp" "$run/status/$1.tsv"
}

mark queue running
failures=0
for i in "${!jobs[@]}"; do
    job=${jobs[i]}
    panel=${panels[i]}
    split=${splits[i]}
    out="$run/results/$job"
    if [[ -f $run/status/$job.tsv && $(<"$run/status/$job.tsv") == complete$'\t'* ]]; then
        continue
    fi
    args=(--panel "$panel" --split "$split" --gate "${gates[i]}" --output "$out")
    if [[ $split == test ]]; then
        args+=(--full-quest "$archive/references/$panel.json")
    fi
    mark "$job" running
    printf '%s %s\n' "$(date -Is)" "$job"
    if "$python" "$run/run_comrad_gate_probe.py" "${args[@]}" >> "$run/logs/$job.log" 2>&1; then
        mark "$job" complete
    else
        mark "$job" failed
        failures=$((failures + 1))
        tail -n 16 -- "$run/logs/$job.log" >&2
    fi
done

if (( failures )); then
    mark queue "failed_$failures"
    exit 1
fi
mark queue complete

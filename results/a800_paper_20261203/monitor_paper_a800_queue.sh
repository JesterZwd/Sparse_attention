#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

mode=${1:---watch}
interval=${COMRAD_MONITOR_INTERVAL:-10}
if (( $# > 1 )) || [[ $mode != --once && $mode != --watch ]] || [[ ! $interval =~ ^[1-9][0-9]*$ ]]; then
    printf 'Usage: bash %s [--once|--watch] (COMRAD_MONITOR_INTERVAL in seconds)\n' "$0" >&2
    exit 2
fi
run=${COMRAD_RUN:-$(dirname -- "${BASH_SOURCE[0]}")}
manifest="$run/paper_a800_jobs.tsv"
if [[ ! -f $manifest ]]; then
    printf 'Queue manifest not found: %s\n' "$manifest" >&2
    exit 2
fi

snapshot() {
    local id relative expected state updated
    local -a receipts
    pending=0
    failed=0
    printf 'CoMRAD A800 experiment queue   %s\n\n' "$(date -Is)"
    printf '%-34s %-10s %s\n' 'Job' 'State' 'Saved prompts'
    while IFS=$'\t' read -r id relative expected; do
        [[ $id != job ]] || continue
        state=queued
        if [[ -f $run/status/$id.tsv ]]; then
            IFS=$'\t' read -r state updated < "$run/status/$id.tsv"
        fi
        receipts=("$run/results/$relative/bundles/"[0-9][0-9][0-9][0-9].json.gz)
        printf '%-34s %-10s %3d/%s\n' "$id" "$state" "${#receipts[@]}" "$expected"
        case $state in
            complete) ;;
            failed) failed=$((failed + 1)) ;;
            *) pending=$((pending + 1)) ;;
        esac
    done < "$manifest"
    printf '\nGPU\n'
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw --format=csv 2>/dev/null ||
        printf 'GPU status unavailable\n'
    for id in main snapkv selectors width; do
        if [[ -f $run/status/$id.tsv ]]; then
            IFS=$'\t' read -r state updated < "$run/status/$id.tsv"
            printf '%-10s %s %s\n' "$id" "$state" "$updated"
        fi
    done
    printf '\nPer-job logs: %s/logs\n' "$run"
}

while :; do
    if [[ $mode == --watch && -t 1 && ${TERM:-dumb} != dumb ]]; then
        printf '\033[H\033[2J'
    fi
    snapshot
    if [[ $mode == --once ]] || (( pending == 0 )); then
        (( failed == 0 ))
        exit
    fi
    sleep "$interval"
done

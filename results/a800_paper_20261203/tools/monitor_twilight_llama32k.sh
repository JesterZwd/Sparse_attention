#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

mode=${1:---watch}
if (( $# > 1 )) || [[ $mode != --once && $mode != --watch ]]; then
    printf 'Usage: bash %s [--once|--watch]\n' "$0" >&2
    exit 2
fi

interval=${COMRAD_MONITOR_INTERVAL:-5}
if [[ ! $interval =~ ^[1-9][0-9]*$ ]]; then
    printf 'COMRAD_MONITOR_INTERVAL must be a positive integer in seconds\n' >&2
    exit 2
fi

run=${COMRAD_RUN:-$(dirname -- "${BASH_SOURCE[0]}")}
if [[ ! -d $run ]]; then
    printf 'Run directory not found: %s\n' "$run" >&2
    exit 2
fi
run=$(cd -- "$run" && pwd -P)

snapshot() {
    local status='waiting for queue to write status' pid='' process='' worker='pending'
    local -a calibration=("$run/calibration/bundles/"[0-9][0-9][0-9][0-9].json.gz)
    local -a test=("$run/test/bundles/"[0-9][0-9][0-9][0-9].json.gz)
    if [[ -f $run/status ]]; then
        IFS= read -r status < "$run/status" || true
    fi
    if [[ -f $run/queue.pid ]]; then
        IFS= read -r pid < "$run/queue.pid" || true
        worker='exited'
        if [[ $pid =~ ^[1-9][0-9]*$ ]]; then
            process=$(ps -p "$pid" -o stat= -o args= 2>/dev/null || true)
            if [[ $process != Z* && $process == *"$run/run_twilight_llama32k.sh"* ]]; then
                worker='running'
            fi
        fi
    fi

    printf 'Twilight / Llama 32K / 5%%   %s\n' "$(date -Is)"
    printf 'Stage: %s\nWorker: %s%s\n' "$status" "$worker" "${pid:+ (PID $pid)}"
    printf 'Saved prompts: calibration %d/2 | independent test %d/64\n' "${#calibration[@]}" "${#test[@]}"
    case $status in
        complete\ *)
            finished=1
            if (( ${#calibration[@]} == 2 && ${#test[@]} == 64 )) &&
                [[ -s $run/test/summary.json && -s $run/test/paired.json ]]; then
                printf 'Reports: %s/test/{summary,paired}.json\n' "$run"
            else
                printf 'Queue marked complete, but prompt receipts or reports are missing.\n'
                result=1
            fi
            ;;
        failed\ *) finished=1; result=1 ;;
        *)
            if [[ $worker == exited ]]; then
                printf 'Queue stopped before recording completion.\n'
                finished=1
                result=1
            fi
            ;;
    esac

    printf '\nGPU\n'
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw --format=csv 2>/dev/null ||
        printf 'GPU status unavailable\n'
    if [[ -f $run/queue.log ]]; then
        printf '\nRecent log\n'
        tr '\r' '\n' < "$run/queue.log" | tail -n 8
    fi
}

finished=0
result=0
while :; do
    if [[ $mode == --watch && -t 1 && ${TERM:-dumb} != dumb ]]; then
        printf '\033[H\033[2J'
    fi
    snapshot
    if [[ $mode == --once || $finished == 1 ]]; then
        exit "$result"
    fi
    sleep "$interval"
done

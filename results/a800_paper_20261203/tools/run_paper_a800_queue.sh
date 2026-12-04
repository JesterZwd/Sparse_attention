#!/usr/bin/env bash
set -euo pipefail

repo=$(realpath "${1:?set repository path}")
run=$(realpath "${2:?set queue directory}")
phase=${3:-main}
python="$repo/.cache/round13-cloud/image-venv/bin/python"
fixed="$repo/.cache/comrad-pv32-independent-20261130"
cd "$repo"
export PYTHONPATH="$repo" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$run/logs" "$run/status"

mark() {
    local job=$1 state=$2
    printf '%s\t%s\n' "$state" "$(date -Is)" > "$run/status/$job.tmp"
    mv "$run/status/$job.tmp" "$run/status/$job.tsv"
}

quest_route() {
    local panel=$1 budget=$2 out="$run/results/quest_int4_full/$1/$2" split
    for split in calibration test; do
        "$python" "$run/tools/run_quest_full.py" --panel "$panel" --budget "$budget" \
            --split "$split" --output "$out/$split" || return
    done
}

dynamic_route() {
    local script=$1 method=$2 panel=$3 budget=$4 calibrate=$5
    local out="$run/results/$method/$panel/$budget" reference="$run/references/$panel.json"
    if [[ $budget != 5 ]]; then
        reference="$run/results/quest_int4_full/$panel/$budget/test/predictions.json"
    fi
    "$python" "$run/tools/$script" --panel "$panel" --budget "$budget" --split test \
        --full-quest "$reference" --preflight || return
    if [[ $calibrate == yes ]]; then
        "$python" "$run/tools/$script" --panel "$panel" --budget "$budget" --split calibration \
            --output "$out/calibration" || return
    fi
    "$python" "$run/tools/$script" --panel "$panel" --budget "$budget" --split test \
        --full-quest "$reference" --output "$out/test"
}

fixed_route() {
    local panel=$1 out="$run/results/pv32_uint16"
    "$python" "$fixed/report_archived_reference.py" --repo "$repo" --panel "$panel" \
        --output "$out" --preflight || return
    "$python" "$fixed/run_independent.py" --repo "$repo" --panel "$panel" \
        --route uint16 --output "$out" || return
    "$python" "$fixed/report_archived_reference.py" --repo "$repo" --panel "$panel" --output "$out"
}

failures=0
run_job() {
    local id=$1
    shift
    if [[ -f $run/status/$id.tsv ]] && [[ $(<"$run/status/$id.tsv") == complete$'\t'* ]]; then
        return
    fi
    mark "$id" running
    printf '%s %s\n' "$(date -Is)" "$id"
    if "$@" >> "$run/logs/$id.log" 2>&1; then
        mark "$id" complete
    else
        mark "$id" failed
        failures=$((failures + 1))
    fi
}

twilight() {
    dynamic_route run_attention_panel.py twilight_quest_int4_kv4 "$@"
}

case $phase in
    main|snapkv) ;;
    *) printf 'Unknown queue phase: %s\n' "$phase" >&2; exit 2 ;;
esac
mark "$phase" waiting
exec 9>"$fixed/queue.lock"
flock 9
mark "$phase" running

case $phase in
    main)
        run_job twilight_llama_64k_5 twilight llama_64k 5 yes
        run_job twilight_qwen3_32k_fwe_5 twilight qwen3_32k_fwe 5 yes
        run_job twilight_qwen3_64k_multivalue_5 twilight qwen3_64k_multivalue 5 no
        run_job twilight_qwen3_longbench_v2_5 twilight qwen3_longbench_v2 5 no
        for panel in llama_32k llama_64k; do
            for budget in 7 10; do
                run_job "quest_${panel}_${budget}" quest_route "$panel" "$budget"
                run_job "twilight_${panel}_${budget}" twilight "$panel" "$budget" yes
            done
        done
        run_job pv32_uint16_qwen3_32k_fwe fixed_route qwen3_32k_fwe
        run_job pv32_uint16_llama_64k fixed_route llama_64k
        ;;
    snapkv)
        run_job snapkv_llama_32k_5 dynamic_route run_snapkv_kv4.py snapkv_kv4 llama_32k 5 yes
        ;;
esac

if (( failures > 0 )); then
    mark "$phase" "finished_with_${failures}_failures"
    exit 1
fi
mark "$phase" complete

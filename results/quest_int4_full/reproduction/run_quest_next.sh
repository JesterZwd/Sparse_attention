#!/usr/bin/env bash
set -uo pipefail
repo=/root/autodl-tmp/CoMRAD-round13
run=/root/autodl-tmp/CoMRAD-round13/.cache/comrad-pv32-llama-32k-20261203
runner=/root/autodl-tmp/CoMRAD-round13/.cache/comrad-pv32-llama-32k-20261203/run_quest_panels.py
python=$repo/.cache/round13-cloud/image-venv/bin/python
cd "$repo" || exit 1
exec 9>"$repo/.cache/comrad-pv32-independent-20261130/queue.lock"
flock 9 || exit 1
export PYTHONPATH="$repo" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

run_split() {
    local panel=$1 split=$2 name=quest_$1
    local out="$run/output/${name}/$split"
    printf '%s %s\n' "$split" "$(date -Is)" > "$run/$name.status"
    "$python" "$runner" --panel "$panel" --split "$split" --budget 5 --output "$out"
}

run_panel() {
    local panel=$1 calibration=$2 name=quest_$1 rc
    if [[ $calibration == 1 ]]; then
        run_split "$panel" calibration >> "$run/$name.log" 2>&1
        rc=$?
        if ((rc != 0)); then
            printf 'calibration failed exit=%s %s\n' "$rc" "$(date -Is)" > "$run/$name.status"
            return "$rc"
        fi
    fi
    run_split "$panel" test >> "$run/$name.log" 2>&1
    rc=$?
    if ((rc == 0)); then
        printf 'complete %s\n' "$(date -Is)" > "$run/$name.status"
    else
        printf 'test failed exit=%s %s\n' "$rc" "$(date -Is)" > "$run/$name.status"
    fi
    return "$rc"
}

run_panel llama_64k 0
run_panel qwen3_32k_fwe 1

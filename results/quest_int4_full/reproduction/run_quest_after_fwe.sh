#!/usr/bin/env bash
set -uo pipefail
repo=/root/autodl-tmp/CoMRAD-round13
run=/root/autodl-tmp/CoMRAD-round13/.cache/comrad-pv32-llama-32k-20261203
cd "$repo" || exit 1
exec 9>"$repo/.cache/comrad-pv32-independent-20261130/queue.lock"
flock 9 || exit 1
export PYTHONPATH="$repo" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python=$repo/.cache/round13-cloud/image-venv/bin/python
for panel in qwen3_64k_multivalue qwen3_longbench_v2; do
    name=quest_$panel
    if ! grep -q '^complete ' "$run/quest_qwen3_32k_fwe.status"; then
        printf 'held for Qwen3 FWE validation %s\n' "$(date -Is)" > "$run/$name.status"
        continue
    fi
    printf 'test %s\n' "$(date -Is)" > "$run/$name.status"
    "$python" "$run/run_quest_panels.py" --panel "$panel" --split test --budget 5 \
        --output "$run/output/$name/test" >> "$run/$name.log" 2>&1
    rc=$?
    if ((rc == 0)); then
        printf 'complete %s\n' "$(date -Is)" > "$run/$name.status"
    else
        printf 'test failed exit=%s %s\n' "$rc" "$(date -Is)" > "$run/$name.status"
    fi
done

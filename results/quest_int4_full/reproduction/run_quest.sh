#!/usr/bin/env bash
set -euo pipefail
repo=/root/autodl-tmp/CoMRAD-round13
run=/root/autodl-tmp/CoMRAD-round13/.cache/comrad-pv32-llama-32k-20261203
python=$repo/.cache/round13-cloud/image-venv/bin/python
cd "$repo"
exec 9>"$repo/.cache/comrad-pv32-independent-20261130/queue.lock"
trap 'rc=$?; if ((rc != 0)); then printf "failed exit=%s at %s\n" "$rc" "$(date -Is)" > "$run/quest_full.status"; fi' EXIT
printf 'waiting for the A800 %s\n' "$(date -Is)" > "$run/quest_full.status"
flock 9
export PYTHONPATH="$repo"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
printf 'calibration %s\n' "$(date -Is)" > "$run/quest_full.status"
"$python" "$run/run_quest_full.py" --split calibration --budget 5 --output "$run/output/quest_int4_full/calibration"
printf 'test %s\n' "$(date -Is)" > "$run/quest_full.status"
"$python" "$run/run_quest_full.py" --split test --budget 5 --output "$run/output/quest_int4_full/test"
printf 'complete %s\n' "$(date -Is)" > "$run/quest_full.status"

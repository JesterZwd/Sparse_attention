#!/usr/bin/env bash
set -euo pipefail

repo=$(realpath "${1:?set the experiment repository path}")
run=$(realpath "${2:?set the run directory}")
python="$repo/.cache/round13-cloud/image-venv/bin/python"
runner="$run/run_twilight_kv4.py"
reference="$run/full_quest_predictions.json"
cd "$repo"
export PYTHONPATH="$repo" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

status() {
    printf '%s %s\n' "$*" "$(date -Is)" > "$run/status.tmp"
    mv "$run/status.tmp" "$run/status"
}
trap 'rc=$?; if (( rc != 0 )); then status "failed exit=$rc"; fi' EXIT

status 'waiting for A800'
exec 9>"$repo/.cache/comrad-pv32-independent-20261130/queue.lock"
flock 9
status 'calibration 2 prompts'
"$python" "$runner" --split calibration --output "$run/calibration"
status 'test 64 prompts'
"$python" "$runner" --split test --output "$run/test" --full-quest "$reference"
status complete

#!/usr/bin/env bash
# Invoke from the frozen LongChat experiment root. Writes only to a new diagnosis tag.
set -euo pipefail
umask 077
here="$PWD/ops/comrad_drop"
dest="$PWD/results_3090/diagnostics/comrad_drop"
[[ -f "$here/paired_replay.py" && -f ops/cuda_env.sh && -d panel/3090-pilot && -x .venv-comrad/bin/python ]]
source ops/cuda_env.sh
export PYTHONPATH="$PWD:$PWD/vendor/twilight:$PWD/vendor/comrad:$PWD/vendor/comrad/paper_tools:$here"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HOME="$PWD/.bootstrap/cache/huggingface" TMPDIR="$here"
device="${1:-cpu}"
tag="${2:-replica_$device}"
[[ "$device" == cpu || "$device" == cuda ]]
[[ "$tag" =~ ^[a-z0-9_]+$ ]]
if [[ "$device" == cpu ]]; then
    export CUDA_VISIBLE_DEVICES=""
fi
py="$PWD/.venv-comrad/bin/python"
mkdir -p "$dest"
nice -n 10 "$py" "$here/test_probe.py"
nice -n 10 "$py" "$here/test_layers.py"
nice -n 10 "$py" "$here/test_paired.py"
nice -n 10 "$py" "$here/paired_replay.py" --device "$device" --tag "$tag" --ids d7fcca67 4b9e15e7 159a474e 6b9d0c1e f4aa62dc 2561836b 091b4028 d230ce07 3b069a54 3278efeb 03ac5475 8fa5af6a 1a1daeb5 a65a814b 92da01e7
nice -n 10 "$py" "$here/summarize_replay.py" "$tag" --final
nice -n 10 "$py" "$here/cross_replay.py" --device "$device" --tag "${tag}_cross" --threads 3
nice -n 10 "$py" "$here/cross_replay.py" --tag "${tag}_cross" --final

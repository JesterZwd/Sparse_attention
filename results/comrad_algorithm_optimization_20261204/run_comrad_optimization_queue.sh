#!/usr/bin/env bash
set -euo pipefail

run=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$run/../.." && pwd)
archive="$repo/.cache/comrad-paper-a800-20261203"
python="$repo/.cache/round13-cloud/image-venv/bin/python"
panels=(llama_32k qwen3_64k_multivalue qwen3_32k_fwe qwen3_longbench_v2)

show() {
    local job=$1 goal=$2 state=queued
    local -a receipts
    if [[ -f $run/status/$job.tsv ]]; then
        IFS=$'\t' read -r state _ < "$run/status/$job.tsv"
    fi
    receipts=("$run/results/$job/bundles/"[0-9][0-9][0-9][0-9].json.gz)
    printf '%-35s %-11s %s/%s\n' "$job" "$state" "${#receipts[@]}" "$goal"
}

if [[ ${1:-} == --status ]]; then
    bash "$run/run_comrad_gate_queue.sh" --status
    shopt -s nullglob
    printf '\n%-35s %-11s %s\n' FOLLOWUP STATE RECEIPTS
    for panel in "${panels[@]:0:2}"; do
        for variant in gate4 gate8; do show "${panel}_$variant" 64; done
        show "${panel}_rank_attribution" 8
    done
    for panel in "${panels[@]}"; do
        for variant in shortlist2 shortlist4; do show "${panel}_$variant" 64; done
    done
    if [[ -f $run/status/followup.tsv ]]; then
        printf 'Follow-up: '
        cat "$run/status/followup.tsv"
    fi
    exit 0
fi
if (( $# )); then
    printf 'Usage: bash %s [--status]\n' "$0" >&2
    exit 2
fi

mkdir -p "$run/status" "$run/logs"
exec 8>"$run/followup.lock"
flock -n 8 || exit 0

mark() {
    printf '%s\t%s\n' "$2" "$(date -Is)" > "$run/status/$1.tmp"
    mv "$run/status/$1.tmp" "$run/status/$1.tsv"
}

mark followup waiting
exec 9>"$run/queue.lock"
flock 9
cd "$repo"
export PYTHONPATH="$archive/tools:$repo" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mark followup running
failures=0

run_job() {
    local panel=$1 variant=$2 job="$1_$2"
    if [[ -f $run/status/$job.tsv && $(<"$run/status/$job.tsv") == complete$'\t'* ]]; then
        return
    fi
    mark "$job" running
    printf '%s %s\n' "$(date -Is)" "$job"
    if "$python" "$run/run_comrad_optimization.py" --panel "$panel" --variant "$variant" --split test \
        --full-quest "$archive/references/$panel.json" --output "$run/results/$job" >> "$run/logs/$job.log" 2>&1; then
        mark "$job" complete
    else
        mark "$job" failed
        failures=$((failures + 1))
        tail -n 18 -- "$run/logs/$job.log" >&2
    fi
}

run_attribution() {
    local panel=$1 job="${1}_rank_attribution"
    if [[ -f $run/status/$job.tsv && $(<"$run/status/$job.tsv") == complete$'\t'* ]]; then
        return
    fi
    mark "$job" running
    printf '%s %s\n' "$(date -Is)" "$job"
    if "$python" "$run/run_comrad_rank_attribution.py" --panel "$panel" \
        --output "$run/results/$job" >> "$run/logs/$job.log" 2>&1; then
        mark "$job" complete
    else
        mark "$job" failed
        failures=$((failures + 1))
        tail -n 18 -- "$run/logs/$job.log" >&2
    fi
}

for panel in "${panels[@]:0:2}"; do
    for variant in gate4 gate8; do run_job "$panel" "$variant"; done
done
for panel in "${panels[@]:0:2}"; do
    run_attribution "$panel"
done
for panel in "${panels[@]}"; do
    for variant in shortlist2 shortlist4; do run_job "$panel" "$variant"; done
done

if ! "$python" - "$run" <<'PY'
import csv
import json
from pathlib import Path
import sys

from run_quest_full import PANELS

root = Path(sys.argv[1])
rows = []
references = set()
for path in sorted((root / "results").glob("*/paired.json")):
    reports = json.loads(path.read_bytes()).get("comparisons", [])
    comparison = next((row for row in reports if row["reference"] == "M"), None)
    if comparison is None:
        continue
    config = json.loads(path.with_name("config.json").read_bytes())
    if config["split"] != "test":
        continue
    summary = json.loads(path.with_name("summary.json").read_bytes())
    panel = config["panel"]
    control = PANELS[panel][1] / "test" / "predictions.json"
    if panel not in references:
        raw = json.loads(control.read_bytes())
        baseline = [row for row in raw if row["policy"] == "M" and row.get("budget_percent", 5) == 5]
        reads = sum(row["read"] for row in baseline)
        steps = sum(row["decode_tokens"] for row in baseline)
        rows.append((panel, "CoMRAD-archived", .02, 1,
                     100 * sum(row["official_score"] for row in baseline) / len(baseline),
                     reads / steps / 1e6, reads / len(baseline) / 1e9,
                     sum(row["over_budget_group_steps"] for row in baseline), 0, 0, 0, 0))
        references.add(panel)
    spec = config["method_config"]
    score = comparison["intervals"]["official_score"]
    rows.append((panel, config["method"], spec["gate_mass_threshold"], spec.get("shortlist_interval", 1),
                 100 * summary["official_score"], summary["read_per_decode"] / 1e6,
                 summary["read_per_answer"] / 1e9, summary["overrun_groups"],
                 100 * score["point_delta"], 100 * score["ci_low"], 100 * score["ci_high"],
                 summary.get("shortlist_write_bytes", 0)))
with (root / "quality_cost.csv.tmp").open("w", encoding="utf-8", newline="") as destination:
    csv_writer = csv.writer(destination)
    csv_writer.writerow(("panel", "route", "gate_mass_threshold", "shortlist_interval",
                         "score_pct", "MB_per_step", "GB_per_answer", "overrun_groups",
                         "delta_pp_vs_M", "ci95_low_pp", "ci95_high_pp", "shortlist_write_bytes"))
    csv_writer.writerows(sorted(rows))
(root / "quality_cost.csv.tmp").replace(root / "quality_cost.csv")
PY
then
    failures=$((failures + 1))
fi

if (( failures )); then
    mark followup "failed_$failures"
    exit 1
fi
mark followup complete

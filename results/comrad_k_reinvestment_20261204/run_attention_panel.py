"""Run separately named KV4 attention baselines on the frozen paper panels."""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re

import torch

import run_quest_full as quest
import run_twilight_kv4 as twilight


def prefill(panel, model, sample):
    if panel.startswith("llama"):
        return quest.prefill_generic(model, sample["input_ids"], max_new_tokens=sample["max_new_tokens"])
    return quest.r13.make_prefill(panel, model, sample, 4)


def quality(sample, answer):
    if sample["task"] == "longbench_v2":
        from scripts.prepare_round13_data import extract_answer
        option = extract_answer(answer)
        correct = option == sample["references"][0]
        return dict(official_score=float(correct), complete_correct=correct, answer_choice=option,
                    domain=sample["source_metadata"]["domain"])
    return quest.score_prediction(answer, sample["references"])


class Twilight:
    name = twilight.METHOD
    file = Path(twilight.__file__)

    def config(self, panel, budget):
        return dict(policy=asdict(self.policy(budget)), top_p=twilight.TOP_P, upstream_commit=twilight.UPSTREAM,
                    top_p_source=("paper Llama setting" if panel.startswith("llama") else "same frozen value as Llama"),
                    protection="32 sink + 128 local with whole P32 protection pages",
                    candidate="P32 INT4 QUEST at 0.80 V reservation; reuse affine32 KV4 logits",
                    cap="rank optional V union by max selecting-head probability; stable candidate slot tie break")

    def policy(self, budget):
        return quest.Workpoint(self.name, "q4", budget=budget, v_reserve=.80)

    def prepare(self, args, model, sample):
        state = prefill(args.panel, model, sample)
        return state, twilight.TwilightAttention(state, self.policy(args.budget))

    def residency(self, sample, geom, steps, attention):
        h = quest.page_history(len(sample["input_ids"]) + steps, 32)
        groups = geom["layers"] * geom["kv_heads"]
        dense = 2 * ((h.pages - 1)*quest.vector_burst(32) + quest.vector_burst(h.tail_size))
        return groups*dense, groups*((h.pages*144 + 31)//32*32)

    def summary(self, rows):
        return twilight.summary(rows)

    def check(self):
        twilight.check()


def record_row(args, route, model, tokenizer, eos, sample, geom):
    state, attention = route.prepare(args, model, sample)
    run = quest.generate_from_prefill(model, state, sample["max_new_tokens"], eos, attention)
    answer = re.sub(r"[\x00-\x1f]", "\n", tokenizer.decode(run.token_ids, skip_special_tokens=True).strip()).strip()
    stats = run.attention_stats
    for field in ("read", "cap_bytes", "dense_comparator_bytes", "summary_bytes", "index_bytes", "k_bytes",
                  "v_bytes", "k_records", "v_records", "over_budget_group_steps", "pre_cap_over_budget_group_steps",
                  "requested_v_records", "trimmed_v_records", "heads_below_top_p", "query_head_calls"):
        stats.setdefault(field, 0)
    n = len(run.token_ids) - 1
    groups = geom["layers"] * geom["kv_heads"]
    prompt = len(sample["input_ids"])
    peak_kv, peak_index = route.residency(sample, geom, n, attention)
    return dict(policy=route.name, task=sample["task"], sample_id=sample["sample_id"], **quality(sample, answer),
                output_ids=run.token_ids,
                output_ids_sha256=sha256(json.dumps(run.token_ids, separators=(",", ":")).encode()).hexdigest(),
                generated_tokens=len(run.token_ids), decode_tokens=n, numeric_seconds=run.elapsed_seconds,
                truncated=run.token_ids[-1] not in eos, read_per_decode=stats["read"]/max(n, 1),
                available_kv_records=groups*(n*prompt + n*(n+1)//2),
                modeled_peak_kv_resident_bytes=peak_kv, modeled_peak_summary_resident_bytes=peak_index, **stats)


def check_row(row, sample, geom, method):
    if (row["policy"], row["task"], row["sample_id"]) != (method, sample["task"], sample["sample_id"]):
        raise ValueError("Receipt does not match the frozen input")
    if (row["kv_group_calls"] != row["decode_tokens"]*geom["layers"]*geom["kv_heads"] or
            row["read"] != sum(row[k] for k in ("summary_bytes", "index_bytes", "k_bytes", "v_bytes")) or
            row["over_budget_group_steps"] or row["read"] > row["cap_bytes"]):
        raise ValueError("Receipt does not reconcile with the physical ledger")
    if method == twilight.METHOD:
        twilight.check_row(row, sample, geom)


def paired(args, rows, archive, method):
    refs = list(quest.paired_inputs(archive, args.budget, rows))
    refs.append((quest.METHOD, twilight.check_full_quest(rows, args.full_quest)))
    comparisons = [dict(reference=ref, candidate=method, intervals={
        key: quest.paired_bootstrap(base + rows, ref, method, key, method_key="policy", confidence=.95)
        for key in ("official_score", "complete_correct", "read", "read_per_decode", "generated_tokens")})
        for ref, base in refs]
    report = dict(archive_sha256=quest._sha(archive), full_quest_sha256=quest._sha(args.full_quest),
                  budget=args.budget, comparisons=comparisons)
    if args.panel == "qwen3_longbench_v2":
        dense = dict(refs)["dense_kv4"]
        solved = [r for r, d in zip(rows, dense) if d["complete_correct"]]
        report["dense_correct_retained"] = dict(available=len(solved), retained=sum(r["complete_correct"] for r in solved))
    quest._write_json(args.output/"paired.json", report)


@torch.inference_mode()
def run(args, route):
    manifest, context, rows, archived, manifest_hash, config_hash, archive = quest.inputs(args)
    if args.split == "calibration":
        limit = getattr(args, "calibration_count", 2)
        if len(rows) < limit:
            raise ValueError(f"Expected {limit} frozen calibration prompts, found {len(rows)}")
        rows = rows[:limit]
    elif args.full_quest:
        twilight.check_full_quest(rows, args.full_quest)
    if args.preflight:
        print(f"{args.panel} {args.budget}% {args.split}: {len(rows)} frozen prompts verified", flush=True)
        return
    if args.panel.startswith("llama"):
        model, tokenizer, eos, assets = quest.load_local_model(quest.MODEL, manifest)
    else:
        model, tokenizer, eos, assets = quest.r13.initialize(args.panel, manifest)
    geom = quest.r13.geometry(model.config)
    if (assets.get("files_sha256", assets) != archived["model"].get("files_sha256", archived["model"]) or
            geom != archived["geometry"] or str(torch.__version__) != archived["torch"]):
        raise ValueError("Model assets, geometry or Torch differ from the paired reference")
    args.output.mkdir(parents=True, exist_ok=True)
    quest.seal(args.output/"config.json", dict(
        method=route.name, panel=args.panel, budget=args.budget, split=args.split, context=context,
        method_config=route.config(args.panel, args.budget), model=assets, geometry=geom,
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), prefill_chunk=2048,
        manifest_sha256=manifest_hash, archive_config_sha256=config_hash,
        rows_sha256=manifest["splits"][args.split]["sha256"], sample_ids=[r["sample_id"] for r in rows],
        runner_sha256=quest._sha(Path(__file__)), method_sha256=quest._sha(route.file),
        quest_runner_sha256=quest._sha(Path(quest.__file__)), source_sha256=quest.source_hashes(),
        full_quest_sha256=quest._sha(args.full_quest) if args.full_quest else None))
    results = []
    for i, row in enumerate(rows, 1):
        bundle = args.output/"bundles"/f"{i:04d}.json.gz"
        if not bundle.is_file():
            print(f"{args.panel} {route.name} {args.budget}% {args.split} {i}/{len(rows)}", flush=True)
            result = record_row(args, route, model, tokenizer, eos, row, geom)
            check_row(result, row, geom, route.name)
            quest.prompt_bundle(bundle, result)
        result = quest.read_bundle(bundle)
        check_row(result, row, geom, route.name)
        results.append(result)
    quest._write_json(args.output/"predictions.json", results)
    quest._write_json(args.output/"summary.json", route.summary(results))
    if args.split == "test":
        paired(args, results, archive, route.name)


def main(route=None):
    route = route or Twilight()
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=quest.PANELS, default="llama_32k")
    parser.add_argument("--budget", type=int, choices=(5, 7, 10), default=5)
    parser.add_argument("--split", choices=("calibration", "test"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--full-quest", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.check:
        route.check()
    elif args.split and (args.preflight or (args.output and (args.split != "test" or args.full_quest))):
        run(args, route)
    else:
        parser.error("set --split and --output, plus --full-quest for a formal test")


if __name__ == "__main__":
    main()

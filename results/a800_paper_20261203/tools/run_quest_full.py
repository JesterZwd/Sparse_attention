"""Run the P32 INT4 QUEST full-page KV4 adaptation on the frozen CoMRAD evaluation panels."""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re

import torch

from gqa_probe.compact_summary import SUMMARY_BYTES
from gqa_probe.fixed_k_v import ranked_pages, vector_burst
from gqa_probe.page_read_budget import page_history
from gqa_probe.paired_statistics import paired_bootstrap, score_prediction
from gqa_probe.round11_workpoints import Workpoint
from gqa_probe.round13_models import load_local_model, prefill_generic
from gqa_probe.ruler_experiment import _sha, _write_json
from gqa_probe.ruler_inference import generate_from_prefill
from gqa_probe.summary_decode import plan, read_trace, screen
from scripts.run_round10 import prefix_layers, prompt_bundle, read_bundle, seal
from scripts.run_round11 import WorkpointAttention, gold_spans, source_hashes
from scripts import run_round13 as r13
from scripts.run_ruler_round3 import load_rows


METHOD = "quest_int4_full"
MODEL = Path("models/Llama-3.1-8B-Instruct")
LLAMA = Path("results/round13_llama_budgets")
PANELS = {
    "llama_32k": (
        LLAMA/"data/32k", LLAMA/"32k",
        "0e906ba05ec3c8f456259d0a788196afbe0bf7836c961477d20e2f7d41267713",
        "f4132a364e462d5f16f93db6d02ecec360db4981c30d67d858c90d9dc7eb9d90"),
    "llama_64k": (
        LLAMA/"data/64k", LLAMA/"64k",
        "3385f4207c67c03ebc8c60cc3b72b468b9a920b22a6ff98aa7c5e82542cc40c4",
        "13fb3c6e9d2981ffa758bcf29b5c079eb955d448723d75435e40765019762aca"),
    "qwen3_64k_multivalue": (
        r13.R12_DATA, r13.ROOT/"qwen3_64k_multivalue",
        "c8eab40c08771b7e7800e7c72b123c67280eb19cba8c25e56d3de89bd31aa437",
        "685478b738b21784cd3b8d64a500b62bfd8a8a3406164d1cc95a02cbf776c368"),
    "qwen3_32k_fwe": (
        r13.ROOT/"data/qwen3_32k_fwe", r13.ROOT/"qwen3_32k_fwe",
        "de82e115ca99216391075cc54f8fe215273a6fcecab2e9a501e2ec586a7be89a",
        "a391603c0071ad1cfe190cbdcd6b3c453af934de9d71b6f1f5ffc2ad8a089efd"),
    "qwen3_longbench_v2": (
        r13.ROOT/"data/qwen3_longbench_v2", r13.ROOT/"qwen3_longbench_v2",
        "b933e50c290fe31935647ac8316221bc948549bff079b76c0eadf9339798b650",
        "bc0ef6c19d3e60bb40449468a87bae6dc8327c8876b11e0f6a4983ff3a15bf31"),
}
BASELINES = ("Quest", "A", "M", "dense_kv4")


def allocation(policy, ranks, history):
    return plan(ranks, history, summary_bytes=SUMMARY_BYTES[policy.method],
                budget_percent=policy.budget, gate="full")


def check_allocation():
    for tokens in (32737, 32768, 65473, 65536):
        history = page_history(tokens, 32)
        ranks = ranked_pages(torch.arange(history.pages, dtype=torch.float32)[None], history)
        for budget in (5, 7, 10):
            policy = Workpoint(METHOD, "q4", budget=budget, v_reserve=1.0)
            alloc = allocation(policy, ranks, history)
            selected = alloc.ids[0].tolist()
            assert selected[:len(history.protected)] == list(history.protected)
            assert selected == ranks[0, :len(selected)].tolist()
            sizes = [vector_burst(history.tail_size if p == history.pages-1 else 32) for p in selected]
            phases = read_trace(alloc, alloc.full_mask())
            assert [sum(size for _, size in phase) for phase in phases] == [
                (history.pages*144+31)//32*32, sum(sizes), sum(sizes)]
            total = sum(sizes)*2 + alloc.summary_bytes
            assert total <= alloc.cap < total + 2*vector_burst(32)

    # A deliberately simple reference with two heads and a partial protected tail.
    h = page_history(8193, 32)
    scores = torch.arange(h.pages, dtype=torch.float32)[None]
    alloc = allocation(Workpoint(METHOD, "q4", v_reserve=1.0), ranked_pages(scores, h), h)
    gen = torch.Generator().manual_seed(47)
    q = torch.randn((1, 2, 128), generator=gen)
    keys = torch.randn((1, 1, h.tokens, 128), generator=gen)
    values = torch.randn((1, 1, h.tokens, 128), generator=gen)
    scale = 128**-.5
    actual = screen(alloc, q, keys, values, scale)
    selected = [t for p in alloc.ids[0].tolist() for t in range(32*p, min(h.tokens, 32*(p+1)))]
    indices = torch.tensor(selected)
    chosen_keys = keys[0].index_select(1, indices)
    chosen_values = values[0].index_select(1, indices)
    expected = ((q @ chosen_keys.transpose(-1, -2)) * scale).softmax(-1) @ chosen_values
    torch.testing.assert_close(actual.output, expected)
    assert not actual.fallback.any()
    print("QUEST whole-page selector, sparse output and 32 B ledger verified", flush=True)


def check_row(result, sample, geom):
    n = result["decode_tokens"]
    assert (result["policy"], result["task"], result["sample_id"]) == (METHOD, sample["task"], sample["sample_id"])
    assert result["kv_group_calls"] == n*geom["layers"]*geom["kv_heads"]
    assert result["read"] == sum(result[key] for key in ("summary_bytes", "k_bytes", "v_bytes"))
    assert result["read"] <= result["cap_bytes"] and not result["over_budget_group_steps"]
    assert result["k_records"] == result["v_records"] and not result["fallback_group_steps"]


def generate_row(panel, model, tokenizer, eos, source, policy, geom):
    if panel.startswith("llama"):
        state = prefill_generic(model, source["input_ids"], max_new_tokens=source["max_new_tokens"])
    else:
        state = r13.make_prefill(panel, model, source, 4)
    attention = WorkpointAttention(policy, prefix_layers(state, policy, {}), {}, gold_spans(source),
                                   allocate=allocation)
    run = generate_from_prefill(model, state, source["max_new_tokens"], eos, attention)
    answer = re.sub(r"[\x00-\x1f]", "\n", tokenizer.decode(run.token_ids, skip_special_tokens=True).strip()).strip()
    if source["task"] == "longbench_v2":
        from scripts.prepare_round13_data import extract_answer
        option = extract_answer(answer)
        correct = option == source["references"][0]
        quality = dict(official_score=float(correct), complete_correct=correct, answer_choice=option,
                       domain=source["source_metadata"]["domain"])
    else:
        quality = score_prediction(answer, source["references"])
    stats = run.attention_stats
    stats["scorer_terms"] = stats.get("fused_updates", 0)
    for key in ("kv_group_calls", "summary_bytes", "k_bytes", "v_bytes", "read",
                "cap_bytes", "dense_comparator_bytes", "k_records", "v_records",
                "over_budget_group_steps", "fallback_group_steps"):
        stats.setdefault(key, 0)
    steps = len(run.token_ids)-1
    prompt_tokens = len(source["input_ids"])
    tokens = prompt_tokens + steps
    h = page_history(tokens, policy.page)
    groups = geom["layers"]*geom["kv_heads"]
    return dict(policy=METHOD, task=source["task"], sample_id=source["sample_id"],
                **quality, output_ids=run.token_ids,
                output_ids_sha256=sha256(json.dumps(run.token_ids, separators=(",", ":")).encode()).hexdigest(),
                generated_tokens=len(run.token_ids), decode_tokens=steps, numeric_seconds=run.elapsed_seconds,
                truncated=run.token_ids[-1] not in eos, read_per_decode=stats.get("read", 0)/max(steps, 1),
                available_kv_records=groups*(steps*prompt_tokens+steps*(steps+1)//2),
                modeled_peak_kv_resident_bytes=groups*2*((h.pages-1)*vector_burst(32)+vector_burst(h.tail_size)),
                modeled_peak_summary_resident_bytes=groups*((h.pages*144+31)//32*32), **stats)


def brief(rows):
    count = len(rows)
    steps = sum(r["decode_tokens"] for r in rows)
    dense = sum(r["dense_comparator_bytes"] for r in rows)
    read = sum(r["read"] for r in rows)
    return {
        "prompts": count, "official_score": sum(r["official_score"] for r in rows)/count,
        "decode_tokens": steps, "read_per_decode": read/steps, "read_per_answer": read/count,
        "actual_fraction_of_dense": read/dense, "overrun_groups": sum(r["over_budget_group_steps"] for r in rows),
        "read_per_decode_breakdown": {k: sum(r.get(k, 0) for r in rows)/steps for k in
                                      ("summary_bytes", "index_bytes", "k_bytes", "v_bytes")},
        "selected_token_fraction": sum(r["v_records"] for r in rows)/sum(r["available_kv_records"] for r in rows),
        "modeled_peak_kv_resident_bytes": max(r["modeled_peak_kv_resident_bytes"] for r in rows),
        "modeled_peak_summary_resident_bytes": max(r["modeled_peak_summary_resident_bytes"] for r in rows),
    }


def paired_inputs(archive, budget, rows):
    archived = json.loads(archive.read_text())
    keys = [(r["task"], r["sample_id"]) for r in rows]
    for ref in BASELINES:
        picked = [r for r in archived if r["policy"] == ref and r.get("budget_percent", 5) in (budget, None)]
        if [(r["task"], r["sample_id"]) for r in picked] != keys:
            raise ValueError(f"Archive does not cover the same ordered prompts: {ref}")
        yield ref, picked


def report_pairs(rows, budget, output, archive):
    paired = []
    for ref, picked in paired_inputs(archive, budget, rows):
        paired.append(dict(reference=ref, candidate=METHOD, intervals={
            metric: paired_bootstrap(picked+rows, ref, METHOD, metric, method_key="policy", confidence=.95)
            for metric in ("official_score", "complete_correct", "read", "read_per_decode", "generated_tokens")}))
    _write_json(output/"paired.json", dict(archive_sha256=_sha(archive), budget=budget, comparisons=paired))


def inputs(args):
    data, archive, manifest_sha, config_sha = PANELS[args.panel]
    test = archive/"test"
    if _sha(data/"manifest.json") != manifest_sha or _sha(test/"config.json") != config_sha:
        raise ValueError(f"Frozen inputs or archive differ: {args.panel}")
    archived = json.loads((test/"config.json").read_text())
    if args.panel.startswith("llama"):
        manifest, context, rows = load_rows(data, args.split)
    else:
        selected_data, manifest, context, rows = r13.panel_data(r13.ROOT, args.panel, args.split)
        if data != selected_data:
            raise ValueError(f"Unexpected data location: {selected_data}")
    pred = test/"predictions.json"
    if context != archived["context"] or archived["prefill_chunk"] != 2048 or not rows:
        raise ValueError("Panel context, prefill chunk or split differs")
    if args.split == "test":
        if len(rows) != 64:
            raise ValueError("Expected all 64 independent prompts")
        list(paired_inputs(pred, args.budget, rows))
    return manifest, context, rows, archived, manifest_sha, config_sha, pred


@torch.inference_mode()
def run(args):
    manifest, context, rows, archived, manifest_hash, config_hash, archive = inputs(args)
    if args.split == "calibration":
        rows = rows[:2]
    if args.panel.startswith("llama"):
        model, tokenizer, eos, assets = load_local_model(MODEL, manifest)
    else:
        model, tokenizer, eos, assets = r13.initialize(args.panel, manifest)
    geom = r13.geometry(model.config)
    if assets.get("files_sha256", assets) != archived["model"].get("files_sha256", archived["model"]):
        raise ValueError("Model assets differ from the archived reference")
    if geom != archived["geometry"] or str(torch.__version__) != archived["torch"]:
        raise ValueError("Model geometry or Torch version differs from the archived reference")

    policy = Workpoint(METHOD, "q4", budget=args.budget, v_reserve=1.0)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    seal(output/"config.json", dict(
        panel=args.panel, method=METHOD, label="INT4 QUEST full-page KV4 adaptation", source="https://arxiv.org/abs/2406.10774",
        layout="P32 affine32 KV4 with packed 144 B INT4 extrema and 32 B physical bursts",
        score="same q4 GQA page ranking as the archived controlled Quest", v_selection="full selected pages",
        page_protection="32 sink + 128 local", page_id_storage="on-chip selection",
        manifest_sha256=manifest_hash, archive_config_sha256=config_hash,
        rows_sha256=manifest["splits"][args.split]["sha256"], split=args.split, context=context,
        sample_ids=[r["sample_id"] for r in rows], policy=asdict(policy), model=assets,
        geometry=geom, prefill_chunk=2048, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
        source_sha256=source_hashes(), runner_sha256=_sha(Path(__file__))))
    predictions = []
    for i, row in enumerate(rows, 1):
        bundle = output/"bundles"/f"{i:04d}.json.gz"
        if not bundle.is_file():
            print(f"{args.panel} {METHOD} {args.split} {i}/{len(rows)}", flush=True)
            result = generate_row(args.panel, model, tokenizer, eos, row, policy, geom)
            check_row(result, row, geom)
            prompt_bundle(bundle, result)
        result = read_bundle(bundle)
        check_row(result, row, geom)
        predictions.append(result)
    _write_json(output/"predictions.json", predictions)
    _write_json(output/"summary.json", brief(predictions))
    if args.split == "test":
        report_pairs(predictions, args.budget, output, archive)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, default="llama_32k")
    parser.add_argument("--split", choices=("calibration", "test"))
    parser.add_argument("--budget", type=int, choices=(5, 7, 10), default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.check:
        check_allocation()
    elif args.preflight:
        if not args.split:
            parser.error("--split is required for preflight")
        _, _, rows, *_ = inputs(args)
        print(f"{args.panel} {args.split}: verified {len(rows)} frozen prompts", flush=True)
    else:
        if not args.split or not args.output:
            parser.error("--split and --output are required to run a panel")
        run(args)


if __name__ == "__main__":
    main()

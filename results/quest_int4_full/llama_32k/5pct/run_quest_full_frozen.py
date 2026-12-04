"""Run the P32 INT4 QUEST full-page KV4 adaptation on frozen Llama 32K MV."""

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
from scripts.run_round13 import geometry
from scripts.run_ruler_round3 import load_rows


METHOD = "quest_int4_full"
MODEL = Path("models/Llama-3.1-8B-Instruct")
PANEL = Path("results/round13_llama_budgets")
ARCHIVE = PANEL / "32k"
MANIFEST = "0e906ba05ec3c8f456259d0a788196afbe0bf7836c961477d20e2f7d41267713"
REFERENCE = "f4132a364e462d5f16f93db6d02ecec360db4981c30d67d858c90d9dc7eb9d90"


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


def generate_row(model, tokenizer, eos, source, policy, geom):
    state = prefill_generic(model, source["input_ids"], max_new_tokens=source["max_new_tokens"])
    attention = WorkpointAttention(policy, prefix_layers(state, policy, {}), {}, gold_spans(source),
                                   allocate=allocation)
    run = generate_from_prefill(model, state, source["max_new_tokens"], eos, attention)
    answer = re.sub(r"[\x00-\x1f]", "\n", tokenizer.decode(run.token_ids, skip_special_tokens=True).strip()).strip()
    stats = run.attention_stats
    stats["scorer_terms"] = stats.get("fused_updates", 0)
    steps = len(run.token_ids)-1
    prompt_tokens = len(source["input_ids"])
    tokens = prompt_tokens + steps
    h = page_history(tokens, policy.page)
    groups = geom["layers"]*geom["kv_heads"]
    return dict(policy=METHOD, task=source["task"], sample_id=source["sample_id"],
                **score_prediction(answer, source["references"]), output_ids=run.token_ids,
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


def report_pairs(rows, budget, output):
    archive = ARCHIVE/"test"/"predictions.json"
    archived = json.loads(archive.read_text())
    paired = []
    for ref in ("Quest", "A", "M", "dense_kv4"):
        picked = [r for r in archived if r["policy"] == ref and r["budget_percent"] in (budget, None)]
        assert [(r["task"], r["sample_id"]) for r in picked] == [(r["task"], r["sample_id"]) for r in rows]
        paired.append(dict(reference=ref, candidate=METHOD, intervals={
            metric: paired_bootstrap(picked+rows, ref, METHOD, metric, method_key="policy", confidence=.95)
            for metric in ("official_score", "complete_correct", "read", "read_per_decode", "generated_tokens")}))
    _write_json(output/"paired.json", dict(archive_sha256=_sha(archive), budget=budget, comparisons=paired))


@torch.inference_mode()
def run(args):
    data = PANEL/"data"/"32k"
    if _sha(data/"manifest.json") != MANIFEST or _sha(ARCHIVE/"test"/"config.json") != REFERENCE:
        raise ValueError("The registered Llama inputs or archive differ")
    manifest, context, rows = load_rows(data, args.split)
    if context != 32768 or (args.split == "test" and len(rows) != 64):
        raise ValueError("Unexpected registered prompt panel")
    if args.split == "calibration":
        rows = rows[:2]
    archived = json.loads((ARCHIVE/"test"/"config.json").read_text())
    model, tokenizer, eos, assets = load_local_model(MODEL, manifest)
    geom = geometry(model.config)
    if assets.get("files_sha256", assets) != archived["model"].get("files_sha256", archived["model"]):
        raise ValueError("Model assets differ from the archived reference")
    if geom != archived["geometry"] or str(torch.__version__) != archived["torch"]:
        raise ValueError("Model geometry or Torch version differs from the archived reference")

    policy = Workpoint(METHOD, "q4", budget=args.budget, v_reserve=1.0)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    seal(output/"config.json", dict(
        method=METHOD, label="INT4 QUEST full-page KV4 adaptation", source="https://arxiv.org/abs/2406.10774",
        layout="P32 affine32 KV4 with packed 144 B INT4 extrema and 32 B physical bursts",
        score="same q4 GQA page ranking as the archived controlled Quest", v_selection="full selected pages",
        page_protection="32 sink + 128 local", page_id_storage="on-chip selection",
        manifest_sha256=MANIFEST, archive_config_sha256=REFERENCE,
        rows_sha256=manifest["splits"][args.split]["sha256"], split=args.split, context=context,
        sample_ids=[r["sample_id"] for r in rows], policy=asdict(policy), model=assets,
        geometry=geom, prefill_chunk=2048, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
        source_sha256=source_hashes(), runner_sha256=_sha(Path(__file__))))
    predictions = []
    for i, row in enumerate(rows, 1):
        bundle = output/"bundles"/f"{i:04d}.json.gz"
        if not bundle.is_file():
            print(f"{METHOD} {args.split} {i}/{len(rows)}", flush=True)
            result = generate_row(model, tokenizer, eos, row, policy, geom)
            check_row(result, row, geom)
            prompt_bundle(bundle, result)
        result = read_bundle(bundle)
        check_row(result, row, geom)
        predictions.append(result)
    _write_json(output/"predictions.json", predictions)
    _write_json(output/"summary.json", brief(predictions))
    if args.split == "test":
        report_pairs(predictions, args.budget, output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("calibration", "test"))
    parser.add_argument("--budget", type=int, choices=(5, 7, 10), default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check_allocation()
    else:
        if not args.split or not args.output:
            parser.error("--split and --output are required to run a panel")
        run(args)


if __name__ == "__main__":
    main()

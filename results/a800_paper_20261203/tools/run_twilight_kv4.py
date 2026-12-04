"""Evaluate Twilight's QUEST + top-p route on the frozen Llama 32K KV4 panel."""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re

import torch

import run_quest_full as quest
from gqa_probe.compact_summary import CompactOnline, SUMMARY_BYTES, weights
from gqa_probe.fixed_k_v import candidate_qk, gather_tokens, masked_output, probabilities, ranked_pages, vector_burst
from gqa_probe.paired_statistics import paired_bootstrap, score_prediction
from gqa_probe.round7_attention import Attention
from gqa_probe.summary_decode import plan, read_trace, value_ledger


METHOD = "twilight_quest_int4_kv4"
PANEL = "llama_32k"
TOP_P = .95
POLICY = quest.Workpoint(METHOD, "q4", budget=5, v_reserve=.80)
UPSTREAM = "ee9b1c42e2f770cde7b3e028260dc6876d2dccda"


def allocation(ranks, history, policy=POLICY):
    return plan(ranks, history, summary_bytes=SUMMARY_BYTES[policy.method],
                budget_percent=policy.budget, v_reserve=policy.v_reserve)


def top_p_mask(probs, valid):
    flat = probs.flatten(2)
    sorted_p, order = flat.sort(dim=-1, descending=True, stable=True)
    reached = sorted_p.cumsum(-1) >= TOP_P
    # Keep the crossing token, even when some later weights round to zero.
    prefix = torch.cat((torch.ones_like(reached[..., :1]), ~reached[..., :-1]), dim=-1)
    kept = torch.zeros_like(prefix).scatter_(-1, order, prefix).reshape_as(probs)
    return kept & valid[:, None]


def apply_cap(alloc, probs, requested, protected, before):
    groups = probs.shape[0]
    optional = (requested.any(1) & ~protected).flatten(1)
    priority = probs.masked_fill(~requested, -torch.inf).amax(1).flatten(1)
    order = priority.masked_fill(~optional, -torch.inf).argsort(dim=-1, descending=True, stable=True)
    live = optional.gather(1, order)
    slots = order.shape[1]
    rank = torch.arange(slots, device=order.device).expand(groups, slots)
    # All protected pages are fully retained. Optional metadata never shares
    # a burst with those pages or with another page.
    increments = 64 * live.long()
    for records_per_burst in (4, 8):
        metadata = order // records_per_burst
        first = order.new_full((groups, slots // records_per_burst), slots)
        first.scatter_reduce_(1, metadata, rank.masked_fill(~live, slots), reduce="amin")
        increments += 32 * (rank == first.gather(1, metadata))
    protected_bytes = sum(vector_burst(alloc.history.tail_size if p == alloc.history.pages - 1
                                      else alloc.history.page_size) for p in alloc.history.protected)
    room = alloc.cap - protected_bytes - before["summary_bytes"] - before["k_bytes"]
    accept = live & (increments.cumsum(1) <= room[:, None])
    allowed = torch.zeros_like(optional).scatter_(1, order, accept).reshape_as(protected) | protected
    return requested & allowed[:, None]


def screen(alloc, q, key, value, scale):
    logits, positions, valid, pins = candidate_qk(q, key, alloc.ids, alloc.history, scale, alloc.active)
    protected = pins[..., None] & valid
    probs = probabilities(logits)
    requested = top_p_mask(probs, valid) | protected[:, None]
    before = value_ledger(alloc, requested.any(1))
    final = apply_cap(alloc, probs, requested, protected, before)
    ledger = value_ledger(alloc, final.any(1))
    torch._assert_async(((ledger["over_bytes"] == 0).all() & (final | ~protected[:, None]).all()),
                        "Twilight KV4 exceeded the byte cap or dropped a protected token")
    output = masked_output(logits, gather_tokens(value, positions), final)
    return output, final, ledger, before, (probs * final).sum((2, 3))


class TwilightAttention(Attention):
    def __init__(self, state, policy=POLICY):
        super().__init__(quest.Workpoint("dense", "q4"), None, ())
        self.workpoint = policy
        self.prefixes = quest.prefix_layers(state, policy, {})

    def attention(self, module, query, key, value, attention_mask, **kwargs):
        if self.step < 0 or query.shape[-2] != 1:
            return self.original(module, query, key, value, attention_mask, **kwargs)
        policy = self.workpoint
        groups, tokens, dim = key.shape[1:]
        history = quest.page_history(tokens, policy.page)
        layer = module.layer_idx
        scale = kwargs.get("scaling") or dim ** -.5
        q = query.reshape(groups, -1, dim).float()
        if layer not in self.online:
            self.online[layer] = CompactOnline(self.prefixes[layer])
        record = self.online[layer].append(key[0, :, -1], tokens)[policy.method]
        alloc = allocation(ranked_pages(weights(q, record, policy.method, scale), history), history, policy)
        output, final, ledger, before, retained_mass = screen(alloc, q, key, value, scale)
        for name, field in ledger.items():
            self._add("read" if name == "total" else name, field)
        for name, field in {
            "kv_group_calls": groups,
            "query_head_calls": groups * q.shape[1],
            "cap_bytes": groups * alloc.cap,
            "dense_comparator_bytes": groups * alloc.dense_bytes,
            "over_budget_group_steps": ledger["over_bytes"] > 0,
            "pre_cap_over_budget_group_steps": before["over_bytes"] > 0,
            "pre_cap_over_budget_bytes": before["over_bytes"],
            "requested_v_records": before["v_records"],
            "trimmed_v_records": before["v_records"] - ledger["v_records"],
            "heads_below_top_p": retained_mass < TOP_P - 2e-6,
            "k_pages": alloc.count,
            "qk_mac": ledger["k_records"] * q.shape[1] * dim,
            "pv_mac": final.sum() * dim,
            "scorer_terms": 2 * groups * q.shape[1] * history.pages * dim,
        }.items():
            self._add(name, field)
        return self.output(query, output)


def generate_row(model, tokenizer, eos, source, geom):
    state = quest.prefill_generic(model, source["input_ids"], max_new_tokens=source["max_new_tokens"])
    run = quest.generate_from_prefill(model, state, source["max_new_tokens"], eos, TwilightAttention(state))
    answer = re.sub(r"[\x00-\x1f]", "\n", tokenizer.decode(run.token_ids, skip_special_tokens=True).strip()).strip()
    stats = run.attention_stats
    for field in ("read", "summary_bytes", "k_bytes", "v_bytes", "cap_bytes", "dense_comparator_bytes",
                  "k_records", "v_records", "over_budget_group_steps", "pre_cap_over_budget_group_steps",
                  "requested_v_records", "trimmed_v_records", "heads_below_top_p", "query_head_calls"):
        stats.setdefault(field, 0)
    steps = len(run.token_ids) - 1
    group_count = geom["layers"] * geom["kv_heads"]
    tokens = len(source["input_ids"])
    hist = quest.page_history(tokens + steps, POLICY.page)
    return dict(policy=METHOD, task=source["task"], sample_id=source["sample_id"],
                **score_prediction(answer, source["references"]), output_ids=run.token_ids,
                output_ids_sha256=sha256(json.dumps(run.token_ids, separators=(",", ":")).encode()).hexdigest(),
                generated_tokens=len(run.token_ids), decode_tokens=steps, numeric_seconds=run.elapsed_seconds,
                truncated=run.token_ids[-1] not in eos, read_per_decode=stats.get("read", 0) / max(steps, 1),
                available_kv_records=group_count*(steps*tokens + steps*(steps + 1)//2),
                modeled_peak_kv_resident_bytes=group_count*2*((hist.pages-1)*vector_burst(32) + vector_burst(hist.tail_size)),
                modeled_peak_summary_resident_bytes=group_count*((hist.pages*144 + 31)//32*32), **stats)


def check_row(row, sample, geom):
    if (row["policy"], row["task"], row["sample_id"]) != (METHOD, sample["task"], sample["sample_id"]):
        raise ValueError("Twilight receipt does not match the frozen input")
    if (row["kv_group_calls"] != row["decode_tokens"] * geom["layers"] * geom["kv_heads"] or
            row["read"] != sum(row[k] for k in ("summary_bytes", "k_bytes", "v_bytes")) or
            row["over_budget_group_steps"] or row["read"] > row["cap_bytes"] or
            row["requested_v_records"] != row["v_records"] + row["trimmed_v_records"] or
            row["v_records"] > row["k_records"]):
        raise ValueError("Twilight receipt does not reconcile with the physical ledger")


def summary(rows):
    result = quest.brief(rows)
    for field in ("kv_group_calls", "pre_cap_over_budget_group_steps", "requested_v_records",
                  "trimmed_v_records", "heads_below_top_p", "query_head_calls"):
        result[field] = sum(row[field] for row in rows)
    return result


def check_full_quest(rows, full_quest):
    full = json.loads(full_quest.read_text())
    def key(row):
        return row["task"], row["sample_id"]

    if [key(row) for row in rows] != [key(row) for row in full] or any(row["policy"] != quest.METHOD for row in full):
        raise ValueError("Full-page QUEST receipt differs from the frozen Twilight panel")
    return full


def paired(rows, archive, full_quest, output):
    references = list(quest.paired_inputs(archive, POLICY.budget, rows))
    references.append((quest.METHOD, check_full_quest(rows, full_quest)))
    comparisons = [dict(reference=ref, candidate=METHOD, intervals={
        metric: paired_bootstrap(base + rows, ref, METHOD, metric, method_key="policy", confidence=.95)
        for metric in ("official_score", "complete_correct", "read", "read_per_decode", "generated_tokens")})
        for ref, base in references]
    quest._write_json(output/"paired.json", dict(archive_sha256=quest._sha(archive),
                     full_quest_sha256=quest._sha(full_quest), budget=POLICY.budget, comparisons=comparisons))


@torch.inference_mode()
def run(args):
    manifest, context, rows, archived, manifest_hash, config_hash, archive = quest.inputs(args)
    if args.split == "calibration":
        rows = rows[:2]
    else:
        check_full_quest(rows, args.full_quest)
    model, tokenizer, eos, assets = quest.load_local_model(quest.MODEL, manifest)
    geom = quest.r13.geometry(model.config)
    if (assets.get("files_sha256", assets) != archived["model"].get("files_sha256", archived["model"]) or
            geom != archived["geometry"] or str(torch.__version__) != archived["torch"]):
        raise ValueError("Model assets, geometry or Torch differ from the paired reference")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    quest.seal(output/"config.json", dict(
        method=METHOD, panel=PANEL, split=args.split, context=context, policy=asdict(POLICY),
        source="https://arxiv.org/html/2502.02770", upstream_commit=UPSTREAM, top_p=TOP_P,
        protection="32 sink + 128 local", top_p_tie_break="candidate slot order",
        quota="shared 144 B P32 INT4 QUEST candidate ranking with 0.80 V reserve",
        accounting="32 B physical read cap per KV group per decode step, applied to all layers",
        cap_trim="longest optional V union priority prefix by max selecting-head probability; stable by candidate slot",
        reuse="affine32 K4 candidate logits reused for final attention; no K reread",
        manifest_sha256=manifest_hash, archive_config_sha256=config_hash,
        rows_sha256=manifest["splits"][args.split]["sha256"], sample_ids=[r["sample_id"] for r in rows],
        model=assets, geometry=geom, prefill_chunk=2048, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
        source_sha256=quest.source_hashes(), runner_sha256=quest._sha(Path(__file__)),
        quest_runner_sha256=quest._sha(Path(quest.__file__)),
        full_quest_sha256=quest._sha(args.full_quest) if args.full_quest else None))
    predictions = []
    for i, row in enumerate(rows, 1):
        bundle = output/"bundles"/f"{i:04d}.json.gz"
        if not bundle.is_file():
            print(f"{PANEL} {METHOD} {args.split} {i}/{len(rows)}", flush=True)
            result = generate_row(model, tokenizer, eos, row, geom)
            check_row(result, row, geom)
            quest.prompt_bundle(bundle, result)
            print(f"saved {i}/{len(rows)} ({result['numeric_seconds']:.1f} s decode)", flush=True)
        result = quest.read_bundle(bundle)
        check_row(result, row, geom)
        predictions.append(result)
    quest._write_json(output/"predictions.json", predictions)
    quest._write_json(output/"summary.json", summary(predictions))
    if args.split == "test":
        paired(predictions, archive, args.full_quest, output)


def check():
    # Two GQA groups with rank ties, overlapping head masks and an incomplete tail.
    history = quest.page_history(32769, 32)
    ranks = ranked_pages(torch.arange(history.pages, dtype=torch.float32).repeat(2, 1), history)
    alloc = allocation(ranks, history)
    valid = alloc.full_mask()
    protected = alloc.protected[..., None] & valid
    logits = torch.zeros((2, 3, *valid.shape[1:]))
    rng = torch.Generator().manual_seed(47)
    logits[1] = torch.randint(-3, 4, logits[1].shape, generator=rng)
    probs = probabilities(logits.masked_fill(~valid[:, None], -torch.inf))
    mask = top_p_mask(probs, valid)
    for g in range(2):
        positions = valid[g].flatten().nonzero().flatten().tolist()
        for head in range(3):
            p = probs[g, head].flatten().tolist()
            expected = []
            mass = 0.
            for idx in sorted(positions, key=lambda i: -p[i]):
                expected.append(idx)
                mass += p[idx]
                if mass >= TOP_P:
                    break
            assert mask[g, head].flatten().nonzero().flatten().tolist() == sorted(expected)
    requested = mask | protected[:, None]
    before = value_ledger(alloc, requested.any(1))
    final = apply_cap(alloc, probs, requested, protected, before)
    after = value_ledger(alloc, final.any(1))
    assert (before["over_bytes"] > 0).any() and not after["over_bytes"].any()
    for g in range(2):
        address = lambda i: (i // 32, i % 32)

        def bursts(i):
            page, token = address(i)
            return {(page, "code", 2*token), (page, "code", 2*token+1),
                    (page, "scale", token//4), (page, "zero", token//8)}

        pins = protected[g].flatten().nonzero().flatten().tolist()
        optional = (requested[g].any(0) & ~protected[g]).flatten().nonzero().flatten().tolist()
        p = probs[g].masked_fill(~requested[g], -torch.inf).amax(0).flatten().tolist()
        keep = set(pins)
        used = set().union(*(bursts(i) for i in pins))
        fixed = int(before["summary_bytes"][g] + before["k_bytes"][g])
        for i in sorted(optional, key=lambda i: -p[i]):
            extended = used | bursts(i)
            if fixed + 32*len(extended) > alloc.cap:
                break
            keep.add(i)
            used = extended
        assert final[g].any(0).flatten().nonzero().flatten().tolist() == sorted(keep)
        assert int(after["v_bytes"][g]) == 32 * len(used)
        for phase, field in zip(read_trace(alloc, final, group=g), ("summary_bytes", "k_bytes", "v_bytes")):
            assert sum(size for _, size in phase) == int(after[field][g])
        for head in range(3):
            assert set(final[g, head].flatten().nonzero().flatten().tolist()) == (
                keep & set(requested[g, head].flatten().nonzero().flatten().tolist()))
    # Concentrated attention fits with its original per-head mask intact.
    concentrated = torch.zeros_like(probs)
    concentrated[:, :, 0, 0] = 1.
    small = top_p_mask(concentrated, valid) | protected[:, None]
    assert torch.equal(apply_cap(alloc, concentrated, small, protected, value_ledger(alloc, small.any(1))), small)
    print("Twilight top-p, GQA V union, protected partial tail and 32 B address ledger verified", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("calibration", "test"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--full-quest", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.set_defaults(panel=PANEL, budget=POLICY.budget)
    args = parser.parse_args()
    if args.check:
        check()
    elif args.preflight and args.split:
        _, _, rows, *_ = quest.inputs(args)
        if args.full_quest:
            check_full_quest(rows, args.full_quest)
        print(f"{PANEL} {args.split}: verified {len(rows)} frozen prompts", flush=True)
    elif args.split and args.output and (args.split != "test" or args.full_quest):
        run(args)
    else:
        parser.error("set --split and --output, plus --full-quest for the test split")


if __name__ == "__main__":
    main()

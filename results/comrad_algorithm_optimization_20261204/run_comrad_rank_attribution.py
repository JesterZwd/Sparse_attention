"""Compare full-width page scores at the same A initial K quota and Q/K state."""

from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path


PANELS = ("llama_32k", "qwen3_64k_multivalue")
METHODS = ("q4", "mean_only", "mean_radius")
ORACLE = "dense_mass_oracle"
PAIRS = tuple(combinations(METHODS, 2))
PAGE = 32


def evidence_pages(spans, tokens):
    pages = set()
    for start, end in spans:
        if not 0 <= start < end <= tokens:
            raise ValueError("Gold value span is outside the frozen prompt")
        pages.update(range(start // PAGE, (end - 1) // PAGE + 1))
    return sorted(pages)


def selection_metrics(selections, page_mass, protected, gold):
    """Count hits across groups and sum mean-per-head dense mass across groups."""
    import torch

    groups, pages, _ = page_mass.shape
    quota = selections[ORACLE].shape[1]
    optional = quota - len(protected)
    masks = {
        name: torch.zeros((groups, pages), dtype=torch.bool, device=ids.device).scatter_(1, ids, True)
        for name, ids in selections.items()
    }
    optional_gold = sorted(set(gold).difference(protected))
    oracle = masks[ORACLE]
    mean_mass = page_mass.mean(-1)
    variant_stats = {
        name: torch.stack((mask[:, gold].sum(), mask[:, optional_gold].sum(),
                           (mask & oracle).sum() - groups * len(protected),
                           (mean_mass * mask).sum()))
        for name, mask in masks.items()
    }
    pair_hits = torch.stack([(masks[a] & masks[b]).sum() - groups * len(protected) for a, b in PAIRS])
    fields = ("gold_hits", "optional_gold_hits", "optional_oracle_hits", "dense_mass_sum")
    counts = {name: dict(zip(fields, values, strict=True))
              for name, values in zip(variant_stats, torch.stack(tuple(variant_stats.values())).tolist(), strict=True)}
    return dict(groups=groups, k_pages=quota, protected_pages=len(protected),
                gold_n=groups * len(gold), optional_gold_n=groups * len(optional_gold),
                optional_selected_n=groups * optional, variants=counts,
                pair_hits=dict(zip((f"{a}/{b}" for a, b in PAIRS), pair_hits.tolist(), strict=True)))


def score_selection(query, key, logits, scale, gold):
    from gqa_probe.compact_summary import CompactOnline, CompactPrefix, weights
    from gqa_probe.fixed_k_v import ranked_pages
    from gqa_probe.oracle_attention import torch_page_mass
    from gqa_probe.page_read_budget import page_history
    from gqa_probe.round11_workpoints import A, allocation

    groups, tokens, dim = key.shape[1:]
    history = page_history(tokens, PAGE)
    q = query.reshape(groups, -1, dim).float()
    prefix = CompactPrefix.build(key[:, :, :-1], PAGE, ("q4", "mr25"))
    records = CompactOnline(prefix).append(key[0, :, -1], tokens)
    page_mass = torch_page_mass(logits, PAGE)
    ranks = {
        "q4": ranked_pages(weights(q, records["q4"], "q4", scale), history),
        "mean_only": ranked_pages(weights(q, records["mr25"], "mr25", scale, alpha=0), history),
        "mean_radius": ranked_pages(weights(q, records["mr25"], "mr25", scale, alpha=.25), history),
        ORACLE: ranked_pages(page_mass.sum(-1), history),
    }
    quota = allocation(A, ranks["mean_radius"], history).ids.shape[1]
    return selection_metrics({name: order[:, :quota] for name, order in ranks.items()},
                             page_mass, history.protected, gold)


def aggregate(states):
    totals = {field: sum(state[field] for state in states)
              for field in ("groups", "gold_n", "optional_gold_n", "optional_selected_n")}

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    rates = {"gold_page_recall": ("gold_hits", "gold_n"),
             "optional_gold_page_recall": ("optional_gold_hits", "optional_gold_n"),
             "optional_oracle_overlap": ("optional_oracle_hits", "optional_selected_n"),
             "dense_attention_mass": ("dense_mass_sum", "groups")}
    variants = {name: {rate: ratio(sum(state["variants"][name][field] for state in states), totals[denom])
                       for rate, (field, denom) in rates.items()}
                for name in (*METHODS, ORACLE)}
    pairs = {f"{a}/{b}": ratio(sum(state["pair_hits"][f"{a}/{b}"] for state in states),
                              totals["optional_selected_n"]) for a, b in PAIRS}
    return dict(sampled_layer_steps=len(states), **totals, variants=variants, pairwise_optional_overlap=pairs)


def observe(quest, model, eos, sample, panel, gold, layers, steps):
    from gqa_probe.oracle_attention import grouped_logits, grouped_output
    from gqa_probe.round7_attention import Attention
    from scripts.round7_run import DENSE

    class RankProbe(Attention):
        def __init__(self):
            super().__init__(DENSE, None, ())
            self.observations = []

        def attention(self, module, query, key, value, attention_mask, **kwargs):
            layer = module.layer_idx
            if self.step not in steps or layer not in layers or query.shape[-2] != 1:
                return super().attention(module, query, key, value, attention_mask, **kwargs)
            scale = kwargs.get("scaling") or key.shape[-1] ** -.5
            logits = grouped_logits(query, key, scale)
            metrics = score_selection(query, key, logits, scale, gold)
            self.observations.append(dict(step=self.step, layer=layer, history_tokens=key.shape[-2], **metrics))
            return self.output(query, grouped_output(logits, value))

    if panel.startswith("llama"):
        state = quest.prefill_generic(model, sample["input_ids"], max_new_tokens=sample["max_new_tokens"])
    else:
        state = quest.r13.make_prefill(panel, model, sample, 4)
    probe = RankProbe()
    run = quest.generate_from_prefill(model, state, min(sample["max_new_tokens"], max(steps) + 2), eos, probe)
    return run.token_ids, probe.observations


def run(args):
    import torch

    import run_quest_full as quest
    from gqa_probe.round11_trace import SAMPLE_LAYERS, SAMPLE_STEPS

    manifest, context, frozen, archived, manifest_hash, config_hash, _ = quest.inputs(args)
    indices = [(2 * i + 1) * len(frozen) // (2 * args.count) for i in range(args.count)]
    rows = [frozen[i] for i in indices]
    gold = [evidence_pages(quest.gold_spans(row), len(row["input_ids"])) for row in rows]
    if not any(gold):
        raise ValueError("No sampled test prompts have frozen value spans")
    print(f"{args.panel}: {len(rows)}/{len(frozen)} frozen test prompts, {sum(map(bool, gold))} with value spans",
          flush=True)
    if args.preflight:
        return

    if args.panel.startswith("llama"):
        model, _, eos, assets = quest.load_local_model(quest.MODEL, manifest)
    else:
        model, _, eos, assets = quest.r13.initialize(args.panel, manifest)
    geom = quest.r13.geometry(model.config)
    if (assets.get("files_sha256", assets) != archived["model"].get("files_sha256", archived["model"]) or
            geom != archived["geometry"] or str(torch.__version__) != archived["torch"]):
        raise ValueError("Model assets, geometry or Torch differ from the frozen reference")
    layers = tuple(layer for layer in SAMPLE_LAYERS if layer < geom["layers"])
    args.output.mkdir(parents=True, exist_ok=True)
    quest.seal(args.output / "config.json", dict(
        panel=args.panel, context=context, split=args.split, frozen_prompt_count=len(frozen),
        sample_indices=indices, sample_ids=[row["sample_id"] for row in rows],
        sample_layers=list(layers), sample_steps=list(SAMPLE_STEPS), model=assets, geometry=geom,
        torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), prefill_chunk=2048,
        manifest_sha256=manifest_hash, archive_config_sha256=config_hash,
        rows_sha256=manifest["splits"][args.split]["sha256"], runner_sha256=quest._sha(Path(__file__)),
        quest_runner_sha256=quest._sha(Path(quest.__file__)), source_sha256=quest.source_hashes(),
        trajectory="Dense KV4 (affine32), greedy, with EOS-aware sampling",
        initial_k_quota="144 B A, 5% physical read cap, 0.80 V reservation, before the V gate",
        score_variants=dict(q4="INT4 extrema", mean_only="mr25 alpha=0", mean_radius="mr25 alpha=.25"),
        oracle="Full-history affine32 softmax mass summed over tokens in each page and over group heads",
        evidence="Pages intersecting frozen value token spans; a page counts once per KV group",
        optional_overlap="Intersection of optional selected pages divided by their common optional quota"))

    results = []
    for i, (row, pages) in enumerate(zip(rows, gold, strict=True), 1):
        path = args.output / "bundles" / f"{i:04d}.json.gz"
        identity = dict(sample_id=row["sample_id"], task=row["task"], gold_page_ids=pages)
        if not path.is_file():
            print(f"{args.panel} rank attribution {i}/{len(rows)}", flush=True)
            token_ids, states = observe(quest, model, eos, row, args.panel, pages, layers, SAMPLE_STEPS)
            quest.prompt_bundle(path, dict(**identity, dense_token_ids=token_ids, states=states))
        result = quest.read_bundle(path)
        if any(result[key] != value for key, value in identity.items()):
            raise ValueError(f"Bundle identity differs from frozen test input: {path}")
        expected = {(step, layer) for step in SAMPLE_STEPS if step < len(result["dense_token_ids"]) - 1
                    for layer in layers}
        actual = [(item["step"], item["layer"]) for item in result["states"]]
        if len(actual) != len(expected) or set(actual) != expected:
            raise ValueError(f"Bundle is missing or duplicating a sampled state: {path}")
        results.append(result)
    quest._write_json(args.output / "per_prompt.json",
                      [dict(sample_id=row["sample_id"], task=row["task"], gold_page_ids=row["gold_page_ids"],
                            **aggregate(row["states"])) for row in results])
    states = [state for row in results for state in row["states"]]
    quest._write_json(args.output / "summary.json", dict(prompts=len(results), **aggregate(states)))


def check():
    import torch

    assert evidence_pages([(29, 32), (30, 34), (129, 130)], 130) == [0, 1, 4]
    selections = {"q4": [[0, 4, 1], [0, 4, 2]], "mean_only": [[0, 4, 2], [0, 4, 3]],
                  "mean_radius": [[0, 4, 3], [0, 4, 2]], ORACLE: [[0, 4, 3], [0, 4, 3]]}
    masses = torch.tensor([[[.1], [.1], [.1], [.5], [.2]]] * 2, dtype=torch.float64)
    state = selection_metrics({k: torch.tensor(v) for k, v in selections.items()}, masses, (0, 4), [1, 3, 4])
    result = aggregate([state])
    assert result["variants"]["q4"]["gold_page_recall"] == .5
    assert result["variants"]["mean_radius"]["optional_gold_page_recall"] == .25
    assert result["variants"][ORACLE]["optional_oracle_overlap"] == 1
    assert result["pairwise_optional_overlap"]["q4/mean_radius"] == .5
    torch.testing.assert_close(result["variants"][ORACLE]["dense_attention_mass"], .8)
    assert aggregate([])["variants"]["q4"]["gold_page_recall"] is None
    print("Passed directed gold-page, protected-page, overlap and dense-mass checks.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, default=PANELS[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--count", type=int, default=8, help="frozen test prompts sampled at evenly spaced midpoints")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.set_defaults(split="test", budget=5)
    args = parser.parse_args()
    if args.check:
        check()
        return
    if not 1 <= args.count <= 64:
        parser.error("--count must be between 1 and 64")
    if not args.preflight and not args.output:
        parser.error("provide --output, --preflight or --check")
    run(args)


if __name__ == "__main__":
    main()

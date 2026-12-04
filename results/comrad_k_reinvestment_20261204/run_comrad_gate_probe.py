"""Pair CoMRAD's original 64-bin route and budgeted full V at fixed M quota."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path


PANELS = ("llama_32k", "qwen3_64k_multivalue")


def allocate_full_v(policy, ranks, history):
    from gqa_probe.compact_summary import SUMMARY_BYTES
    from gqa_probe.round11_workpoints import allocation
    from gqa_probe.summary_decode import plan

    original = allocation(policy, ranks, history)
    return plan(ranks, history, summary_bytes=SUMMARY_BYTES[policy.method],
                budget_percent=policy.budget, max_pages=original.ids.shape[1], gate="full")


def frozen_mask(panel):
    import run_quest_full as quest

    mask_path = (quest.LLAMA if panel == "llama_32k" else quest.r13.R10) / "channels.json"
    archive = quest.PANELS[panel][1] / "test" / "config.json"
    expected = json.loads(archive.read_text(encoding="utf-8"))
    digest = quest._sha(mask_path)
    if digest != (expected.get("mask_sha256") or expected["channel_mask_sha256"]):
        raise ValueError("Candidate must use the frozen CoMRAD channel mask")
    return mask_path, digest


class GateProbe:
    file = Path(__file__)

    def __init__(self, full_v):
        self.full_v = full_v
        self.name = "comrad_full_v" if full_v else "comrad_gate_2pct"

    def config(self, panel, budget):
        _, digest = frozen_mask(panel)
        return dict(gate="full" if self.full_v else "hist64",
                    gate_mass_threshold=0 if self.full_v else 0.02,
                    initial_k_quota="M with the longest full-K/V prefix under the cap"
                                    if self.full_v else "M",
                    summary_bytes_per_page=112, mask_sha256=digest)

    def prepare(self, args, model, sample):
        import torch

        import run_attention_panel as shared
        import run_quest_full as quest
        from gqa_probe.round11_workpoints import M, allocation

        if not hasattr(self, "masks"):
            mask_path, _ = frozen_mask(args.panel)
            if args.panel == "llama_32k":
                saved = json.loads(mask_path.read_text(encoding="utf-8"))["masks"]
                self.masks = {name: {int(layer): torch.tensor(ids, device="cuda")
                                     for layer, ids in layers.items()}
                              for name, layers in saved.items()}
            else:
                self.masks = quest.r13.read_masks(mask_path.parent, "cuda")

        state = shared.prefill(args.panel, model, sample)
        policy = replace(M, name=self.name, budget=args.budget)
        prefixes = quest.prefix_layers(state, policy, self.masks)
        candidate = quest.WorkpointAttention(
            policy, prefixes, self.masks, quest.gold_spans(sample),
            allocate=allocate_full_v if self.full_v else allocation,
        )
        return state, candidate

    def residency(self, sample, geom, steps, attention):
        import run_quest_full as quest

        history = quest.page_history(len(sample["input_ids"]) + steps, 32)
        groups = geom["layers"] * geom["kv_heads"]
        dense = 2 * ((history.pages - 1) * quest.vector_burst(32) + quest.vector_burst(history.tail_size))
        return groups * dense, groups * ((history.pages * 112 + 31) // 32 * 32)

    def summary(self, rows):
        import run_quest_full as quest

        result = quest.brief(rows)
        groups = sum(row["kv_group_calls"] for row in rows)
        return dict(result,
                    gate_mass_threshold=0 if self.full_v else 0.02,
                    k_pages_per_group=sum(row["k_pages"] for row in rows) / max(1, groups),
                    fallback_group_steps=sum(row["fallback_group_steps"] for row in rows))


def check():
    import torch

    from gqa_probe.fixed_k_v import ranked_pages
    from gqa_probe.page_read_budget import page_history
    from gqa_probe.round11_workpoints import M, allocation
    from gqa_probe.summary_decode import read_trace, screen

    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(22)
    records = (16_466, 32_000, 32_737, 32_768, 64_000, 65_473, 65_536)
    for tokens in records:
        history = page_history(tokens, 32)
        ranks = ranked_pages(torch.rand(1, history.pages, generator=generator), history)
        original = allocation(M, ranks, history)
        new = allocate_full_v(M, ranks, history)
        expected = original.ids[:, :new.ids.shape[1]]
        torch.testing.assert_close(new.ids, expected)
        if tokens >= 32_000:
            torch.testing.assert_close(new.ids, original.ids)
        data = torch.randn(1, 1, tokens, 8, generator=generator)
        query = torch.randn(1, 2, 8, generator=generator)
        output = screen(new, query, data, data, 8 ** -0.5)
        ids = (new.ids[..., None] * 32 + torch.arange(32))[new.full_mask()]
        chosen = data[0, 0, ids]
        dense = ((query @ chosen.T) * (8 ** -0.5)).softmax(-1) @ chosen
        torch.testing.assert_close(output.output, dense)
        addresses = read_trace(new, output.final_mask)
        cost = sum(size for phase in addresses for _, size in phase)
        assert cost == int(output.ledger["total"].item()) <= new.cap
        assert output.ledger["v_records"].item() == output.ledger["k_records"].item()
    print(f"Full-V selector, attention and 32 B read ledger verified on {len(records)} histories.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, default="llama_32k")
    parser.add_argument("--gate", choices=("full", "hist64"), default="full")
    parser.add_argument("--split", choices=("calibration", "test"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--full-quest", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.set_defaults(budget=5)
    args = parser.parse_args()
    if args.check:
        check()
        return
    if not args.split or not args.preflight and not args.output:
        parser.error("provide --split and --output, or use --check / --preflight")
    if args.split == "test" and not args.preflight and not args.full_quest:
        parser.error("provide --full-quest for the shared paired report")
    if args.panel == "qwen3_64k_multivalue" and args.split == "calibration":
        parser.error("this frozen 64K panel only provides the test split")

    from run_attention_panel import run

    run(args, GateProbe(full_v=args.gate == "full"))


if __name__ == "__main__":
    main()

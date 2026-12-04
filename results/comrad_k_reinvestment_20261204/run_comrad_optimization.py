"""Closed-loop CoMRAD gate and shortlist variants under the frozen 5% cap."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from gqa_probe.compact_summary import CompactOnline, CompactPrefix, weights
from gqa_probe.fixed_k_v import ranked_pages
from gqa_probe.page_read_budget import page_history
from gqa_probe.round11_workpoints import M, allocation
from gqa_probe.summary_decode import screen
from run_attention_panel import run
from run_comrad_gate_probe import GateProbe
import run_quest_full as quest


SHORTLIST = 128
ID_BYTES = SHORTLIST * 2
THRESHOLDS = {"gate4": .04, "gate8": .08, "shortlist2": .02, "shortlist4": .02}
INTERVALS = {"gate4": 1, "gate8": 1, "shortlist2": 2, "shortlist4": 4}


def shortlist_indices(prior, pins, pages):
    protected = torch.isin(prior, pins)
    optional = prior.gather(1, protected.long().argsort(dim=1, stable=True))
    result = torch.cat((pins.expand(prior.shape[0], -1), optional[:, :SHORTLIST - len(pins)]), dim=1)
    torch._assert_async(((result >= 0) & (result < pages)).all(), "invalid shortlist page ID")
    return result


def summary_reads(ids):
    physical = ids.sort(dim=1).values
    shared_burst = (physical[:, 1:] == physical[:, :-1] + 1) & (physical[:, :-1] % 2 == 0)
    return 32 * (4 * physical.shape[1] - shared_burst.sum(dim=1))


class OptimizationAttention(quest.WorkpointAttention):
    def __init__(self, original, threshold, interval):
        super().__init__(original.workpoint, original.prefixes, original.masks, original.gold_spans)
        self.threshold = threshold
        self.interval = interval
        self.shortlists = {}

    def reuse_plan(self, base, ranks, summary_bytes):
        return base

    def observe_reuse(self, base, plan, out, shortlist):
        pass

    def attention(self, module, query, key, value, attention_mask, **kwargs):
        if self.step < 0 or query.shape[-2] != 1:
            return self.original(module, query, key, value, attention_mask, **kwargs)
        policy = self.workpoint
        groups, tokens, dim = key.shape[1:]
        q = query.reshape(groups, -1, dim).float()
        layer = module.layer_idx
        scale = kwargs.get("scaling") or dim ** -.5
        history = page_history(tokens, 32)
        if layer not in self.online:
            self.online[layer] = CompactOnline(self.prefixes[layer])
        record = self.online[layer].append(key[0, :, -1], tokens)[policy.method]
        channels = self.masks[policy.method][layer]

        reused = self.interval > 1 and layer in self.shortlists and self.step % self.interval != 0
        if reused:
            pins = torch.tensor(history.protected, device=q.device)
            ids = shortlist_indices(self.shortlists[layer], pins, history.pages)
            group = torch.arange(groups, device=q.device)[:, None]
            local_record = tuple(field[group, ids] for field in record)
            local_scores = weights(q, local_record, policy.method, scale, channels=channels)
            score = local_scores.new_full((groups, history.pages), -torch.inf).scatter_(1, ids, local_scores)
            summary_bytes = summary_reads(ids)
        else:
            score = weights(q, record, policy.method, scale, channels=channels)

        ranks = ranked_pages(score, history)
        base = allocation(policy, ranks, history)
        plan = self.reuse_plan(base, ranks, summary_bytes) if reused else base
        if reused and plan.ids.shape[1] > SHORTLIST:
            raise ValueError("shortlist cannot supply the frozen K quota")
        if self.interval > 1 and not reused and plan.summary_bytes >= SHORTLIST * 128 + ID_BYTES:
            self.shortlists[layer] = ranks[:, :SHORTLIST].clone()
            self._add("shortlist_write_bytes", groups * ID_BYTES)

        out = screen(plan, q, key, value, scale, gold_spans=self.gold_spans, epsilon=self.threshold)
        ledger = out.ledger
        if reused:
            # Charge actual summary bursts and the off-chip shortlist IDs to this step.
            total = summary_bytes + ID_BYTES + ledger["k_bytes"] + ledger["v_bytes"]
            if not bool((summary_bytes + ID_BYTES <= plan.summary_bytes).all()):
                raise ValueError("shortlist and IDs cost more than the reference scan")
            payload = torch.full_like(summary_bytes, SHORTLIST * 112)
            ledger = dict(ledger, total=total, over_bytes=(total - base.cap).clamp_min(0),
                          summary_bytes=summary_bytes,
                          summary_payload_bytes=payload, summary_alignment_bytes=summary_bytes - payload,
                          index_bytes=torch.full_like(summary_bytes, ID_BYTES))
            self.observe_reuse(base, plan, out, ids)

        for name, val in ledger.items():
            self._add("read" if name == "total" else name, val)
        self._add("kv_group_calls", groups)
        self._add("cap_bytes", groups * base.cap)
        self._add("dense_comparator_bytes", groups * plan.dense_bytes)
        self._add("over_budget_group_steps", ledger["total"] > base.cap)
        self._add("fallback_group_steps", out.fallback)
        self._add("k_pages", plan.count)
        self._add("qk_mac", ledger["k_records"] * q.shape[1] * dim)
        self._add("pv_mac", out.final_mask.sum() * dim)
        self._add("scanned_summary_pages", groups * (SHORTLIST if reused else history.pages))
        self._add("shortlist_reuse_groups", groups if reused else 0)
        return self.output(query, out.output)


class Optimization(GateProbe):
    file = Path(__file__)

    def __init__(self, variant):
        super().__init__(full_v=False)
        self.name = f"comrad_{variant}"
        self.threshold = THRESHOLDS[variant]
        self.interval = INTERVALS[variant]

    def config(self, panel, budget):
        base = super().config(panel, budget)
        return dict(base, gate_mass_threshold=self.threshold, shortlist_interval=self.interval,
                    shortlist_capacity=SHORTLIST if self.interval > 1 else 0,
                    shortlist_id_bytes_per_reuse_group=ID_BYTES if self.interval > 1 else 0,
                    gate_runner_sha256=quest._sha(Path(GateProbe.file)))

    def prepare(self, args, model, sample):
        state, base = super().prepare(args, model, sample)
        return state, self.make_attention(base)

    def make_attention(self, base):
        return OptimizationAttention(base, self.threshold, self.interval)

    def summary(self, rows):
        result = super().summary(rows)
        return dict(result, gate_mass_threshold=self.threshold, shortlist_interval=self.interval,
                    shortlist_write_bytes=sum(row.get("shortlist_write_bytes", 0) for row in rows),
                    shortlist_reuse_groups=sum(row["shortlist_reuse_groups"] for row in rows))


def check():
    torch.set_num_threads(1)
    random = torch.Generator().manual_seed(26)
    dim, groups, tokens = 128, 2, 16_467
    values = torch.randn(1, groups, tokens + 5, dim, generator=random)
    q = torch.randn(1, 4, 1, dim, generator=random)
    method = M.method
    mask = torch.arange(96).expand(groups, -1)
    prefix = CompactPrefix.build(values[:, :, :tokens], 32, (method,), {method: mask})
    base = quest.WorkpointAttention(M, {0: prefix}, {method: {0: mask}}, ())
    layer = SimpleNamespace(layer_idx=0)
    for variant in THRESHOLDS:
        route = OptimizationAttention(base, THRESHOLDS[variant], INTERVALS[variant])
        for step in range(5):
            route.step = step
            selected = values[:, :, :tokens + step + 1]
            result, _ = route.attention(layer, q, selected, selected, None)
            assert result.isfinite().all()
        stats = route.stats()
        assert stats["over_budget_group_steps"] == 0
        assert stats["read"] == sum(stats[k] for k in ("summary_bytes", "index_bytes", "k_bytes", "v_bytes"))
        expected = sum(step % route.interval != 0 for step in range(5)) * groups
        assert stats["shortlist_reuse_groups"] == expected and stats["index_bytes"] == expected * ID_BYTES
        if expected:
            assert stats["shortlist_write_bytes"] == (5 * groups - expected) * ID_BYTES
    for pages in ([0, 1, 2, 3], [0, 2, 5, 11], [1, 2, 3, 4]):
        exact = {address // 32 for page in pages for address in range(page * 112, (page + 1) * 112)}
        assert summary_reads(torch.tensor([pages])).item() == len(exact) * 32
    print("All gate/refresh variants passed consecutive-step and physical-ledger checks.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("llama_32k", "qwen3_64k_multivalue",
                                           "qwen3_32k_fwe", "qwen3_longbench_v2"))
    parser.add_argument("--variant", choices=THRESHOLDS)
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
    if not (args.panel and args.variant and args.split and (args.preflight or args.output)):
        parser.error("provide --panel, --variant, --split and --output, or use --check / --preflight")
    if args.split == "test" and not args.preflight and not args.full_quest:
        parser.error("provide --full-quest for the shared paired report")
    run(args, Optimization(args.variant))


if __name__ == "__main__":
    main()

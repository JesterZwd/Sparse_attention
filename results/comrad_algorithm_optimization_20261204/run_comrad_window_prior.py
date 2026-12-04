"""Evaluate a 32-query prompt-end page prior without changing the CoMRAD K quota."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import torch

from gqa_probe.compact_summary import CompactPrefix, weights
from gqa_probe.fixed_k_v import burst_round, ranked_pages, vector_burst
from gqa_probe.oracle_attention import OracleAttention
from gqa_probe.page_read_budget import page_history
from gqa_probe.round11_workpoints import M, allocation
from run_attention_panel import run
from run_comrad_gate_probe import GateProbe
import run_quest_full as quest


WINDOW = 32
PRIOR_PAGES = 4
PRIOR_BYTES = 32
RECORD_BYTES = 112


class ObserveQueries(OracleAttention):
    def __init__(self):
        super().__init__()
        self.last_queries = {}

    def attention(self, module, query, key, value, attention_mask, **kwargs):
        layer = module.layer_idx
        previous, _ = self.last_queries.get(layer, (None, None))
        tail = query[..., -WINDOW:, :]
        if tail.shape[-2] < WINDOW and previous is not None:
            tail = torch.cat((previous, tail), dim=-2)[..., -WINDOW:, :]
        scale = kwargs.get("scaling") or key.shape[-1] ** -.5
        self.last_queries[layer] = (tail.clone(), scale)
        return self.original(module, query, key, value, attention_mask, **kwargs)


def window_priority(prefix, query, scale, channels):
    # Only score sealed pages visible to every observation Query.
    pre_window = (prefix.tokens - WINDOW) // 32
    records = tuple(field[:, :pre_window] for field in prefix.records[M.method])
    groups = records[0].shape[0]
    observation = query.reshape(groups, -1, query.shape[-1]).float()
    votes = weights(observation, records, M.method, scale, channels=channels)
    pins = [p for p in page_history(prefix.tokens, 32).protected if p < pre_window]
    votes[:, pins] = -torch.inf
    if pre_window - len(pins) < PRIOR_PAGES:
        raise ValueError("too few unprotected causal pages for the observation prior")
    return votes.argsort(dim=-1, descending=True, stable=True)[:, :PRIOR_PAGES], pre_window


def merge_order(ranks, prior, protected_pages):
    # Reserve up to four existing optional slots and preserve the current dynamic rank elsewhere.
    pinned, optional = ranks[:, :protected_pages], ranks[:, protected_pages:]
    order = torch.zeros_like(ranks).scatter_(1, ranks, torch.arange(ranks.shape[1], device=ranks.device).expand_as(ranks))
    priority = torch.zeros_like(ranks).scatter_(
        1, prior, torch.arange(PRIOR_PAGES, 0, -1, device=ranks.device).expand_as(prior))
    priority = priority.gather(1, optional)
    order = order.gather(1, optional) - priority * ranks.shape[1]
    return torch.cat((pinned, optional.gather(1, order.argsort(dim=1, stable=True))), dim=1)


def prior_plan(policy, ranks, history, prior):
    promoted = merge_order(ranks, prior, len(history.protected))
    base = allocation(policy, promoted, history)
    # Set aside one physical burst for the IDs. The K quota stays the same.
    cap = base.cap - PRIOR_BYTES
    page = vector_burst(history.page_size)
    protected = len(history.protected)
    pinned_bytes = (protected - 1) * page + vector_burst(history.tail_size)
    k_bytes = (base.ids.shape[1] - protected) * page + pinned_bytes
    room = cap - base.summary_bytes - k_bytes - pinned_bytes
    if room < 0:
        raise ValueError("read budget cannot preserve K and the protected V after charging prior IDs")
    safe = min(base.ids.shape[1], protected + room // page)
    return replace(base, cap=cap, safe_count=base.safe_count.new_full(base.safe_count.shape, safe))


class WindowAttention(quest.WorkpointAttention):
    def __init__(self, base, priorities):
        super().__init__(base.workpoint, base.prefixes, base.masks, base.gold_spans, allocate=self.select_with_prior)
        self.priorities = priorities

    def select_with_prior(self, policy, ranks, history):
        return prior_plan(policy, ranks, history, self.priorities[self.layer])

    def attention(self, module, query, key, value, attention_mask, **kwargs):
        self.layer = module.layer_idx
        result = super().attention(module, query, key, value, attention_mask, **kwargs)
        if self.step >= 0 and query.shape[-2] == 1:
            debit = key.shape[1] * PRIOR_BYTES
            self._add("read", debit)
            self._add("index_bytes", debit)
            self._add("cap_bytes", debit)
        return result


class WindowPrior(GateProbe):
    file = Path(__file__)

    def __init__(self):
        super().__init__(full_v=False)
        self.name = "comrad_window_prior4"

    def config(self, panel, budget):
        return dict(super().config(panel, budget), observation_queries=WINDOW,
                    observed_candidates=PRIOR_PAGES, prior_id_burst_bytes_per_group=PRIOR_BYTES,
                    prior="uniform prompt-end Query votes over complete pre-window 112 B pages",
                    gate_runner_sha256=quest._sha(Path(GateProbe.file)))

    def prepare(self, args, model, sample):
        probe = ObserveQueries()
        with probe:
            state, base = super().prepare(args, model, sample)
        if set(probe.last_queries) != set(base.prefixes):
            raise ValueError("prefill observer did not see all layers")
        priorities = {}
        prefill_reads = id_writes = score_terms = 0
        for layer, prefix in base.prefixes.items():
            query, scale = probe.last_queries[layer]
            if query.shape[-2] != WINDOW:
                raise ValueError("incomplete prompt-end observation window")
            ids, pages = window_priority(prefix, query, scale, base.masks[M.method][layer])
            priorities[layer] = ids
            prefill_reads += ids.shape[0] * burst_round(RECORD_BYTES * pages)
            id_writes += ids.shape[0] * PRIOR_BYTES
            score_terms += 2 * query.shape[1] * WINDOW * pages * 96
        attention = WindowAttention(base, priorities)
        attention._add("prior_prefill_read_bytes", prefill_reads)
        attention._add("prior_prefill_write_bytes", id_writes)
        attention._add("prior_prefill_score_terms", score_terms)
        return state, attention

    def summary(self, rows):
        result = super().summary(rows)
        cost = ("prior_prefill_read_bytes", "prior_prefill_write_bytes", "prior_prefill_score_terms")
        return dict(result, **{f"{key}_per_prompt": sum(row[key] for row in rows) / len(rows) for key in cost})


def check():
    from types import SimpleNamespace

    torch.set_num_threads(1)
    random = torch.Generator().manual_seed(25)
    n, groups = 16_491, 2
    keys = torch.randn(1, groups, n + 1, 128, generator=random)
    query = torch.randn(1, 4, WINDOW, 128, generator=random)
    channels = torch.arange(96).expand(groups, -1)
    prefix = CompactPrefix.build(keys[:, :, :n], 32, (M.method,), {M.method: channels})
    priority, pre_window = window_priority(prefix, query, 128 ** -.5, channels)
    assert (priority < pre_window).all()
    assert not torch.isin(priority, torch.tensor(page_history(n, 32).protected)).any()
    # Editing all K inside the observation window cannot affect the prior.
    other = keys[:, :, :n].clone()
    other[:, :, -WINDOW:] *= -3
    another = CompactPrefix.build(other, 32, (M.method,), {M.method: channels})
    torch.testing.assert_close(window_priority(another, query, 128 ** -.5, channels)[0], priority)
    history = page_history(n + 1, 32)
    ranks = ranked_pages(torch.rand(groups, history.pages, generator=random), history)
    base = allocation(M, ranks, history)
    work = prior_plan(M, ranks, history, priority)
    assert work.ids.shape == base.ids.shape and work.cap + PRIOR_BYTES == base.cap
    assert torch.isin(priority, work.ids).all() and (work.safe_count <= base.safe_count).all()
    source = quest.WorkpointAttention(M, {0: prefix}, {M.method: {0: channels}}, ())
    current = WindowAttention(source, {0: priority})
    current.step = 0
    current.attention(SimpleNamespace(layer_idx=0), query[..., -1:, :], keys, keys, None)
    stats = current.stats()
    assert stats["index_bytes"] == PRIOR_BYTES * groups and stats["cap_bytes"] == base.cap * groups
    assert stats["read"] == sum(stats[k] for k in ("summary_bytes", "index_bytes", "k_bytes", "v_bytes"))
    assert stats["over_budget_group_steps"] == 0
    print("Observation causality, fixed K quota and 32 B prior ledger passed.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("llama_32k",), default="llama_32k")
    parser.add_argument("--split", choices=("calibration", "test"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--full-quest", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.set_defaults(budget=5)
    args = parser.parse_args()
    if args.check:
        check()
        return
    if not args.split or (not args.preflight and not args.output):
        parser.error("provide --split and --output, or use --check / --preflight")
    if args.split == "test" and not args.preflight and not args.full_quest:
        parser.error("provide --full-quest for the paired report")
    run(args, WindowPrior())


if __name__ == "__main__":
    main()

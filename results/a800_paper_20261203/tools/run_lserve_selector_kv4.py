"""LServe's P64/P16 page selector and four-step reuse, evaluated on shared KV4."""

from pathlib import Path

import torch

import run_attention_panel as panel_run
import run_quest_full as quest
from gqa_probe.compact_summary import CompactOnline, CompactPrefix, scores
from gqa_probe.fixed_k_v import ranked_pages, vector_burst
from gqa_probe.round7_attention import Attention
from gqa_probe.summary_decode import plan, read_trace, screen


UPSTREAM = "02b2925aa6fa3b92b06316a1524b7f38922cd9c8"
PAGE = 64
CHUNK = 16
SUMMARY = 144 * (PAGE // CHUNK)
INTERVAL = 4


def page_scores(subpage_scores):
    pad = (-subpage_scores.shape[-1]) % (PAGE//CHUNK)
    if pad:
        subpage_scores = torch.nn.functional.pad(subpage_scores, (0, pad), value=-torch.inf)
    per_head = subpage_scores.unflatten(-1, (-1, PAGE//CHUNK)).amax(-1)
    return per_head.softmax(-1).sum(1)


def allocation(score, cached, history, budget):
    if score is not None:
        ranks = ranked_pages(score, history)
        return plan(ranks, history, summary_bytes=SUMMARY, budget_percent=budget, gate="full")
    priority = torch.arange(cached.shape[1], 0, -1, device=cached.device).float().expand_as(cached)
    weights = torch.zeros((cached.shape[0], history.pages), device=cached.device)
    ranks = ranked_pages(weights.scatter_(1, cached, priority), history)
    width = max(cached.shape[1], len(history.protected))
    return plan(ranks, history, summary_bytes=0, budget_percent=budget, max_pages=width, gate="full")


class SelectorAttention(Attention):
    def __init__(self, state, budget):
        super().__init__(quest.Workpoint("dense", "q4"), None, ())
        self.online = {i: CompactOnline(CompactPrefix.build(key, CHUNK, ("q4",)))
                       for i, key in enumerate(state.cache.key_cache)}
        self.budget = budget
        self.cached = {}

    def attention(self, module, query, key, value, attention_mask, **kwargs):
        if self.step < 0 or query.shape[-2] != 1:
            return self.original(module, query, key, value, attention_mask, **kwargs)
        groups, tokens, dim = key.shape[1:]
        layer = module.layer_idx
        h = quest.page_history(tokens, PAGE)
        q = query.reshape(groups, -1, dim).float()
        scale = kwargs.get("scaling") or dim**-.5
        record = self.online[layer].append(key[0, :, -1], tokens)["q4"]
        refresh = layer not in self.cached or (tokens-1) % INTERVAL == 0
        score = page_scores(scores(q, record, "q4", scale)) if refresh else None
        alloc = allocation(score, self.cached.get(layer), h, self.budget)
        if refresh:
            self.cached[layer] = alloc.ids
        result = screen(alloc, q, key, value, scale)
        for name, field in result.ledger.items():
            self._add("read" if name == "total" else name, field)
        phase = "refresh" if refresh else "reuse"
        for name, field in {
            "kv_group_calls": groups, "cap_bytes": groups*alloc.cap,
            "dense_comparator_bytes": groups*alloc.dense_bytes, "k_pages": alloc.count,
            "over_budget_group_steps": result.ledger["over_bytes"] > 0,
            f"{phase}_groups": groups, f"{phase}_read_bytes": result.ledger["total"],
            f"{phase}_summary_bytes": result.ledger["summary_bytes"],
            f"{phase}_k_bytes": result.ledger["k_bytes"], f"{phase}_v_bytes": result.ledger["v_bytes"],
        }.items():
            self._add(name, field)
        return self.output(query, result.output)


class LServeSelector:
    name = "lserve_page_selector_kv4"
    file = Path(__file__)

    def config(self, panel, budget):
        if not panel.startswith("llama") or budget not in (7, 10):
            raise ValueError("The P64/P16 retrieval selector is registered for Llama 7% and 10%")
        return dict(upstream_commit=UPSTREAM, page_tokens=PAGE, subpage_tokens=CHUNK,
                    quantization="144 B INT4 extrema per logical subpage; four slots per physical P64 page",
                    ranking="maximum subpage score per query head; normalized head sums for one physical GQA plan",
                    retention="whole selected KV4 pages; P64 expansion of 32 sink and 128 local tokens",
                    reuse="four steps, refresh by absolute history position, current protection merged on reuse",
                    scope="retrieval page selector on every KV group; no model-specific streaming-head mask")

    def prepare(self, args, model, sample):
        state = panel_run.prefill(args.panel, model, sample)
        return state, SelectorAttention(state, args.budget)

    def residency(self, sample, geom, steps, attention):
        h = quest.page_history(len(sample["input_ids"]) + steps, PAGE)
        groups = geom["layers"] * geom["kv_heads"]
        dense = 2*((h.pages-1)*vector_burst(PAGE)+vector_burst(h.tail_size))
        return groups*dense, groups*h.pages*SUMMARY

    def summary(self, rows):
        result = quest.brief(rows)
        for phase in ("refresh", "reuse"):
            for field in ("groups", "read_bytes", "summary_bytes", "k_bytes", "v_bytes"):
                name = f"{phase}_{field}"
                result[name] = sum(row.get(name, 0) for row in rows)
        return result

    def check(self):
        subpages = torch.tensor([[[1., 2., 3., 4., 5.], [6., 1., 0., 0., -2.]]])
        torch.testing.assert_close(page_scores(subpages), torch.tensor([[[4., 5.], [6., -2.]]]).softmax(-1).sum(1))
        for budget in (7, 10):
            for tokens in (32737, 32768, 65505, 65536):
                h = quest.page_history(tokens, PAGE)
                score = torch.arange(h.pages, dtype=torch.float32)[None]
                initial = allocation(score, None, h, budget)
                later = allocation(None, initial.ids, quest.page_history(tokens+1, PAGE), budget)
                for p in (initial, later):
                    trace = read_trace(p, p.full_mask())
                    assert sum(size for phase in trace for _, size in phase) <= p.cap
                    assert len(set(p.ids[0].tolist())) == p.ids.shape[-1]
                    assert set(p.history.protected).issubset(p.ids[0].tolist())
                assert set(later.ids[0].tolist()).issubset(set(initial.ids[0].tolist()) | set(later.history.protected))
        print("LServe max across subpages, protection, refresh/reuse and 32 B ledgers verified", flush=True)


if __name__ == "__main__":
    panel_run.main(LServeSelector())

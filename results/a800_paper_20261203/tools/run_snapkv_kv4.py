"""SnapKV observation-window selection with a shared, packed KV4 cache per GQA group."""

from pathlib import Path

import torch
from torch.nn import functional as F

import run_attention_panel as panel_run
import run_quest_full as quest
from gqa_probe.fixed_k_v import gather_tokens, vector_burst
from gqa_probe.round7_attention import Attention


WINDOW = 32
POOL = 5
UPSTREAM = "e216ddc84c5bd210378cbdbbba12ba02102aa640"


def kv_bytes(tokens):
    pages, tail = divmod(tokens, 32)
    return 2 * (pages*vector_burst(32) + vector_burst(tail))


def capacity(tokens, max_append, budget):
    """Choose the largest static prompt capacity that fits every append step."""
    ceilings = [kv_bytes(tokens + step)*budget//100 for step in range(1, max_append+1)]
    retained = min(tokens, ceilings[-1]//128 - max_append)
    while any(kv_bytes(retained + step) > cap for step, cap in enumerate(ceilings, 1)):
        retained -= 1
    return retained


def select(query, key, keep, protected, scaling):
    groups, tokens, dim = key.shape[1:]
    q = query.reshape(groups, -1, WINDOW, dim)
    logits = torch.matmul(q.float(), key[0, :, None].float().transpose(-2, -1))*scaling
    idx = torch.arange(tokens, device=key.device)
    allowed = idx <= idx[-WINDOW:, None]
    votes = logits.masked_fill(~allowed, -torch.inf).softmax(-1)[..., :-WINDOW].sum(-2).mean(1)
    scores = F.avg_pool1d(votes[:, None], POOL, stride=1, padding=POOL//2).squeeze(1)
    scores[:, protected[protected < tokens - WINDOW]] = -torch.inf
    chosen = scores.argsort(dim=-1, descending=True, stable=True)[:, :keep - protected.numel()]
    return torch.cat((chosen, protected.expand(groups, -1)), dim=1).sort(dim=1).values


def source_bytes(ids, tokens):
    mask = torch.zeros((ids.shape[0], (tokens+7)//8*8), dtype=torch.bool, device=ids.device)
    mask.scatter_(1, ids, True)
    return 2*(64*ids.numel() + 32*mask.unflatten(1, (-1, 4)).any(-1).sum() +
              32*mask.unflatten(1, (-1, 8)).any(-1).sum())


class SnapAttention(Attention):
    def __init__(self, tokens, max_append, budget):
        super().__init__(quest.Workpoint("dense", "q4"), None, ())
        self.tokens = tokens
        self.budget = budget
        self.keep = capacity(tokens, max_append, budget)
        history = quest.page_history(tokens, 32)
        self.protected = sorted({i for p in history.protected for i in range(32*p, min(tokens, 32*(p+1)))}
                                | set(range(tokens-WINDOW, tokens)))
        if not len(self.protected) <= self.keep <= tokens:
            raise ValueError("SnapKV capacity cannot preserve sink and observation/local tokens")
        self.indices = {}
        self.tail_queries = {}
        self.selection_events = []

    def attention(self, module, query, key, value, mask, **kwargs):
        groups, tokens, dim = key.shape[1:]
        layer = module.layer_idx
        scaling = kwargs.get("scaling") or dim**-.5
        if self.step < 0:
            tail = self.tail_queries.pop(layer, None)
            current = query[..., -WINDOW:, :]
            if tail is not None and current.shape[-2] < WINDOW:
                current = torch.cat((tail, current), dim=-2)[..., -WINDOW:, :]
            if tokens < self.tokens:
                self.tail_queries[layer] = current.clone()
            else:
                protected = torch.tensor(self.protected, device=key.device)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                ids = select(current, key, self.keep, protected, scaling)
                end.record()
                self.selection_events.append((start, end))
                self.indices[layer] = ids
                self._add("prefill_vote_k_bytes", groups*kv_bytes(tokens)//2)
                self._add("prefill_repack_source_kv_bytes", source_bytes(ids, tokens))
                self._add("prefill_repack_write_kv_bytes", groups*kv_bytes(self.keep))
            return self.original(module, query, key, value, mask, **kwargs)

        appended = torch.arange(self.tokens, tokens, device=key.device).expand(groups, -1)
        ids = torch.cat((self.indices[layer], appended), dim=-1)
        q = query.reshape(groups, -1, dim).float()
        k = gather_tokens(key, ids)
        v = gather_tokens(value, ids)
        probs = (torch.bmm(q, k.transpose(1, 2))*scaling).softmax(-1)
        read = kv_bytes(ids.shape[-1])
        dense = kv_bytes(tokens)
        cap = dense*self.budget//100
        if read > cap:
            raise ValueError("Packed SnapKV decode exceeded its read cap")
        for name, count in dict(kv_group_calls=groups, k_records=groups*ids.shape[-1],
                                v_records=groups*ids.shape[-1], dense_comparator_bytes=groups*dense,
                                cap_bytes=groups*cap, read=groups*read, k_bytes=groups*read//2,
                                v_bytes=groups*read//2).items():
            self._add(name, count)
        return self.output(query, torch.bmm(probs, v))

    def stats(self):
        result = super().stats()
        result["prefill_selection_gpu_ms"] = sum(start.elapsed_time(end) for start, end in self.selection_events)
        return result


class SnapKV:
    name = "snapkv_kv4"
    file = Path(__file__)

    def config(self, panel, budget):
        if (panel, budget) != ("llama_32k", 5):
            raise ValueError("SnapKV currently registers only the Llama 32K 5% panel")
        return dict(upstream_commit=UPSTREAM, observation_window=WINDOW, avg_pool_kernel=POOL,
                    gqa="average per-query-head causal attention votes before pooling and per-group ranking",
                    capacity="packed P32 affine32 KV4, reserve all possible appended tokens under the 5% cap",
                    protection="observation window plus shared P32 sink and local pages",
                    storage="modeled packed cache; numerical tensor reference gathers from the affine32 KV4 backing cache",
                    prefill="shared full-context KV4 prefill, with observation scoring and repack ledger reported separately")

    def prepare(self, args, model, sample):
        attention = SnapAttention(len(sample["input_ids"]), sample["max_new_tokens"]-1, args.budget)
        with attention:
            state = panel_run.prefill(args.panel, model, sample)
        if len(attention.indices) != model.config.num_hidden_layers:
            raise ValueError("SnapKV prefill missed an observation selection")
        return state, attention

    def residency(self, sample, geom, steps, attention):
        return geom["layers"]*geom["kv_heads"]*kv_bytes(attention.keep+steps), 0

    def summary(self, rows):
        result = quest.brief(rows)
        for field in ("prefill_vote_k_bytes", "prefill_repack_source_kv_bytes", "prefill_repack_write_kv_bytes",
                      "prefill_selection_gpu_ms"):
            result[field+"_per_prompt"] = sum(row[field] for row in rows)/len(rows)
        return result

    def check(self):
        gen = torch.Generator().manual_seed(8)
        q = torch.randn((1, 4, WINDOW, 8), generator=gen)
        k = torch.randn((1, 2, 65, 8), generator=gen)
        pins = torch.tensor([0, *range(33, 65)])
        actual = select(q, k, 41, pins, 8**-.5)
        for g in range(2):
            votes = torch.zeros(33)
            for head in range(2*g, 2*g+2):
                for t in range(WINDOW):
                    weights = (k[0, g, :34+t] @ q[0, head, t])*8**-.5
                    votes += weights.softmax(0)[:33]/2
            radius = POOL//2
            order = sorted(range(1, 33), key=lambda i: -float(votes[max(0, i-radius):i+radius+1].sum()))
            assert actual[g].tolist() == sorted(pins.tolist() + order[:8])
        assert source_bytes(actual, 65) == sum(
            2*(64*len(row) + 32*len({x//4 for x in row}) + 32*len({x//8 for x in row}))
            for row in actual.tolist())
        for prompt in (32641, 32737, 32768):
            kept = capacity(prompt, 127, 5)
            assert all(kv_bytes(kept+s) <= kv_bytes(prompt+s)*5//100 for s in range(1, 128))
            assert any(kv_bytes(kept+1+s) > kv_bytes(prompt+s)*5//100 for s in range(1, 128))
        print("SnapKV GQA selector, causal pooling, pack ledger and all-append cap verified", flush=True)


if __name__ == "__main__":
    panel_run.main(SnapKV())

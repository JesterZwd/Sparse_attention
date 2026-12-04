"""Loki rank-16 selection using a private INT4 index and the common full KV4 cache."""

import json
import os
from pathlib import Path
import sys

import torch

import run_attention_panel as panel_run
import run_quest_full as quest
from gqa_probe.fixed_k_v import burst_round, gather_tokens, vector_burst
from gqa_probe.round7_attention import Attention


RANK = 16
METHOD = "loki_rank16_kv4"


def index_bytes(tokens):
    return sum(burst_round(tokens*width) for width in (8, 2, 1))


def projected_index(key, basis):
    projected = torch.bmm(key.float(), basis)
    low = projected.amin(-1, keepdim=True)
    high = projected.amax(-1, keepdim=True)
    scale = ((high.clamp_min(0)-low.clamp_max(0))/15).clamp_min(2**-24).half().float()
    zero = (-low / scale).round().clamp(0, 15)
    codes = (projected/scale + zero).round().clamp(0, 15)
    return (codes - zero)*scale


def select(score, history, cap):
    groups, tokens = score.shape
    protected = [t for p in history.protected for t in range(32*p, min(tokens, 32*(p+1)))]
    scores = score.clone()
    scores[:, protected] = torch.inf
    order = scores.argsort(dim=-1, descending=True, stable=True)
    position = torch.arange(tokens, device=order.device).expand_as(order)
    increment = torch.full_like(order, 64)
    for records_per_burst in (4, 8):
        metadata = order//records_per_burst
        first = order.new_full((groups, (tokens+records_per_burst-1)//records_per_burst), tokens)
        first.scatter_reduce_(1, metadata, position, reduce="amin")
        increment += 32*(position == first.gather(1, metadata))
    room = cap - index_bytes(tokens)
    read = 2*increment.cumsum(-1)
    keep = read <= room
    count = keep.sum(-1)
    torch._assert_async((count >= len(protected)).all(), "Loki cap cannot retain all protected tokens")
    width = int(count.max())
    kv = read.gather(1, (count-1)[:, None]).squeeze(1)
    return order[:, :width], keep[:, :width], count, kv


class LokiAttention(Attention):
    def __init__(self, state, basis, max_append, budget):
        super().__init__(quest.Workpoint("dense", "q4"), None, ())
        self.basis = basis
        self.budget = budget
        self.cache = {}
        for i, key in enumerate(state.cache.key_cache):
            groups, tokens, _ = key.shape[1:]
            store = key.new_empty((groups, tokens+max_append, RANK), dtype=torch.float32)
            store[:, :tokens] = projected_index(key[0], basis[i])
            self.cache[i] = store

    def attention(self, module, query, key, value, attention_mask, **kwargs):
        if self.step < 0 or query.shape[-2] != 1:
            return self.original(module, query, key, value, attention_mask, **kwargs)
        groups, tokens, dim = key.shape[1:]
        layer = module.layer_idx
        scale = kwargs.get("scaling") or dim**-.5
        q = query.reshape(groups, -1, dim).float()
        self.cache[layer][:, tokens-1:tokens] = projected_index(key[0, :, -1:], self.basis[layer])
        approx = torch.bmm(torch.bmm(q, self.basis[layer]), self.cache[layer][:, :tokens].transpose(1, 2))*scale
        score = approx.softmax(-1).amax(1)
        history = quest.page_history(tokens, 32)
        dense = 2*((history.pages-1)*vector_burst(32)+vector_burst(history.tail_size))
        cap = dense*self.budget//100
        ids, valid, count, kv = select(score, history, cap)
        full = torch.bmm(q, gather_tokens(key, ids).transpose(1, 2))*scale
        probs = full.masked_fill(~valid[:, None], -torch.inf).softmax(-1)
        idx = groups*index_bytes(tokens)
        for name, field in dict(kv_group_calls=groups, cap_bytes=groups*cap, dense_comparator_bytes=groups*dense,
                                index_bytes=idx, k_bytes=kv//2, v_bytes=kv//2, k_records=count,
                                v_records=count, read=kv.sum()+idx).items():
            self._add(name, field)
        return self.output(query, torch.bmm(probs, gather_tokens(value, ids)))


class Loki:
    name = METHOD
    file = Path(__file__)

    def config(self, panel, budget):
        if (panel, budget) != ("llama_32k", 10):
            raise ValueError("The rank-16 Loki adapter registers only Llama 32K 10%")
        return dict(source="https://arxiv.org/html/2406.02542v1", rank=RANK,
                    projection_sha256=quest._sha(Path(os.environ["LOKI_PROJECTION"])),
                    index="post-RoPE PCA; 16 INT4 codes, FP16 scale and uint8 zero point per token in 32 B planes",
                    layout="separate full index scan, selected original affine32 K/V paid in full, no read reuse",
                    ranking="max normalized head score for the physical GQA group; append protected tokens first",
                    final="exact QK and PV on the selected original KV4 tensors")

    def prepare(self, args, model, sample):
        state = panel_run.prefill(args.panel, model, sample)
        if not hasattr(self, "basis"):
            fitted = torch.load(os.environ["LOKI_PROJECTION"], map_location=state.last_logits.device, weights_only=True)
            if fitted["manifest_sha256"] != quest.PANELS["llama_32k"][2]:
                raise ValueError("PCA projection was fitted on different inputs")
            self.basis = fitted["basis"]
        return state, LokiAttention(state, self.basis, sample["max_new_tokens"]-1, args.budget)

    def residency(self, sample, geom, steps, attention):
        tokens = len(sample["input_ids"]) + steps
        h = quest.page_history(tokens, 32)
        groups = geom["layers"]*geom["kv_heads"]
        return groups*2*((h.pages-1)*vector_burst(32)+vector_burst(h.tail_size)), groups*index_bytes(tokens)

    def summary(self, rows):
        return quest.brief(rows)

    def check(self):
        gen = torch.Generator().manual_seed(271)
        for tokens in (32737, 32768, 32769):
            history = quest.page_history(tokens, 32)
            dense = 2*((history.pages-1)*vector_burst(32)+vector_burst(history.tail_size))
            cap = dense//10
            score = torch.randn((2, tokens), generator=gen)
            ids, valid, _, kv = select(score, history, cap)
            for g in range(2):
                keep = ids[g][valid[g]].tolist()
                addresses = lambda selected: 2*(64*len(selected) + 32*len({i//4 for i in selected}) +
                                                32*len({i//8 for i in selected}))
                assert addresses(keep) == int(kv[g]) and addresses(keep) + index_bytes(tokens) <= cap
                assert all(i in keep for p in history.protected for i in range(p*32, min(tokens, (p+1)*32)))
                next_id = next(i for i in score[g].argsort(descending=True).tolist() if i not in keep)
                assert addresses(keep+[next_id]) + index_bytes(tokens) > cap
            assert index_bytes(tokens) > dense*7//100
        print("Loki rank-16 index floor, protection and selected K/V address ledger verified", flush=True)


@torch.inference_mode()
def fit(path):
    data, archive, manifest_hash, config_hash = quest.PANELS["llama_32k"]
    reference = archive/"test"/"config.json"
    if quest._sha(data/"manifest.json") != manifest_hash or quest._sha(reference) != config_hash:
        raise ValueError("Frozen Loki fitting inputs differ")
    manifest, _, rows = quest.load_rows(data, "fit")
    rows = rows[:4]
    if not rows:
        raise ValueError("No registered Loki fitting prompts")
    model, _, _, assets = quest.load_local_model(quest.MODEL, manifest)
    if assets.get("files_sha256", assets) != json.loads(reference.read_text())["model"]["files_sha256"]:
        raise ValueError("Loki fit weights differ from the registered model")
    sums = grams = None
    count = 0
    for i, row in enumerate(rows, 1):
        print(f"Loki PCA fitting prompt {i}/{len(rows)}", flush=True)
        state = panel_run.prefill("llama_32k", model, row)
        count += len(row["input_ids"])
        xsum = torch.stack([key[0].float().sum(1) for key in state.cache.key_cache])
        xgram = torch.stack([torch.bmm(key[0].float().transpose(1, 2), key[0].float())
                             for key in state.cache.key_cache])
        sums = xsum if sums is None else sums+xsum
        grams = xgram if grams is None else grams+xgram
        del state
    mean = sums.double()/count
    cov = grams.double()/count - mean[..., None]*mean[..., None, :]
    basis = torch.linalg.eigh(cov.cpu()).eigenvectors[..., -RANK:].flip(-1).float().contiguous()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(dict(basis=basis, manifest_sha256=manifest_hash, fit_sha256=manifest["splits"]["fit"]["sha256"],
                    samples=[r["sample_id"] for r in rows], tokens=count, source_sha256=quest._sha(Path(__file__))), temp)
    temp.replace(path)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--fit":
        fit(Path(sys.argv[2]))
    else:
        panel_run.main(Loki())

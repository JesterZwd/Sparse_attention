"""Complete the sealed Round 12 32K width ablation at one initial K quota."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path

import torch

from gqa_probe.compact_summary import SUMMARY_BYTES
from gqa_probe.fixed_k_v import ranked_pages
from gqa_probe.page_read_budget import page_history
from gqa_probe.round11_workpoints import A, M, allocation
from gqa_probe.round12_narrow import N64, N80, same_k
from gqa_probe.summary_decode import plan
from scripts import run_round12 as archive


WIDE = replace(A, name="A_same_M_K")
NEW = WIDE, N64
ARCHIVED_PREDICTIONS_SHA256 = "f1fca902cb9131782942be1024782a34a8bec05f0db89ccc8a49fe6ed64b5cc6"


def matched_allocation(policy, ranks, history):
    if policy != WIDE:
        return same_k(policy, ranks, history)
    target = allocation(M, ranks, history).ids.shape[1]
    # Spend the same K quota as M. The common hist64 safe-prefix mechanism
    # uses the actual smaller V allowance of the wider summary.
    result = plan(ranks, history, summary_bytes=SUMMARY_BYTES[policy.method],
                  budget_percent=policy.budget, v_reserve=0, max_pages=target)
    if result.ids.shape[1] != target:
        raise ValueError("144 B record cannot match the archived M candidate width")
    return result


def inputs():
    root = archive.ROOT
    folder = root/"32k"/"independent"
    data = root/"data"/"32k"
    config = archive.read_json(folder/"config.json")
    receipt = archive.read_json(folder/"complete.json")
    inventory, rows = archive.split_inventory(data, "test")
    manifest, _, _ = archive.load_rows(data, "test")
    # The dataset was repackaged after Round 12. The complete test payload
    # digest, context and ordered sample/instance identities are unchanged.
    frozen_inputs = {k: v for k, v in config["dataset"].items() if k != "manifest_sha256"}
    live_inputs = {k: v for k, v in inventory.items() if k != "manifest_sha256"}
    if (archive._sha(folder/"config.json") != receipt["config_sha256"] or
            live_inputs != frozen_inputs or len(rows) != 128 or
            config["policies"] != [asdict(M), asdict(N80)] or
            any(archive._sha(Path(p)) != sha for p, sha in config["sources"].items()) or
            archive._sha(root/"channels.json") != config["channels_sha256"]):
        raise ValueError("Archived 112 B and 96 B comparisons differ from their frozen config")
    prediction_path = folder/"predictions.json"
    old = archive.read_json(prediction_path)
    if (archive._sha(prediction_path) != ARCHIVED_PREDICTIONS_SHA256 or
            receipt["predictions"] != len(old) or len(old) != 2*len(rows)):
        raise ValueError("Archived per-prompt width predictions differ from the published file")
    for index, sample in enumerate(rows, 1):
        name = f"{index:04d}.json.gz"
        bundle = folder/"bundles"/name
        pair = old[2*(index-1):2*index]
        if bundle.is_file() and (archive._sha(bundle) != receipt["bundles"][name] or
                                 archive.read_bundle(bundle) != pair):
            raise ValueError(f"Archived width bundle differs: {name}")
        if ([r["policy"] for r in pair] != [M.name, N80.name] or
                any((r["task"], r["sample_id"]) != (sample["task"], sample["sample_id"]) or r["over_budget_group_steps"] or
                    r["read"] > r["cap_bytes"] for r in pair)):
            raise ValueError(f"Archived width receipt mismatch: {name}")
    return manifest, inventory, rows, old, config, folder


@torch.inference_mode()
def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not args.preflight and not args.output:
        parser.error("--output is required for generation")

    manifest, inventory, rows, old, config, source = inputs()
    lengths = {len(row["input_ids"]) + offset for row in rows for offset in range(1, row["max_new_tokens"])}
    for tokens in sorted(lengths):
        h = page_history(tokens, 32)
        ranks = ranked_pages(torch.zeros((1, h.pages)), h)
        count = allocation(M, ranks, h).ids.shape[1]
        assert all(matched_allocation(p, ranks, h).ids.shape[1] == count for p in NEW)
    if args.preflight:
        print(f"128 archived width pairs and both new matched-K endpoints verified for {len(lengths)} lengths", flush=True)
        return

    model, tokenizer, eos, assets = archive.init_model(manifest)
    if assets != config["model_sha256"]:
        raise ValueError("Width point model differs from the archived references")
    masks = archive.masks(archive.ROOT)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    archive.seal(out/"config.json", dict(dataset=inventory, frozen_config_sha256=archive._sha(source/"config.json"),
                 archived_manifest_sha256=config["dataset"]["manifest_sha256"],
                 archived_predictions_sha256=ARCHIVED_PREDICTIONS_SHA256,
                 archived_receipt_sha256=archive._sha(source/"complete.json"), model_sha256=assets,
                 runner_sha256=archive._sha(Path(__file__)), policy=[asdict(p) for p in NEW],
                 common_k="Round 12 112 B M candidate count; all routes account actual fallback separately"))
    new = []
    for index, row in enumerate(rows, 1):
        path = out/"bundles"/f"{index:04d}.json.gz"
        if not path.exists():
            print(f"Qwen3 32K width endpoints {index}/{len(rows)}", flush=True)
            state = archive.prefill(model, row)
            answers = [archive.group_result(p, model, state, masks, tokenizer, eos, row, allocate=matched_allocation)
                       for p in NEW]
            archive.prompt_bundle(path, answers)
            del state
        answers = archive.read_bundle(path)
        if ([r["policy"] for r in answers] != [p.name for p in NEW] or
                any(r["sample_id"] != row["sample_id"] or r["over_budget_group_steps"] or
                    r["read"] > r["cap_bytes"] for r in answers)):
            raise ValueError(f"Width receipt mismatch: {path}")
        new.extend(answers)
    all_rows = old+new
    archive._write_json(out/"predictions.json", all_rows)
    archive._write_json(out/"paired.json", [dict(candidate=p.name, scores={
        metric: archive.paired_bootstrap(all_rows, M.name, p.name, metric, method_key="policy", confidence=.95)
        for metric in ("official_score", "complete_correct", "read_per_decode", "read", "qk_mac", "pv_mac")})
        for p in (WIDE, N80, N64)])
    archive.write_csv(out/"quality_cost.csv", archive.summarize(all_rows))


if __name__ == "__main__":
    main()

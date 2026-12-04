"""Reinvest short-list read savings in extra K pages on reuse steps only."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path

import torch

from gqa_probe.fixed_k_v import ranked_pages, vector_burst
from gqa_probe.page_read_budget import page_history
from gqa_probe.round11_workpoints import M, allocation
from gqa_probe.summary_decode import screen
import run_attention_panel as shared
from run_comrad_optimization import ID_BYTES, SHORTLIST, Optimization, OptimizationAttention, summary_reads
import run_quest_full as quest


EXTENSIONS = (0, 4, 8)
CALIBRATION_COUNT = 16
MAX_PAGES = 50
SCORE_MARGIN = .01
PANEL = "llama_32k"
REFERENCE = "comrad_shortlist2"
EVIDENCE_FIELDS = (
    "reuse_gold_page_opportunities", "reuse_gold_outside_shortlist", "reuse_gold_in_original_k",
    "reuse_gold_recovered_by_extra_k", "reuse_gold_below_expanded_k",
    "reuse_gold_pages_after_fallback", "reuse_gold_tokens_in_initial_v", "reuse_gold_tokens_in_final_v",
)


def reuse_allocation(base, ranks, summary_bytes, extra):
    if extra == 0:
        return base

    h = base.history
    page_bytes = vector_burst(h.page_size)
    pinned = len(h.protected)
    pinned_bytes = (pinned - 1) * page_bytes + vector_burst(h.tail_size)
    physical_index = summary_bytes + ID_BYTES
    spare = base.cap - physical_index - 2 * pinned_bytes
    torch._assert_async((spare >= 0).all(), "reuse budget cannot preserve protected pages")
    width = min(base.ids.shape[1] + extra, SHORTLIST, MAX_PAGES, h.pages)
    # Each optional page requires K plus a 4/5 reservation for V.
    count = (pinned + spare * 5 // (9 * page_bytes)).clamp(max=width)
    ids = ranks[:, :width]
    slots = torch.arange(width, device=ids.device)
    active = slots < count[:, None]
    counts = ids.new_full(ids.shape, h.page_size).masked_fill(ids == h.pages - 1, h.tail_size)
    counts = counts.masked_fill(~active, 0)
    paid_k = pinned_bytes + (count - pinned) * page_bytes
    # All issued K remains charged if the V gate switches to the safe prefix.
    safe_count = torch.minimum(count, pinned + (base.cap - physical_index - paid_k - pinned_bytes) // page_bytes)
    torch._assert_async((safe_count >= pinned).all(), "unsafe fallback prefix")
    # screen() uses one scalar summary charge. Shift each group's cap so that
    # its gate compares against the exact sparse summary and shortlist-ID cost.
    gate_cap = base.cap + base.summary_bytes - physical_index
    return replace(base, ids=ids, active=active, count=count, safe_count=safe_count, k_counts=counts,
                   protected=(slots < pinned).expand_as(ids), cap=gate_cap)


class ReinvestmentAttention(OptimizationAttention):
    def __init__(self, original, extra):
        super().__init__(original, .02, 2)
        self.extra = extra
        self.gold_page_ids = sorted({page for start, end in self.gold_spans
                                     for page in range(start // 32, (end - 1) // 32 + 1)})

    def reuse_plan(self, base, ranks, summary_bytes):
        return reuse_allocation(base, ranks, summary_bytes, self.extra)

    def observe_reuse(self, base, plan, out, shortlist):
        self._add("extra_k_pages", plan.count - base.count)
        if not self.gold_page_ids:
            return
        gold = shortlist.new_tensor(self.gold_page_ids)
        in_shortlist = (shortlist[..., None] == gold).any(dim=1)
        in_original = (base.ids[..., None] == gold).any(dim=1)
        in_expanded = ((plan.ids[..., None] == gold) & plan.active[..., None]).any(dim=1)
        self._add("reuse_gold_page_opportunities", shortlist.shape[0] * gold.numel())
        self._add("reuse_gold_outside_shortlist", ~in_shortlist)
        self._add("reuse_gold_in_original_k", in_original)
        self._add("reuse_gold_recovered_by_extra_k", in_expanded & ~in_original)
        self._add("reuse_gold_below_expanded_k", in_shortlist & ~in_expanded)
        for metric, key in (("pages_after_fallback", "final_k_page_hits"),
                            ("tokens_in_initial_v", "initial_v_gold_token_hits"),
                            ("tokens_in_final_v", "v_gold_token_hits")):
            self._add(f"reuse_gold_{metric}", out.evidence[key])


class Reinvestment(Optimization):
    file = Path(__file__)

    def __init__(self, extra):
        super().__init__("shortlist2")
        self.extra = extra
        self.name = f"comrad_shortlist2_kplus{extra}"

    def config(self, panel, budget):
        return dict(super().config(panel, budget), extra_k_pages_on_reuse=self.extra,
                    max_selected_pages=MAX_PAGES, v_reservation=.80, full_refresh_quota="M",
                    reuse_gate_allowance="original M" if not self.extra else "exact summary + ID bursts",
                    optimization_runner_sha256=quest._sha(Optimization.file))

    def make_attention(self, base):
        return ReinvestmentAttention(base, self.extra)

    def summary(self, rows):
        summary = super().summary(rows)
        return dict(summary, extra_k_pages=sum(r.get("extra_k_pages", 0) for r in rows),
                    qk_mac_per_decode=sum(r["qk_mac"] for r in rows) / summary["decode_tokens"],
                    reuse_evidence={k: sum(r.get(k, 0) for r in rows) for k in EVIDENCE_FIELDS})


def archived_shortlist(directory, current):
    cfg = json.loads((directory / "config.json").read_text())
    expected = (PANEL, "test", 5, REFERENCE, 2, SHORTLIST, .02, ID_BYTES)
    options = cfg["method_config"]
    actual = (cfg["panel"], cfg["split"], cfg["budget"], cfg["method"], options["shortlist_interval"],
              options["shortlist_capacity"], options["gate_mass_threshold"], options["shortlist_id_bytes_per_reuse_group"])
    if actual != expected:
        raise ValueError("The archived comparison is not the frozen +0 shortlist")
    for key in ("manifest_sha256", "archive_config_sha256", "rows_sha256", "sample_ids"):
        if current[key] != cfg[key]:
            raise ValueError(f"Archived +0 does not match {key}")
    if current["method_config"]["mask_sha256"] != options["mask_sha256"]:
        raise ValueError("Archived +0 channel mask differs")
    path = directory / "predictions.json"
    rows = json.loads(path.read_text())
    if ([row["sample_id"] for row in rows] != current["sample_ids"] or
            any(row["policy"] != REFERENCE or row["over_budget_group_steps"] for row in rows)):
        raise ValueError("Archived +0 predictions do not match the frozen paired comparison")
    return rows, path


def select(root):
    arms = []
    configs = []
    for extra in EXTENSIONS:
        arm = root / "results" / f"cal_plus{extra}"
        config_path, summary_path = arm / "config.json", arm / "summary.json"
        config = json.loads(config_path.read_text())
        summary = json.loads(summary_path.read_text())
        if (summary["prompts"] != CALIBRATION_COUNT or summary["overrun_groups"] or
                config["split"] != "calibration" or config["method_config"]["extra_k_pages_on_reuse"] != extra):
            raise ValueError(f"Ineligible calibration arm +{extra}")
        configs.append((config["rows_sha256"], config["sample_ids"]))
        arms.append(dict(extra=extra, official_score=summary["official_score"],
                         read_per_answer=summary["read_per_answer"], read_per_decode=summary["read_per_decode"],
                         summary_sha256=quest._sha(summary_path), config_sha256=quest._sha(config_path)))
    if configs.count(configs[0]) != len(EXTENSIONS):
        raise ValueError("Calibration arms did not use identical prompts")
    best = max(arm["official_score"] for arm in arms)
    eligible = [arm for arm in arms if arm["official_score"] >= best - SCORE_MARGIN - 1e-12]
    choice = min(eligible, key=lambda arm: (arm["read_per_answer"], arm["read_per_decode"], arm["extra"]))
    quest.seal(root / "choice.json", dict(selected_extra=choice["extra"], score_margin=SCORE_MARGIN,
               rule="Within 1 pp of best calibration score, minimize GB/answer, then MB/step, then extra pages",
               calibration_arms=arms))
    print(choice["extra"])


def check():
    torch.set_num_threads(1)
    random = torch.Generator().manual_seed(31)
    for tokens in (32_000, 32_737, 32_768):
        h = page_history(tokens, 32)
        ranks = ranked_pages(torch.rand(2, h.pages, generator=random), h)
        ids = ranks[:, :SHORTLIST]
        actual_index = summary_reads(ids)
        base = allocation(M, ranks, h)
        assert reuse_allocation(base, ranks, actual_index, 0) is base
        for extra in (4, 8):
            plan = reuse_allocation(base, ranks, actual_index, extra)
            assert (plan.count == base.count + extra).all() and plan.ids.shape[1] <= MAX_PAGES
            assert (plan.ids[:, :base.ids.shape[1]] == base.ids).all()
            q = torch.randn(2, 4, 128, generator=random)
            data = torch.randn(1, 2, tokens, 128, generator=random)
            out = screen(plan, q, data, data, 128 ** -.5)
            physical = actual_index + ID_BYTES + out.ledger["k_bytes"] + out.ledger["v_bytes"]
            assert (physical <= base.cap).all()
            assert torch.equal(out.ledger["total"] - plan.cap, physical - base.cap)
        assert allocation(M, ranks, h).ids.shape == base.ids.shape
    print("+0 reuse identity, +4/+8 quotas, full-refresh quota and physical ledger verified", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--extra", type=int, choices=EXTENSIONS)
    parser.add_argument("--split", choices=("calibration", "test"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--full-quest", type=Path)
    parser.add_argument("--archived-shortlist", type=Path)
    parser.add_argument("--select", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        return check()
    if args.select:
        return select(args.select)
    if args.extra is None or not args.split or (not args.preflight and not args.output):
        parser.error("Set --extra and --split, with --output or --preflight")
    args.panel, args.budget, args.calibration_count = PANEL, 5, CALIBRATION_COUNT
    route = Reinvestment(args.extra)
    if args.split == "test":
        if not (args.full_quest and args.archived_shortlist):
            parser.error("Test requires both frozen comparison paths")
        manifest, _, frozen, _, manifest_hash, config_hash, _ = quest.inputs(args)
        baseline, archive = archived_shortlist(args.archived_shortlist, dict(
            manifest_sha256=manifest_hash, archive_config_sha256=config_hash,
            rows_sha256=manifest["splits"]["test"]["sha256"],
            sample_ids=[row["sample_id"] for row in frozen], method_config=route.config(PANEL, 5)))
    shared.run(args, route)
    if args.split == "test" and not args.preflight:
        rows = json.loads((args.output / "predictions.json").read_text())
        report_path = args.output / "paired.json"
        report = json.loads(report_path.read_text())
        report["shortlist_archive_sha256"] = quest._sha(archive)
        report["comparisons"].append(dict(reference=REFERENCE, candidate=route.name, intervals={
            key: quest.paired_bootstrap(baseline + rows, REFERENCE, route.name, key, method_key="policy", confidence=.95)
            for key in ("official_score", "complete_correct", "read", "read_per_decode", "generated_tokens")}))
        quest._write_json(report_path, report)


if __name__ == "__main__":
    main()

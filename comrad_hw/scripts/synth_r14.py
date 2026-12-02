"""Map individual CoMRAD RTL modules and time them with Nangate45."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODULES = ("r14_coef_unit", "r14_qk_core", "r14_a1_norm", "r14_hist_gate", "r14_pv")
SRAM_COUNTS = {"r14_a1_norm": 1, "r14_hist_gate": 2, "r14_pv": 1, "r14_backend_top": 2}
PV_EXP_PARAMETERS = {"r14_pv": "EXP_FRAC_BITS", "r14_backend_top": "PV_EXP_FRAC_BITS"}
PV_UINT8_PARAMETERS = {"r14_pv": "ENABLE_UINT8", "r14_backend_top": "PV_ENABLE_UINT8"}
SOURCES = {
    "r14_coef_unit": ("r14_coef_unit",),
    "r14_qk_core": ("r14_coef_unit", "r14_qk_core"),
    "r14_a1_norm": ("r14_sram_1p", "r14_a1_norm"),
    "r14_hist_gate": ("r14_sram_1p", "r14_hist_gate"),
    "r14_pv": ("r14_sram_1p", "r14_pv_normalize", "r14_pv"),
    "r14_backend_top": ("r14_sram_1p", "r14_a1_norm", "r14_topk", "r14_coef_unit",
                        "r14_qk_core", "r14_hist_gate", "r14_pv_normalize", "r14_pv", "r14_backend_top"),
    "r14_topk": ("r14_topk",),
    "r14_page_plan": ("r14_page_plan",),
    "r14_burst_reader": ("r14_burst_reader",),
}


def run(args, work, log):
    with log.open("w", encoding="utf-8") as output:
        completed = subprocess.run(args, cwd=work, stdout=output, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"{args[0]} exited {completed.returncode}. See {log}")
    return log.read_text(encoding="utf-8", errors="replace")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def map_design(top, options):
    work = options.output / top
    work.mkdir()
    sources = [ROOT / "rtl" / (name + ".sv") for name in SOURCES[top]]
    source = b"\n".join(path.read_bytes() for path in sources)
    abc_constraints = "set_driving_cell BUF_X1\nset_load 5.0\n"
    lib = json.dumps(str(options.lib))
    abc = json.dumps(options.abc)
    period = options.period_ns
    abc_recipe = ""
    if options.abc_fast:
        delay = f"-D {period * 1000:g}"
        abc_recipe = f"strash; &get -n; &nf {delay}; &put; buffer; upsize {delay}; dnsize {delay}; stime -p\n"
    abc_strategy = " -script fast.abc" if abc_recipe else ""
    sram_blackbox = options.sram_blackbox and top in SRAM_COUNTS
    defines = " -D R14_SRAM_BLACKBOX" if sram_blackbox else ""
    pv_param = ""
    if top in PV_EXP_PARAMETERS and options.pv_exp_steps == 32:
        pv_param = f" -G {PV_EXP_PARAMETERS[top]}=5"
    if top in PV_UINT8_PARAMETERS and options.pv_mode == "uint16":
        pv_param += f" -G {PV_UINT8_PARAMETERS[top]}=0"
    macro_netlist = "write_verilog -noattr -blackboxes sram_stubs.v\n" if sram_blackbox else ""
    script = f"""read_slang{defines}{pv_param} --top {top} source.sv
proc
opt
select -assert-none t:$div t:$mod t:$divfloor t:$modfloor
synth -top {top} -flatten -noabc
dfflibmap -liberty {lib}
abc{abc_strategy} -exe {abc} -liberty {lib} -D {period * 1000} -constr abc.constr
clean
tee -o stat.json stat -liberty {lib} -json
write_verilog -noattr -noexpr mapped.v
{macro_netlist}"""
    mapping = work
    if options.reuse_mapping:
        mapping = options.reuse_mapping / top
        if ((mapping / "source.sv").read_bytes() != source
                or (mapping / "synth.ys").read_text() != script
                or (mapping / "abc.constr").read_text() != abc_constraints
                or (abc_recipe and (mapping / "fast.abc").read_text() != abc_recipe)):
            raise ValueError(f"Mapping source or constraints differ: {mapping}")
    else:
        (work / "source.sv").write_bytes(source)
        (work / "abc.constr").write_text(abc_constraints)
        (work / "synth.ys").write_text(script)
        if abc_recipe:
            (work / "fast.abc").write_text(abc_recipe)
        print(f"{top}: mapping started", flush=True)
        run([options.yosys, "-Q", "-T", "-s", "synth.ys"], work, work / "yosys.log")
    mapped = mapping / "mapped.v"
    stats = json.loads((mapping / "stat.json").read_text())["design"]
    macros = {kind: count for kind, count in stats["num_cells_by_type"].items()
              if "r14_sram_1p" in kind}
    expected = SRAM_COUNTS[top] if sram_blackbox else 0
    if sum(macros.values()) != expected:
        raise RuntimeError(f"{top}: expected {expected} SRAM macros, got {macros}")
    if any(kind.startswith("$") and kind not in macros for kind in stats["num_cells_by_type"]):
        raise RuntimeError(f"{top} contains unmapped cells. See {work / 'stat.json'}")
    print(f"{top}: mapped {stats['num_cells']} cells, running STA", flush=True)
    lefs = "".join(f"read_lef {json.dumps(str(path.resolve(strict=True)))}\n" for path in options.lef)
    sta_netlist = mapped
    macro_model = ""
    geometry = []
    if sram_blackbox:
        # The generated stub already has resolved widths. OpenSTA's netlist
        # reader only accepts structural instances without parameter overrides.
        def resolve_macro(match):
            params = dict(re.findall(r"\.(DEPTH|WIDTH|ADDR_W)\(\d+'d(\d+)\)", match[2]))
            if params.keys() != {"DEPTH", "WIDTH", "ADDR_W"}:
                raise RuntimeError(f"{top}: could not read SRAM shape from {match[2]!r}")
            geometry.append({key.lower(): int(value) for key, value in params.items()})
            return f"{match[1]} "

        flat, replaced = re.subn(r"(?m)^([ \t]*r14_sram_1p)[ \t]+#\(([\s\S]*?)^[ \t]*\)[ \t]+",
                                 resolve_macro, mapped.read_text())
        if replaced != expected:
            raise RuntimeError(f"{top}: {replaced} SRAM instances prepared for STA, expected {expected}")
        sta_netlist = work / "sta_mapped.v"
        sta_netlist.write_text(flat)
        macro_model = f"read_verilog {json.dumps(str(mapping / 'sram_stubs.v'))}\n"
    (work / "sta.tcl").write_text(f"""{lefs}read_liberty {lib}
{macro_model}read_verilog {json.dumps(str(sta_netlist))}
link_design {top}
create_clock -name clock -period {period} [get_ports clk]
set_input_delay -clock clock 0 [all_inputs -no_clocks]
set_output_delay -clock clock 0 [all_outputs]
set_driving_cell -lib_cell BUF_X1 [all_inputs -no_clocks]
set_load 5 [all_outputs]
set_false_path -from [get_ports rst_n]
check_setup
report_checks -path_delay max -group_path_count 3 -digits 9
report_worst_slack -max -digits 9
""")
    timing = run([options.sta, "-no_init", "-exit", "sta.tcl"], work, work / "sta.log")
    match = re.search(r"^worst slack(?:\s+max)?\s+([-+\d.eE]+)\s*$", timing, re.MULTILINE)
    if not match or re.search(r"^(?:Error:|\[ERROR)", timing, re.MULTILINE):
        raise RuntimeError(f"Missing or invalid STA results. See {work / 'sta.log'}")
    slack = float(match[1])
    start = re.search(r"^Startpoint:\s*(\S+)", timing, re.MULTILINE)
    end = re.search(r"^Endpoint:\s*(\S+)", timing, re.MULTILINE)
    entry = dict(area_um2=stats["area"], cells=stats["num_cells"], setup_wns_ns=slack,
                 critical_period_ns=period-slack, mapped_sha256=digest(mapped),
                 startpoint=start[1] if start else None, endpoint=end[1] if end else None,
                 mapping_log=str(mapping / "yosys.log"),
                 timing_sha256=digest(work / "sta.log"),
                 sram_macros=macros,
                 sram_geometry=geometry,
                 pv_exp_steps=options.pv_exp_steps if top in PV_EXP_PARAMETERS else None,
                 pv_mode=options.pv_mode if top in PV_UINT8_PARAMETERS else None,
                 timing_scope="logic paths only; no SRAM timing arcs" if sram_blackbox else "mapped standard cells",
                 source_sha256={str(path.relative_to(ROOT)): digest(path) for path in sources})
    (work / "result.json").write_text(json.dumps(entry, indent=2) + "\n")
    print(f"{top}: {entry['area_um2']:.1f} um², {entry['critical_period_ns']:.5f} ns", flush=True)
    return top, entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--module", action="append", choices=SOURCES)
    parser.add_argument("--yosys", default="yosys")
    parser.add_argument("--abc", default="yosys-abc")
    parser.add_argument("--abc-fast", action="store_true", help="Skip ABC's sequential and AIG optimization passes")
    parser.add_argument("--sram-blackbox", action="store_true", help="Preserve SRAM cells and report standard-cell logic only")
    parser.add_argument("--pv-exp-steps", choices=(16, 32), type=int, default=16)
    parser.add_argument("--pv-mode", choices=("dual", "uint16"), default="dual")
    parser.add_argument("--sta", default="sta", help="OpenSTA or OpenROAD with embedded OpenSTA")
    parser.add_argument("--lef", action="append", type=Path, default=[],
                        help="Technology and cell LEFs for OpenROAD, in load order")
    parser.add_argument("--reuse-mapping", type=Path, help="Retiming only, from matching completed mapping")
    parser.add_argument("--period-ns", default=1.25, type=float)
    parser.add_argument("--jobs", default=2, type=int)
    options = parser.parse_args()
    if options.period_ns <= 0 or options.jobs < 1:
        parser.error("period and job count must be positive")
    options.lib = options.lib.resolve(strict=True)
    if options.reuse_mapping:
        options.reuse_mapping = options.reuse_mapping.resolve(strict=True)
    options.output = options.output.resolve()
    options.output.mkdir(parents=True, exist_ok=False)
    versions = {
        name: subprocess.check_output(command, text=True, stderr=subprocess.STDOUT).strip()
        for name, command in {
            "yosys": [options.yosys, "-V"],
            "abc": [options.abc, "-c", "version"],
            "sta": [options.sta, "-version"],
        }.items()
    }
    selected = dict.fromkeys(options.module or DEFAULT_MODULES)
    designs, failures = {}, {}
    with ThreadPoolExecutor(options.jobs) as workers:
        pending = {workers.submit(map_design, top, options): top for top in selected}
        for future in as_completed(pending):
            try:
                name, result = future.result()
                designs[name] = result
            except (OSError, RuntimeError, ValueError) as error:
                name = pending[future]
                failures[name] = str(error)
                print(f"{name}: {error}", file=sys.stderr, flush=True)
    receipt = dict(library_sha256=digest(options.lib), tool_versions=versions,
                   period_ns=options.period_ns, io_delay_ns=0, input_drive="BUF_X1",
                   output_load_ff=5, reset_false_path=True,
                   abc_strategy="fast" if options.abc_fast else "default",
                   designs={name: designs[name] for name in selected if name in designs},
                   failures=failures,
                   scope=("Pre-layout logic; listed SRAM macros have no area, power or timing model. "
                          "Other small arrays are mapped to standard cells." if options.sram_blackbox else
                          "Pre-layout, register-mapped memories. QK includes its coefficient unit."))
    (options.output / "synthesis.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())

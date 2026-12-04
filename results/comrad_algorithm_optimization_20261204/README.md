# CoMRAD A800 算法优化补测

三段队列均于 2026-12-04 完成，最后一段结束于北京时间 20:02:57。20 项任务共归档 982 份逐题收据，其中独立测试生成 960 条，校准生成 6 条，同一状态下的摘要诊断 16 条。生成路线累计核对了 10,875,680 个 KV 组步，物理读量零超限。

- [完整质量与读量汇总](comparison.csv)含观察窗结果。原队列生成的 [quality_cost.csv](quality_cost.csv)在观察窗队列前封存。
- [验收清单](audit.json)记录各项完成时间、收据数和传输压缩包 SHA256。
- [逐项配置、逐题收据与配对区间](results/)各自按任务归档。指标使用每任务总读字节除以总解码步数计算 MB/步，除以题数计算 GB/题，单位均为十进制。

## 结果摘要

各生成路线使用原 5% 物理读上限，与同题归档 CoMRAD 配对。读量由 32 B 目标布局账本建模。摘要归因沿稠密 KV4 轨迹采样，固定三种表示的初选 K 配额，报告可选证据页召回。

| 实验 | 结果 |
|---|---|
| Llama 32K 全读 V | 与原 2% 门控同为 74.61%，每步读量从 51.77 增至 60.90 MB |
| Qwen3 64K 每 2 步刷新 | 94.14%，相对原版 +2.34 pp，配对 95% 区间 [0.39, 4.69]，每步 82.28 MB |
| Qwen3 64K 每 4 步刷新 | 92.58%，相对原版 +0.78 pp，配对 95% 区间 [−1.56, 3.52]，每步 66.93 MB，每题解码少读 43.34% |
| Qwen3 32K FWE 每 4 步刷新 | 90.63%，原版 90.10%，每步 37.41 MB |
| Qwen3 LongBench v2 每 4 步刷新 | 与原版同为 32.81%，每步 30.52 MB |
| Llama 32K 观察窗 | 75.39%，相对原版 +0.78 pp，配对 95% 区间 [−3.12, 5.08]，每步 51.55 MB，每题解码读量增加 4.03%，另有 28.82 MB/题的准备读取 |

同一状态下的诊断每个模型使用 8 道冻结题。Llama 32K 的 INT4 极值、仅均值和 Mean–Radius 可选证据页召回分别为 27.07%、30.30% 和 32.25%，Qwen3 64K 分别为 22.51%、24.10% 和 26.39%。[Llama 32K 归因](results/llama_32k_rank_attribution/summary.json) · [Qwen3 64K 归因](results/qwen3_64k_multivalue_rank_attribution/summary.json)

短名单复用步的 ID 读计入物理上限，刷新时的 ID 写单列。观察窗每组最多提升四个已有配额内的页，准备扫描读和 ID 写分列，解码阶段每组每步的 ID 读纳入预算。[观察窗逐题结果](results/llama32_window_test/) · [候选方案汇总](comparison.csv)

## 复跑

按 [Round 13 工作站说明](../../docs/round13-workstation.md)与 [上一批 A800 复跑说明](../a800_paper_20261203/README.md)准备登记版本的权重、冻结题档、归档参考结果和 CUDA 环境。以下命令在仓库根目录运行。队列沿用 `.cache/round13-cloud/image-venv/bin/python`。

```bash
src="$PWD/results/comrad_algorithm_optimization_20261204"
reference="$PWD/results/a800_paper_20261203"
archive="$PWD/.cache/comrad-paper-a800-20261203"
run="$PWD/.cache/comrad-alg-opt-gate-rerun"
mkdir -p "$archive" "$run"
cp -a "$reference/tools" "$reference/references" "$archive/"
cp "$src"/run_comrad_* "$run/"
bash "$run/run_comrad_gate_queue.sh"
bash "$run/run_comrad_optimization_queue.sh"
bash "$run/run_comrad_window_queue.sh"
```

执行期间运行 `bash "$run/run_comrad_window_queue.sh" --status` 查看三段队列和逐题收据数。三段原始日志、配置和监控脚本均保留在本归档。

# CoMRAD A800 补测归档

[验收报告](验收报告.md)给出 21 项任务结果、同题配对区间和物理读量。[核验汇总](audit_summary.json)保存复算数值，[任务清单](paper_a800_jobs.tsv)列出每项结果目录和逐题收据数。[实验清单](../../docs/comrad-paper-experiment-checklist.md)记录补测范围和论文优先级。

## 离线检查

在仓库根目录执行，查看每项任务的状态和已保存题数，重算 32 B 物理读量下限。

```bash
archive="$PWD/results/a800_paper_20261203"
bash "$archive/monitor_paper_a800_queue.sh" --once
python "$archive/tools/report_paper_read_floors.py" /tmp/comrad-paper-read-floors.json
cmp /tmp/comrad-paper-read-floors.json results/physical_read_floors.json
```

每个任务的 `predictions.json` 提供逐题指标，`bundles/` 保存原始压缩收据。`references/` 是五个 5% 面板的整页 INT4 QUEST 对照输入。`results/loki_rank16_kv4/llama_32k/projection.pt` 是该次 Loki 适配的 rank-16 PCA 拟合产物，其 SHA256 记录在测试配置中。

## GPU 复跑

按 [Round 13 工作站复现说明](../../docs/round13-workstation.md)和 [Llama 环境说明](../round13_llama_budgets/README.md)准备 Linux CUDA 环境、冻结题档和校验通过的 Qwen3、Llama 权重。队列沿用 AutoDL 的 `.cache/round13-cloud/image-venv/bin/python`。使用原始冻结输入及清单，启动前的配置和数据 SHA256 检查会发现重新打包造成的差异。仓库公开的结果收据可以离线检查。完整生成须另备冻结输入与模型权重。

在复跑专用仓库副本中，从仓库根目录执行：

```bash
repo="$PWD"
archive="$repo/results/a800_paper_20261203"
run="$repo/.cache/comrad-paper-a800-rerun"
fixed="$repo/.cache/comrad-pv32-independent-20261130"

mkdir -p "$run" "$fixed"
cp -a "$archive/tools" "$archive/references" "$archive/paper_a800_jobs.tsv" \
  "$archive/monitor_paper_a800_queue.sh" "$run/"
cp -a "$archive/tools/fixed/." "$fixed/"

# Restore the exact float-reference bundles used by pointwise PV32 comparison.
for panel in round13_comrad/qwen3_32k_fwe/test round13_llama_budgets/64k/test; do
  cp -a "$archive/results/$panel/bundles" "$repo/results/$panel/"
done

# Reuse the same frozen Loki fit.
mkdir -p "$run/results/loki_rank16_kv4/llama_32k"
cp -a "$archive/results/loki_rank16_kv4/llama_32k/projection.pt" \
  "$run/results/loki_rank16_kv4/llama_32k/"

for phase in main snapkv selectors width; do
  bash "$run/tools/run_paper_a800_followup.sh" "$repo" "$run" "$phase" || break
done
```

完成后用 `bash "$run/monitor_paper_a800_queue.sh" --once` 核对复跑状态。[定点登记协议](tools/fixed/independent_protocol.json)保留四组面板的输入、权重和区间判据。日志及配置记录了实际运行的命令和环境。

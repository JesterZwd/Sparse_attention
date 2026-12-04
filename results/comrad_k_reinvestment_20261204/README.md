# CoMRAD 短名单复用与 K 页回投

本轮于 2026-12-04 23:32:50（北京时间）完成。Llama 3.1 8B 在 32K RULER Multi-Value 上使用 P32、affine32 KV4 和 5% 每 KV 组物理读上限。短名单容量为 128 页，每两步刷新一次。全扫步沿用原 112 B CoMRAD 配额，复用步分别尝试追加 0、4、8 个 K 页。短名单 ID 读取计入上限，刷新时的 ID 写量单列。保留 0.80 V 预留、2% 门控、保护页、64-bin 安全前缀回退和 50 个初选页的上限。

## 校准与选档

| 复用步额外 K 页 | 题数 | 官方得分 | MB／解码步 | GB／答案 |
|---|---:|---:|---:|---:|
| +0 | 16 | 71.88% | 39.12 | 2.007 |
| +4 | 16 | 73.44% | 40.79 | 1.820 |
| +8 | 16 | 78.13% | 42.44 | 1.658 |

队列从距最高校准分 1 个百分点以内的档位中选择每答案解码读量最低的一档。本轮仅 `+8` 进入该区间。选档记录绑定三档配置和汇总文件的 SHA256。[选档记录](choice.json)

## 64 题同题对比

| 方法 | 官方得分 | MB／解码步 | GB／答案 |
|---|---:|---:|---:|
| 原全扫 CoMRAD | 74.61% | 51.77 | 1.843 |
| 短名单 +0 | 75.39% | 39.35 | 1.350 |
| 短名单 +8 | 77.73% | 42.53 | 1.651 |

`+8` 相对短名单 `+0` 的得分差为 +2.34 个百分点，配对 95% 区间为 [−2.73, +7.42] 个百分点。每步读量增加 8.07%，每答案读量增加 22.35%。相对原全扫 CoMRAD，每步少读 17.85%。这 64 题沿用已报告队列的测试题，用于同题配对。表中的每步读量按所有解码步加权，配对区间按题计算。读量来自 32 B 物理事务账本。[测试汇总](results/test_selected/summary.json) · [配对区间](results/test_selected/paired.json) · [逐题结果](results/test_selected/predictions.json)

校准和测试合计保存 112 份逐题收据，均与逐题汇总一致。所有 KV 组步零超限、零回退。[验收记录](audit.json)

## 复跑与监控

按 [Round 13 工作站说明](../../docs/round13-workstation.md)和 [上一批 A800 环境说明](../a800_paper_20261203/README.md)准备冻结输入、登记模型权重和 CUDA 环境。在 Linux 仓库根目录执行以下命令。队列沿用 `.cache/round13-cloud/image-venv/bin/python`。

```bash
src="$PWD/results/comrad_k_reinvestment_20261204"
archive="$PWD/.cache/comrad-paper-a800-20261203"
previous="$PWD/.cache/comrad-alg-opt-gate-20261204/results/llama_32k_shortlist2"
run="$PWD/.cache/comrad-k-reinvestment-rerun"

mkdir -p "$archive" "$previous" "$run"
cp -a "$PWD/results/a800_paper_20261203/"{tools,references} "$archive/"
cp "$PWD/results/comrad_algorithm_optimization_20261204/results/llama_32k_shortlist2/"{config,predictions}.json "$previous/"
cp "$src"/*.py "$src/run_comrad_reinvestment_queue.sh" "$run/"
bash "$run/run_comrad_reinvestment_queue.sh" --preflight
nohup bash "$run/run_comrad_reinvestment_queue.sh" > "$run/queue.log" 2>&1 < /dev/null &
```

在同一终端执行 `watch -n 15 "bash '$run/run_comrad_reinvestment_queue.sh' --status"` 查看进度。原始日志和队列状态随归档提供。

# CoMRAD 论文补测执行清单

**算力分工。** 新增的完整生成实验和 PV32 + UINT16 软件定点闭环集中在 A800 80 GB。开始计费前，在本地完成算法接入、小张量对拍、索引读量下限核算、冻结输入核验与归档复算。RTL 仿真、LPDDR5 轨迹回放和 28 nm 综合分别使用本地 CPU／EDA 环境。A800 产生的是模型分数、地址账本和必要的数值向量。

**论文优先级。** P0 并行推进同边界 28 nm 引擎 PPA、跨基线 LPDDR5 回放，并将已归档的定点独立验收与 5% 算法核心对比纳入论文。P1 补 Llama 预算曲线与有必要的宽度消融。P2 保留完整外部矩阵的其余单元。正文按六页篇幅规划，2027 年投稿日期和页数以正式 CFP 为准。 [GLSVLSI 2026 往届要求](https://www.glsvlsi.org/)

## 1. 开机前准备

- [ ] 给 **QUEST、Twilight、LServe、SnapKV、Loki** 分配独立配置和结果目录，记录原实现版本、选取逻辑和 KV4 适配差异。现有受控 `INT4 QUEST + shared 64-bin` 保留为独立对照。先用同一小输入核对各方法自身的选择结果，再接入共同的生成与计账入口。
- [ ] 固定 Qwen3-4B 和 Llama-3.1-8B-Instruct 的权重、tokenizer、题目与模板哈希。每个模型／任务／长度的比较共用独立题集、生成限制、评分脚本与 Dense KV4 分母。CoMRAD 沿用归档掩码和配额规则。方法参数用分离的校准题冻结。
- [ ] 核对索引与必读数据在 5%、7%、10% 下的可行性。按 32 B 物理事务计入索引、选择元数据、K、V 的实际读取与必要重读，写入另列。LServe 记录刷新步和复用步，SnapKV 计观察窗口和解码追加的 KV，Loki 计低维扫描及选中后的完整 KV 访问。初次扫描已超过硬预算的配置记录分析或可复跑的地址证据，标为该预算不可行。
- [ ] 校验历史逐题 ID、配置、读账本和输入哈希，标记可复用单元。相同任务和长度的不同批次保持各自配对关系。完成新方法的小张量核验与基本账本检查后，再上 A800 验收长输入显存和每题耗时。 [统一协议与文献指标](comrad-project-status.md#2-数据通路与实验口径)

满页 Dense KV4 为 **152 B／历史 token／KV 组**，三档额度分别为 **7.60、10.64、15.20 B／token**。下列数值用于筛可行配置，随后用实际布局、有效尾页和保护页的地址账本核实。

- **INT4 QUEST（整页 K/V）** 使用 144 B INT4 Min/Max 摘要与选中页完整 K/V，在共同 P32／KV4 布局下实验并标注适配。其摘要约占 Dense 的 2.96%。P32 下 512 B 的 FP16 摘要扫描单项约占 10.53%，只用作布局算例。受控 `INT4 QUEST + shared 64-bin` 单列，与全维 Mean–Radius 组成评分替换对照，再单看 CoMRAD 的摘要压缩与回投。 [QUEST](https://arxiv.org/html/2406.10774)
- **Twilight** 使用同一个 INT4 QUEST 候选器和自身的分层 Top-p，计入初选索引、候选 K 复核、后续 K/V 实际访问与明确的缓冲复用。主表使用有字节上限的适配，校准初选上限和阈值，避免已经发出 K 读后才尝试消除超额。原生自适应路线如用于少量组步诊断，另报超限率，保留实际请求证据。 [Twilight §4](https://arxiv.org/html/2502.02770)
- **LServe** 的官方实现按 KV head 标注检索和流式状态，并把上下文掩码扩展给同一组的 Query 头。适配保持该分组方式，跨头命中的页按共享物理地址并集计读，复用结果只从其真正生效的解码步开始计。保持统一 Dense BF16 prefill，并标为 LServe 解码算法；若只有分层选页，使用 `LServe page selector` 标签。 [LServe §3.1、§3.5](https://arxiv.org/html/2502.14866v1) · [官方分组实现](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/layers/ctx_attn/ctx_attn_init.py#L19-L32)
- **SnapKV** 属于静态 prompt KV 压缩。观察窗口只使用各方法同样可见的 prompt，按真实策略运行，记录一次性压缩开销、KV 驻留和解码读量。新增追问或多轮能力需要专门验证。 [SnapKV §4–5](https://arxiv.org/html/2404.14469v1)
- **Loki** 假定每步全历史扫描、低维字段不驻留，理想 INT4 打包的 rank 16／32 代码就需 **8／16 B／token**，分别占 Dense 的 **5.26%／10.53%**。rank 16 在 7% 是否可行还要扣实际 scale、对齐、保护及完整 K/V。只对已登记布局和驻留假设给不可行结论，保留最小地址验证。 [Loki §4–5](https://arxiv.org/html/2406.02542v1)

## 2. P0，硬件主线并行推进

- [ ] **28 nm 同边界整引擎。** 先按交接默认配置跑 144 B 全维 Mean–Radius 与 112 B CoMRAD，确认相同后端、端口、PVT、约束与 SRAM 宏绑定方式。报告 STA 周期、逻辑／SRAM 面积和明确活动来源的功耗；按实测周期与同源读写回放核算每步能耗。Dense KV4、受控 INT4 QUEST 的同边界 PPA 为扩展项，有对应顶层时单独加入。 [综合交接](../comrad_hw/README.md)
- [ ] **同边界 LPDDR5 完整步。** 优先补 144 B 全维与 112 B CoMRAD 的 32K／64K 对照，再接受控 INT4 QUEST，保留 Dense 作为具备真实地址与服务量时的扩展。复用可核验的同题轨迹，第一轮固定 LPDDR5-6400、请求窗、FIFO、SRAM 边界及调度规则，公布物理突发总账、时延、总线占用与采样数。最终周期从目标库回填；三步回放的尾分位保留为模型诊断。现有同层提前扫描曲线放在调度消融，其 SRAM 资源与 RTL 集成状态分别标注。缺归档的基线轨迹在 A800 实测时按选定工作点一并保存。 [当前回放与待补项](comrad-hardware-design.md#102-当前回归结果)
- [ ] **以目标库结果指导优化。** 先测现有 RTL。若页预算分配器在 28 nm 整顶层的 STA 中是瓶颈，再考虑切流水；若 PV 面积或功耗主导，再用同一轨迹评估 128 路与 64 路分时的面积、延迟及能耗。45 nm 表中的独立模块面积和周期用于定位。写论文时突出定点系数、两块单口 SRAM 的分时复用和跨 burst 写后读栅栏；52.7% 是旧版与共享版的大数组位数差。 [缓冲与综合](comrad-hardware-design.md#91-缓冲)

## 3. A800 算法矩阵，分批执行

五条外部方法保留独立身份，按下表的优先级进入共同题集。Dense KV4 在每个题集只需一套完整读参考。144 B 全维 Mean–Radius 和受控 INT4 QUEST 同口径复用。

| 任务与模型 | 长度及预算 | 独立题集 | 已有同题结果及需补内容 |
|---|---|---|---|
| Multi-Value／Qwen3-4B | 32K，5%／7%／10% | Round 11 的 128 题 | **P2。** 5% 的全维、固定 K 和 CoMRAD 用于现有消融；外部 5% 与全套 7%／10% 待主表与硬件收齐后评估。 [32K 归档](https://github.com/JesterZwd/Sparse_attention/blob/577feffaa85e2b1256f8a28e735a1fd1121ed719/results/round11_workpoints/32k/independent/quality_cost.csv) |
| Multi-Value／Qwen3-4B | 64K，5%／7%／10% | Round 13 已配对的 64 题 | **P0** 只补 5% 三条动态基线，四路参考归档复用。7%／10% 扩展列 **P2**。 [64K 归档](https://github.com/JesterZwd/Sparse_attention/blob/577feffaa85e2b1256f8a28e735a1fd1121ed719/results/round13_comrad/qwen3_64k_multivalue/test/quality_cost.csv) |
| Multi-Value／Llama-3.1-8B | 32K 和 64K，各 5%／7%／10% | 各 64 题 | **P0** 补两种长度的 5% 动态对照；**P1** 补可行的 7%／10% 外部点。六档内部参考已归档。SnapKV 先在 32K、5% 做一次静态压缩对照，优先级为 **P1**。 [预算归档](https://github.com/JesterZwd/Sparse_attention/blob/577feffaa85e2b1256f8a28e735a1fd1121ed719/results/round13_llama_budgets/quality_cost.csv) |
| FWE／Qwen3-4B | 32K，5% | 冻结的 64 题 | **P0** 补三条动态基线。四路参考已复算。 [FWE 归档](https://github.com/JesterZwd/Sparse_attention/blob/577feffaa85e2b1256f8a28e735a1fd1121ed719/results/round13_comrad/qwen3_32k_fwe/test/quality_cost.csv) |
| LongBench v2／Qwen3-4B | 16K–32K，5% | 冻结的 64 题，六个领域 | **P0** 补三条动态基线。四路参考已复算，另报 Dense KV4 答对题目的保留率及分母。 [LongBench v2 归档](https://github.com/JesterZwd/Sparse_attention/blob/577feffaa85e2b1256f8a28e735a1fd1121ed719/results/round13_comrad/qwen3_longbench_v2/test/quality_cost.csv) |

**原排队顺序。** Llama 32K 定点验收已完成，见 §4。外部方法先在 Llama 32K Multi-Value 的校准题上冒烟，再填五个 **5%** 共同面板。P0 正式外部生成最多 **5 个面板 × 3 条动态基线，共 15 个方法条件**，另有 Loki 的 CPU 可行性检查。Loki 在代表性 Llama 面板上有可行的冻结配置时再做 P1 生成。原 70 个方法条件保留为可扩展上限。中断后按方法、题集和预算的逐题收据续跑，独立集只用于正式评估。

**每个条件保存。** 配置及精确版本、题目 ID 和逐题收据、官方分和同题配对 95% 区间、索引／元数据／K／V／总读量、每步和每答案读量、实际读量占 Dense 的比例、保留 token 比例、峰值 KV 与索引驻留字节、超限组步数、输出长度及截断。主图同时画物理读量组成和质量–总读量曲线。在相同题集和预算下比较各方法，并保留超限或不可行的原始证据。

**当前进度。** 5% 整页 INT4 QUEST 已完成五个同题面板，每组 64 题。逐题收据、权重与输入回执、配对区间及 5,362,784 个组步的零超限账本已核验并归档。CoMRAD 在三组 Multi-Value 上提高 10.55–27.34 pp，五组每步少读 13.04%–20.65%。FWE 与 LongBench v2 的质量差区间跨零。 [五组质量与读量汇总](../results/quest_int4_full/quality_cost_5pct.csv) · [整页 QUEST 复跑脚本](../results/a800_paper_20261203/tools/run_quest_full.py)

**Twilight 补测已验收。** Llama-3.1-8B 32K Multi-Value 的 5% 面板完成 2 条校准和 64 条冻结独立题。Twilight KV4 适配得分 52.73%，每步读 54.98 MB，其中摘要 37.22 MB。相对整页 INT4 QUEST 的配对分差为 +5.47 pp，95% 区间 [−0.39, +11.33] pp。CoMRAD 得分 74.61%，每步读 51.77 MB，其中摘要 28.86 MB。CoMRAD 相对 Twilight 的配对分差为 +21.88 pp，95% 区间 [+14.45, +29.69] pp。 [测试配置](../results/twilight_quest_int4_kv4/llama_32k/5pct/test/config.json) · [读量汇总](../results/twilight_quest_int4_kv4/llama_32k/5pct/test/summary.json) · [配对报告](../results/twilight_quest_int4_kv4/llama_32k/5pct/test/paired.json)

Twilight 使用 Llama 的 `p=0.95`，计入 144 B INT4 QUEST 摘要、候选 K 和实际 V 并集，并复用候选 K4 logits。小张量对拍覆盖逐头 Top-p、GQA 的 V 并集、保护尾页与 32 B 地址账本。独立测试有 3,117 个组步触发读 V 前的预算裁剪，占 0.229%。裁剪后 1,360,896 个组步零超限。 [运行脚本](../results/a800_paper_20261203/tools/run_twilight_kv4.py) · [后台队列](../results/a800_paper_20261203/tools/run_twilight_llama32k.sh) · [监控脚本](../results/a800_paper_20261203/tools/monitor_twilight_llama32k.sh)

### A800 后台队列

21 项已全部完成并归档。已核对 1,408 个独立集逐题收据、1,536 条新预测和 21,202,912 个零超限组步，并复算 450 项同题配对统计。 [验收报告](../results/a800_paper_20261203/验收报告.md) · [任务清单](../results/a800_paper_20261203/paper_a800_jobs.tsv) · [队列脚本](../results/a800_paper_20261203/tools/run_paper_a800_queue.sh)

| 队列 | 补测内容 |
|---|---|
| 主队列，14 个任务 | Twilight 剩余四个 5% 面板。Llama 32K／64K 的整页 INT4 QUEST 和 Twilight 各补 7%／10%。PV32 + UINT16 补 Qwen3 32K FWE、Llama 64K。没有独立校准分割的 Qwen3 64K MV 和 LongBench v2 使用前序面板冻结的 `p=0.95`。 |
| SnapKV，1 个任务 | Llama 32K 5%，32-token 观察窗口与 5 点平均池化，共享 GQA 按组计账，单列 prefill 选取及重排开销。 |
| 选择器，5 个任务 | LServe P64／P16 选择器在 Llama 32K／64K 补 7%／10%。Loki rank-16 私有 INT4 索引补 Llama 32K 10%，先用独立拟合题生成 PCA。 |
| 宽度，1 个任务 | Round 12 Qwen3 32K 的 128 题补 144 B／80 B 两端，复用同初选配额的 112 B／96 B。已核对题档 SHA256、顺序实例 ID、掩码、源码哈希和已发布逐题预测。当前数据清单封装哈希与旧版不同，结果配置同时记录两版哈希。 |

LServe 的 P64／P16 刷新索引在 32K 要读 294,912 B／KV 组，超过 5% 的 249,024 B 物理额度。Loki 的私有 rank-16 索引含 FP16 尺度和零点，在 32K 要读 360,448 B，超过 5% 与 7% 的额度。LServe 以页选择器适配的身份报告，按原版的四步周期复用，在每个 KV 组使用检索选择器。 [32 B 读量核算](../results/physical_read_floors.json) · [核算脚本](../results/a800_paper_20261203/tools/report_paper_read_floors.py)

在仓库根目录运行以下命令可查看已归档的 21 项任务状态。 [GPU 复跑说明](../results/a800_paper_20261203/README.md)

```bash
bash results/a800_paper_20261203/monitor_paper_a800_queue.sh --once
```

Qwen3 32K Multi-Value 外部基线及 Qwen3 的 7%／10% 扩展仍按上表的 P2 条件处理。当前 Qwen3 的 7%／10% 工作点缺少与主表同题的完整内部对照。

## 4. P0，A800 定点独立验收

- [x] **Llama-3.1-8B，32K Multi-Value，5%，64 题**已运行并核验。PV32 + UINT16 得分 73.83%，同题浮点 CoMRAD 为 74.61%。分差 −0.78 pp，95% 配对区间 [−3.52, +1.95] pp，632,320 个定点组步零超限，**未达到 −2 pp 非劣门槛**。原流程依次执行 `report_archived_reference.py --preflight`、`run_independent.py --route uint16` 和 `report_archived_reference.py`，统一使用 `--panel llama_32k`、`--repo` 与 `--output`。 [配对报告](../results/round14_fixed_backend/independent_pv32/llama_32k/paired.json)
- [x] **Qwen3 64K Multi-Value，5%，64 题**已完成定点验收，可以复用。 [归档结果](../comrad_hw/evidence/fixedpoint_64k_paired.json)
- [x] **Qwen3 32K FWE 与 Llama 64K Multi-Value 定点验收**均已生成并核对。FWE 分差 +0.52 pp，95% 配对区间 [0.00, +1.56] pp，达到 −2 pp 非劣门槛。Llama 64K 分差 −2.34 pp，区间 [−7.81, +2.73] pp，未达到门槛。 [FWE 配对](../results/a800_paper_20261203/results/pv32_uint16/qwen3_32k_fwe.archived-reference.paired.json) · [Llama 64K 配对](../results/a800_paper_20261203/results/pv32_uint16/llama_64k.archived-reference.paired.json)

## 5. P1，按需补通道剪枝消融

- [ ] **先用 CPU 整理已有宽度证据。** 基准为 128／96／80／64 维，对应 144／112／96／80 B。归档已有 32K 同 K 的 **112 B 对 96 B 独立生成**、80 B 小样本校准和共同状态分析。保留不同证据层级。单列同宽度的贡献排序与 K 幅值排序结果，用于界定排序指标本身的证据。 [Round 12 扫描](https://github.com/JesterZwd/Sparse_attention/blob/577feffaa85e2b1256f8a28e735a1fd1121ed719/results/round12_frontend/checkpoint.md) · [Round 10 同宽度对照](https://github.com/JesterZwd/Sparse_attention/blob/577feffaa85e2b1256f8a28e735a1fd1121ed719/results/round10_summary_64k/checkpoint.md)
- [x] **完成四档同初选 K 配额消融。** Round 12 Qwen3 32K Multi-Value 的冻结 128 题补测 144 B／80 B，复用同题 112 B／96 B。80 B 相对 112 B 每步少读约 16.0%，分差 −0.20 pp，95% 区间 [−2.34, +1.95] pp。144 B 有 24.50% 的组步采用安全前缀回退。 [宽度 CSV](../results/a800_paper_20261203/results/width_edges/qwen3_32k/5/quality_cost.csv) · [配对报告](../results/a800_paper_20261203/results/width_edges/qwen3_32k/5/paired.json)
- [ ] **本地整理论文证据。** 用已有同题收据复算 Mean–Radius 表示与带宽回投的两段差异。需要排名机制诊断时先找同 Query/K 快照，在 CPU 上统一 K 配额对比 extrema、mean-only、Mean–Radius；缺真实快照才从 A800 少量导出。A800 租期结束前核对新增逐题结果、配置、复现日志和需要留存的向量。

## 6. LongChat 工作站补测与异常诊断

- [x] **2026-12-13 已归档。** RTX 3090 完成 LongBench v1 三任务 48 题的 5%／7%／10% 预检和可行组实验。CPU 复验 Qasper 的 25 个题目与预算组合，并对 GovReport 和 HotpotQA 做 18 个异常组合的短重放。运行时检索对照为 INT4 QUEST 整页 KV4 和 Twilight KV4，SnapKV 按静态缓存裁剪单列。前两层补权重可缓解原有提前结束，但 10% 档在两档共同题集上的质量下降。保留原版 M，干预仅作诊断。工作站输入加预留输出上限为 12,288 tokens，以上结果与 A800 长上下文面板分列。[报告](../results/comrad_longchat_20261213/README.md) · [逐题数据与复算](../results/comrad_longchat_20261213/DATA.md) · [质量及读量](../results/comrad_longchat_20261213/data/quality_cost.csv)

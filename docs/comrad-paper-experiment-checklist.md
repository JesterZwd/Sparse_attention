# CoMRAD 论文补测执行清单

**算力分工。** 新增的完整生成实验和 PV32 + UINT16 软件定点闭环集中在 A800 80 GB。开始计费前，在本地完成算法接入、小张量对拍、索引读量下限核算、冻结输入核验与归档复算。RTL 仿真、LPDDR5 轨迹回放和 28 nm 综合分别使用本地 CPU／EDA 环境。A800 产生的是模型分数、地址账本和必要的数值向量。

**论文优先级。** P0 并行推进同边界 28 nm 引擎 PPA、跨基线 LPDDR5 回放、Llama 32K 定点独立验收及 5% 算法核心对比。P1 补 Llama 预算曲线与有必要的宽度消融。P2 保留完整外部矩阵的其余单元。正文按六页篇幅规划，2027 年投稿日期和页数以正式 CFP 为准。 [GLSVLSI 2026 往届要求](https://www.glsvlsi.org/)

## 1. 开机前准备

- [ ] 给 **QUEST、Twilight、LServe、SnapKV、Loki** 分配独立配置和结果目录，记录原实现版本、选取逻辑和 KV4 适配差异。现有受控 `INT4 QUEST + shared 64-bin` 保留为独立对照。先用同一小输入核对各方法自身的选择结果，再接入共同的生成与计账入口。
- [ ] 固定 Qwen3-4B 和 Llama-3.1-8B-Instruct 的权重、tokenizer、题目与模板哈希。每个模型／任务／长度的比较共用独立题集、生成限制、评分脚本与 Dense KV4 分母。CoMRAD 沿用归档掩码和配额规则。方法参数用分离的校准题冻结。
- [ ] 核对索引与必读数据在 5%、7%、10% 下的可行性。按 32 B 物理事务计入索引、选择元数据、K、V 的实际读取与必要重读，写入另列。LServe 记录刷新步和复用步，SnapKV 计观察窗口和解码追加的 KV，Loki 计低维扫描及选中后的完整 KV 访问。初次扫描已超过硬预算的配置记录分析或可复跑的地址证据，标为该预算不可行。
- [ ] 校验历史逐题 ID、配置、读账本和输入哈希，标记可复用单元。相同任务和长度的不同批次保持各自配对关系。完成新方法的小张量核验与基本账本检查后，再上 A800 验收长输入显存和每题耗时。 [项目数据通路与实验口径](comrad-project-status.md#2-数据通路与实验口径)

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

**执行顺序。** Llama 32K 定点验收见 §4，可以先用 A800 开跑。外部方法先在 Llama 32K Multi-Value 的校准题上冒烟，再填五个 **5%** 共同面板。P0 正式外部生成最多 **5 个面板 × 3 条动态基线，共 15 个方法条件**，另有 Loki 的 CPU 可行性检查。Loki 在代表性 Llama 面板上有可行的冻结配置时再做 P1 生成。原 70 个方法条件保留为可扩展上限。中断后按方法、题集和预算的逐题收据续跑，独立集只用于正式评估。

**每个条件保存。** 配置及精确版本、题目 ID 和逐题收据、官方分和同题配对 95% 区间、索引／元数据／K／V／总读量、每步和每答案读量、实际读量占 Dense 的比例、保留 token 比例、峰值 KV 与索引驻留字节、超限组步数、输出长度及截断。主图同时画物理读量组成和质量–总读量曲线。在相同题集和预算下比较各方法，并保留超限或不可行的原始证据。

## 4. P0，A800 定点独立验收

定点命令使用工作站的 `CoMRAD_round14/` 执行包，并通过 `--repo` 指向包含冻结数据的本仓库工作副本。

- [ ] **Llama-3.1-8B，32K Multi-Value，5%，64 题。** 只跑 CoMRAD 的 **PV32 + UINT16**，复用逐题同源的归档浮点 CoMRAD。用 `report_archived_reference.py --panel llama_32k --preflight` 核对参考，再运行 `run_independent.py --panel llama_32k --route uint16`。候选完成后用 `report_archived_reference.py --panel llama_32k` 生成配对报告。三条命令使用同一 `--repo` 和 `--output`。按已登记的 **95% 配对区间下界 ≥ −2 pp、零预算超限**判定，保留 `paired.json`、配置、逐题与读量账本。外部基线若还在准备，可先执行本项。
- [x] **Qwen3 64K Multi-Value，5%，64 题**已完成定点验收，可以复用。 [归档结果](../comrad_hw/evidence/fixedpoint_64k_paired.json)
- [ ] **按需追加**登记的 Qwen3 32K FWE 或 Llama 64K Multi-Value 定点验收。需要进一步覆盖任务类型时优先 FWE，需要扩展长上下文定点主张时优先 Llama 64K。 [原登记协议](../comrad_hw/evidence/independent_protocol.json)

## 5. P1，按需补通道剪枝消融

- [ ] **先用 CPU 整理已有宽度证据。** 基准为 128／96／80／64 维，对应 144／112／96／80 B。归档已有 32K 同 K 的 **112 B 对 96 B 独立生成**、80 B 小样本校准和共同状态分析。保留不同证据层级。单列同宽度的贡献排序与 K 幅值排序结果，用于界定排序指标本身的证据。 [Round 12 扫描](https://github.com/JesterZwd/Sparse_attention/blob/577feffaa85e2b1256f8a28e735a1fd1121ed719/results/round12_frontend/checkpoint.md) · [Round 10 同宽度对照](https://github.com/JesterZwd/Sparse_attention/blob/577feffaa85e2b1256f8a28e735a1fd1121ed719/results/round10_summary_64k/checkpoint.md)
- [ ] **若需要四档同批独立生成曲线，在 A800 只补一个面板。** 优先用 Round 12 冻结的 Qwen3 32K Multi-Value 128 题、5%，保持同一有效初选 K 配额、Mean6+Radius2 和门控。核验 112 B／96 B 已有结果能否直接复用，原则上仅新增同配额 144 B／80 B 两档。各宽度使用同一离线贡献排名截取。报告质量区间、摘要读量和总读量，额外 K 页回投另用已有配额消融。
- [ ] **本地整理论文证据。** 用已有同题收据复算 Mean–Radius 表示与带宽回投的两段差异。需要排名机制诊断时先找同 Query/K 快照，在 CPU 上统一 K 配额对比 extrema、mean-only、Mean–Radius；缺真实快照才从 A800 少量导出。A800 租期结束前核对新增逐题结果、配置、复现日志和需要留存的向量。

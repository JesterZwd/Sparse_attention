# CoMRAD 项目方案、实验结果与进展

**论文工作题目**  *CoMRAD — Compact Page Summaries for Sparse Attention in Edge LLM Decoding*

**方法全称**  Contribution-Pruned Mean–Radius Attention Decoding

**当前配置** 112 B 摘要，32-token 页，affine32 KV4，5% 物理 Attention 读预算。主配置将页摘要省下的读量用于少量额外 K 页。32K 另有固定页数档，用于降低外存读量。

**当前进度** PV32 UINT16 已通过 Qwen3 64K 独立非劣验收。单组读写 RTL 已通过定向联仿，正在交接 28 nm 整引擎综合。 [硬件说明](comrad-hardware-design.md) · [综合交接](../comrad_hw/README.md)

## 1. 论文主张

端侧 LLM 长上下文解码在紧预算下，需要先读遍页摘要，再从剩余预算中购买 K/V。摘要过宽会挤占真实证据页的预算，摘要过薄又会丢掉排序信息。CoMRAD 用**基于评分贡献的静态通道裁剪**，把每个 32-token 页的 Mean–Radius 摘要从 **144 B 缩到 112 B**，并把节省的带宽分给少量额外 K 页。在 **5% Attention 物理读上限**下，Qwen3 64K 和 Llama 32K／64K 的独立配对结果均显示，M 相对 INT4 Quest 同时提高 Multi-Value 分数并减少每解码步读量。 [Round 13 结案](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round13_comrad/checkpoint.md) · [Llama 六档结果](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round13_llama_budgets/README.md)

论文可以围绕三个贡献组织。

1. **贡献导向的紧凑页摘要。** 在每个模型上用 4 条拟合提示，按层与 KV 组统计 Mean–Radius 评分的通道贡献，冻结 Top-96 掩码，同一 KV 组的 Query 头共享掩码。保留通道沿用 **6-bit Mean + 2-bit Radius**。112 B 记录比全维摘要小 **22.22%**，每页评分通道数少 **25%**。 [通道裁剪消融](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round10_summary_64k/checkpoint.md) · [摘要实现](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/gqa_probe/compact_summary.py)
2. **按物理字节分配省出的带宽。** 默认 M 档把 K 初选页数限制为 `min(C112, A144 + 4)`。`C112` 是 112 B 自身预算允许的初选页数，`A144` 是同预算下全维参考的初选页数。M 在增加证据页覆盖的同时限制 QK 工作量和 logits 容量。32K 省读档 B 使用 `min(C112, A144)`，让节省的摘要带宽留在账上。 [工作点定义](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/gqa_probe/round11_workpoints.py) · [B/M/C 对照](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round11_workpoints/checkpoint.md)
3. **与定点评分前端协同设计。** Q8 Query 同时驱动 Mean 乘加和 Radius 移位加，Q24 系数在整数归约之后缩放。112 B 与 144 B 使用同边界四头前端完成反压对拍和同库综合，并把实际记录接收间隔和映射频率回填到有限缓冲模型。 [融合评分器](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round9_fused_scorer/report/checkpoint.md) · [同边界前端](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round13_comrad/hardware/README.md)

## 2. 数据通路与实验口径

```mermaid
flowchart LR
    K["Post-RoPE affine32 K"] --> S["S4 生成并写回 P32 的 112 B 摘要"]
    F["离线拟合的 96 维静态掩码"] --> S
    F --> Q["Query 取对应通道"]
    S --> R["Q8/Q24 评分与组内选页"]
    Q --> R
    R --> A["保护页与预算限制确定 K 前缀"]
    A --> KQ["单遍读取 K 并缓存 logits"]
    KQ --> G["64-bin 筛 V 与安全前缀回退"]
    G --> V["组内 V 地址去重后读取并计算 PV"]
```

页摘要在 Post-RoPE K 上计算。对每个保留维，均值记为 $\mu$，半径取相对均值的最大偏离。页分数由 $q^\top\mu$、$0.25\,|q|^\top r$ 和有效 token 数偏置 $\ln n$ 构成，两个点积共享 Attention 缩放。评分贡献统计使用校准 Query 的平均绝对幅值与页内 $|\mu|+0.25r$ 的乘积。各头将页分数归一化，组内按归一化权重之和排序。实际记录由 96 B 编码、两个 FP16 scale 与一个有效长度字节组成，按 16 B 对齐到 112 B。 [摘要与通道统计](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/gqa_probe/compact_summary.py) · [整数评分参考](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/gqa_probe/scorer_int.py)

QK/PV 读取全维 affine32 KV4。分配器先扣除摘要扫描与保护页的字节，再按 0.80 的 V 预留规划可选页。64-bin 生成逐头 V mask，物理读取按 KV 组取并集。触及预算时，回退到可负担的安全 K 前缀，用已缓存 logits 再做 64-bin。首轮已读 K 及其 QK 继续计费。约 2% 的上限衡量 **最终 K 前缀内 V 筛选所丢弃的注意力权重占比**。 [物理预算、读量与回退](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/gqa_probe/summary_decode.py)

- **预算分母**是同状态下 Dense affine32 KV4 的 Attention 读量。摘要、K/V 编码、量化元数据与 burst 对齐均计入。结果同时报告每步和每答案成本，生成长度用来解释两者的差异。 [实验协议](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/docs/round13-workstation.md)
- **对照**包括 Dense KV4、144 B 全维 Mean6+Radius2 参考 A，以及同一门控与预算口径的 INT4 Quest。Quest 对照采用 SPARTA 式算法口径，比较范围是 affine32 KV4 下的选页与 Token 门控。 [Round 13 方法定义](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round13_comrad/checkpoint.md)
- **验收**使用分离的拟合、校准和独立测试，质量按题配对并报告 95% bootstrap 区间。提质门槛为至少 +1 pp、区间下界大于零、每步读量增加至多 1% 且零超限。保质省读门槛为区间下界至少 −1 pp、每步少读至少 5%、主算术计数下降且零超限。主算术计数由融合通道更新、QK 和 PV 构成。 [冻结门槛](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/gqa_probe/round13_comrad.py) · [分项成本](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round13_comrad/cross_panel_quality_cost.csv)

## 3. 当前结果

§3.1–3.4 使用浮点 Attention 后端比较摘要、预算和门控策略。§3.5–3.6 单独报告后端定点化的校准和独立验收。

### 3.1 5% 主比较

各行来自各自的 64 条独立 Multi-Value 提示，统计量为官方分。最后两列为 M 相对同批 INT4 Quest 的配对改善。

| 模型／上下文 | Dense KV4 | INT4 Quest | 144 B A | 112 B M | M − Quest，95% 区间 | M 每步读量变化 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B／64K | 98.83% | 84.38% | 92.58% | **91.80%** | **+7.42 pp** [+2.73, +11.72] | **−8.94%** |
| Llama-3.1-8B／32K | 99.61% | 48.83% | 67.58% | **74.61%** | **+25.78 pp** [+16.80, +34.77] | **−6.81%** |
| Llama-3.1-8B／64K | 95.31% | 54.69% | 67.97% | **71.09%** | **+16.41 pp** [+9.38, +23.44] | **−9.45%** |

M 相对全维 A 的提升取决于模型和样本。Llama 32K 提高 **7.03 pp**，区间 **[+2.73, +12.11] pp**，每步少读 **8.29%**。Llama 64K 和 Qwen3 64K 分别少读 **11.71%**，但两批样本的质量区间下界分别为 **−1.95 pp** 和 **−2.73 pp**，均低于 −1 pp 非劣门槛。 [Qwen3 配对结果](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round13_comrad/qwen3_64k_multivalue/test/paired.json) · [Llama 32K 配对](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round13_llama_budgets/32k/test/paired.json) · [Llama 64K 配对](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round13_llama_budgets/64k/test/paired.json)

### 3.2 Qwen3 的提质档与省读档

Round 11 用统一的 0.80 V 预留验证了省出的带宽有两种用法。每行比较同批提示，读量和主算术变化均相对 A。

| 上下文／工作点 | 独立提示 | A → 候选官方分 | 分差，95% 配对区间 | 每步读量 | 主算术计数 |
|---|---:|---:|---:|---:|---:|
| 32K／B 限 K | 128 | 89.26% → 90.63% | +1.37 pp [−0.39, +3.12] | −14.45% | −12.99% |
| 32K／M 加 4 页 | 128 | 89.26% → 91.99% | +2.73 pp [+1.17, +4.49] | −8.70% | −5.62% |
| 64K／M 加 4 页 | 64 | 88.67% → 92.19% | +3.52 pp [+0.78, +6.25] | −11.75% | −9.63% |

32K B 通过非劣验收。M 将部分摘要节省换成额外 K，QK/PV 增加的同时主算术计数仍下降。Qwen3 64K 两批均少读约 11.7%，M 的官方分分别为 92.19% 和 91.80%，相对 A 的配对分差分别为 +3.52 pp 和 −0.78 pp。论文并列报告两批及各自区间。如需合并为 128 题的补充结果，先核对样本无重叠及运行口径一致，再按批次分层对提示配对重采样。Round 13 的 Quest 结果使用其已配对的 64 题。 [Round 11 端到端工作点](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round11_workpoints/checkpoint.md) · [Round 13 新独立批次](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round13_comrad/qwen3_64k_multivalue/test/paired.json)

### 3.3 Llama 预算曲线

三个预算均已有同批 **INT4 Quest、144 B A、112 B M** 数据。每格为官方分／每解码步物理读量。同一长度的三个预算使用同一批提示和同一份 CoMRAD 掩码。

| 上下文 | 预算 | INT4 Quest | 144 B A | 112 B M |
|---|---:|---:|---:|---:|
| 32K | 5% | 48.83%／55.55 MB | 67.58%／56.45 MB | 74.61%／51.77 MB |
| 32K | 7% | 79.30%／72.92 MB | 88.28%／75.46 MB | 89.45%／70.73 MB |
| 32K | 10% | 92.19%／99.98 MB | 94.53%／103.97 MB | 94.14%／99.32 MB |
| 64K | 5% | 54.69%／111.12 MB | 67.97%／113.96 MB | 71.09%／100.61 MB |
| 64K | 7% | 82.03%／146.64 MB | 80.47%／152.24 MB | 82.81%／139.27 MB |
| 64K | 10% | 88.67%／201.55 MB | 90.23%／210.65 MB | 89.84%／197.45 MB |

5% 升至 7% 时，M 在 32K、64K 分别提高 **14.84 pp** 和 **11.72 pp**。64K 从 7% 到 10% 再提高 **7.03 pp**，配对区间 **[+3.52, +10.94] pp**。10% 时两种长度的 M 均距 Dense KV4 **5.47 pp**。两长度各 16 题 Dense 校准中 BF16 与 KV4 均为 100%。六档独立测试合计 **11,995,904 个稀疏组步零超限**。 [逐预算成本](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round13_llama_budgets/quality_cost.csv) · [验收复算](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round13_llama_budgets/reproduction/accept-llama-matrix.log)

### 3.4 跨任务与模型适用范围

| Qwen3 独立面板，各 64 题 | Dense KV4 | INT4 Quest | 144 B A | 112 B M | M 相对 A 每步读量 |
|---|---:|---:|---:|---:|---:|
| 32K FWE 词频提取 | 91.15% | 89.06% | 89.58% | **90.10%** | **−8.73%** |
| LongBench v2，16K–32K | 31.25% | 34.38% | 32.81% | **32.81%** | **−7.68%** |

两项均通过 M 相对 A 的保质省读门槛。LongBench v2 的 M 与 A 逐题同分，保留 Dense KV4 答对的 **20/20** 题。两项相对 Quest 的质量优势均未建立。Round 13 主队列的四个独立面板合计 **9,274,080 个稀疏组步零超限**，其中包含 Qwen2.5 的量化失效面板。 [跨面板汇总与验收](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round13_comrad/checkpoint.md)

**Qwen2.5-7B 是当前量化配置的边界。** 32K Multi-Value 16 题中，Dense BF16 为 **93.75%**，Dense affine32 KV4 为 **0%**。K4 隔离复测复现崩塌，缩短 K 分组至 16 维也未恢复。保留 32 维分组、改为 K8/V4 后，原 16 条 Multi-Value 和新 4 条 FWE 校准样本均与 BF16 逐题同分。当前 5% 跨家族主张采用 Qwen3 与 Llama，Qwen2.5 的混合精度后续需要独立核算 K 页和预算。 [Qwen2.5 诊断](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round13_comrad/qwen25_diagnostic/README.md)

### 3.5 定点 Attention 闭环校准

Round 14 在 A800 上用 **52 条校准提示**运行 112 B M 的浮点后端参考和两条定点候选。三条路线共享冻结掩码、5% 物理读上限、0.80 V 预留及 M 配额。定点候选接入 Light-A1 页评分归一化、INT8 Query 与 affine32 K4 的整数 QK、定点 logits 和 64-bin，以及带 V scale/ZP 的 PV。稠密 prefill 和模型投影沿用 BF16。 [Round 14 报告](https://github.com/JesterZwd/Sparse_attention/blob/99799861517860677c160b361a519b4e9053d4d6/results/round14_fixed_backend/README.md) · [定点参考实现](https://github.com/JesterZwd/Sparse_attention/blob/99799861517860677c160b361a519b4e9053d4d6/results/round14_fixed_backend/reproduction/fixed_backend.py)

论文定点校准主表采用 PV16，与原始 280 个归档向量同档。PV32 + UINT16 的补正和独立证据见 §3.6。当前外存读 RTL 默认使用 PV32。

| 校准面板 | 指数表档位 | 提示数 | 浮点后端 M | UINT8 Block-Max | UINT16 |
|---|---|---:|---:|---:|---:|
| Qwen3 32K FWE | PV16 / A1 16 | 8 | 91.67% | 91.67%（0.00 pp） | 91.67%（0.00 pp） |
| Qwen3 32K Multi-Value | PV16 / A1 16 | 16 | 92.19% | 93.75%（+1.56 pp） | 95.31%（+3.13 pp） |
| Qwen3 64K Multi-Value | PV16 / A1 16 | 12 | 95.83% | 93.75%（−2.08 pp） | 93.75%（−2.08 pp） |
| Llama 3.1 32K Multi-Value | PV16 / A1 16 | 16 | 79.69% | 75.00%（−4.69 pp） | 82.81%（+3.13 pp） |

两条路线编码的都是 PV 使用的 **softmax 归一化前指数权重 P**，PV 累加后再除以权重和。UINT8 为每个头、每个页单独取最大值定标，UINT16 在每个头内使用跨页统一尺度。校准同时改变了位宽与缩放方式。八个定点配置合计 **1,259,232 个组步**，物理读量零超限，logits 零饱和。使用 16 项 PV 指数表时，两档在 Qwen3 64K 上均低于 **−2 pp** 校准门槛。Llama 32K 的原 UINT16 分差区间为 **[−4.69, +10.94] pp**。 [校准分数、配对区间与成本](https://github.com/JesterZwd/Sparse_attention/blob/99799861517860677c160b361a519b4e9053d4d6/results/round14_fixed_backend/calibration_summary.csv)

在原 12 条 Qwen3 64K 校准提示上，PV 指数表增至 32 项后，UINT16 总命中从 **45/48 恢复到 46/48**，与浮点参考相同。固定 logits、掩码和 V 时，PV 输出的相对 L2 误差中位数从 0.314% 降至 0.181%。单独加密 A1 指数表也能恢复这批题的总分。后续独立验收采用 **原 A1 配置 + PV32 + UINT16**，沿用既有选页、门控和 P 编码。 [64K 掉分诊断](../comrad_hw/evidence/fixedpoint_64k_calibration.json) · [RTL 综合配置](comrad-hardware-design.md#96-时钟域与综合)

### 3.6 Qwen3 64K 定点独立验收

在 Round 13 冻结的 **64 条 Multi-Value 独立提示**上运行 PV32 + UINT16，以通过哈希和逐题账本核验的同批 112 B M 浮点结果为基线。验收要求配对 95% 区间下界至少 **−2 pp**，且组步零超限。原 12 条调参提示的结果见 §3.5。 [冻结协议](../comrad_hw/evidence/independent_protocol.json)

| 同批 Qwen3 64K，5% 上限 | 官方分 | 全部命中 | MB／解码步 | GB／答案 | 组步超限 |
|---|---:|---:|---:|---:|---:|
| 112 B M 浮点后端 | 91.80% | 44/64 | 113.01 | 5.513 | 0 / 899,136 |
| 112 B M 定点后端，PV32 + UINT16 | **93.75%** | **48/64** | 113.18 | 5.491 | 0 / 894,240 |

官方分差为 **+1.95 pp**，95% 配对区间 **[−0.39, +4.30] pp**，7 胜、55 平、2 负。区间跨零，下界满足预设非劣门槛。定点路线每步读量增加 **0.15%**，平均生成长度由 49.78 降到 49.52 token，每答案读量减少 **0.40%**。此项定点质量证据覆盖 Qwen3 64K Multi-Value，其他登记面板留待需要扩展结论时执行。 [配对报告与逐题归档](../comrad_hw/evidence/fixedpoint_64k_paired.json)

## 4. 采用的配置

采用 96 维／112 B 的 Mean–Radius 摘要。80 维／96 B 的 32K 独立测试虽然再省 7.99% 读量，质量区间下界为 −2.15 pp，未满足原 −1 pp 门槛。64K 校准下降 2.08 pp。后端目标配置为 PV32 UINT16，前端页评分和门控保持各自的定点近似。 [宽度消融收据](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round12_frontend/checkpoint.md)

## 5. 硬件进展与证据层级

### 5.1 前端 RTL 与同库映射

两路前端共用 **512 B 接收 FIFO、每拍双发系数、四头合组、同宽尾部乘加**。已完成实记录与合成输入的分数、标签和多 Query 对拍，覆盖随机停顿与长输出反压。同 Nangate45 约束下的 4 槽／3 结果信用配置如下。 [前端配置和验证](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round13_comrad/hardware/README.md)

| 前端 | 持续接页间隔 | 映射临界周期 | 服务时间 | 映射面积 |
|---|---:|---:|---:|---:|
| 144 B A | 8.0 拍／记录 | 1.751 ns | 14.009 ns／记录 | 274,710 µm² |
| 112 B M | 6.5 拍／记录 | 1.745 ns | 11.345 ns／记录 | 248,653 µm² |
| M 相对 A | — | — | **−19.02%** | **−9.49%** |

上述时序为布线前 STA，两种映射均未达到 **1.25 ns** 目标。Round 9 单独的融合评分核在同吞吐下比双串行 Mean–Radius 的面积少 **30.60%**，门级切换计数少 **20.35%**。该核相对 Quest 小核面积多 **48.44%**。这两组比较对应不同模块边界。 [前端映射表](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round13_comrad/hardware/mapped_frontends.csv) · [评分小核对照](https://github.com/JesterZwd/Sparse_attention/blob/8f0ca65e121b087a1d0ebd98332a45ae75ddfe28/results/round9_fused_scorer/report/checkpoint.md)

### 5.2 整引擎 RTL 与 LPDDR5

`r14_engine_top` 包含评分、页配额、整数 QK、门控、稀疏 PV、尾页摘要生成和 32 B 读写端口。32 在途、8 槽 V 预取的定向联仿覆盖满 64K 及预算回退，每组 512 项 Q12 与参考对拍。S4 输出的记录和写掩码也已逐字节对拍。 [完整硬件验证](comrad-hardware-design.md#102-当前回归结果)

共享配置的两个 1024×86 位 SRAM 共 **21.50 KiB**。加入 S4 工作存储和 K 双缓冲后为 **30.94 KiB**。独立页评分 SRAM 增加 **12.25 KiB**，拆分配置通过了顺序组步联仿。 [存储账本](comrad-hardware-design.md#91-缓冲)

Qwen3 32K 和 64K 各以三个完整步进行混合读写回放。64K 的 112 B 配置串行组为 **18.108 ms/步**，同层扫描提前发起时为 **13.808 ms/步**。生产顶层的跨组启动仍待接入。 [层边界回放收据](../comrad_hw/evidence/lpddr5_replay_summary.json)

## 6. 下一阶段

28 nm 综合使用 PV32 UINT16、32 在途、8 槽 V 预取及共享 SRAM。112 B M 与 144 B 全维 A 通过同一个整引擎顶层的 `SUMMARY_CHANNELS` 参数分别展开。工艺库、SRAM 宏、目标约束和后续物理验证以目标机为准。Llama 32K 的独立定点验收沿用登记的 64 条样本。 [28 nm 综合交接](../comrad_hw/README.md) · [独立面板协议](../comrad_hw/evidence/independent_protocol.json)

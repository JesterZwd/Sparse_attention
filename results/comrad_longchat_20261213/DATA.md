# 数据字典与复算

## 不依赖模型的复核

在仓库根目录执行以下命令。需要 Python 3.10 或更新版本，仅使用标准库。

```bash
python -B results/comrad_longchat_20261213/verify.py
```

脚本按 [SHA256SUMS](SHA256SUMS) 校验发布文件，检查校准与测试题不重叠、各预算可行性、方法配对、输出长度、逐题分数均值、早停与重复、诊断干预的一致性。它还根据真实生成步数重建 Dense 物理字节数及各组预算之和，核对 K、V、摘要和索引读量，最后在内存重建 [quality_cost.csv](data/quality_cost.csv) 并逐字节比较。维护归档时可使用 `--write-summary` 只更新派生表，再单独更新校验清单。

预期通过的规模为 48 道题、455 行 GPU KV4、96 行 BF16、225 行 CPU 自然生成、18 个跨任务异常组合和 112 行质量与读量汇总。只发布数值、公开数据集标识符和校验摘要。公开副本可重算分数统计，无法由这些数据重新判读答案文本或逐事务回放。逐题文本计分、源运行器检查和逐组预算断言在原环境执行。

## 如何配对

以 `id` 连接 LongBench 题目，按设备、预算、方法及题目集合分组。预算值 5、7、10 表示百分数。每题所有参考答案取最高分，Qasper 与 HotpotQA 用 QA F1，GovReport 用 ROUGE-L。所有分数均为 0 至 100，汇总在求平均后舍入。空字段表示未记录或不适用，不能直接当成零分。

- [panel.csv](data/panel.csv) 保存 48 道冻结题的原始 ID、任务、顺序、prompt token 数与预留输出上限。模型、数据、代码和校准掩码的版本信息在 [protocol.json](data/protocol.json)。LongChat 原生位置配置为 4,096，使用 8 倍线性 RoPE。面板使用冻结的 3090 限长设置。
- [feasibility.csv](data/feasibility.csv) 每题每档一行，共 144 行。先检查完整预留区间内每步能否容纳 144 B 参照计划的摘要与保护页。失败时记录首个失败步的必需字节和上限。通过时 `first_*` 记录首个稀疏步的 112 B M 方案。首步历史长度为 prompt 加 1。P32，固定前 32 个和最近 128 个 token 所触及的页。`first_extra_K` 为首选总页数扣除保护页，`first_safe_extra` 为安全回退前缀的可选页数。
- [GPU 5%](data/gpu_kv4_5pct.csv)、[7%](data/gpu_kv4_7pct.csv)、[10%](data/gpu_kv4_10pct.csv) 的 `dense_kv4`、`comrad_refresh`、`comrad_reuse2`、`comrad_reuse4` 共用 CoMRAD 可行集。`snapkv_kv4` 只出现在联合可行集。每两步或四步刷新时，复用步重评 128 页短名单。`shortlist_reuse_groups` 记录实际复用次数。
- [CPU 自然生成](data/cpu_generations.csv) 中 `dense` 为同题参照，`M` 为 112 B 每步刷新，`A` 为 144 B 全维内部对照，`quest` 和 `twilight` 为同预算适配，`snap` 为辅助裁剪。其余三个诊断方法见 [验证设计](README.md#验证设计)。Dense 在每个适用预算下重复登记同一条参照，不能加算为独立样本。`first_match`、`first_two_match`、`sequence_match` 记录与 3090 的一致性，后两项只针对已有同名参照的方法。输入与原回执摘要见 [cpu_input_hashes.csv](data/cpu_input_hashes.csv)。
- [汇总表](data/quality_cost.csv) 中 `all` 为 GPU 各档可行题，`paired_snap` 为其与 SnapKV 的交集。`qasper_10_on_7` 按 7% ID 子集重算 CPU 10% 结果。`qasper_10_omit_discovery_case` 排除首个用于探索的例子。原始配对、配对区间及跨任务汇总分别在 [paired_audit.json](data/paired_audit.json)、[verified_summary.json](data/verified_summary.json) 和 [verified_cross.json](data/verified_cross.json)。
- [BF16 数据](data/bf16_reference.csv) 与 KV4 表分开使用，显存字段为字节，时间字段为秒。只使用修正了历史绝对位置的 SnapKV 结果。[冒烟与试跑校验](data/smoke_and_pilot_checks.csv) 区分 smoke 与 pilot，冒烟题不加入主表。

## 字节与输出长度

每个 decode 步有 32 层 × 32 个 KV 组。`steps` 等于生成序列长度减一，首 token 已来自预填充。`content_tokens` 排除末尾 EOS。`immediate_eos` 表示第二个 token 为 EOS，`extra_eos` 只统计同题 Dense 在此步未结束的情形。`echo` 表示第二个 token 重复首 token，`single_token_loop` 表示整段输出重复同一个 token。两者应分开使用。

`read` 为整次解码的物理读字节数，包含摘要、索引、K、V。`dense` 是沿该方法自身步数构造的 Dense KV4 参照。`cap` 为各步各组上限之和，每组先向下取整。`groups` 为 KV 组步数，`over` 为最终超限数。`pre_cap_over_budget_group_steps` 表示 Twilight 截取前可能超限的组步，不能与最终超限数混用。`fallback_group_steps` 为预算安全前缀回退次数。单次预填充和摘要写入等字段另列，未合并进 decode 读量。

每个 token 每个 K 或 V 的编码部分 64 B，尺度和零点分别为 8 B 和 4 B，两个元数据平面分别按 32 B 对齐。每个完整页有 32 个 token，因此 Dense 可直接对历史长度按两个平面计算对齐。汇总表的 `read_pct` 等于所有题总读量除以对应总 Dense 字节数再乘 100。`MB_per_step` 用总读量除以总解码步数，`MB_per_answer` 用总读量除以题数。1 MB 等于 1,000,000 B。

## 单步诊断与短重放

[首步 7%](data/cpu_locked_7pct.csv) 与 [首步 10%](data/cpu_locked_10pct.csv) 固定归档首 token，逐步观察第二个 token 的 EOS 概率、与最佳非 EOS 的 logit 差、排名及是否与 Dense 一致。完整生成得分只取自然生成表。

- `M`、`fullV`、`no_fallback` 分别为原路径、首选 K 对应的完整 V、禁用回退。`oracle` 按真实注意力质量排名，`oracle_fullV` 另读完整 V。`plus8` 放宽 8 页，`allK_gate` 保留所有 K 并使用门控，`true_denom` 用全量 softmax 分母并将未读 V 当零。
- `dense0`、`dense1`、`dense01` 分别只将第 0、1、前两层换成 Dense。`denom01` 只改前两层的分母。`top_plain01`、`top_scale01`、`keep_scale01` 对应正文三种干预。诊断表中的读量仅计模拟路径，不含为求真实注意力而额外访问的完整 KV。
- `K_mass`、`final_mass` 为候选和最终保留项在本层当前查询完整注意力中的占比，范围 0 至 1。`available_oracle_mass` 在当前查询和同页数下按真实注意力质量选页。`lost_V_and_fallback` 是 K 覆盖与最终覆盖的差。`K_mass_L0` 至 `L3` 为最前四层的头均值。
- [跨任务短重放](data/cross_locked.csv) 按原先早停或重复的失败类型选样，`prefix_*` 只对做了至多 6 个 token 重放的对照填写。它没有完整回答得分。[截短对照](data/length_controls.csv) 保留 Dense 前缀并重算分数。`remaining` 是截短后 Dense 减 M 的分差，`repeat4` 字段为重复四元组占比。
- 首例的 [干预](data/discovery_controls.csv)、[逐层](data/discovery_layers.csv)、[逐头](data/discovery_heads.csv) 与 [连续解码](data/continuation.csv) 是额外诊断。连续解码观察最多 8 个 token，`forced` 只记录是否强制替换了贪心选择。不能当作自然生成计分。

## 在原实验环境复跑

[scripts](scripts/) 保存本轮诊断程序及测试。完整运行需要原 LongChat 工作站实验包、清单中对应的本地权重与冻结输入、原始逐题回执及通道掩码、上游 LongBench 评分器和 KV4 适配器。公共归档没有分发这些资产。工作站使用 Python 3.11、PyTorch 2.5.1+cu124、Transformers 4.51.3。将脚本目录的内容放到原实验包根目录下的 `ops/comrad_drop/`，从实验包根目录运行以下命令。

```bash
bash ops/comrad_drop/reproduce.sh cpu qasper_replica
```

该入口先运行三组测试，再跑完整 CPU 生成和短重放，写入独立标签。GPU 使用不同标签，注意不同 SDPA 内核可能改变生成轨迹。原面板审计使用 [audit_pairs.py](scripts/audit_pairs.py) 和 [length_controls.py](scripts/length_controls.py)。首例分层消融与短前缀对照另见 [prepare_probe.py](scripts/prepare_probe.py) 及 [continuation_control.py](scripts/continuation_control.py)。只加载可信的本地生成缓存。

[export_public.py](scripts/export_public.py) 在原工作站上读取已完成的 `qasper_pilot_cpu`、`cross_cpu` 和额外诊断，按字段白名单生成发布数据。它默认指向本次原始结果目录。用于新标签时应显式切换输入路径。派生的 `quality_cost.csv` 由 [verify.py](verify.py) 生成。

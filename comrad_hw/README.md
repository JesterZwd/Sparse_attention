# CoMRAD 28 nm 综合交接

整引擎入口为 `r14_engine_top`，SystemVerilog 文件表为 `rtl.f`。文件路径以本目录为基准。RTL 快照包含评分前端、定点注意力后端、尾页摘要生成及外存 burst 接口。

## 配置

| 参数 | 首轮配置 | 说明 |
|---|---:|---|
| `SUMMARY_CHANNELS` | 96 或 128 | 96 对应 112 B CoMRAD M。128 对应 144 B 全维 Mean–Radius A |
| `PV_EXP_FRAC_BITS` | 5 | 32 项 PV 指数表 |
| `PV_ENABLE_UINT8` | 0 | UINT16 专用，运行时 `bits16` 接 1 |
| `READ_WINDOW` | 32 | 外存读请求窗口 |
| `V_PREFETCH_DEPTH` | 8 | V token 预取八槽 |
| `EARLY_SUMMARY_SCAN` | 1 | 允许扫描未与尾页写回重叠的摘要 |
| `TAIL_STATE_IO` | 0 | 沿用定向联仿配置。需片外状态收发时另建开启该接口的配置 |
| `A1_DEDICATED_SRAM` | 0 | 共用 SRAM。独立 A1 宏的拓扑对照设为 1 |

按目标工具读取 `rtl.f`，展开上述参数并指定目标 Liberty、工艺角、时钟和 I/O 约束。两套综合均以 `r14_engine_top` 为顶层。评分前端、摘要生成及写回、读取地址和页配额随 `SUMMARY_CHANNELS` 展开。112 B 按 96 个保留通道及 `min(C112, A144+4)` 配额运行，144 B 使用全部 128 个通道及自身的 `A144` 配额。两套配置均保留 5% 物理上限、0.80 V 预留、保护页及安全前缀回退。QK、门控、PV 和接口配置共用。

在本目录执行下列命令可检查展开。目标综合工具读取同一份 `rtl.f`，并按表设置 elaboration 参数。

```sh
yosys -m slang -s elaborate.ys       # 112 B M, SUMMARY_CHANNELS=96
yosys -m slang -s elaborate_144.ys   # 144 B A, SUMMARY_CHANNELS=128
```

## SRAM 宏绑定

整引擎展开使用 `R14_ENGINE_SRAM_BLACKBOX`。此宏为每种几何生成独立的固定端口黑盒 `r14_sram_1rw_<深度>x<位宽>`，避免展开时混用不同银行的端口宽度。正式综合在这些黑盒处绑定目标工艺的 1RW 宏或适配封装，并加载对应 Liberty。接口为同步单口。时钟上升沿在 `en=1` 时执行一次读或写，读结果在该沿后更新，写入或空闲时保持上一次读值。宏接口若有极性、行宽、深度或保持行为差异，按此契约封装。

两种宽度均例化两个 1024×86 位共享银行。112 B 的尾页 SRAM 为 96×235 和 96×165 位，共享配置含 K 双缓冲为 30.94 KiB。144 B 的尾页 SRAM 为 128×235 和 128×165 位，同边界为 32.50 KiB。若打开 `TAIL_STATE_IO`，完整尾页状态分别为 96 或 128 行，每行 64 位。独立 A1 再加一个 2048×49 位银行。RTL 实例路径、综合黑盒类型及逻辑容量见 `sram_geometry.json`。K 双缓冲另计。LPDDR5 控制器、PHY 与生产级跨组启动在本顶层的测量边界之外。

`scripts/synth_r14.py` 是既有 Nangate45 单模块对照脚本，用于复算历史映射。其驱动单元和时序环境按旧库配置。28 nm 标准单元库、宏网表、Liberty、LEF、最终 SDC 和综合结果由目标机提供。

## 校验

在 Linux 可运行 `sha256sum -c SHA256SUMS`。`rtl.sha256` 以及 `uint16_full_64k.log`、`uint16_fallback.log` 对应 [既有 112 B 联仿快照](https://github.com/JesterZwd/Sparse_attention/tree/577feffaa85e2b1256f8a28e735a1fd1121ed719/comrad_hw)。当前包的文件哈希以 `SHA256SUMS` 为准。

定向仿真从 S4 尾页写回跑到 PV 输出。144 B 覆盖 65,536 token 奇数尾页与 65,473 token 偶数尾页，112 B 保留一个部分尾页回归。用例检查记录字节、四／五个掩码写 burst、尾页写后读栅栏、摘要扫描计数、初选配额、物理读账本及每组 512 项 Q12 输出。外存使用有反压的有序响应模型。

| 配置 | 历史 token | 摘要读 burst | 初选 K 页 | 最终 V 页 | 总读 burst | Q12 对拍 |
|---|---:|---:|---:|---:|---:|---:|
| 144 B A | 65,536 | 9,216 | 45 | 38 | 15,524 | 512/512 |
| 144 B A | 65,473 | 9,212 | 46 | 39 | 15,528 | 512/512 |
| 112 B M | 32,737 | 3,584 | 27 | 27 | 7,544 | 512/512 |

复跑命令适用于安装了 Verilator 和 C++ 工具链的环境。

```sh
set -e
for top in tb_summary_width tb_summary_width_112; do
  verilator --binary --timing -Wno-fatal -j 4 --top-module "$top" \
    --Mdir "obj_$top" -f rtl.f sim/tb_summary_width.sv
  "./obj_$top/V$top"
done
```

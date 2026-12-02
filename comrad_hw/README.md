# CoMRAD 28 nm 综合交接

整引擎入口为 `r14_engine_top`，SystemVerilog 文件表为 `rtl.f`。文件路径以本目录为基准。RTL 快照包含评分前端、定点注意力后端、尾页摘要生成及外存 burst 接口。

## 配置

| 参数 | 首轮配置 | 说明 |
|---|---:|---|
| `PV_EXP_FRAC_BITS` | 5 | 32 项 PV 指数表 |
| `PV_ENABLE_UINT8` | 0 | UINT16 专用，运行时 `bits16` 接 1 |
| `READ_WINDOW` | 32 | 外存读请求窗口 |
| `V_PREFETCH_DEPTH` | 8 | V token 预取八槽 |
| `EARLY_SUMMARY_SCAN` | 1 | 允许扫描未与尾页写回重叠的摘要 |
| `TAIL_STATE_IO` | 0 | 沿用定向联仿配置。需片外状态收发时另建开启该接口的配置 |
| `A1_DEDICATED_SRAM` | 0 | 共用 SRAM。独立 A1 宏的拓扑对照设为 1 |

按目标工具读取 `rtl.f`，展开上述参数并指定目标 Liberty、工艺角、时钟和 I/O 约束。若只检查展开，可在支持 Slang 的 Yosys 上运行 `yosys -m slang -s elaborate.ys`。

## SRAM 宏绑定

`R14_SRAM_BLACKBOX` 用于保持宏边界。正式综合须用目标工艺的 1RW 宏实现 `r14_sram_1p`，并加载对应 Liberty。接口为同步单口。时钟上升沿在 `en=1` 时执行一次读或写，读结果在该沿后更新，写入或空闲时保持上一次读值。宏接口若有极性、行宽、深度或保持行为差异，按此契约封装。

默认配置例化两个 1024×86 位银行和两个尾页 SRAM，容量分别为 96×235 与 96×165 位。独立 A1 再加一个 2048×49 位银行。实例路径及逻辑容量见 `sram_geometry.json`。K 双缓冲另计。LPDDR5 控制器、PHY 与生产级跨组启动在本顶层的测量边界之外。

`scripts/synth_r14.py` 是既有 Nangate45 单模块对照脚本，用于复算历史映射。其驱动单元和时序环境按旧库配置。28 nm 标准单元库、宏网表、Liberty、LEF、最终 SDC 和综合结果由目标机提供。

## 校验

在 Linux 可运行 `sha256sum -c SHA256SUMS`。`rtl.sha256` 保留现有 Verilator/LPDDR5 联仿所用 RTL 的文件哈希，`uint16_full_64k.log` 与 `uint16_fallback.log` 是该快照的既有定向联仿收据。

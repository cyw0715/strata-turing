# Strata SM75 split 上游贡献进度

2026-12-06 复测已确认解码净收益，默认路径对照进度见 [续验记录](VALIDATION_20261206.md)。

更新于 2026-12-05 16:28（北京时间）。开发已按用户要求暂停，详细信息见 [HANDOFF.md](HANDOFF.md)。验收基线为 Strata 0.2.22，提交 `c2347740`。双卡为两张 22 GiB RTX 2080 Ti，NVLink 互联，功耗上限各 280 W，主机 32 GiB RAM。当前目标是保留实测有收益的可选改动，prefill 至少达到原版的 95%。

## 三个 PR

| 工作项 | 当前代码 | 审阅与验证状态 |
| --- | --- | --- |
| PR1 通信 | 独立候选 `068c40eb` | 上游已有 NCCL 和 peer 的相近改动，已向维护者询问提交基线。等范围回复。 [范围讨论](https://github.com/Niko1221/Strata/issues/7224#issuecomment-7315354315) |
| PR2 内存 | [fork 分支](https://github.com/cyw0715/strata-turing/tree/codex/sm75-split-memory)，`50455c5d` | 代码验收修订为 `bb9fbb1b`。CUDA 开关两侧、no-peer 符号、split CPU、gfx1201 HIP 编译均通过。Ubuntu 24.04 的 `py-tests` 为 4,630 通过、91 跳过，`py-tools` 为 1,974 通过、19 跳过。 |
| PR3 计算 | [fork 分支](https://github.com/cyw0715/strata-turing/tree/codex/sm75-split-compute)，`bc635b09` | 代码验收修订为 `bddafe0c`。CPU、split、双卡数值与 sanitizer 已通过。独立 CUDA 与 HIP 在队列中，`py-serve` 超时需重跑。 |

PR2 和 PR3 的提交已推到 fork，后续验收仍在本地进行，尚无这两个上游 PR。PR3 已撤出与 [上游 #7756](https://github.com/Niko1221/Strata/pull/7756) 重叠的 GDN prompt 实现。实验 HC 和 gate/up 权重对复用未达到可重复收益，也已排除。Top64 的 [#7217](https://github.com/Niko1221/Strata/pull/7217) 单独审阅。

## 32K 输入、4K 输出两轮

下表是同一天、同一对 GPU 的 65,536 context 结果。split 各组使用同一完整模型、合并验收树 `fbec2f8b` 和 host exchange。输入 32,768 token，输出 4,096 token，缓存复用为零。原版层切分使用相同权重与目标采样参数，两种引擎的 MTP 配置不同。第二轮反转了测试顺序。

| 配置 | Prefill 第 1 / 2 轮（tok/s） | Decode 第 1 / 2 轮（tok/s） |
| --- | ---: | ---: |
| 0.2.22 原版层切分 | 1,999.06 / 1,993.30 | 76.42 / 77.79 |
| Split 对照，关闭缓存借用和计算开关 | 2,057.79 / 2,054.34 | 49.97 / 49.65 |
| 开启闲置 staging 和 KV 借用 | 2,055.99 / 2,048.14 | 73.73 / 73.23 |
| 再打开 PR3 的 decode 内核 | 2,053.51 / 2,052.54 | 74.48 / 74.66 |
| 再启用另一个专家布置 profile | 2,060.36 / 2,065.01 | 74.69 / 74.83 |

- PR2 的借用两轮解码均提升 **47.5%**，生成 token 和 draft 统计一致。合并树打开 PR3 内核后再提升 **1.0% / 2.0%**，生成轨迹和 MTP 接受数随之变化。
- 最佳 split 相对原版层切分的 prefill 为 **103.1% / 103.6%**，decode 低 **2.3% / 3.8%**。专家 profile 通过已有参数启用。
- 双卡最终硬件窗口通过 15 项直接执行、12 项 memcheck、5 项 synccheck、5 项 racecheck。较早的真实模型归还实验中，各卡用过并归还 750 个 staging/KV 槽，KV-only 为各卡 170 个。

逐次数据与设置见 [整模型原始记录](checks-20261205/fbec2f8b-32k4k.json) 和 [数值与 sanitizer 记录](checks-20261205/bddafe0c-numerics.json)。

## 提交前待解决

1. 两轮整模型和最终数值、sanitizer 均已跑完。原 vLLM 容器已恢复，健康与文本生成检查通过。
2. 收齐两个独立分支的 CUDA、HIP、split 和 Python 验收日志。AMD 实卡执行留为未测试。
3. 修正启动说明。0.2.22 的普通 `strata launch --split-engine on` 仍会因本地混合 IQ2 格式和内存计划拒绝该配置。实测使用显式指定的自编译 split 引擎。原版 split 无法载入同一套权重，无法在这台机器证明开关关闭时的全模型 token、内存计划和速度一致。
4. 已在 #7224 请求维护者确认能否先审 PR2 草案，以及是否可用他们的 SM86 双卡补默认路径对照。等待回复。 [已发送的范围确认](https://github.com/Niko1221/Strata/issues/7224#issuecomment-7434761330)

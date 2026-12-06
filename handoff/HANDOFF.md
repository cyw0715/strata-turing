# Strata SM75 split 引擎交接

2026-12-06 复测已确认解码净收益，默认路径对照进度见 [续验记录](VALIDATION_20261206.md)。

**2026-12-05 16:28 北京时间。开发已暂停。** 两轮完整模型和最终 CUDA 数值检查已结束，原 vLLM 容器已恢复并通过健康与文本生成验证。已经启动的独立编译和 Python 检查仍在运行。接手后先查看已有日志，以免启动重复任务。本文中的发布状态指用户的 GitHub fork。

## 1. 目标与限制

- 以 Strata 0.2.22 `c234774038d1c9249cb33637d27b895d47b39786` 为开发和测量基线，给双卡 Turing `strata-split` 补齐内存与计算能力。开发机为 Linux、两张 22 GiB RTX 2080 Ti、NVLink、32 GiB RAM，远程别名 `home`。
- 当前验收目标是保留可重复获得正收益的改动，32,768 输入、4,096 输出，prefill 至少达到原版层切分的 95%。解码无需提高 50%。用户允许微小舍入差异及生成文本变化，要求保留权重精度、正确采样及数值验证。
- 保持默认选择和默认采样。MTP row-cost、proposal-probability 调整以及单独的 Top64 工作不属于这两个 PR。上游讨论要求将通信、内存、计算拆开，每份 PR 用准确修订提供 CUDA 开关两侧、split、CPU、Python、数值、sanitizer、HIP 编译和同日吞吐证据。
- 当前测试使用 IQ3_XXS 混合 pack。用户试过 IQ3_S 方案后选择回到 XXS。IQ3_S 的路由专家已估到约 48.82 GiB，超过双卡总显存，原版 host cache 的主存需求也超出本机。

## 2. Git 与上游审阅

| 项目 | Fork 分支 | 修订与状态 |
| --- | --- | --- |
| PR1 通信 | [codex/sm75-split-transport](https://github.com/cyw0715/strata-turing/tree/codex/sm75-split-transport) | 候选 `068c40eb`。上游尚未创建这份 PR。 |
| PR2 内存 | [codex/sm75-split-memory](https://github.com/cyw0715/strata-turing/tree/codex/sm75-split-memory) | `50455c5d26636f6b6b06c2241bae4da1053c6028`。代码验收修订 `bb9fbb1b6e33e5b812143f13504201421eb481ce`。最后一提交只修启动说明。 |
| PR3 计算 | [codex/sm75-split-compute](https://github.com/cyw0715/strata-turing/tree/codex/sm75-split-compute) | `bc635b09106806339f3dd8518186dbaf4e8324a6`。代码验收修订 `bddafe0ca74322a36a715360a0df2184b6e34a30`。最后一提交只修启动说明。 |
| 冻结合并验收树 | [codex/sm75-pr23-validation](https://github.com/cyw0715/strata-turing/tree/codex/sm75-pr23-validation) | `fbec2f8b450820abda13383318fe0b4d57dc496e`。只作复现，包含独立 PR2、PR3 的代码和技术上的通信依赖。正式性能组始终走 host exchange。 |
| 单独的 Top64 | [上游 #7217](https://github.com/Niko1221/Strata/pull/7217) | 独立提交 `b97729b8`，本系列未合入。 |

本地分别比较过上表代码修订和文档修订的 `engine`、`terminal` Git 树，内容一致。两个文档修订的标准 docs 检查各 **6 通过**。PR 正文应如实写出硬件测试 SHA 与文档修订 SHA，必要时在最终 PR head 上重跑，由接手者补齐。保留 `fbec2f8b` 作为冻结证据。

维护者原定先审通信。上游已有 [#7380 NCCL](https://github.com/Niko1221/Strata/pull/7380)、[#7554 peer](https://github.com/Niko1221/Strata/pull/7554) 和 [#7757 prompt peer islands](https://github.com/Niko1221/Strata/pull/7757)。此前已报告 mailbox tag 重用及 FP16 归约顺序问题，并询问基线。本轮已另行询问能否先收独立 PR2 草案，以及能否在维护者 SM86 双卡上补默认路径对照。查询实时状态后再决定公开 PR 的顺序。 [维护者同意范围](https://github.com/Niko1221/Strata/issues/7224#issuecomment-7190814032) · [通信留言](https://github.com/Niko1221/Strata/issues/7224#issuecomment-7315354315) · [内存留言](https://github.com/Niko1221/Strata/issues/7224#issuecomment-7434761330)

PR3 已移除与 [#7756](https://github.com/Niko1221/Strata/pull/7756) 同范围的 GDN prompt 16 列实现。0.2.22 本机运行使用原版 row recurrence，`FNX_PF_GDN_CHUNK=0`。#7756 主要优化 prompt MoE 和 prompt attention，保留的 PR3 路径主要优化 decode。

## 3. 已验证的性能

两轮按正反顺序跑同一份 32K 输入，输出各 4,096 token，缓存复用均为 0。双卡在每次测试前后均报告 **280 W**。上下文上限 65,536，采样 seed 42、temperature 0.4、top-p 0.95、top-k 20。层切分与 split 使用同一模型权重和目标采样设置，MTP 参数存在差异。比较 PR2 和 PR3 效果时，应使用同一个 split 二进制的相邻组。

| 组别 | Prefill 轮 1 / 2（tok/s） | Decode 轮 1 / 2（tok/s） |
| --- | ---: | ---: |
| 0.2.22 层切分 | 1,999.06 / 1,993.30 | 76.42 / 77.79 |
| Split 对照 | 2,057.79 / 2,054.34 | 49.97 / 49.65 |
| PR2 staging 和 KV 借用 | 2,055.99 / 2,048.14 | 73.73 / 73.23 |
| PR2 + PR3 decode 内核 | 2,053.51 / 2,052.54 | 74.48 / 74.66 |
| 上组 + 替代专家 profile | 2,060.36 / 2,065.01 | 74.69 / 74.83 |

- PR2 借用带来 **+47.53% / +47.49%** split decode，原始输出 token SHA 与 draft 接受/尝试数在配对内完全一致。prefill 没有明显下降。
- 打开 PR3 内核的额外收益为 **+1.03% / +1.96%**。两轮计算组的 split 输出 SHA 一致，和关闭计算开关的组不同。MTP 接受数随生成轨迹移动，报告按实测端到端吞吐表述。
- 最佳主机交换配置达到原版层切分 prefill 的 **103.07% / 103.60%**，decode 比原版层切分慢 **2.26% / 3.81%**。完整性能要求仍需争取净收益，不能把 split 组内 47.5% 当作相对原版层切分的提升。
- 替代 profile 使用已有 `FNX_EXPERT_PROFILE`，无需修改产品源码。在本轮只比同配置默认 profile 快 0.22–0.28%。旧实验曾观察到 +6.34%，但使用了不同通信和 GDN 配置。不要以旧数值替代本轮。

共同 split 参数为 `FNX_STATIC_EXPERTS=1 FNX_EXPERT_RAM_GIB=20 FNX_ARENA=0 FNX_KV8=1 FNX_PLE_DIRECT=1 FNX_PF_ROWS=4096 FNX_PF_PASS=4 FNX_PF_STAGE_MIB=512 FNX_NATIVE_Q2_0=1 FNX_PF_HCSPLIT=0 FNX_PF_GDN_CHUNK=0 FNX_PEER=0 FNX_PF_RCCL=0`。split 对照也使用固定专家和混合格式支持，关闭的是两个借用开关以及三个计算开关与 dense 调整。各组精确参数和原始毫秒见 [逐次结果](checks-20261205/fbec2f8b-32k4k.json)。

## 4. 测试矩阵

| 检查 | PR2 `bb9fbb1b` | PR3 `bddafe0c` |
| --- | --- | --- |
| CUDA SM75 Release，选项开 / 关 | 两侧通过，均通过 no-peer 动态符号检查。各 11 个 split CPU 项通过。 | 合并树编译通过。独立选项开 / 关仍在顺序队列。 |
| HIP gfx1201 编译 | 通过，HIP split CPU 项通过。 | configure 通过，编译待收尾。 |
| 标准 CPU CTest | 173 通过，4 条件跳过。 | 173 通过，4 条件跳过。 |
| split Python | 72 通过。 | 独立项通过。 |
| Ubuntu 24.04 `py-tests` | 4,630 通过，91 跳过。 | 已启动，等待结果。 |
| Ubuntu 24.04 `py-tools` | 恢复容器登录环境后 1,974 通过，19 跳过。 | 同容器串行队列。若遇同一环境问题，用正确登录环境重跑。 |
| `py-serve` | 通过。 | 16:28 已记录超时。测试在双卡窗口前暂停进程约 27 分钟，恢复后耗尽 1,800 秒总超时。待单独重跑，当前结果仍记失败。 |
| Docs（最终文档 head） | 6 通过。 | 6 通过。 |
| SM75 数值和 sanitizer | 精确代码修订的 reclamation 夹具，两张卡都通过。 | CPU 转换夹具、两卡 qdot、attention、gate/up、down、dense reference/tuned 均通过。 |
| HIP 硬件 | 本机无 AMD 实卡，未执行。 | 同左。 |
| 原版 split 全模型默认路径对照 | IQ3_XXS 无法在原版 split 启动，未完成。 | 同左。 |

[最终数值记录](checks-20261205/bddafe0c-numerics.json)共有 15 个直接执行、12 个 memcheck、5 个 synccheck、5 个 racecheck，全通过。memcheck 使用 full leak check。两张卡都跑了数值和 memcheck，同型号一张卡跑了同步和共享内存竞态检查。GPU 实测与编译结果分开报告。

Ubuntu 容器首次遇到三类环境问题。宿主 coreutils 是统一二进制，影响 `test_keep_symbols`；宿主 locale 使 Git 错误字符串不符合测试期望。两个用例在 Ubuntu 24.04 镜像和基线均通过。容器起初没设 `USER` / `USERNAME`，使 redaction 测试用假名 `tester`，基线和 PR2 都能重现。用实际容器用户 `USER=root` 后单测通过，独立全量重跑也通过。保留原始失败记录，别修改产品测试来适应环境。

PR2 真实模型归还用的是较早的合并树 `b698a754`。staging 组各卡占过并归还 750 槽，KV-only 组各卡 170 槽，第二次 prefill 后还能 decode。独立 PR2 最终数值夹具验证了设备归还，最终生产硬件测试用的是 `fbec2f8b`。精确修订上的完整模型 reclamation 驱动如果需要复做，可用 [现有脚本](scripts/run_reclaim.py)，避免把旧树结果当成新树的真实模型归还证明。

## 5. 设计与已排除的尝试

- PR2 启用 `STRATA_SPLIT_SM75_MEMORY` 后可限制冷专家的锁页主存副本，把热专家留在显存。PLE 读 GGUF 原始行，缓存按行数设上限。分配失败要明确报错，降低冷专家预算需要更多显存。借用只在空闲的单 lane 边界发布，新增 lane、下一次 prefill 或 KV 容量不足时归还。
- PR3 使用 `STRATA_SPLIT_SM75_COMPUTE`。保留 IQ2_XXS / IQ2_XS、路由 Q2_0 的原生物理块、warp attention、融合 gate/up、整数 Tensor Core down、测得有利形状的 dense Q8。共享专家仍用要求的 Q8 布局。不适配的形状由 reference 路径处理。
- HC Tensor Core / staging 试验及 GU 权重对复用均排除。HC 试验没有稳定整模型收益，早期重构还导致 off 构建的 HC GPU 指令发生变化。GU 权重复用取得数值正确性，配对速度中位数约 0.999–1.000 倍。
- CPU 离线 CLOCK 重放显示 750 个额外槽把估计 miss 数从 86,234 降至 37,216，2,500 个槽估计为 14,224。它是从路由轨迹推算得出的容量趋势，不能用作实时 cache miss 或吞吐结果。
- PR1 曾实际复现 ring tag 重置后 mailbox 残留导致 81,920 值中有 40,960 个错误。清除 mailbox 改正。启用 peer 后改用 one-hop sum 会改变 FP16 舍入，测传输时应固定归约运算顺序。

## 6. 接手步骤

1. 确认用户准备恢复开发。先查 GitHub 上 #7224 的两条留言有没有回信，并了解并行 PR 的新状态。原版 split 默认路径证明需要支持的 pack 和合适硬件。若维护者同意让 SM86 补测，按回信约定提交 PR2 draft，再处理 PR3。
2. 查已有远程进程与日志。两个独立任务运行在 `~/strata-opt/pr23-validation`，不要重复启动。日志位置和续跑方式见下节。
3. 补 PR3 的 `py-serve`，同一修订、避免冻结。收齐 PR3 HIP、独立 CUDA 开关两侧、no-peer 和 Python。在 Ubuntu 容器给 `py-tools` 设置实际用户。对每项保留原始失败及明确的重跑结果。
4. 纠正全模型启动材料。普通 `strata launch --split-engine on` 仍会拒绝 SM75 未验证架构、这套混合类型和显存/主存计划。允许 untested 只放宽架构。实测 native 驱动直接启动自编译栈。两份最新文档改为说明显式自定义 serve profile。若要把普通 CLI 的显式 On 路径也打通，先确认上游接受范围，再写只对显式双 SM75、本地相应构建、受约束内存计划生效的测试，保留 Auto 行为。
5. 若目标需要实际超过原版层切分，先做无需改内核的候选。一项具体候选是用 `full_model.py --expert-ram-gib 18 --only dense` 在相同 65,536 context、输入和采样下，把约 1 GiB/卡从冷主存再放进显存。此候选尚未执行。当前 20 GiB 方案 READY 后仍有约 2 GiB/卡可用。先做一个短验证，再做 32K/4K 两轮。若只改变 expert placement，核对生成 token 和 draft 统计。保存设备余量、内存压力和全部负结果。
6. 独占双卡前确认在线容器身份，结束后用同一容器恢复，验证 `/health` 及有正 `completion_tokens` 的请求。机器重启后重新查实 280 W。sudo 要交互时由用户在自己的终端执行，聊天和报告都不记录凭据。

## 7. 运行位置和命令

Windows 项目目录是当前聊天的 `home` 工作区。主 checkout 是 `strata-turing`，另有 `nvlink-analysis-20261124/pr23-validation/memory-work` 和 `final-stack-work`。既有进度报告见 [PROGRESS.md](PROGRESS.md)。该交接分支只供协作，向上游发 PR 时用对应的独立分支。

```bash
ssh home
cd ~/strata-opt/pr23-validation
systemctl --user show pr23-cuda-hip-independent.service \
  pr23-python-ubuntu-recheck.service pr2-python-tools-ubuntu-login.service \
  -p Id -p ActiveState -p SubState -p Result
tail -n 25 cuda-hip-bb9-bdd.log
tail -n 25 pr23-python-ubuntu-recheck.log
nvidia-smi --query-gpu=index,power.limit,memory.used --format=csv,noheader
```

- 正式队列日志为 `cuda-hip-bb9-bdd.log`。结构化记录为 `formal-validation/runs/20261205T072253.664266Z/status.json`，PR2 的 CPU/HIP 等早期完整证据在 `formal-validation/runs/20261204T125848.384140Z`。仓库对象位于 `audit-repo`，既有 Ninja 构建在 `formal-validation/builds`。可从已有目标增量续编。重跑 py-serve 可以用 `formal_validation.py` 的 `--only pr3.py-serve`，选择新的输出目录或保留上一轮日志。
- Ubuntu 结果在 `python-container-results/{c2347740,bb9fbb1b,bddafe0c}`，PR2 正确登录环境的结果为 `bb9fbb1b/tools-root.json`，环境复现和重跑摘要在 `ubuntu-login-recheck`。
- 整模型日志 `final-model-fbec2f8b.log`，明细 `final-model-fbec2f8b/*/results.json`，恢复记录 `final-model-fbec2f8b-service.json`。精确数值日志 `numeric-bddafe0c-results`。二进制 SHA-256 为 `b9ef8c7b189d309299d70aaeb6bf4a0fbe1140e12154484f721877a0c1b56b12`。
- 复现脚本见 [scripts/](scripts/)。`full_model.py` 会读取本机安装和既有公开 workload token 文件。其依赖路径沿用了远程目录现状。换机器时按原始记录设置模型、drafter、profile 和输入，再用 `benchmark_native.py` 直接运行。测试资料不含权重、原始 prompt、密钥或生产环境配置。
- Windows 到 GitHub Git 直连会超时或被复位。已验证的路径是在本机以 SSH 本地端口转发连接 `home` 现有的 7897 代理，再用 Git 的单次 `-c http.proxy=...`。认证由本机 Git Credential Manager 完成，钥匙不需要转移到 `home`。不要把凭据写进远端 URL、日志或 Markdown。

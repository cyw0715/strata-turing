# 2026-12-06 Strata SM75 split 续验

两张 22 GiB RTX 2080 Ti，均为 280 W，Linux，主机 32 GiB RAM。Strata 基线为 0.2.22 `c2347740`。本次仅增加验收与运行参数实验。

## 32K/4K 整机收益

用冻结验收树 `fbec2f8b450820abda13383318fe0b4d57dc496e` 的同一二进制，保持 host exchange、固定专家、staging/KV 借用及 SM75 计算开关，将 `FNX_EXPERT_RAM_GIB` 从 20 降到 18。每卡有 9 GiB 冷专家副本，比此前少 1 GiB，启动后的显存余量约为 1.0/1.1 GiB。

每组都是 32,768 输入 / 4,096 输出，65,536 上下文，零缓存复用。两轮反转顺序，使用同一套 IQ3_XXS 权重与目标采样参数。原版层切分和 split 的 MTP 设置不同，下表反映端到端表现。

| 轮次 | 原版 prefill | Split prefill | 原版 decode | Split decode | Prefill 变化 | Decode 变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,995.34 | 2,082.09 | 73.36 | 81.86 | +4.35% | +11.58% |
| 2 | 1,980.60 | 2,082.41 | 73.05 | 82.03 | +5.14% | +12.30% |

吞吐单位为 tok/s。两轮优化配置与此前 20 GiB 的同一 split 配置产生相同 token SHA-256，MTP 接受 / 提议数也一致，均为 2,663 / 5,087。同日两轮均超过原版解码吞吐，也满足原版 prefill 95% 的要求。 [完整记录](checks-20261206/fbec2f8b-budget18-32k4k.json)

## 关闭选项的默认路径

实跑了 Strata 0.2.22 原版、PR2 `bb9fbb1b` MEMORY=OFF、PR3 `bddafe0c` COMPUTE=OFF。三个构建各自通过 11 个 split CPU 测试。每构建在两张卡上各跑 176 组量化点积 golden，零差异。三者都在加载本机同一 IQ3_XXS 权重时报告 `unknown ggml type 17`，均未到达 READY。 [运行记录](checks-20261206/sm75-default-runtime.json)

三个链接产物均含 28 个 SM75 cubin 与 3,490 个内核实例。与原版相比，PR2-off / PR3-off 分别有 14 / 19 个内核符号的机器码不同，各有 3 个资源声明不同。部分差异出现在两份 PR 均未触及的原生 CUDA 源码。该检查不能作为默认二进制逐字节一致的证明。 [机器码对照](checks-20261206/sm75-device-code-release-vs-off.json)

原版的 `kernels_p3.cu` 在同路径重复编译，104 个内核的机器码和资源均一致。只移动内容相同的生成源码到另一目录，有 2 个内核的机器码发生变化，资源相同。其中一个符号也出现在两份关闭选项构建与原版的差异中。此实验确认路径能造成一部分所见差异。 [路径对照](checks-20261206/sm75-release-p3-source-path.json)

原版 split 的专家缓存为路由专家保留完整的锁页主存副本。本机 32 GiB RAM 容不下兼容 IQ3_S 的专家集合，双卡也容不下全量专家及运行缓冲。整模型默认路径的 token、内存计划和速度对照仍需一台能同时运行这三个构建的机器。

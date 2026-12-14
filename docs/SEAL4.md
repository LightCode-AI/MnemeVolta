# MnemeVolta 的 Seal4：和 llama.cpp 的 Q4_0、Q8_0 相比，能省多少？

**存储相同数量的 K/V 标量，按完整块计入元数据后，Seal4 比 Q4_0 节省约 2.60% 的空间，比 Q8_0 节省约 48.44%。** 给 Qwen4-35B-A3B 的 TP2 服务做显存预算时，还要算上稀疏注意力（QSA）的索引和 FP16 缓冲区。512K 配置下，长缓存每卡每槽占 **1,813,176,320 字节**，其中仅 QSA 的索引池就占 320 MiB。

这里比较的是推理时保存的键和值（KV cache），不是模型权重。`UD-Q4_K_M` 描述 GGUF 权重量化；[服务入口](../overlay/mlc-qwen4-exp/scripts/v100_qwen4_native_serve.py#L37-L41)另外指定 `seal4`，即 K、V 两侧的残差码流均为 4 位。`Q4_0` 和 `Q8_0` 是下文的格式参照，不是该服务可切换的 KV 后端。

## 和 Seppia、SealKV 的关系

MnemeVolta 借鉴了 Sfumato AI 的 [Seppia](https://github.com/sfumato-ai/seppia) 对 `seal4` 的命名和[前缀、封存历史、近期环形缓冲区的分区思路](https://github.com/sfumato-ai/seppia/blob/main/docs/sealkv.md)。Seppia 的 [Qwen4 格式选择](https://github.com/sfumato-ai/seppia/blob/main/src/models/qwen4/arch.h)也有 `seal4`。其文档中按 Inkling-2-Mini 算出的每值位数不适用于这里的 Qwen4 布局。

两者的算法依据是 Yang 等人的 [SealKV 论文](https://arxiv.org/abs/2612.02036)。本仓库针对 SM70 和 TP2 独立实现 CUDA 编解码器，按论文附录 F [生成重建表](../overlay/mlc-qwen4-exp/cpp/sealkv/cptc_table.h#L14-L17)。按 [NOTICE](../NOTICE) 和[算法归属说明](../overlay/mlc-qwen4-exp/cpp/sealkv/codec_attribution.md)，本实现采用 Apache-2.0，没有复制或改写 Seppia 的源码或数据，也不依赖其运行库。Seppia 自身适用 [BUSL-1.1](https://github.com/sfumato-ai/seppia/blob/main/LICENSE)。同名不表示码流兼容。

## 先算格式：一个 K 或 V 标量占多少字节？

以下按完整块计算，包含各块的缩放因子和均值，不含索引、工作区或分配器开销。最后一列统一换算成**一个注意力层的一个 KV 头，每个 token 的 K 和 V 合计**，即 `2 × 256 = 512` 个标量。

| 格式 | 单侧一块的标量数 | 每块字节（数据 + 元数据） | 字节/标量 | 位/标量 | K+V 字节/token |
|---|---:|---:|---:|---:|---:|
| FP16 | 1 | 2 | 2 | 16 | 1,024 |
| llama.cpp `Q8_0` | 32 | 32 + 2 = 34 | 1.0625 | 8.5 | 544 |
| llama.cpp `Q4_0` | 32 | 16 + 2 = 18 | 0.5625 | 4.5 | 288 |
| MnemeVolta `seal4` | 16 × 256 = 4,096 | 2,048 + 64 + 132 = 2,244 | 0.5478515625 | 4.3828125 | 280.5 |

**GGML 的两种格式**都让 32 个标量共享一个 FP16 缩放因子 `d`。`Q4_0` 把两个四位码装进一个字节，重建为 `(码值 − 8) × d`；`Q8_0` 直接用有符号八位整数乘 `d`。参见 llama.cpp 的 [块定义 `block_q4_0`、`block_q8_0`](https://github.com/ggml-org/llama.cpp/blob/c0bdc415ba4e845d6d26dc952148a2be50bd4201/ggml/src/ggml-common.h)和[参考反量化函数](https://github.com/ggml-org/llama.cpp/blob/c0bdc415ba4e845d6d26dc952148a2be50bd4201/ggml/src/ggml-quants.c)。这里描述的是块格式；该版本 llama.cpp 的[量化缓存也能做注意力旋转](https://github.com/ggml-org/llama.cpp/blob/c0bdc415ba4e845d6d26dc952148a2be50bd4201/src/llama-kv-cache.cpp#L301-L370)，不能把旋转本身说成 Seal4 独有的优势。

**Seal4 的四位码不能单独乘一个缩放因子还原。** 每侧每块有 16 个 token，每个 256 维向量分成两个 128 维半向量：

1. 对每个半向量做带符号的归一化 Hadamard 变换。跨 16 个 token 求各通道的均值，存成 256 个四位数及两个 FP16 缩放因子，共 `128 + 4 = 132` 字节。编码时减去的是**从存储格式重建的均值**，不是原始均值。
2. 每个 token 的每个半向量另存一个 FP16 残差缩放因子，共 `16 × 2 × 2 = 64` 字节。归一化残差用 CPTC 网格编码，码流占 `16 × 256 × 4 / 8 = 2,048` 字节。[两遍 Viterbi 搜索](../overlay/mlc-qwen4-exp/cpp/sealkv/volta_seal_codec.cu#L168-L194)先选边界再闭合路径。由于没有穷举所有边界，结果不保证全局最优。
3. [解码器](../overlay/mlc-qwen4-exp/cpp/sealkv/volta_seal_codec.cu#L367-L403)沿循环码流每次前进 4 位，取相互重叠的 10 位窗口查表，恢复缩放和均值，再逆变换为注意力使用的 FP16 向量。10 位是查表窗口宽度，不是每个标量另存 10 位。

可对照[布局约定](../overlay/mlc-qwen4-exp/cpp/sealkv/volta_seal_codec.h#L4-L24)、[`vsc_block_bytes`](../overlay/mlc-qwen4-exp/cpp/sealkv/volta_seal_codec.h#L113-L119)和[块大小测试](../overlay/mlc-qwen4-exp/tests/cpp/volta_seal_codec_test.cu#L317-L321)。两种四位格式的纯码流同为 0.5 字节/标量；换算到 4,096 个标量，Q4_0 的缩放因子占 256 字节，Seal4 的元数据占 196 字节，差额只有 **60 字节**。

## 再算部署：512K 每卡每槽为什么要 1.69 GiB？

TP2 每卡一个 rank。[模型的 40 层](../overlay/mlc-qwen4-exp/python/mlc_llm/model/qwen4_moe/qwen4_moe_model.py#L3-L6)中，只有 [10 个注意力层](../overlay/mlc-qwen4-exp/scripts/v100_qwen4_long_bench.py#L304-L317)分配这类长缓存。每层每卡有 [8 个查询头、1 个 256 维 KV 头](../overlay/mlc-qwen4-exp/cpp/sealkv/volta_attention.h#L12-L19)，不是给每个查询头各存一份 K/V。

**封存决定怎样存，QSA 决定读哪些位置。** 两种分组不能混算：

- **16 个 token 一个封存块。** 前 128 个位置和近期位置保留 FP16，较早的完整块压缩。对从零开始的查询位置 `p`，[读取分界](../overlay/mlc-qwen4-exp/cpp/sealkv/long_cache.cc#L354-L366)为 `b = max(128, 16 × floor((p − 240) / 16))`，只有 `[128, b)` 读封存数据。例如 `p = 384` 时，位置 128–143 首次按封存格式读取。物理尾环容量不等于每次查询保留的近期长度。
- **4 个 token 一个 QSA 索引组。** 每个完整组[汇聚出一个 128 维 FP16 索引键](../overlay/mlc-qwen4-exp/cpp/sealkv/volta_attention.cu#L91-L115)。按[默认预算 2,048](../overlay/mlc-qwen4-exp/python/mlc_llm/model/qwen4_moe/qwen4_moe_model.py#L99-L103)，完整组不超过 512 个时全部可见；超过时每行选出 512 个完整组，再加末尾未成组的 0–3 个位置。参见[选组与位置展开](../overlay/mlc-qwen4-exp/cpp/sealkv/volta_attention.h#L68-L76)。未选中的历史仍占容量，保留为 FP16 也不等于必然入选。

[512K 服务配置](../overlay/mlc-qwen4-exp/scripts/v100_qwen4_native_serve.py#L188-L197)的容量 `C = 524,288`，预填充分块为 512 行。[缓存构造函数](../overlay/mlc-qwen4-exp/cpp/sealkv/long_cache.cc#L88-L115)将内部追加分块限制为 `min(512, 240 − 16) = 224` 行；尾环向上对齐到 16 行后为 `224 + 256 + 16 = 496` 行。此容量不启用整段解码镜像。逐项代入 [`Allocate`](../overlay/mlc-qwen4-exp/cpp/sealkv/long_cache.cc#L428-L452)：

| 单卡、单槽的常驻张量 | 每层字节计算 | 10 层字节合计 |
|---|---:|---:|
| 封存 K/V（含缩放因子和均值） | `(C / 16) × 2 × 2,244` | 1,470,627,840 |
| QSA 索引池 `pool` | `(C / 4) × 128 × 2` | 335,544,320 |
| QSA 原始索引环 `index_raw` | `(224 + 16) × 128 × 2` | 614,400 |
| FP16 前缀 K/V | `128 × 2 × 256 × 2` | 1,310,720 |
| FP16 尾环 K/V | `496 × 2 × 256 × 2` | 5,079,040 |
| **合计** | **181,317,632 字节/层** | **1,813,176,320** |

封存区按**全部容量**预留，不能先从 `C` 中扣掉前缀和尾环。服务[启动时分配两槽并逐卡核对字节数](../overlay/mlc-qwen4-exp/scripts/v100_qwen4_native_serve.py#L56-L78)，合计每卡 **3,626,352,640 字节**。这与[公开记录](../benchmarks/results.json#L3-L13)一致。[`ResidentBytes`](../overlay/mlc-qwen4-exp/cpp/sealkv/long_cache.cc#L238-L256)统计各槽张量，不含跨槽共享的码表、临时解码和注意力工作区，也不含模型权重、GDN 状态或分配器开销。

按满容量摊销，`1,813,176,320 / (524,288 × 10 × 2 × 256) ≈ 0.67546` 字节，即 **5.404 位/标量**。其中 QSA 索引池就相当于额外 1 位/标量。这是槽位预算，短输入也不会让已经预留的槽变小。

若要比较格式，只看表中第一行：封存区占 **1,402.5 MiB**。相同层数、头数和容量下，按 `524,288 × 10 × 每个 token 的 K+V 字节数` 推算，Q4_0 为 **1,440 MiB**，Q8_0 为 **2,720 MiB**。后两项只是理论块大小之和，不是 llama.cpp 的实测显存，也不能直接与含 QSA 的整槽相减。

## 如何取舍

- **Q4_0**：按小块独立解包，计算简单，单位标量的存储成本接近 Seal4；同一块内的极值会影响其他值可用的量化步长。**Q8_0** 有更多整数级别，代价是每 32 个值比 Q4_0 多存 16 字节。具体模型、后端与注意力内核能否使用相应的 K/V 类型，需要另行确认。
- **Seal4**：能把跨 token 的共同分量单独存储，并按查询位置解码历史；代价是封存要等完整块，编码要做变换和路径搜索，读取要查表和逆变换。它仍是有损压缩。与 Q4_0 相比，单靠块大小差距不能判断这些额外计算是否值得。

对长文档来说，Seal4 的价值还在于**不必对全部位置一视同仁**：前缀和近期窗口不承担低位封存误差，旧块把共享均值和各行残差分开编码。相对 INT8，主要收益是节省历史存储；相对 INT4，块大小只小一点，更值得关注的是这些误差处理方式和按需读取。实际能容纳的上下文还取决于索引布局、权重切分和计算工作区。

[同机 llama.cpp 基准](LLAMA.md)是另一套推理引擎的实测，不是只替换 KV 格式的消融。现有数据不能说明 Seal4 一定比 Q4_0 更准、达到 Q8_0 的质量，或单靠压缩就能把容量翻倍。两槽都分配到 512K，也不代表已验证满深度的速度或检索准确率。

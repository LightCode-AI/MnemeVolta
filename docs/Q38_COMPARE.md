# Qwen3.8-27B：双 V100 单槽与双流复测

对照 [llama.cpp 原生库](../benchmarks/q38_llama.cpp) 与 MnemeVolta [按层切分](../overlay/mlc-qwen4-exp/scripts/q38_model.py) 或 [TP2](../overlay/mlc-qwen4-exp/scripts/q38_tp.py)。基准直接调用推理接口，不走 HTTP。第一节是 **8,192 个位置的容量，实际填入 512 个 token，再做 32 次单步解码**；另见 [8K / 32K 实际输入](#加速模式长输入)及[双槽 256K 对照](#双槽-256k-对照-llamacpp)。只有 FP16 对 FP16 属于同缓存格式比较。

## 双 V100 实测

2026-12-15，2 × Tesla V100-SXM2 16 GB，CUDA 12.8，驱动 580.159.03，CuPy 14.2。三组使用同一份 `UD-Q4_K_M`、相同的默认输入和 FP16 KV。每组单独启动，完整预热一次后测三轮，单位 tok/s。llama.cpp 日志确认 `offloaded 66/66 layers to GPU`、Flash Attention 开启、每卡 256 MiB KV。显存为每 150 ms 采样的整卡使用量峰值，可能漏掉瞬时峰值。

| 引擎 | Prefill 三轮 | 中位数 | Decode 三轮 | 中位数 | GPU 0 / 1 峰值（MiB） |
|---|---|---:|---|---:|---:|
| llama.cpp `c0bdc41` 按层 | 357.85 / 357.49 / 357.65 | 357.65 | 37.77 / 37.75 / 37.74 | **37.75** | 7,819 / 8,841 |
| MnemeVolta 按层 | 357.43 / 357.41 / 357.53 | 357.43 | 16.90 / 16.90 / 16.91 | **16.90** | 8,255 / 9,233 |
| MnemeVolta TP2 | 461.16 / 464.46 / 471.79 | **464.46** | 8.68 / 8.70 / 8.69 | 8.69 | 8,951 / 8,951 |

**按层适合优先看生成速度，TP2 在这组输入上预填充更快。** 相对 llama.cpp，TP2 预填充快 29.86%，但解码慢 76.99%；按层预填充相差不到 0.1%，解码慢 55.22%。这些结果不代表图像、长输入或并发吞吐。TP2 每层两次经锁页主存交换部分和；尚未通过消融区分通信、主机调度与计算的耗时。

**输出链**：三种配置各自的四条链（含预热）均可复现。两种 MnemeVolta 配置相对 llama.cpp 均为三轮各 11/33 个位置匹配，首个差异为下标 11，未通过跨引擎逐 token 一致性验证。不能将其解释成回答准确率。两种引擎并非相同的数值实现。

**单行量化投影对照**：同一窗口额外测一次按层配置，仅将 `q38_quant.FAST_GEMV` 设为 `False`。原实现的 Decode 为 16.61 / 16.64 / 16.63 tok/s，优化后中位数从 16.63 提升至 16.90，约 +1.6%，四条链逐项一致。不是所有形状都更快：[微基准](../benchmarks/q38_gemv.py)中 TP2 第 0 秩的 IQ4_XS 下投影（5,120 × 8,704）从 91.60 µs 增至 131.20 µs；六个样本的 FP32 输出都逐位一致。单个矩阵的结果不能外推为整机增益。

## 加速模式长输入

这是 [TP2 加速路径](DEPLOY.md#27b-双卡加速)内部的对照，不是与上面 512-token 基线的加速比。单槽，FP16 KV 预留 65,536 个位置（每卡 2,147,483,648 字节），输入分块 2,048，每块按 512 行计算并与跨卡交换重叠。解码使用单步 CUDA 图、FP32 激活、FP16 部分和通信和 FP32 残差，不使用 DP4A 激活量化。`lookup` 额外捕获四行验证图，逐行和单步的贪心预测比较，提交到首个不匹配位置或 EOS 为止。只统计已确认的输出，不把被拒绝的行计入吞吐。

双 V100，单槽实测，2026-12-16。下表取三轮中位数（tok/s），每个输入都是完整聊天模板加源码，未提前遇到 EOS。四个工作量各跑了 3 次 `fast` 和 3 次 `lookup`，同一工作量均与首轮单步的 129 个预测逐项一致。此结果来自双槽开发前的单槽版本，不能与双流速率相加。

| 任务 | 实际输入 | fast Prefill | fast Decode | lookup Prefill | lookup Decode | 每轮验证次数 / 经验证输出 |
|---|---:|---:|---:|---:|---:|---:|
| 代码评审 | 8,192 | 1,676.47 | 46.79 | 1,702.52 | 47.98 | 0 / 0 |
| 代码评审 | 32,768 | 1,522.37 | 38.59 | 1,518.66 | 38.64 | 0 / 0 |
| 原文摘录 | 8,192 | 1,661.80 | 41.05 | 1,642.51 | 68.36 | 29 / 113 |
| 原文摘录 | 32,768 | 1,485.45 | 36.77 | 1,483.27 | 61.71 | 29 / 114 |

代码评审没有命中可靠的重复后缀，`lookup` 的小幅差异不能解释为加速。摘录使用同一个提示中的代码，不能代表开放式生成。单槽 1,400 tok/s 的 Prefill 目标在这里达到，75 tok/s 的 Decode 目标未达到。

### 复现长输入

按[构建说明](BUILD.md#qwen38-27b)准备文件和 CUDA 环境，在**两张卡独占、无其他推理进程**时运行。无需编译 llama.cpp。

```bash
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4
export CUPY_CACHE_DIR="$PWD/work/cupy-q38"
unset Q38_PP_OVERLAP Q38_PP_ALGO Q38_PP_MIB CUDA_LAUNCH_BLOCKING
flock -n work/inference.lock work/venv-q38/bin/python -Bu benchmarks/q38_long.py \
  --depth 8192 32768 --steps 128 --rounds 3 --lookup --task review extract
```

[长输入驱动](../benchmarks/q38_long.py)先用 2,048 个 token 预热单步 4 步，若指定 `--lookup` 再建立验证图、预热 32 步。不计校验、加载、分词、重置和建图。每轮从空槽开始，两个阶段都以双卡同步后的墙钟计时。Prefill 包括每个输入块的选词；最后一块产生第一个预测，不算 Decode。后续最多 128 步；计时包含回填、提案、校验和提交。`--lookup` 交替执行两种模式，每个工作量的第一条单步链是参考，后续逐个 ID 对比，包括长度。工作量相同时对照 `input_sha256`，不要按预留容量比较速度。

- `review` 和 `extract` 使用仓库 CUDA 源码及 Qwen3.8 非思考聊天模板，精确计入模板长度，遇 EOS 停止。前者要求用自己的话讲解，后者要求逐字摘录 `gdn_prepare`。后者刻意提供大量可复制文本，**不能代表普通生成**。链相等只表示与相同加速配置的单步生成一致，不代表回答正确、完整摘录成功或与 llama.cpp 相同。
- `--task fixed` 复用图书馆日记，不套聊天模板，即使 EOS 也跑完固定步数。曾在 8K 第 17 步、32K 首个预测遇到 EOS，因此这组只能测引擎固定步数吞吐。`--text` 只替换此模式的输入。

## 双流 MTP=2

[双流驱动](../benchmarks/q38_dual.py)用两个不同的源码顺序和问题；每路自行生成，不把另一条流当作候选。硬件仍是同一对 V100，两路共享 64 层 TP2 主干权重，分别维护 GDN、FP16 KV、位置和草稿状态。单个原生 NextN 层连续运行两次，每路给出两个候选；[主模型验证](../overlay/mlc-qwen4-exp/scripts/q38_verify_graph.py)合并六行投影，按路做因果注意力并独立提交 1–3 行。首个不匹配位置保留主模型预测，不提交不匹配的候选输入；下一轮用主模型确认过的真实隐藏状态更新草稿 KV。

2026-12-16，双 V100-SXM2 16 GB，每槽预留 36,864 个位置，测试 `review`，每轮每路实际完成 128 次解码，无提前 EOS。单位为 tok/s，**双流为两路合计**，单流只运行第一个提示。未锁定频率，不跨配置拼接最优值。

**`dual17` 单流与双流**（传输清单 SHA-256 `d8378e0cb81b0aa9d6d1345d3b8eaf34658abd9042f4c4373ae258f82d1de9dd`）。同一进程先预热单步、三行和六行图，再分别测试单请求及双请求。整卡显存每 150 ms 采样一次，峰值为 13,327 / 12,689 MiB。

| 每路实际输入 | 请求 | Prefill 三轮 | 中位数 | Decode 三轮 | 中位数 |
|---|---|---|---:|---|---:|
| 8,192 | 单流 | 1,894.68 / 1,880.87 / 1,800.93 | **1,880.87** | 80.26 / 77.42 / 75.37 | **77.42** |
| 8,192 | 双流 | 2,431.83 / 2,278.80 / 2,217.02 | **2,278.80** | 107.02 / 102.60 / 100.79 | **102.60** |
| 32,768 | 单流 | 1,596.80 / 1,578.53 / 1,563.49 | **1,578.53** | 60.33 / 60.03 / 59.29 | **60.03** |
| 32,768 | 双流 | 1,833.56 / 1,817.98 / 1,795.83 | **1,817.98** | 76.25 / 75.55 / 75.02 | **75.55** |

18 条链共 2,322 个预测位置，全部与当次独立单步参考一致。四组输入及参考链的摘要也都与 `dual3` 一致。直接比较 `dual14` 与 `dual17`，两轮的接受直方图和逐步尾部计数相同。双流预填充中位数分别提高 34.34% 和 14.37%，双流解码提高 3.06% 和 3.57%。这是**组合配置**的跨窗口比较，不是某一个内核的加速比。另跑的 57 项测试全部通过。

- 预填充将每个 512 行部分和分为四段，经两个交替使用的 128 行锁页缓冲区传输。只有两路各 512 行、gate 和 up 各 8,704 个输出通道的指定形状才合并前馈投影。全注意力只对最早查询也能完整看见的 4,096 键分块使用无掩码专用核；独立参考仍用原始带掩码实现。
- 解码在三行和六行验证图中改用每个 64 位字携带三个 FP16 值的传输格式。草稿回填只复用本轮已匹配的锚点 KV，后续 KV 仍由确认过的主模型隐藏状态重算。四种在两卡上均变慢的 Q4_K 输入预排改回原路径。没有采用出现逐位差异的跨查询 KV 扫描候选。
- 8K 单流两项和双流预填充三轮都达标。32K 仅单流预填充达标。双流解码若要达到 120 tok/s，256 个已确认预测的共同用时需降至 2.133 秒以内；本轮 8K、32K 的中位数为 2.495 和 3.389 秒。

### 历史结果和调度对照

**`dual14` 单流与双流**（传输清单 SHA-256 `5168cbba5e0a582b521521ebedc03a79d7f87896b6ab68e448ce49fc56bc4dbf`）。同一进程、同一套权重和两个已分配的槽。与 `dual10` 相比，新增三行单请求验证、两行草稿词表头及六行主干投影的专用调度。整卡显存每 150 ms 采样一次，峰值为 13,339 / 12,701 MiB。

| 每路实际输入 | 请求 | Prefill 三轮 | 中位数 | Decode 三轮 | 中位数 |
|---|---|---|---:|---|---:|
| 8,192 | 单流 | 1,899.65 / 1,904.64 / 1,857.24 | **1,899.65** | 78.20 / 75.15 / 73.22 | **75.15** |
| 8,192 | 双流 | 1,696.26 / 1,745.80 / 1,645.78 | **1,696.26** | 103.65 / 99.55 / 97.42 | **99.55** |
| 32,768 | 单流 | 1,594.75 / 1,573.51 / 1,562.32 | **1,573.51** | 59.41 / 58.74 / 58.27 | **58.74** |
| 32,768 | 双流 | 1,594.39 / 1,589.58 / 1,587.95 | **1,589.58** | 74.03 / 72.92 / 72.94 | **72.94** |

每档分别检查 3 条单流链和 6 条双流链。18 条链各 129 个预测位置，共 2,322 个，均与当次独立单步生成一致。两档的四组输入和独立参考链摘要也与早期 `dual3` 一致。8K 单流中位数达到 1,400 / 75 的目标，但第三轮解码低于 75；32K 单流只达到预填充目标。两档双流都低于 2,200 / 120。单独运行的 40 项投影、状态、调度与图回放等测试均通过。

**`dual10` 实验构建**（传输清单 SHA-256 `d18ad211c19d62660fb025e708cd0f61a2e882913829639d28687d2bee28d0e0`）。启用双卡 NextN 词表头、三行分块扫描、六行标量投影和提前发送。每 150 ms 采样一次，整卡显存峰值为 12,855 / 12,215 MiB。

| 每路实际输入 | Prefill 三轮 | 中位数 | Decode 三轮 | 中位数 |
|---|---|---:|---|---:|
| 8,192 | 1,743.74 / 1,730.21 / 1,758.39 | **1,743.74** | 99.47 / 97.78 / 96.37 | **97.78** |
| 32,768 | 1,599.86 / 1,566.52 / 1,583.28 | **1,583.28** | 71.49 / 70.66 / 70.38 | **70.66** |

两档各六条链，均与当次独立单步生成的参考链一致；四条独立参考链及输入的 SHA-256 也都与 `dual3` 一致。每条链含预填充首个预测和 128 个解码预测，共核对 1,548 个位置。两个深度均未达到 2,200 / 120 tok/s。`dual8` 的两档预填充中位数为 1,823.84 和 1,634.26，均高于 `dual10`，但解码只有 91.77 和 66.61；不同维护窗口的差值不能归因于某一项调度改动。

**8K 调度对照。** `dual11` 在同一进程内轮换三种预填充调度，三轮分别采用 ABC、BCA、CAB 顺序。A 为两个槽都算完再发送，B 为每完成一个 512 行输出就发送，C 在 B 上把下一子层的权重解包移到首次接收等待之前。两路合计 Prefill 中位数分别为 1,992.47、2,016.75 和 2,001.59 tok/s。B 比 A 高约 1.2%，三组范围有重叠，不能据此解释不同窗口间的全部波动。该对照只测 8K，不能替换双档结果。

**初始 `dual3` 对照**（基于 `ed041149` 的工作树，传输清单 SHA-256 `6852c09e470c024f8375023e6022fb9edb03ad141ce286660da51e3ec7c16520`）。整卡显存采样峰值为 13,353 / 12,213 MiB。

| 每路实际输入 | Prefill 三轮 | 中位数 | Decode 三轮 | 中位数 | 每轮接受的候选 / 提出的候选 |
|---|---|---:|---|---:|---:|
| 8,192 | 1,515.27 / 1,479.20 / 1,496.29 | 1,496.29 | 80.11 / 79.85 / 77.18 | 79.85 | 147 / 204（72.1%） |
| 32,768 | 1,397.86 / 1,400.76 / 1,396.18 | 1,397.86 | 59.30 / 57.60 / 58.25 | 58.25 | 137 / 216（63.4%） |

以上两档都未达到 2,200 / 120 的目标。每档每路三轮共 12 条链，各 129 个位置均与对应的独立单步链一致，累计 1,548 个位置。早期只把双路合成一次 1,024 行 GEMM，8K 第一路在下标 92 分叉；交叉试验在独立预填充加六行验证时两路都匹配，联合预填充加单步生成则复现分叉。`dual3` 因此共用解包后的权重，但将主干 GEMM 分成与独立路径相同的 512 行。`dual17` 的前馈特例同时合并行和输出通道，已在两张 V100 上逐位对照。该工作量的一致性不等于对任意提示、其他 CUDA 版本或其他引擎保证逐位相同。

同一构建启用真实分词器、TP2 权重和 F16 投影器，183 项测试全部通过。另一个窗口对 `mtp2` 服务并发发送不同长度的两个文本问题，交换流式和非流式请求后，回答摘要和用量均与串行请求一致。该 HTTP 检查不计入引擎吞吐。

**同一双流负载关闭草稿的对照。** `dual4` 窗口额外加 `--ablate --rounds 2`，在同一进程中按「MTP、无草稿、无草稿、MTP」运行。两种模式都使用相同的双路预填充和 FP16 KV；无草稿时用两行图各推进一步，不执行预测层，也不为它建立 KV。权重仍驻留，不能用此对照估算释放的显存。每条输出链均与独立参考相符。

| 每路输入 | 无草稿 Prefill | MTP=2 Prefill | 无草稿 Decode | MTP=2 Decode | Decode 提升 |
|---|---:|---:|---:|---:|---:|
| 8,192 | 1,545.34 | 1,503.64 | 64.10 | 77.84 | +21.4% |
| 32,768 | 1,429.91 | 1,424.48 | 52.82 | 57.92 | +9.7% |

此处为两轮中位数，不与前表三轮混算。8K 的另一次同步诊断中，51 次双路提案共 284 ms，主干六行验证共 2,624 ms，提交 GDN 快照共 33 ms；草稿状态回填（含尾步）共 81 ms。验证占用远高于提案，单独优化预测层不足以达到 120 tok/s。

### 复现双档实验

使用上面的 CUDA 环境，确保两卡空闲，从仓库根目录按 `dual17` 的配置运行。保留旧版可信基线的输出，勿用本轮结果覆盖：

```bash
unset Q38_PAIR_ROWS Q38_PP_OVERLAP Q38_PP_ALGO Q38_PP_MIB CUDA_LAUNCH_BLOCKING
export Q38_NEXTN_TP_HEAD=1 Q38_VERIFY_SCAN=4W-64-4 Q38_PAIR_EARLY_SEND=1
export Q38_MTP_SINGLE=1 Q38_VERIFY_SIX=1 Q38_VERIFY_SHORT=1
export Q38_PAIR_STRIPED=1 Q38_PAIR_JOIN_FFN=1 Q38_FULL_SOFTMAX=1
export Q38_VERIFY_TRIPLE=1 Q38_NEXTN_REPAIR=1
flock -n work/inference.lock work/venv-q38/bin/python -Bu benchmarks/q38_dual.py \
  --context 36864 --depth 8192 32768 --steps 128 --rounds 3 --task review \
  --include-single > work/candidate.jsonl
```

`--context` 和 `--depth` 都是**每路**的 token 数。每路先在独立的加速单步路径上生成参考链，再重置两个槽，按共同墙钟测量联合请求。Prefill 分子为两路实际输入之和，包含草稿 KV 建立和每块末行选词；Decode 分子为两路实际确认步数之和，不含预填充的首个预测，包括生成的 EOS，不含被拒绝的候选。计时包括提案、主模型验证、提交、草稿回填和任一路结束后的单路尾部。`accepted_hist` 每路三列分别是接受零、一、两个候选的轮数。`first_mismatch` 按路列出与独立参考的首个差异，`null` 表示无差异。若有差异，驱动会在打印诊断数据后以非零退出，不视作验收通过。`--serial-prefill` 用于隔离联合预填充的数值差异；`--breakdown` 会引入额外同步，不用于发布吞吐。

### 单请求与双流联合验收

使用 `Q38_MTP_SINGLE=1` 和 `--include-single` 时，每轮先在双槽实例上只运行第一个提示，再重置两槽并运行两个提示。`single_trial` 是只有一个请求使用 MTP 的单流计时，不是关闭草稿的 `reference`。`trial` 里 `solo_hist` 只记录一路结束后另一槽独自验证的轮次；`single_steps` 只记录逐步解码。两类请求均不把第一个预测计入解码步数。

将双档运行的标准输出保存在本地 `work/` 中。用[离线校验器](../benchmarks/q38_validate.py)对照另一次可信的、相同输入的双档运行。基线只需含两个槽的独立参考链，不必有单请求试验。示例：

```bash
python3 benchmarks/q38_validate.py work/candidate.jsonl --baseline work/baseline.jsonl --require-targets
```

校验器会核对输入摘要、两路独立单步链摘要、每轮的首个分叉位置、提交数和计时，再重算中位数。`--require-targets` 下退出码 0 表示四组指标都达到目标，1 表示数据有效但吞吐未达标，2 表示日志不符合验收要求。不要把两份日志指向同一次运行来证明跨版本一致性。

## 图文和缓存验收

双 V100 上启用真实语言权重、分词器、F16 视觉投影器及 TP2 后运行 123 项测试，全部通过。视觉编码器非对称图像与 NumPy 全层参考的相对 L2 误差为 `1.35e-5`。另用 [TP2 + 256K Seal4 + 单图](DEPLOY.md#27b-长缓存和单图) 启动 HTTP 服务，检查补全、流式多轮、中文短答、两张不同纯色图、图片后的纯文本复测及 532-token 数字检索。两卡 KV 各 2,369,781,760 字节，采样整卡峰值为 11,199 / 10,983 MiB。这是图文功能检查，**并未用图片填满 256K**。

同一台主机上，双卡按层 32K Seal4 和单卡主机传输 8K Seal4 也通过了上述 HTTP 图文检查。前者两张卡的采样峰值为 8,609 / 9,289 MiB，后者仅暴露一张 V100，峰值 13,131 MiB。单卡这里测的是功能，不用请求总用时推算解码速度。

另一独占窗口以完整 27B 模型逐档加载 Seal4，每档预热 128 个位置后重置，使用带递增编号的合成段落，在开头放置四位数、末尾提问。以下每档仅一轮，预填充墙钟包括每个 128-token 块的末行选词，不包括模型加载、模板分词和后续解码。每次生成 5 个 token（含 EOS），首个预测来自预填充，故最终占用比输入多 4 个位置。

| 预留容量 | 放置 | 每卡 KV（字节） | 实际输入（含模板） | 最终占用 | 预填充 | tok/s | 开头数字检索 |
|---|---|---:|---:|---:|---:|---:|---|
| 32K | 按层 | 310,902,784 | 32,732 | 32,736 | 152.91 s | 214.06 | 正确 |
| 128K | 按层 | 1,193,279,488 | 988 | 992 | 3.00 s | 329.77 | 正确 |
| 256K | TP2 | 2,369,781,760 | 8,156 | 8,160 | 21.16 s | 385.42 | 正确 |

**这组 Seal4 检索最长实际输入为 32,732 个 token。** 128K、256K 两档验证了缓存分配及较短请求，不是满深度验收。[Seal4 算子测试](../tools/test_q38_seal.py)另以已知历史检查末位置计算，不替代整模型读入。三个长度和并行模式不同，不能据此推算压缩加速比或通用长文本质量。

## 双槽 256K 对照 llama.cpp

2026-12-16，`ctx256a/ctx256test1`，同一台双 V100-SXM2 16 GB 主机、同一窗口先跑 llama.cpp 再跑 MnemeVolta。两边使用同一份 Qwen3.8-27B `UD-Q4_K_M` GGUF 和相同的两组代码评审输入 ID，**实际分配 2 × 262,144 个位置**。单流只用第一槽；双流按两路总 token 数除以墙钟。每个活跃槽实际输入 8,192 token，分成 128-token 块，首个预测算入预填充计时；随后固定解码 128 步，不因 EOS 提前结束。活跃槽最终占用 8,320 个位置，单流的第二槽始终为空但保留分配。不含加载、分词、预热、重置和 HTTP。各阶段独立取三轮中位数，单位 tok/s。

| 引擎 | 负载 | Prefill 三轮 | 中位数 | Decode 三轮 | 中位数 |
|---|---|---:|---:|---:|---:|
| MnemeVolta | 单流 | 386.51 / 382.54 / 387.37 | **386.51** | 8.09 / 8.66 / 8.71 | **8.66** |
| llama.cpp | 单流 | 351.02 / 351.23 / 351.70 | **351.23** | 35.03 / 35.01 / 35.02 | **35.02** |
| MnemeVolta | 双流合计 | 385.24 / 384.27 / 385.49 | **385.24** | 8.35 / 8.47 / 8.67 | **8.47** |
| llama.cpp | 双流合计 | 350.46 / 350.43 / 350.29 | **350.43** | 59.42 / 59.41 / 59.38 | **59.41** |

按未舍入的中位数计算，MnemeVolta 单流 / 双流预填充分别快 **10.04% / 9.94%**，解码分别慢 **75.28% / 85.75%**。**预填充有优势，但固定 128 步生成的解码明显落后。**

- **MnemeVolta：** 实验驱动在双卡 TP2 eager 路径上共享权重，独立分配两套 Seal4 KV 和 GDN 状态。两路轮转预填充和解码，不合批、不用 CUDA 解码图、不开 MTP。每卡每槽实分配 2,369,781,760 字节 KV（两槽每卡 4,739,563,520 字节，不含 GDN）。GPU 0 / 1 整卡采样峰值 **13,371 / 13,373 MiB**（150 ms）。三轮单流与双流的槽 0 输出摘要一致，槽 1 在双流三轮自身一致，每条链含首个预测及随后 128 步。
- **llama.cpp：** `c0bdc415ba4e845d6d26dc952148a2be50bd4201`，按层 1:1 切分，日志确认 66/66 层卸载到 GPU；K/V 均 `Q4_0`，关闭统一 KV，回读总容量 524,288、每槽 262,144、槽数 2。每卡 KV 4,608 MiB，GPU 0 / 1 整卡采样峰值 **14,539 / 15,559 MiB**（150 ms）。双流按槽轮转预填充，每次解码合批推进两个序列，不开 MTP。核对两槽实际位置，未验证跨引擎输出链一致。

这是同容量的**两套引擎配置**对照，不是同 KV 格式、同调度的消融。未测 32K 实际输入或 256K 满深度，也未把这组实验驱动作为部署支持；上文每槽 36,864 的 MTP=2 路径不参与计算。实验快照清单 SHA-256 为 `56f5bc9c0bb6b080515d1865f8cdf5353148eb7adedf4825d98b142cd9b3cede`。维护结束后原服务恢复，文本与图像冒烟均通过，`NRestarts=0`。

## 双槽 256K Seal4 流水线

`ctx256pipe1/ctx256pipebench` 在同一台双 V100 上复用上节两路输入 ID，分别预留两个 262,144 位置的 Seal4 槽，每路实际输入 8,192 token、解码 128 步，各三轮。迁入第 17 轮的 512 行投影分块、权重复用、合并 gate/up 与双流条带交换；外层输入块为 2,048 token。完整注意力仍走 Seal4 解压与扫描，解码仍为 eager 逐槽执行，启用向量投影与半精度部分和交换；不使用解码图或 MTP。

| 负载 | Prefill 三轮 | 中位数 | Decode 三轮 | 中位数 |
|---|---:|---:|---:|---:|
| 单流 | 942.09 / 944.99 / 944.61 | **944.61** | 17.43 / 17.28 / 17.29 | **17.29** |
| 双流合计 | 1,036.98 / 1,031.91 / 1,027.01 | **1,031.91** | 17.07 / 17.16 / 17.14 | **17.14** |

相对上节旧 Seal4 路径，单流 / 双流 Prefill 快 **144.40% / 167.86%**，Decode 快 **99.68% / 102.45%**。相对同容量历史 llama.cpp，Prefill 快 **168.94% / 194.47%**，Decode 仍慢 **50.63% / 71.15%**。这里是跨窗口、组合配置比较，不是同窗口复测或单个优化的消融。

9 条实测链共 1,161 个预测位置，均与同配置各槽独立预填充、单步解码参考一致。与上节旧 eager Seal4 摘要相比，槽 0 不同，槽 1 一致；不声称旧路径或 llama.cpp 的输出等价。两卡采样峰值均为 13,959 MiB（150 ms）；原服务恢复，文本与图像冒烟通过，`NRestarts=0`。

### Seal4 单步解码图

`ctx256graph1/ctx256graphbench` 同容量同输入，再加入分桶 CUDA 图和按查询边界复用的 Seal4 尾部解压；仍不启用 MTP，双流解码仍逐槽，没有合批。图按实际位置捕获有限 8K 窗口，跨桶重建，直接绑定独立的 Seal4 池和 GDN 状态，无 FP16 历史镜像。预建当前工作深度的图，捕获不计入吞吐。

| 负载 | Prefill 三轮 | 中位数 | Decode 三轮 | 中位数 |
|---|---:|---:|---:|---:|
| 单流 | 893.51 / 920.86 / 919.59 | **919.59** | 44.93 / 42.29 / 41.76 | **42.29** |
| 双流合计 | 1,030.55 / 1,019.57 / 1,003.25 | **1,019.57** | 43.87 / 42.84 / 41.87 | **42.84** |

同窗口的 9 条实测输出链（1,161 个预测位置）均匹配各槽独立的 eager Seal4 参考。七项测试通过，覆盖窗口边界、最后一个缓存位置、跨桶重建、槽隔离和复位。两卡采样峰值 **14,015 / 14,055 MiB**。相对历史 llama.cpp，单流 / 双流 Prefill 快 **161.82% / 190.95%**，单流 Decode 快 **20.76%**，双流 Decode 仍慢 **27.88%**。这是跨窗口参考；同窗口原服务恢复，文本与图像冒烟通过，`NRestarts=0`。

### Seal4 Prefill 1,800 目标复测

`ctx256fast3/ctx256fastbench` 在同一双 V100、同样 2 × 262,144 Seal4 容量和两路 8,192-token 输入上，开启 4096-key Tensor Core common-prefix、四个 128-row band 的历史 tile 复用、512-row 提前编码、融合 raw/decoded suffix 扫描，以及 512-row TP2 投影、joined FFN、striped exchange 和分桶 decode graph。

| 负载 | Prefill 三轮 | 中位数 | Decode 三轮 | 中位数 |
|---|---:|---:|---:|---:|
| 单流 | 1,716.64 / 1,625.36 / 1,608.76 | **1,625.36** | 45.31 / 40.84 / 40.53 | **40.84** |
| 双流合计 | 1,979.71 / 1,890.57 / 1,810.04 | **1,890.57** | 58.49 / 56.88 / 56.19 | **56.88** |

双流 Prefill 首次超过 **1,800 tok/s**，单流尚未达到。相对历史 llama.cpp，单流 / 双流 Prefill 快 **362.76% / 439.50%**；Decode 分别快 **16.63%**、慢 **4.26%**。13 项候选测试通过，服务恢复和图文冒烟通过，`NRestarts=0`。阶段同步诊断显示 bulk GEMM/softmax 仍约占 1.10 s；完整诊断含同步为 10.52 s，不用于吞吐表。

候选输出与当次独立 Seal4 参考链一致，但两个槽摘要都不等于早期 `graph1` 的归档摘要。本轮同时改变了 Tensor Core 前缀和缓存调度，不能把差异归因于某个单项，也不宣称与旧 eager Seal4 或 FP16 MTP 链逐 token 等价。后续 MTP 对照以本轮的独立链为参考；单流 Prefill 离 1,800 tok/s 仍差约 10.7%。

### 双槽 256K Seal4 原生 MTP=2

`ctx256mtp1/ctx256mtpbench`：同一双 V100、相同 8K 代码评审输入，双槽各实分配 262,144 位置、每路实际解码 128 步。复用第 17 轮的三行 / 六行主干验证投影和三 FP16 交换。每行验证读取自己因果可见的 Seal4 / FP16 尾部，拒绝的行不推进游标；草稿也使用两套 Seal4 KV（GPU 0 合计 565 MiB），关闭第 17 轮的草稿修复图，由主干确认后的隐藏状态重算接受前缀。

| 负载 | Prefill 三轮 | 中位数 | Decode 三轮 | 中位数 |
|---|---:|---:|---:|---:|
| 单流 | 950.32 / 941.09 / 927.13 | **941.09** | 62.68 / 60.26 / 60.16 | **60.26** |
| 双流合计 | 1,015.61 / 1,005.53 / 1,000.05 | **1,005.53** | 81.48 / 79.65 / 77.63 | **79.65** |

与独立、无草稿的 Seal4 单步图参考逐一核对，9 条链的 **1,161 / 1,161** 个预测位置一致，两路独立参考摘要也与上一窗口相同。12 项测试均通过（含压缩边界、拒绝后重放、缓存桶切换及草稿回填）。两卡采样峰值 **15,957 / 15,795 MiB**，不宜加挂其他模型。相对历史 llama.cpp，单流 Prefill / Decode **+167.94% / +72.09%**，双流 **+186.94% / +34.07%**，不是同窗口配对；两套引擎的 KV 和草稿配置不同。未测双槽填满或 32K 实际输入，吞吐仍低于第 17 轮的双槽短 FP16 配置。源码清单 SHA-256 为 `30732dc77c2b719073c8a9ec11743370755daa3fb8df273cf14319972bd00c6a`，原服务恢复且图文冒烟通过，`NRestarts=0`。

### 运行双槽 Seal4 基准

[隔离驱动](../benchmarks/q38_seal_pair.py)不改服务默认配置。下例复用 `review` 的两路输入生成器；输入文件两行分别是两个槽的十进制 token ID，仅留在本地。按 [构建说明](BUILD.md#qwen38-27b)准备权重、分词器及 Python 环境，确保两卡独占。

```bash
py=work/venv-q38/bin/python
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$PWD/benchmarks${PYTHONPATH:+:$PYTHONPATH}"
run=$(mktemp -d work/seal-pair.XXXXXX)
umask 077
"$py" -B - >"$run/ids.txt" <<'PY'
from tokenizers import Tokenizer
from q38_long import code_prompt
tok = Tokenizer.from_file('work/qwen38/tokenizer.json')
for slot in (0, 1):
    print(*code_prompt(tok, 8192, 'review', variant=slot))
PY
unset Q38_PAIR_ROWS Q38_PP_OVERLAP Q38_PP_ALGO Q38_PP_MIB Q38_SEAL_BULK CUDA_LAUNCH_BLOCKING
export Q38_PAIR_EARLY_SEND=1 Q38_PAIR_STRIPED=1 Q38_PAIR_JOIN_FFN=1 Q38_SEAL_SUFFIX_REUSE=1
flock -n work/inference.lock "$py" -Bu benchmarks/q38_seal_pair.py \
  "$run/ids.txt" 128 3 both 2048 --pipelined --decode-graph >"$run/seal.jsonl"
```

此命令测非 MTP 单步图，对照仍由同一 Seal4 配置独立生成。没有 `--decode-graph` 时使用 eager 解码；如需重现最早逐槽轮转基线，移除 `--pipelined --decode-graph`，分块改为 `128` 并关闭 `Q38_SEAL_SUFFIX_REUSE`。

复测 `ctx256mtp1` 的原生 MTP=2 时，沿用 CUDA 环境和流水线开关，使用同一输入生成器的双流驱动（不需传 `ids.txt`）：

```bash
unset Q38_NEXTN_REPAIR Q38_SEAL_BULK Q38_SEAL_NEXTN_GRAPH Q38_VERIFY_SEAL_BATCH
unset Q38_SEAL_SHARE_GDN Q38_SEAL_NEXTN_REUSE_ANCHOR Q38_VERIFY_SEAL_IO Q38_VERIFY_SEAL_HOT
export Q38_MTP_SINGLE=1 Q38_NEXTN_TP_HEAD=1 Q38_VERIFY_SIX=1 Q38_VERIFY_SHORT=1 Q38_VERIFY_TRIPLE=1
flock -n work/inference.lock "$py" -Bu benchmarks/q38_dual.py \
  --seal4 --context 262144 --depth 8192 --steps 128 --rounds 3 --include-single >"$run/seal-mtp.jsonl"
```

### Seal4 Decode 对照与当前结论

之前约 **80/100 tok/s** 的路径来自 `dual17` 的 FP16、36K 槽原生 MTP=2：单流 77.42、双流 102.60。每路 NextN 连续提出两个候选，再由三行/六行 TP2 验证图一次确认最多三行；还使用了双卡 NextN 词表头、`4W-64-4` 并行验证扫描、每包三个 FP16 的跨卡交换，以及已确认锚点的草稿回填。单步参考约 49 tok/s；102.60 是两路确认输出之和，不是单步内核速度。

双 256K Seal4 的原生 MTP=2 在关闭 Tensor Core 前缀时复测（`ctx256mtp3`）为单流 **60.25**、双流合计 **78.93 tok/s**。三轮的 1,161 个预测位置均与独立 Seal4 参考一致。该组与 `dual17` 的缓存格式、扫描核、草稿回填乃至接受计数不同：8K 双流联合验证分别是 53 轮和 51 轮，不能把全部延迟差归给某一项。

`ctx256decode1` 在同一窗口组合了快速 Prefill 和 MTP=2。候选启用按深度重建的草稿图、槽内三行共用历史解压；对照关闭这两项。两边均共用串行 B3/B6 的 GDN 快照缓冲，但不共享请求状态，使用同一输入、同一预填充路径。各档三轮中位数：

| 路径 | 单流 Prefill | 单流 Decode | 双流 Prefill | 双流 Decode |
|---|---:|---:|---:|---:|
| 逐行解压、eager 草稿 | 1,587.12 | 54.99 | 1,815.82 | 73.65 |
| 共用解压、草稿图 | **1,616.61** | **59.49** | **1,870.16** | **80.60** |

同窗口 Decode 分别提升 **8.19% / 9.43%**；组合单独跑两次进程，未交叉轮换，不按单项归因。两边各 **1,161/1,161** 个预测位置对齐独立单步链，链摘要也与此前同数值路径的 `ctx256fast3` 一致，候选接受计数不变。候选显存峰值 **15,567 / 14,687 MiB**，20 项测试全部通过，原服务文本与图像冒烟通过、`NRestarts=0`。候选仍未达到 80 / 100；继续优化时应保持每行自身的 scan 边界和归约顺序，不借用完整 FP16 历史镜像。源码传输清单 SHA-256：`a326150027566f354379b26fc3d61bc3e17501853bf43b70de37edd2331eda1f`。

- **`ctx256decodetile2`：** 将 `4W-64-4` 改为扫描 Seal4 解压后的局部窗口，未通过拒绝重放及窗口边界的逐位对照。移出运行路径，不进入整模计时。
- **`ctx256decodeanchor1`：** 保持草稿图和共用解压，只切换 `Q38_SEAL_NEXTN_REUSE_ANCHOR`。开启后复用立即前一轮的锚点 KV；接受的后续行仍用主模型的真实隐藏状态重算。单流 Decode **57.51 → 58.71 tok/s（+2.09%）**，双流 **78.16 → 80.22 tok/s（+2.63%）**。两组各 1,161 个预测位置和接受计数均一致。25 项测试通过（包括草稿回填逐位对照），1 项跳过。独立的阶段诊断超时，不计入这两组成对计时；原服务恢复，图文冒烟均通过。

**`ctx256decodeio1`：** 保留上述草稿图、锚点、共用解压与 GDN 快照，候选再合并三行 KV 准备／编码收尾，并复用每槽每层从位置 128 起最多 2,048 个已经提交且封存的位置。复用缓存不含未确认行；每槽重置会清除有效标记。仍分配两个 256K Seal4 槽，无全长 FP16 镜像。8K 实际输入、每路 128 步、三轮中位数如下（tok/s）：

| 路径 | 单流 Prefill | 单流 Decode | 双流 Prefill | 双流 Decode |
|---|---:|---:|---:|---:|
| 关闭三行合并和有限复用 | 1,565.70 | 57.56 | 1,785.21 | 79.11 |
| 开启两项 | **1,566.36** | **59.34** | **1,847.99** | **81.92** |

候选单流 Decode 三轮为 **59.70 / 59.34 / 58.43**，双流为 **82.77 / 81.68 / 81.92**。相对同窗口对照分别 **+3.10% / +3.56%**；未拆分两个开关的单项收益，也不将连续两次进程的 Prefill 波动归因于 Decode 改动。两组各 **1,161/1,161** 个预测位置匹配同数值路径的 `ctx256fast3` 独立链，接受计数一致。候选峰值 **15,699 / 14,819 MiB**，比对照每卡多 132 MiB；28 项测试通过、1 项跳过。另行阶段诊断超时，不计入吞吐。原服务恢复，图文冒烟均通过，`NRestarts=0`。传输清单 SHA-256：`359bb3f7f171e95292fb0dbd7bfabc917592068a220ac9c24c37ed1d12b6f893`。

相对[同容量、同输入的历史 llama.cpp](#双槽-256k-对照-llamacpp)，候选单流 Prefill / Decode 分别快 **345.96% / 69.47%**，双流合计分别快 **427.35% / 37.91%**。这不是同窗口比较，且 llama.cpp 用 `Q4_0`、不开 MTP。256K 是预留容量；本组未测 32K 实际输入或双槽填满，也不是 HTTP 服务基准。

#### 复现双槽 Seal4 MTP 解码对照

沿用上文的 CUDA 环境，确保两张卡独占。`ctx256decodeio1` 的候选和对照按以下顺序在两个进程分别运行；两组只切换三行准备／收尾合并和有限历史复用。

```bash
set -euo pipefail
umask 077
py=work/venv-q38/bin/python
run=$(mktemp -d work/seal-mtp.XXXXXX)
unset Q38_PAIR_ROWS Q38_PP_OVERLAP Q38_PP_ALGO Q38_PP_MIB CUDA_LAUNCH_BLOCKING Q38_NEXTN_REPAIR
export Q38_PAIR_EARLY_SEND=1 Q38_PAIR_STRIPED=1 Q38_PAIR_JOIN_FFN=1 Q38_SEAL_SUFFIX_REUSE=1
export Q38_MTP_SINGLE=1 Q38_NEXTN_TP_HEAD=1 Q38_VERIFY_SIX=1 Q38_VERIFY_SHORT=1 Q38_VERIFY_TRIPLE=1
export Q38_SEAL_BULK=1 Q38_FULL_SOFTMAX=1 Q38_SEAL_BATCH_PREFIX=1
export Q38_SEAL_EARLY_CODEC=1 Q38_SEAL_SUFFIX_FUSED=1
export Q38_SEAL_NEXTN_GRAPH=1 Q38_VERIFY_SEAL_BATCH=1 Q38_SEAL_SHARE_GDN=1
export Q38_SEAL_NEXTN_REUSE_ANCHOR=1
args=(--seal4 --context 262144 --depth 8192 --steps 128 --rounds 3 --include-single)
Q38_VERIFY_SEAL_IO=1 Q38_VERIFY_SEAL_HOT=2048 \
  flock -n work/inference.lock "$py" -Bu benchmarks/q38_dual.py "${args[@]}" >"$run/candidate.jsonl"
Q38_VERIFY_SEAL_IO=0 Q38_VERIFY_SEAL_HOT=0 \
  flock -n work/inference.lock "$py" -Bu benchmarks/q38_dual.py "${args[@]}" >"$run/control.jsonl"
```

两份输出各包含输入摘要、两条独立单步参考、三轮单流和双流结果。核对输入与参考摘要相同、`first_mismatch` 均为 `null`、每路 `decoded=128`，再比较 `single_median` 和 `median`。复测 `ctx256decode1` 时两边都关闭锚点复用、三行准备／收尾合并和有限历史复用，对照再关掉 `Q38_SEAL_NEXTN_GRAPH` 与 `Q38_VERIFY_SEAL_BATCH`。

## 编译基线

先按 [Qwen3.8 构建说明](BUILD.md#qwen38-27b) 准备 Python 环境、CUDA 12.x、权重和分词器。以下均从仓库根目录在同一个 Bash 中运行。需 CMake、支持 C++17 的 g++ 以及两张独占的 V100。已有干净且版本一致的 llama.cpp 仓库可略过克隆与检出。

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=8
export CUPY_CACHE_DIR="$PWD/work/cupy-q38"
ll="$PWD/work/llama.cpp"
rev=c0bdc415ba4e845d6d26dc952148a2be50bd4201
git clone https://github.com/ggml-org/llama.cpp.git "$ll"
git -C "$ll" checkout --detach "$rev"
test "$(git -C "$ll" rev-parse HEAD)" = "$rev"
git -C "$ll" diff --exit-code HEAD --
cmake -S "$ll" -B "$ll/build-sm70" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DGGML_CUDA_GRAPHS=ON
cmake --build "$ll/build-sm70" --target llama -j 4
bin="$ll/build-sm70/bin"
g++ -std=c++17 -O3 -I"$ll/include" -I"$ll/ggml/include" \
  -DQ38_LLAMA_REV=$(git -C "$ll" rev-parse HEAD) benchmarks/q38_llama.cpp \
  -L"$bin" -Wl,-rpath,"$bin" -lllama -lggml -lggml-base -o work/q38-llama
export LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ldd work/q38-llama
```

驱动在编译时检查[固定提交](https://github.com/ggml-org/llama.cpp/commit/c0bdc415ba4e845d6d26dc952148a2be50bd4201)。检查 `ldd` 中的 `libllama` 和 `libggml*` 都指向刚构建的目录，避免旧动态库覆盖；版本宏不能代替这项检查。

## 顺序运行

在两卡空闲、没有其他推理进程时运行。`flock` 只防止同时运行遵循同一把锁的进程。保留显卡型号、驱动、构建参数、项目提交及每次运行的日志。显存由外部按相同频率逐卡采样，报告采样周期和基线占用；驱动不把分配量当作显存峰值。

```bash
nvidia-smi
py=work/venv-q38/bin/python
b=benchmarks/q38_compare.py
m=work/qwen38
run=$(mktemp -d work/q38-run.XXXXXX)
args=(--depth 512 --steps 32 --chunk 128 --repeats 3 --kv fp16)
flock -n work/inference.lock "$py" "$b" run llama "$m" --llama-bin work/q38-llama "${args[@]}" \
  >"$run/llama.jsonl" 2>"$run/llama.log"
for engine in layer tp; do
  flock -n work/inference.lock "$py" "$b" run "$engine" "$m" "${args[@]}" \
    >"$run/$engine.jsonl" 2>"$run/$engine.log"
  "$py" "$b" compare "$run/llama.jsonl" "$run/$engine.jsonl" | tee "$run/$engine-summary.json"
done
```

检查 `llama.log` 的版本、层卸载、Flash Attention、K/V 类型和两卡放置。驱动请求 `layer` 1:1、`n_gpu_layers=99`、8 个 CPU 线程、GPU KV 和 FP16 K/V；不要把静默回退或部分卸载当作相同配置。输入嵌入可以映射在主机。MnemeVolta 的 `layer` 是 32+32 层，`tp` 才是张量并行；比较 `tp` 时基线仍是 llama.cpp 按层切分。

- [Python 驱动](../benchmarks/q38_compare.py) 每次运行都用同一加载器校验 `Qwen3.8-27B-UD-Q4_K_M.gguf` 和 `tokenizer.json` 的 SHA-256 及权重布局。不重新量化，不加载 MTP。MnemeVolta 会在加载时将四个 3 位矩阵展开为 FP16；使用同一原文件不表示内部存储和计算精度相同。
- 默认公开文本为脚本内生成的图书馆日记。固定分词器、`add_special_tokens=False`、无聊天模板，截取开头 512 个 ID。llama.cpp 从标准输入直接接收这些 ID，不再分词。默认 `input_sha256` 为 `eb1a46eb5b76e8ccbc399ddef27dab8ec02b758bfb8908c87b023471d54b5aec`，对十进制 ID 以单空格连接、末尾一个 LF 的 ASCII 字节计算。也可给所有运行加相同的 `--text 文件名`，要求 UTF-8 且长度足够。日志含完整输出 ID，使用私有文本时请勿公开。
- 其他工作量须两边同时改，`depth + steps <= 8192`，`chunk` 不超过目标支持的块长。仅 MnemeVolta 可选 `--kv seal4`，此时 `same_kv=false`；不要标成同精度。纯 CPU 的协议测试：`python3.11 -m unittest tools.test_q38_compare`，不代表实机验收。

## 计时与判读

每个引擎单独加载；`ready` 后每轮重置槽和递推状态并同步，不复用前缀。用单调墙钟计时，排除校验、加载、分词、重置、长度检查和日志。预填充包含每块末行的贪心选择；解码每步回填上一步的预测，即使遇到 EOS 也执行固定步数。两边都检查前 248,077 行有限值，并将每次预测同步返回主机；llama.cpp 在 CPU 扫描 logits，MnemeVolta 在 GPU 归约。包含各引擎驱动与同步开销，不是纯 CUDA 内核时间。

`result` 每轮给出 `prefill_s`、`decode_s`、`prefill_tps`、`decode_tps`、`end_per_slot` 和 `chain`。默认末位置计数 544，链有 33 项：下标 0 是预填充最后的预测，1–32 是解码结果。`done.stable` 表示同引擎预热与所有实测轮的链完全相同。日志缺失、配置不符或计时不自洽时，`compare` 不生成报告。

`trial=0` 是同样长度的完整预热，不参加统计。分别取三轮 `512 / prefill_s` 和 `32 / decode_s` 的中位数，`throughput_gain_pct` 为 `(候选中位数 / 基线中位数 − 1) × 100`。`chains` 逐轮列出对应位置相等数 `matched`、链长 `total`、首个差异 `first_mismatch`（全同为 `null`）和所有差异位置 `mismatches`。两边分别自由生成，分叉后输入历史可能不同；位置相等率不是相同前缀下的准确率。链不稳定或跨引擎有差异时仍输出计时，应一并报告，不能据此声称数值等价。

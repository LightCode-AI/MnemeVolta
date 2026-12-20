# 双 V100 八路文本解码

按[构建说明](BUILD.md#可选的-v2-双分片文本构建)在新的工作目录编译原生运行库和对应模型的优化图。同一张图包含单行、双行、四行和八行完整词表入口。Unsloth 与 AtomicChat v6 分别使用各自的布局、图和权重。两套模型的有效词表均为 248,077，TP2 每张卡的物理行宽为 124,160。见[吞吐与正确性结果](PERFORMANCE.md#八路文本引擎)。

## 启用

八路实测使用 `LongTarget`、`FlexSession` 和两个独立的 Disco 工作进程。加载八个常驻槽并为每槽预留计算空间，按 `widths=[4,8]` 创建调度器。每个槽拥有独立的 KV、循环状态和 PLE 历史。保留当前服务的启动参数，仅更改 `max_batch_size` 无法启用此调度器。生产 HTTP 服务仍沿用自己的双槽入口。

环境变量需在父进程和两个工作进程启动前设置。部分变量由运行库在第一次调用时读取，部分内核也会被 CUDA Graph 捕获。变更后重建会话。下表为覆盖原有优化配置的选项。

| 选项 | 未设置时 | 作用 |
|---|---|---|
| `MLC_DECODE8_ATTN` | 开 | 八个独立文本请求共用一组封存、位置准备、读取和注意力扫描内核。设为 0 回到逐行路径。 |
| `MLC_DECODE8_SELECT` | 开 | 合并稀疏选组。设为 0 使用原单行选组，保留其他批量计算。 |
| `MLC_DECODE8_DENSE` | 开 | 采用测过的 Q8 和 BF16 投影分块。设为 0 关闭这部分特化。 |
| `MLC_DECODE8_MHC` | 开 | 在残差下投影中同时复用八个请求的激活和权重。设为 0 禁用。 |
| `MLC_DECODE8_LOCAL` | 关 | 设为 1 启用 `batch_decode_b8_local` 和 `forward_batch_local8`。仅限八行贪心选词，较早的图保持关闭。 |
| `MLC_DECODE8_COMPACT` | 关 | 设为 1 允许在八槽专用工作进程的 GPU 权重内重排 Q8，避免完整的额外副本。需要 v2 布局、`MLC_NATIVE_Q8_PLANES=1` 和 `MLC_NEXT_EXPAND=1`。 |

关闭全部新增路径可将表中各项设为 0。关闭预排时同时设 `MLC_NATIVE_Q8_PLANES=0` 和 `MLC_NEXT_EXPAND=0`。显存预算按单卡分别计算，两秩中更紧张的一张决定是否启用。控制器的 `MLC_NATIVE_LOCAL_TOP1` 是旧的单槽选项，八路保持为 0。

## 独立八路基准

进入已编译的组合源码根目录。以下命令不会启停服务。第一条仅检查模型和图。正式运行需要独占两张空闲 GPU。

```bash
bash deploy/decode8_bench.sh --check
bash deploy/decode8_bench.sh --depth 512 --steps 128 --rounds 5 --verify
MLC_DECODE8_COMPACT=1 bash deploy/decode8_bench.sh --depth 8192 --steps 128 --rounds 3 --verify
```

该工具默认启用完整 Q8 副本和局部选词。可用 `QV_Q8_PLANES=0` 关闭副本，或用 `MLC_DECODE8_LOCAL=0` 选择完整词表。默认输入为固定种子的合成词号，用于本机检查。指定 `--input requests.json` 可读入实际输入，文件应包含 8 个互不相同的整数数组，每个数组长度需等于 `--depth`。输入会影响专家路由和吞吐，研发报告使用的真实切片未随包分发。

`--verify` 会先独立跑八次单路完整词表，再对所有生成位置逐一检查。工具为每槽保存预填充状态，先预热最多 8 步，每个计时轮从相同的状态开始，最后一轮换序核对且不计入普通轮中位数。输出包括首步、P50、P95、总速和单路平均速度。生成链只记录摘要。128K 每路的主机快照和预填充开销较大。

## 数据和数值保证

- 只有八个真实请求都在场时才调用八行图。调度器允许乱序和暂停，物理通信行号和逻辑槽号独立。任何一次提交后发生错误均需丢弃会话，禁止重试已经生效的部分更新。
- 快速注意力要求每行有至少 128 个已提交的文本位置、Seal4、64 维旋转、2,051 个候选位置以及足够的已有工作区。图像请求、较短请求及不匹配配置使用原路径。每层写入前先核对所有层的封存位置，使用各槽自身的 RoPE 表或切片。稀疏位置用负数屏蔽，按原有顺序合并。每行的 4-token 组和 16-token 封存边界独立。
- 稠密点积保持原有 32 条 FP32 累加链和归约顺序。BF16 仅按位扩展，Q8 仅重排码字与尺度。按描述符检查实际布局，类型不同或奇数偏移走通用按字节读取逻辑。不压缩额外位数，不共用不同请求的隐状态。
- 局部选词在每张卡仅归约有效行，分数相同取较小的全局词号。每卡提供 8 对分数和词号，通信输入共 64 字节。非法分数使结果无效。要完整分数或实施其他采样策略，使用完整词表图。
- 可选的紧凑模式只在首次计算前重排进程私有的 GPU 副本，退出时还原。必须使用独立工作进程，不能把这些权重同时交给其他图或流。常驻临时区为每卡 13,438,976 字节，转换单卡词表时临时使用约 515.3 MiB 主机内存。非常规尾块按需还原成原始 GGUF 块。文件内容保持不变。模型启动异常后销毁工作进程再加载。
- 满配 128K 测量的每槽容量为 131,200，即 131,072 个输入位置加 128 个生成位置。工程上限不等于每种模型或并发配置都能放入显存。

## 独立复核

在组合源码根目录运行 `python -B -m unittest discover -s tools -p 'test_*.py'`。下列 C++ 测试只需要 C++17 编译器。

```sh
p=overlay/mlc-qwen4-exp
g++ -O2 -std=c++17 "$p/tests/cpp/compact8_test.cc" -o /tmp/check-compact8
/tmp/check-compact8
g++ -O2 -std=c++17 "$p/tests/cpp/prefill_scratch_test.cc" -o /tmp/check-scratch
/tmp/check-scratch
```

在独立 Linux SM70 环境中，CUDA 测试需使用已编译的正式对象，以下命令采用默认 Ninja 目录。运行时选择独占的空闲 GPU。

```bash
p=overlay/mlc-qwen4-exp
obj=work/mlc-build/CMakeFiles/mlc_llm_objs.dir/cpp
nvcc -O3 -std=c++17 -arch=sm_70 -I"$p/cpp/gguf_native" -I"$p/cpp/sealkv" \
  "$p/tests/cpp/decode8_test.cu" \
  "$obj"/gguf_native/{gguf_kernels,push_q8,mhc_pair,mhc_mix_fast,shared}.cu.o \
  "$obj"/sealkv/{volta_attention,volta_seal_codec}.cu.o -ldl -o /tmp/check-decode8
CUDA_VISIBLE_DEVICES=0 /tmp/check-decode8
CUDA_VISIBLE_DEVICES=1 /tmp/check-decode8
```

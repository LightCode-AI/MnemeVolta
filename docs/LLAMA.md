# MnemeVolta 与 llama.cpp：双 V100，2 × 256K

**预填充吞吐提高 28.4%，解码吞吐提高 1.7%。** 在同一台双 Tesla V100-SXM2 16 GB 主机上，两套引擎都分配两个独立的 256K 槽，使用同源 Qwen4-35B-A3B `UD-Q4_K_M` GGUF 和同一对输入 ID 文件。每路实际输入 8,192 个 token，随后各解码 128 步。下表是同一组工作负载的三轮中位数，吞吐均为双流合计。

| 引擎 | KV 格式 | 两路预填充用时 | 预填充 | 解码 |
|---|---|---:|---:|---:|
| **MnemeVolta** | Seal4 | **7.09 s** | **2,312.09 tok/s** | **114.93 tok/s** |
| llama.cpp | INT4：`Q4_0` / `Q4_0` | 9.10 s | 1,800.22 tok/s | 113.01 tok/s |

读完两份输入，MnemeVolta 少用约 **2.01 秒**。后续 256 个解码步的总耗时为 2.23 秒和 2.27 秒，差距很小。增幅按未舍入的吞吐中位数计算，不能把 28.4% 当作整个请求的加速比。每槽最终使用 8,320 个位置；**256K 是分配容量，不是测试时已读入的文本长度。**

## 两边如何计时

使用两段不同文本的前 8,192 个 token，不额外加特殊标记，也不重复填充。每个引擎单独运行，先按每路 512 个输入、8 步解码预热，正式轮次之间重置序列，不复用前缀。两边均以 512 个 token 为一块轮转预填充，计至两路首个预测都可用；随后贪心解码固定步数，不因 EOS 提前结束。不启用草稿或 MTP。时间包括各自的采样开销，不含模型加载、分词、重置和 HTTP 排队。

### MnemeVolta

[双流驱动](../benchmarks/mneme_dual.py)复用部署图与运行库，将运行时 Seal4 容量改成每槽 262,144 个位置，而不修改服务默认值。TP2 按张量切分，两槽逐步轮转，GPU 执行贪心归约。两个槽在每张卡上分别分配 910,090,240 字节，计时前后都检查物理分配与序列长度。每卡显存采样峰值 14,665 MiB。各轮每槽的 129 个预测 ID（含预填充首个预测）与 MnemeVolta 自身的历史生产基准一致；这不代表跨引擎输出一致。

### llama.cpp

- [llama.cpp `c0bdc41`](https://github.com/ggml-org/llama.cpp/commit/c0bdc415ba4e845d6d26dc952148a2be50bd4201)，Release、CUDA SM70、Flash Attention 开启。`layer` 按层分配，两卡比例 1:1；运行日志确认 `offloaded 42/42 layers to GPU`。PLE 查找表和输入嵌入仍映射在主机内存，不是所有张量都在显卡上。两个 GGUF 均通过[项目 SHA-256 清单](../build/gguf.sha256)校验。
- `n_ctx=524288`，`n_seq_max=2`，`kv_unified=false`，原生 API 回读 `n_ctx_seq=262144`。不自动缩容。每卡主 K/V 缓冲 1,440 MiB，另有 QSA 索引缓冲 360 MiB；包含模型及工作区的整卡采样峰值为 14,103 / 14,449 MiB（间隔 150 ms，可能漏掉瞬时峰值）。
- [原生库驱动](../benchmarks/llama_dual.cpp)使用 8 个 CPU 线程、128 行物理微批；解码每次同时处理两个槽各一个 token，每次前向后同步，读取有效词表的 logits 并在主机上贪心选取下一个 token。

这是两套引擎在上述配置下的速度对比，不是仅替换 KV 格式的消融。并行策略、内核、缓存布局和采样实现均有差异，不能把速度或显存差异单独归因于 [Seal4](SEAL4.md)。两边的显存采样间隔均为 150 ms。默认双槽 512K 的结果见[性能记录](PERFORMANCE.md)，不参与此处计算。

## 自行复测

从仓库根目录运行。只测 llama.cpp 时，按[模型准备步骤](BUILD.md#4-获取指定模型输入并打包)取得原始 GGUF 和 `tokenizer-compat/tokenizer.json` 即可。要复测两边，先完成[完整构建](BUILD.md)。准备 Linux、Git、CMake、G++、支持 SM70 的 CUDA 12.x、NCCL 及已安装 `tokenizers` 的 Python 虚拟环境。请先确保两卡空闲，不要和服务共用显卡。

```bash
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=8
ll="$PWD/work/llama.cpp"
git clone https://github.com/ggml-org/llama.cpp.git "$ll"
git -C "$ll" checkout --detach c0bdc415ba4e845d6d26dc952148a2be50bd4201
cmake -S "$ll" -B "$ll/build-sm70" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DGGML_CUDA_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DGGML_CUDA_GRAPHS=ON
cmake --build "$ll/build-sm70" --target llama -j 4
bin="$ll/build-sm70/bin"
g++ -std=c++17 -O3 -I"$ll/include" -I"$ll/ggml/include" benchmarks/llama_dual.cpp \
  -L"$bin" -Wl,-rpath,"$bin" -lllama -lggml -lggml-base -o work/llama-dual
```

将两份足够长的 UTF-8 文本放在 `work/input/a.txt` 和 `work/input/b.txt`。原始输入不公开，换用自己的文本可以复现流程，不能保证复现相同速度。每次使用新目录；输入 ID 和日志仅保存在本地。

```bash
root=$PWD
(cd work/input/gguf && sha256sum -c "$root/build/gguf.sha256")
stem=work/input/gguf/Qwen4-35B-A3B-UD-Q4_K_M
run=$(mktemp -d work/llama-run.XXXXXX)
.venv/bin/python benchmarks/llama_dual.py prepare \
  work/input/hf/tokenizer-compat/tokenizer.json "$run/ids" work/input/{a,b}.txt
flock -n work/inference.lock work/llama-dual \
  "$stem-00001-of-00002.gguf" "$stem-00002-of-00002.gguf" "$run/ids" \
  q4_0 layer 99 128 3 8192 batch gpu >"$run/times.jsonl" 2>"$run/runtime.log"
.venv/bin/python benchmarks/llama_dual.py summary "$run/times.jsonl"
```

在同一 Bash 会话中复用上面的 `run` 目录和两份 ID 文件，再测 MnemeVolta：

```bash
source build/env.sh
source deploy/profile.sh
flock -n work/inference.lock "$QV_PYTHON" -Bu benchmarks/mneme_dual.py \
  "$QV_MODEL" "$QV_GRAPH" "$run/ids" >"$run/mneme.jsonl" 2>"$run/mneme.log"
"$QV_PYTHON" benchmarks/llama_dual.py compare "$run/times.jsonl" "$run/mneme.jsonl"
```

[汇总脚本](../benchmarks/llama_dual.py)核对配置、两槽最终长度、预热与三轮计时，按 `2 × 每槽 token 数 ÷ 墙钟秒数` 校验每轮速率后取中位数。另请在 `runtime.log` 核对实际层放置、`flash_attn`、`kv_unified` 及主缓存的 `K (q4_0)`、`V (q4_0)`。不要把加载失败、混合卸载或单流结果当成上表配置。

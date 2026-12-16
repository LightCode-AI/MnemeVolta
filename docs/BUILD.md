# MnemeVolta：按模型准备环境和权重

**二选一**：[Qwen3.8-27B](#qwen38-27b) 直接读取一个 GGUF，CUDA 内核在首次运行时编译；[Qwen4-35B-A3B](#qwen4-35b-a3b) 需要两份 GGUF 分片、MLC/TVM、NCCL、打包和编图。两个环境的 NumPy 版本不同，不要共用 venv。下面均从 Linux x86-64 的普通用户 Bash 开始，任一步失败先停下。

## Qwen3.8-27B

默认单槽 8,192 个位置，支持文本和可选单图。[双 V100 加速模式](DEPLOY.md#27b-双卡加速)可预留单槽 32K 或 64K FP16；双卡原模式用 Seal4 可预留至 256K。另有[双流 MTP](DEPLOY.md#27b-双流-mtp)纯文本模式，每槽最多 36,864 个位置。建议 32 GiB 主存、至少 30 GiB 可用 SSD、Python 3.11（含 venv）、Git、`flock`、`nvidia-smi` 和完整 CUDA 12.x Toolkit（含 NVRTC、头文件、cuBLAS）。目标为两张 16 GB V100；单卡模式会从主机传输部分权重。不要用移除老架构支持的 CUDA 13。无需运行下方 Qwen4 的步骤 1–5。

首次使用时克隆；已经克隆过就进入仓库根目录，直接从建立环境开始。请用干净终端，不要加载 Qwen4 的 `build/env.sh`。

```bash
git clone https://github.com/LightCode-AI/MnemeVolta.git
cd MnemeVolta
```

```bash
export CUDA_PATH=/usr/local/cuda  # 按实际安装路径修改，启动时也要设置
export PATH="$CUDA_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUPY_CACHE_DIR="$PWD/work/cupy-q38"
nvidia-smi --query-gpu=index,name,compute_cap,memory.free --format=csv
mkdir -p work/qwen38
mkdir -p -m 700 "$CUPY_CACHE_DIR"
python3.11 -m venv work/venv-q38
work/venv-q38/bin/python -m pip install -U pip
work/venv-q38/bin/python -m pip install -r build/qwen38.txt
work/venv-q38/bin/python -m pip check
```

确认模型许可后，下载 [Qwen 官方分词器](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) 和 [Unsloth 的单个 UD-Q4_K_M](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4af51b3542f775b0a8e4b310bfb3f17e01c306c9)。已有相同文件时放在 `work/qwen38/` 后直接跑最后一条。不要混入 Qwen4 的分词器、分片、同名投影器或额外 MTP 文件。

```bash
work/venv-q38/bin/hf download Qwen/Qwen3.8-27B tokenizer.json \
  --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir work/qwen38
work/venv-q38/bin/hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_M.gguf \
  --revision 4af51b3542f775b0a8e4b310bfb3f17e01c306c9 --local-dir work/qwen38
work/venv-q38/bin/python overlay/mlc-qwen4-exp/scripts/q38_serve.py --check
```

`--check` 仅用 CPU，逐字节计算两份文件的 SHA-256，再校验 GGUF 头、张量形状、混合量化类型及有效词表。预期 `Qwen3.8-27B UD-Q4_K_M OK: 851 main tensors, 248077 active tokens`。每次启动也会复核。[校验值与加载器](../overlay/mlc-qwen4-exp/scripts/q38_model.py)

- 权重文件为 16,564,259,744 字节。GGUF 的 `qwen35.block_count=65` 含一个预测层。主干有 48 层线性注意力和 16 层全注意力；只有[双流 MTP](DEPLOY.md#27b-双流-mtp)另外加载第 65 层的 15 个张量用于提案。分词器可用 248,077 个 ID，不对补齐至 248,320 的无效行采样。
- `UD-Q4_K_M` 是混合量化。Q4_K、Q5_K、Q6_K、Q8_0、IQ4_XS 和 IQ4_NL 保留原块；4 个 Q3_K / IQ3_S 矩阵在加载时分块展开为 FP16，不重新量化，不另写权重。默认 8K 全注意力的 FP16 K/V 合计 512 MiB，另需递推状态、权重和工作区。
- 可选：在 GPU 空闲时运行 `work/venv-q38/bin/python -m unittest tools.test_q38_quant tools.test_q38_attn tools.test_q38_tp tools.test_q38_seal` 对照数值参考。首次运行需有可写的 CuPy 缓存目录。不要在生产服务占用显卡时运行。

### 27B 单图权重

只用文本可跳过。27B 的投影器有 334 个张量，输出宽度 5,120。**它与 Qwen4 的投影器文件名相同，但内容不兼容。** 使用独立目录，先核对 927,607,488 字节文件的 SHA-256：

```bash
work/venv-q38/bin/hf download unsloth/Qwen3.8-27B-GGUF mmproj-F16.gguf \
  --revision 4af51b3542f775b0a8e4b310bfb3f17e01c306c9 --local-dir work/qwen38
printf '%s  %s\n' cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e \
  work/qwen38/mmproj-F16.gguf | sha256sum -c -
```

启动时设置 `QV_VISION=1` 会额外校验并预热视觉路径。若要独立对照 NumPy 全层参考，在显卡空闲时运行 `MNEME_Q38_VISION_TEST=1 work/venv-q38/bin/python -m unittest tools.test_q38_vision`。视觉模型按矩阵传输，权重为 F16，矩阵乘、注意力和残差使用 FP32；专用临时池上限 384 MiB，不含 CUDA 库、输出和语言模型。

### 27B 整模型自检

可选的[整模型自检](../tools/test_q38_model.py)会加载完整权重，对同一算术题生成两次，检查答案、EOS 和重置后的短输出链。先确认显卡独占且服务已停止，只选与你的部署匹配的一条：

```bash
# 双卡按层；要验证张量并行，将 MNEME_Q38_TEST 改成 qwen38-tp
CUDA_VISIBLE_DEVICES=0,1 MNEME_Q38_TEST=qwen38 flock -n work/inference.lock \
  work/venv-q38/bin/python -m unittest tools.test_q38_model.ModelTests.test_full_checkpoint
```

```bash
# 单卡
CUDA_VISIBLE_DEVICES=0 MNEME_Q38_TEST=qwen38-single flock -n work/inference.lock \
  work/venv-q38/bin/python -m unittest tools.test_q38_model.ModelTests.test_full_checkpoint
```

未指定 `MNEME_Q38_TEST` 时，此项测试会跳过，不代表已经跑过模型。

**下一步：[启动和检查 Qwen3.8-27B](DEPLOY.md#qwen38-27b)。到这里即可，不要继续打包或编图。**

## Qwen4-35B-A3B

MnemeVolta 是非官方实验项目。本文构建 **Qwen4-35B-A3B、原生 UD-Q4_K_M、TP2、每槽 524,288 token**，可选配 F16 视觉编码器。预填充每次最多处理一个槽的 512 个 token。打包配置的 `max_batch_size` 仍为 1；双行解码通过另一个固定形状的 `batch_decode_pair` 入口实现，无需手改配置。编图成功不等于双槽已分配，更不是满深度或生成质量验收。

**先选目录，再建环境。** 只试跑可用普通用户的全新目录。如果打算用 [systemd 模板](DEPLOY.md#systemd)，先按该节准备 `/opt/qwen4-volta`，直接在那里构建；不要搬移已有 venv。以下命令在同一个干净的 Bash 会话中以非 root 用户执行，某一步失败就先停下。脚本不会安装服务或清理其他进程；请勿用符号链接把 `work/` 指向已有部署。

## 1. 确认主机与工具链

- **GPU**：原生 Linux x86-64、小端。实测为同机两张 V100-SXM2 16 GB（SM70），没有把两卡合并为一张 32 GB 卡的模式。编图、双卡自检和服务要预留独占窗口。历史环境为 CUDA Toolkit 12.8、NCCL 2.27.3，使用两卡共享内存通信。驱动须兼容所选工具链；`nvcc --list-gpu-code` 必须列出 `sm_70`，CUDA 13 已移除 Volta 离线编译支持。
- **主机**：建议 64 GiB RAM、100 GiB 以上可用空间和支持硬链接的本地 SSD 文件系统。两份 GGUF 合计约 35.18 GB，新增两秩参数约 23.94 GB，还要容纳依赖、缓存与构建目录。`ram64-512k` 的共享 PLE 路径要求系统报告至少 48 GiB 物理内存、4 KiB 页，且编译时头文件和运行时内核支持 `MADV_POPULATE_READ`（Linux 5.14 起）；48 GiB 是开关条件，不是实测最低配置。另查容器内存限制和 `/dev/shm` 可用空间。
- **开发包**：C/C++17 编译器（如 GCC 12）、与其匹配的 CUDA 开发包及 cuBLAS、NCCL 开发包（含 `nccl.h` 和 `libnccl.so`）、LLVM 开发包（如 LLVM 15 或 18，含 `llvm-config` 和共享库）、Rust stable 与 Cargo。建议 Python 3.11，含 venv 和开发头文件。Debian 系还可准备 `build-essential pkg-config libssl-dev zlib1g-dev python3-dev python3-venv`。
- **命令与网络**：Bash、GNU coreutils、Git、`flock`（util-linux）、`nvidia-smi`，手工测试用 `curl`。获取源码、子模块、Python 包、Rust tokenizer 依赖和模型需要访问各自的发布源。仓库不附带模型、编译库或凭据。

```bash
# 按本机安装位置调整；另开终端时复用同一 CUDA / NCCL 设置。
export CUDA_HOME=/usr/local/cuda LLVM_CONFIG=llvm-config-15
export CUDA_VISIBLE_DEVICES=0,1
# 系统开发包提供 NCCL 时无需设置；非标准前缀须含 include/ 和 lib/ 或 lib64/。
# export NCCL_HOME=/opt/nccl
nvidia-smi --query-gpu=index,name,compute_cap,memory.free --format=csv
"$CUDA_HOME/bin/nvcc" --list-gpu-code | grep -w sm_70
"$LLVM_CONFIG" --version
getconf PAGESIZE
free -h
df -h . /dev/shm
```

## 2. 克隆仓库并准备 Python 环境

```bash
git clone https://github.com/LightCode-AI/MnemeVolta.git
cd MnemeVolta
```

如果已按首页或部署指南克隆，直接从仓库根目录继续。已成功准备 `work/mlc-llm` 时不要再运行 `tools/prepare.py`；它只接受不存在的目标目录。

```bash
git rev-parse HEAD
python3.11 tools/check_public.py
python3.11 benchmarks/validate_public_data.py
python3.11 tools/prepare.py --dest work/mlc-llm
python3.11 -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r build/requirements.txt
.venv/bin/python -m pip check
```

前两项 Python 检查只验公开文件与基准数据，不需要模型或 GPU。[tools/prepare.py](../tools/prepare.py) 单独检出固定的 [MLC](https://github.com/alansrobotlab2/mlc-llm/tree/1e76221ceab3271d029c352d478d16e69db9b079)，递归初始化子模块、核对 [TVM](https://github.com/alansrobotlab2/relax/tree/c8e7cf5a74a0b7877378f7461e2930b659bb349c) 后复制本仓库的 overlay。不要另装 MLC/TVM wheel；二者直接从源码导入。`apache-tvm-ffi==0.1.10` 应与该 TVM 的 FFI 子模块匹配。CPU 版 torch 用于上游 Python 依赖，原生 CUDA 算子不靠它运行。

## 3. 编译 TVM 与 MLC 运行库

如果 SentencePiece 需要 Abseil 而构建机不能联网获取它，可将 `QV_ABSL_DIR` 指向本机匹配版本的 `abslConfig.cmake` 所在目录；不设置则沿用上游依赖方案。使用非系统 NCCL 时将 `NCCL_HOME` 指向含 `include/nccl.h` 和 `lib/libnccl.so`（或 `lib64`）的目录。

```bash
JOBS=4 bash build/runtime.sh
```

[runtime.sh](../build/runtime.sh) 分两次调用 CMake/Ninja，均面向 SM70，启用 CUDA、Thrust、cuBLAS 和 NCCL。`work/tvm-build/` 提供完整 LLVM 编译器和运行时；`work/mlc-build/` 生成 `libmlc_llm_module.so` 和 `libmlc_llm.so`，开启 `MLC_QWEN4_VOLTA_QSA`。MLC 子构建中的占位 `libtvm.so` 不能代替完整编译器。末尾会检查 Python 导入、LLVM 和几个原生算子注册，但不会分配模型。

## 4. 获取指定模型输入并打包

先自行确认权重许可、来源和存储配额。需要 [Qwen 官方模型](https://huggingface.co/Qwen/Qwen4-35B-A3B) 的两个配置和 **tokenizer-compat** 下的 tokenizer，以及 [Unsloth 固定版本](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M) 的两个 GGUF。无需下载官方 safetensors 或投机解码权重。以下示例只下载指定文件；已有本地文件可直接按相同目录放置。官方配置没有历史提交锁定，示例先解析并记录当前版本；可设置 `HF_REV` 为自己核验过的提交。

```bash
mkdir -p work/input/{hf,gguf}
HF_REV=${HF_REV:-$(.venv/bin/python -c 'from huggingface_hub import model_info; print(model_info("Qwen/Qwen4-35B-A3B").sha)')}
printf '%s\n' "${HF_REV:?请先确认官方配置的提交号}" > work/input/hf-revision.txt
.venv/bin/hf download Qwen/Qwen4-35B-A3B config.json generation_config.json \
  tokenizer-compat/tokenizer.json --revision "$HF_REV" --local-dir work/input/hf
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf \
  --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad --local-dir work/input
ln work/input/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf work/input/gguf/
```

已有输入时，确认 `work/input/hf/` 内保留 `tokenizer-compat/` 子目录，`work/input/gguf/` 内的两个文件名与 [gguf.sha256](../build/gguf.sha256) 一致即可。让 PLE 分片和 `work/` 在同一文件系统上。下列命令从本地读取，不再从 Hub 下载：

```bash
bash build/pack.sh --check
bash build/pack.sh
.venv/bin/python build/prepare.py --verify-model
```

`--check` 检查输入大小、tokenizer、GGUF 头、TP2 词表分片和 FP32 缓存写入，不读完整载荷或校验文件摘要。正式打包由 `scripts/qwen4_native_gguf_pack.py` 按 [gguf.sha256](../build/gguf.sha256) 核验两份输入后写出新目录 `work/model/`。配置生成阶段的 `q4f16_1` 仅是打包器需要的临时标签；没有运行常规 `convert_weight`。主量化矩阵保留 GGML 块，按秩重排并附加行、列索引；非量化参数按图的数据类型转换，GDN 的 `A_log`、`dt_bias` 为 FP32。排除 MTP 头。第二份 GGUF 是 IQ4_NL PLE 主机表，以硬链接保留，**不要原地修改任一链接**。

检查点包含 `gguf-native-layout.json`、`mlc-chat-config.json`、`mlc-disk-tables.json`、`tokenizer.json`、PLE 及 `shard-0/`、`shard-1/`。每秩缓存预期 11,969,606,916 字节；embedding 和 LM head 均为每秩 124,160 行。编图必须使用这次正式打包的布局，不能使用预检布局。

### 可选的 F16 视觉权重

视觉库 `work/mlc-build/libmneme_vision.so` 由 `build/runtime.sh` 单独编译。只运行文本时不需要下载投影器。若要启用图片，请安装带 JPEG 和 zlib 的 Pillow（已列入构建依赖），再下载与语言模型同版本的视觉权重：

```bash
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf \
  --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad --local-dir work/input/gguf
printf '%s  %s\n' 3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6 \
  work/input/gguf/mmproj-F16.gguf | sha256sum -c -
```

启动时 `QV_VISION=1` 会复核 899,283,200 字节文件的 SHA-256、检查特殊 token 并预热视觉路径。权重不写入语言模型分片。主机另需约 846 MiB 可锁页内存保存矩阵，读取、整理和图片解码还需额外临时空间。GPU 0 只保留双缓冲和工作区，不常驻完整视觉模型。

## 5. 在双卡上编图并核验

```bash
export CUDA_VISIBLE_DEVICES=0,1
bash build/graph.sh
sha256sum -c work/graph/BUILD.sha256
```

[graph.sh](../build/graph.sh) 检查两张可见卡都是 SM70，再以逻辑 `cuda:1` 推导编译目标。默认 `optimized` 导出单行和双行解码入口，检查 GDN、共享专家、路由、MoE 输出以及跨卡求和与残差写回的融合符号。贪心选词仍使用完整词表归约，不走分卡局部 top-1，也不加载草稿模型。关闭通用 IPC all-reduce、FlashInfer 和 CUTLASS；`cublas_gemm=0` 不禁用原生运行库里的 cuBLAS 路径。

在独立构建目录可改用 `QV_OFFLINE_SM70=1 bash build/graph.sh`，指定 SM70 目标并隐藏编图进程可见的 GPU。此时跳过双卡探测，部署前仍须在目标机确认两张空闲 V100 和足够显存。

**升级必须重建**：模型分片格式与 64 KiB 交换区保持不变。优化图新增并行路由与专家下投影，服务通过新的单步入口取回 token。请在独立目录重新准备 overlay、编译运行库和图，配套使用本版服务脚本。新图目录包含 `qwen4-v100-native.so`、`kernels`、`runtime-abi` 和 `compile.log`。`runtime-abi` 由脚本生成，值为 `paired-tp2-boost1`，请勿手工修改。

**回退构建**：如需逐槽轮转或 DFlash2 目标函数，在另一份独立工作区把上面的编图命令换成 `QV_KERNELS=baseline bash build/graph.sh`。默认优化图不导出草稿验证及中间层采集函数。两种构建都使用本版运行库、相同的原生 GGUF 打包布局、上下文缓存和 HTTP 接口。部署与基准脚本从 `work/graph/kernels` 读取模式；启动时指定不同的 `QV_KERNELS` 会报错。

`BUILD.sha256` 的路径相对仓库根目录，覆盖图、内核模式、ABI 标记、四个主库、视觉库、配置、tokenizer、布局与两秩缓存索引，**不覆盖所有参数二进制或 PLE**。它用于发现本地混用构建，不是上游签名或不同机器按字节复现的承诺。

在两卡空闲时，可单独验证 NCCL 求和与 PLE 查表，预期输出含 `"status": "pass"`、`"gpus": 2` 和 `"nccl_fp16_sum": 3`。它不运行完整推理，也不验证共享映射是否生效：

```bash
(
  source build/env.sh
  "$QV_PYTHON" "$QV_MLC/scripts/v100_distributed_ple_runtime.py" --ple-dir "$QV_MODEL"
)
```

[env.sh](../build/env.sh) 可从任意目录 `source`，不切换目录。提供 `QV_ROOT`、`QV_WORK`、`QV_MLC`、`QV_TVM`、`QV_PYTHON`、`QV_MODEL`、`QV_GRAPH` 和两个库目录，设置 Python、动态链接器搜索路径；单机默认 `NCCL_P2P_DISABLE=1`、`NCCL_SOCKET_IFNAME=lo`。部署须配套使用这次的图、运行库、模型和服务开关。

**下一步：** 在本目录运行 `bash deploy/serve.sh qwen4`，另开终端按[Qwen4 部署指南](DEPLOY.md#qwen4-35b-a3b)检查回环接口并发起一次短补全。若已选择 systemd 目录，请先按该指南配置服务账号的访问权限。

## 可选：验证优化算子

以下命令需要独占两张空闲 V100，不能与服务或基准同时运行。在仓库根目录执行：

```bash
source build/env.sh
src="$QV_MLC/cpp/gguf_native"
tests="$QV_MLC/tests/cpp"
nvcc -O3 -std=c++17 -arch=sm_70 -I"$QV_MLC/cpp/sealkv" "$tests/vision_rope_test.cu" \
  "$QV_MLC/cpp/sealkv/volta_attention.cu" -o work/vision-rope-test
flock -n work/inference.lock work/vision-rope-test
nvcc -O3 -std=c++17 -arch=sm_70 -I"$src" "$tests/q8fast_test.cu" \
  "$src"/{q8fast,q8_direct_v2,gguf_decode_fast}.cu -o work/q8fast-test
nvcc -O3 -std=c++17 -arch=sm_70 -I"$src" "$tests/tp2_overlap_test.cu" \
  "$src/tp2_exchange.cu" -o work/tp2-overlap-test
nvcc -O3 -std=c++17 -arch=sm_70 -I"$src" "$tests/bench_q8.cu" \
  "$src"/{push_q8,q8fast,pair}.cu -o work/bench-q8
flock -n work/inference.lock work/q8fast-test
flock -n work/inference.lock timeout 90s work/tp2-overlap-test
flock -n work/inference.lock work/bench-q8
```

第一项测试检查 4 种矩阵形状的图重放结果与原始 Q8_0 路径逐位相同。第二项检查双卡通信在两侧进度不同时的结果、超时和计数回绕处理。第三项在轮换权重上对比单行、双行 Q8 内核，逐位检查后报告七轮中位耗时，不会修改部署开关。它们都不加载模型，不能替代[完整输出链测试](PERFORMANCE.md#运行自己的输入)。

## 常见问题与复现边界

- 编译器被系统杀死：降低 `JOBS`，核对 RAM、交换空间与磁盘。若 `llvm-config` 不存在，指定带版本的可执行文件；若出现 FFI 类型重复注册，检查是否加载了另一份 TVM、MLC 或不匹配的 `libtvm_ffi.so`。
- 运行时不能初始化 NCCL：检查两卡可见性、驱动、`/dev/shm` 和容器共享内存限制。16 GiB 卡余量很小；服务或验收前应自行安排独占窗口。
- 脚本拒绝覆盖已有模型或图。编图失败时保留 `work/.graph-*` 供查看日志。变更编译器、源码或布局时请在新的独立目录重建，避免改写在用库；不要用旧运行库配新图。
- 这是一条从已有实验整理出的构建路径，不是已在新机器上完整重跑的二进制发行版。历史构建曾使用同版本 SentencePiece 源码替代固定提交；本流程按上游子模块准备。Python 依赖也非全量锁定。复测时请记录工具链、驱动、输入版本、`pip freeze`、本地清单和实际测试深度；不要把历史吞吐或容量外推到本次构建。

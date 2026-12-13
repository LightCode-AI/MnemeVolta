# 从源码构建双 V100 版本

本文构建的是 **Qwen4-35B-A3B 文本模型、原生 UD-Q4_K_M、TP2、c512-step 计算图**。这里的 `512` 是一次预填充最多 512 个 token，不是上下文长度。单槽容量为 524,288 token；服务在一个模型实例上交替调度两个槽，图的 `max_batch_size` 仍是 1。编图成功不等于双槽已分配，更不是满深度或生成质量验收。

请从仓库根目录、干净的 Bash 会话执行。脚本只面向独立的 `work/`，不安装系统服务、不清理其他进程，也不附带模型、已编译库或访问凭据。不要把 `work/` 指向原有部署或正在服务的模型目录。

## 1. 准备环境与源码

- 原生 Linux x86-64、小端、两张空闲的 V100（SM70，每卡至少 16 GiB）。历史环境为 CUDA Toolkit 12.8、NCCL 2.27.3，使用两卡共享内存通信。驱动要兼容所选工具链，`nvcc --list-gpu-code` 必须列出 `sm_70`；不要直接改用移除 Volta 离线编译支持的 CUDA 13。
- Bash、GNU coreutils、Git、C/C++17 编译器（如 GCC 12）、与其匹配的 CUDA 开发包及 cuBLAS、NCCL 开发包（含 `nccl.h` 和 `libnccl.so`）、LLVM 开发包（如 LLVM 15 或 18，含 `llvm-config` 和共享库）、Rust stable 与 Cargo。Debian 还可准备 `build-essential pkg-config libssl-dev zlib1g-dev python3-dev python3-venv`。首次拉取依赖、安装 Python 包和编译 Rust tokenizer 可能需要网络。
- 建议 Python 3.11、至少 64 GiB 主机内存、100 GiB 以上空闲磁盘和支持硬链接的本地文件系统。两份 GGUF 合计约 35.18 GB，新增两秩参数约 23.94 GB；还需容纳构建目录、依赖、缓存和临时文件。建议值不是最低配置保证。

```bash
python3 tools/prepare.py --dest work/mlc-llm
python3.11 -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r build/requirements.txt
.venv/bin/python -m pip check
```

`tools/prepare.py` 负责带 overlay 和子模块的源码树，基线为 [MLC](https://github.com/alansrobotlab2/mlc-llm/tree/1e76221ceab3271d029c352d478d16e69db9b079) 和其 [TVM](https://github.com/alansrobotlab2/relax/tree/c8e7cf5a74a0b7877378f7461e2930b659bb349c)。不要另装 MLC/TVM wheel；二者直接从源码导入。`apache-tvm-ffi==0.1.10` 应与该 TVM 的 FFI 子模块匹配。CPU 版 torch 用于上游 Python 依赖，原生 CUDA 算子并不靠它运行。

## 2. 编译 TVM 与 MLC 运行库

```bash
# 按本机实际安装位置调整，在后续每个 shell 中使用相同设置。
export CUDA_HOME=/usr/local/cuda
export LLVM_CONFIG=llvm-config-15
# NCCL 由系统开发包提供时无需设置；非标准前缀需含 include/ 和 lib/ 或 lib64/。
# export NCCL_HOME="$PWD/work/deps/nccl"
JOBS=4 bash build/runtime.sh
```

[runtime.sh](../build/runtime.sh) 分两次调用 CMake/Ninja，均面向 SM70，启用 CUDA、Thrust、cuBLAS 和 NCCL。`work/tvm-build/` 提供完整 LLVM 编译器和运行时；`work/mlc-build/` 生成 `libmlc_llm_module.so` 和 `libmlc_llm.so`，开启 `MLC_QWEN4_VOLTA_QSA`。MLC 子构建中的占位 `libtvm.so` 不能代替完整编译器。末尾会检查 Python 导入、LLVM 和几个原生算子注册，但不会分配模型。

## 3. 获取输入并打包

先自行确认权重许可、来源和存储配额。需要 [Qwen 官方模型](https://huggingface.co/Qwen/Qwen4-35B-A3B) 的两个配置和 **tokenizer-compat** 下的 tokenizer，以及 [Unsloth 固定版本](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M) 的两个 GGUF。无需下载官方 safetensors 或投机解码权重。以下示例只下载指定文件；已有本地文件可直接按相同目录放置。官方配置没有历史提交锁定，示例先解析并记录当前版本；可设置 `HF_REV` 为自己核验过的提交。

```bash
mkdir -p work/input/{hf,gguf}
HF_REV=${HF_REV:-$(.venv/bin/python -c 'from huggingface_hub import model_info; print(model_info("Qwen/Qwen4-35B-A3B").sha)')}
printf '%s\n' "$HF_REV" > work/input/hf-revision.txt
.venv/bin/hf download Qwen/Qwen4-35B-A3B config.json generation_config.json \
  tokenizer-compat/tokenizer.json --revision "$HF_REV" --local-dir work/input/hf
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf \
  --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad --local-dir work/input
for part in work/input/UD-Q4_K_M/*.gguf; do ln "$part" work/input/gguf/; done
bash build/pack.sh --check
bash build/pack.sh
```

`--check` 检查输入大小、tokenizer、GGUF 头、TP2 词表分片和 FP32 缓存写入，不读完整载荷或校验文件摘要。正式打包由 `scripts/qwen4_native_gguf_pack.py` 按 [gguf.sha256](../build/gguf.sha256) 核验两份输入后写出新目录 `work/model/`。配置生成阶段的 `q4f16_1` 仅是打包器需要的临时标签；没有运行常规 `convert_weight`。主量化矩阵保留 GGML 块，按秩重排并附加行、列索引；非量化参数按图的数据类型转换，GDN 的 `A_log`、`dt_bias` 为 FP32。排除 MTP 头。第二份 GGUF 是 IQ4_NL PLE 主机表，以硬链接保留，**不要原地修改任一链接**。

检查点包含 `gguf-native-layout.json`、`mlc-chat-config.json`、`mlc-disk-tables.json`、`tokenizer.json`、PLE 及 `shard-0/`、`shard-1/`。每秩缓存预期 11,969,606,916 字节；embedding 和 LM head 均为每秩 124,160 行。编图必须使用这次正式打包的布局，不能使用预检布局。

## 4. 编译图与核验

```bash
export CUDA_VISIBLE_DEVICES=0,1
bash build/graph.sh
sha256sum -c work/graph/BUILD.sha256
```

[graph.sh](../build/graph.sh) 检查两张可见卡都是 SM70，再以逻辑 `cuda:1` 推导编译目标，输出 `work/graph/qwen4-v100-native.so` 和 `compile.log`。图启用 CUDA Graph、原生混合权重、GDN 单步融合和 TP2 交换，禁用通用 IPC all-reduce、FlashInfer 和 CUTLASS。`QWEN4_DFLASH2_TARGET=1` 仅导出驱动调用的目标模型函数，不加载草稿。图选项中的 `cublas_gemm=0` 针对通用编译器优化，不禁用原生运行库里的 cuBLAS 路径。

`BUILD.sha256` 的路径相对仓库根目录，覆盖图、四个主库、配置、tokenizer、布局与两秩缓存索引，**不覆盖所有参数二进制或 PLE**。它用于发现本地混用构建，不是上游签名或不同机器按字节复现的承诺。

在两卡空闲时可进一步验证 NCCL 求和和 PLE 查表，再启动项目服务：

```bash
source build/env.sh
"$QV_PYTHON" "$QV_MLC/scripts/v100_distributed_ple_runtime.py" --ple-dir "$QV_MODEL"
bash deploy/serve.sh
```

[env.sh](../build/env.sh) 可从任意目录 `source`，不切换目录。提供 `QV_ROOT`、`QV_WORK`、`QV_MLC`、`QV_TVM`、`QV_PYTHON`、`QV_MODEL`、`QV_GRAPH` 和两个库目录，设置 Python、动态链接器搜索路径；单机默认 `NCCL_P2P_DISABLE=1`、`NCCL_SOCKET_IFNAME=lo`。部署须配套使用这次的图、运行库、模型和服务开关。

## 常见问题与复现边界

- 编译器被系统杀死：降低 `JOBS`，核对 RAM、交换空间与磁盘。若 `llvm-config` 不存在，指定带版本的可执行文件；若出现 FFI 类型重复注册，检查是否加载了另一份 TVM、MLC 或不匹配的 `libtvm_ffi.so`。
- 运行时不能初始化 NCCL：检查两卡可见性、驱动、`/dev/shm` 和容器共享内存限制。16 GiB 卡余量很小；服务或验收前应自行安排独占窗口。
- 脚本拒绝覆盖已有模型或图。编图失败时保留 `work/.graph-*` 供查看日志。变更编译器、源码或布局时请在新的独立目录重建，避免改写在用库；不要用旧运行库配新图。
- 这是一条从已有实验整理出的构建路径，不是已在新机器上完整重跑的二进制发行版。历史构建曾使用同版本 SentencePiece 源码替代固定提交；本流程按上游子模块准备。Python 依赖也非全量锁定。复测时请记录工具链、驱动、输入版本、`pip freeze`、本地清单和实际测试深度；不要把历史吞吐或容量外推到本次构建。

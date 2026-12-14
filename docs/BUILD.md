# MnemeVolta：在双 V100 上从源码构建

MnemeVolta 是非官方实验项目。本文只构建 **Qwen4-35B-A3B 文本模型、原生 UD-Q4_K_M、TP2、c512-step 计算图**。`512` 是一次预填充最多 512 个 token，不是上下文长度。单槽容量为 524,288 token；一个模型实例交替调度两个槽，图的 `max_batch_size` 仍是 1。编图成功不等于双槽已分配，更不是满深度或生成质量验收。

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

## 5. 在双卡上编图并核验

```bash
export CUDA_VISIBLE_DEVICES=0,1
bash build/graph.sh
sha256sum -c work/graph/BUILD.sha256
```

[graph.sh](../build/graph.sh) 检查两张可见卡都是 SM70，再以逻辑 `cuda:1` 推导编译目标，输出 `work/graph/qwen4-v100-native.so` 和 `compile.log`。图启用 CUDA Graph、原生混合权重、GDN 单步融合和 TP2 交换，禁用通用 IPC all-reduce、FlashInfer 和 CUTLASS。`QWEN4_DFLASH2_TARGET=1` 仅导出驱动调用的目标模型函数，不加载草稿。图选项中的 `cublas_gemm=0` 针对通用编译器优化，不禁用原生运行库里的 cuBLAS 路径。

`BUILD.sha256` 的路径相对仓库根目录，覆盖图、四个主库、配置、tokenizer、布局与两秩缓存索引，**不覆盖所有参数二进制或 PLE**。它用于发现本地混用构建，不是上游签名或不同机器按字节复现的承诺。

在两卡空闲时，可单独验证 NCCL 求和与 PLE 查表，预期输出含 `"status": "pass"`、`"gpus": 2` 和 `"nccl_fp16_sum": 3`。它不运行完整推理，也不验证共享映射是否生效：

```bash
(
  source build/env.sh
  "$QV_PYTHON" "$QV_MLC/scripts/v100_distributed_ple_runtime.py" --ple-dir "$QV_MODEL"
)
```

[env.sh](../build/env.sh) 可从任意目录 `source`，不切换目录。提供 `QV_ROOT`、`QV_WORK`、`QV_MLC`、`QV_TVM`、`QV_PYTHON`、`QV_MODEL`、`QV_GRAPH` 和两个库目录，设置 Python、动态链接器搜索路径；单机默认 `NCCL_P2P_DISABLE=1`、`NCCL_SOCKET_IFNAME=lo`。部署须配套使用这次的图、运行库、模型和服务开关。

**下一步：** 在本目录运行 `bash deploy/serve.sh`，另开终端按[部署指南](DEPLOY.md)检查回环接口并发起一次短补全。若已选择 systemd 目录，请先按该指南配置服务账号的访问权限。

## 常见问题与复现边界

- 编译器被系统杀死：降低 `JOBS`，核对 RAM、交换空间与磁盘。若 `llvm-config` 不存在，指定带版本的可执行文件；若出现 FFI 类型重复注册，检查是否加载了另一份 TVM、MLC 或不匹配的 `libtvm_ffi.so`。
- 运行时不能初始化 NCCL：检查两卡可见性、驱动、`/dev/shm` 和容器共享内存限制。16 GiB 卡余量很小；服务或验收前应自行安排独占窗口。
- 脚本拒绝覆盖已有模型或图。编图失败时保留 `work/.graph-*` 供查看日志。变更编译器、源码或布局时请在新的独立目录重建，避免改写在用库；不要用旧运行库配新图。
- 这是一条从已有实验整理出的构建路径，不是已在新机器上完整重跑的二进制发行版。历史构建曾使用同版本 SentencePiece 源码替代固定提交；本流程按上游子模块准备。Python 依赖也非全量锁定。复测时请记录工具链、驱动、输入版本、`pip freeze`、本地清单和实际测试深度；不要把历史吞吐或容量外推到本次构建。

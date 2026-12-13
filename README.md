# Qwen4 Volta

在两张 **Tesla V100-SXM2 16 GB** 上运行 Qwen4-35B-A3B 文本推理。保留原生 GGUF `UD-Q4_K_M` 量化块，使用 TP2、Seal4 和主机内存中的 PLE 查找表。单个模型实例有两个独立请求槽，每槽预分配 **524,288 个 token** 的容量。默认不加载草稿模型。

[构建与权重准备](docs/BUILD.md) · [部署、HTTP 与回退](docs/DEPLOY.md) · [性能与测量边界](docs/PERFORMANCE.md) · [优化路线](docs/ROADMAP.md) · [数据校验](benchmarks/validate_public_data.py)

这是基于 MLC 和 TVM 的实验性源码项目，不是官方发行版，也不是直接打开任意 GGUF 的通用推理器。仓库不含模型、分词器、编译好的动态库或原始测试输入。

## 实测能跑多快？

同一台 64 GB 主机、两张 SM70，`ram64-512k` 同一组构建和开关。以下均为三轮中位数，单位为 tok/s。每个槽在每张卡上实际占用 1,813,176,320 字节的长缓存，单卡采样峰值 **16,001 MiB**。

| 实际输入长度 | 单流预填充 | 读到首 token | 单流解码 | 双流解码合计 | 双流每路约 |
|---|---:|---:|---:|---:|---:|
| 8,192 | **2,397.00** | 3.42 s | **114.82** | 114.63 | 57 |
| 32,768 | **2,193.81** | 14.94 s | **113.23** | 112.72 | 56 |

- 两路采用轮转调度，不是两个模型副本或批量解码。双流合计不是每路速度。
- 测量窗口是非重复输入后再解码 **128 步**，不含加载、分词、排队或 HTTP。512K 是容量，不是表中输入长度。旧版做过满容量压力测试，新版尚未完成满深度复验。
- 与同机重新测试的上一版相比，8K / 32K 预填充提高 9.37% / 9.72%，单流解码提高 1.39% / 0.77%。在固定测试输入上，新版和上一混合版的贪心序列一致。与早期原部署并非处处相同，详见[逐轮结果](docs/PERFORMANCE.md)。不能据此推断回答质量不变。

## 最低需要什么显卡？

**当前完整配置验证过的最低档是同机两张 V100-SXM2 16 GB**，并不是“任意总显存 32 GB”都能运行。构建脚本检查两张设备的计算能力都为 7.0。

| 设备或环境 | 判断 |
|---|---|
| 2 × V100-SXM2 16 GB，SM70 | 已实测。显存余量很小，建议独占两卡，实际可用显存、驱动和工作区都可能影响是否 OOM。 |
| 2 × V100 PCIe 16 GB / V100 32 GB | 同属 SM70，是优先复测候选；本项目未在这些型号上验收，带宽及拓扑不同。 |
| 单张 V100 32 GB、两张 12 GB 卡 | 发布配置不支持。前者不符合 TP2，后者单卡显存低于当前峰值。 |
| P100、P40 等 Pascal 卡 | 不支持这条 Volta WMMA 路径。 |
| T4、RTX 20/30/40/50、A100、H100 等非 SM70 设备 | 不是现成适配目标。需要重新选择编译架构、验证算子和通信；不能仅按显存或算力推断兼容。 |

**主机**：推荐 Linux x86-64、64 GB RAM、本地 SSD 和至少 100 GiB 空闲空间。`ram64` 共享读路径要求系统报告至少 48 GiB 物理内存、4 KiB 页和支持 `MADV_POPULATE_READ` 的 Linux；这是启用条件，不是 48 GiB 已通过整机验证的承诺。历史低内存模式另有实现。CPU 有 AVX2/F16C 时可用向量化反量化。构建环境使用支持 `sm_70` 的 CUDA 12.x、cuBLAS、NCCL 与 LLVM；详见[依赖与版本](docs/BUILD.md)。

## 实现特点

| 部分 | 实现 |
|---|---|
| 原生量化 | [打包器](overlay/mlc-qwen4-exp/scripts/qwen4_native_gguf_pack.py)按整行和完整 GGML 块分片，embedding 与 LM head 按词表切分；不重新量化主矩阵。GDN 控制参数保留 FP32。 |
| 长上下文 | [Seal4 与 QSA](overlay/mlc-qwen4-exp/cpp/sealkv/)保留前缀和近期未封存区，压缩历史 K/V，按组选择并归并注意力结果。 |
| GPU | [SM70 CUDA 算子](overlay/mlc-qwen4-exp/cpp/gguf_native/)包含单步 GDN、mHC、分组专家 WMMA、自适应尾块、路由门控和 GPU argmax。预填充为 512 行分块，部分 CUDA Graph 捕获。 |
| 双卡通信 | 实测机器无 GPU P2P。预填充使用 NCCL，固定大小的逐步归约通过同机映射主存交换。不是跨机实现。 |
| PLE | [主机路径](overlay/mlc-qwen4-exp/cpp/support/disk_table.cc)让两个进程只读映射同一份约 11.52 GB 的 IQ4_NL 表，按需解码每个 token 的 16 行。两秩约 23.95 GB 的权重文件也可留在页缓存中；未锁页，内存压力下可被回收。 |
| 服务 | [启动入口](deploy/serve.sh)提供本机 `GET /health` 与 `POST /completion`，支持 systemd。仅文本、贪心生成、一次性返回，不是 OpenAI Chat Completions API。 |

## 如何开始

```bash
git clone https://github.com/LightCode-AI/qwen4-volta.git
cd qwen4-volta
python3 benchmarks/validate_public_data.py   # 不需要 GPU 或模型
python3 tools/prepare.py --dest work/mlc-llm
```

然后按[构建指南](docs/BUILD.md)建立 Python 环境、编译运行库，取得授权的两个模型分片和配置，执行打包与编图。不要把工作目录指向正在使用的服务。构建完成且 GPU 空闲后：

```bash
bash deploy/serve.sh
# 在第二个终端执行
python3 deploy/check.py --wait 840 --smoke
curl -fsS http://127.0.0.1:8092/completion -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":16}'
```

[部署说明](docs/DEPLOY.md)包含服务用户、就绪检查、启动失败处理和停用步骤。示例服务没有鉴权，不要直接暴露到公网。若要用自己的输入复测，见[基准运行方法](docs/PERFORMANCE.md#运行自己的输入)。

## 代码来源与验证范围

`overlay/mlc-qwen4-exp/` 是需要新增或覆盖的源文件，不是完整上游仓库。[准备工具](tools/prepare.py)在新目录检出固定的 [MLC 提交](https://github.com/alansrobotlab2/mlc-llm/commit/1e76221ceab3271d029c352d478d16e69db9b079)及其 [TVM 子模块](https://github.com/alansrobotlab2/relax/commit/c8e7cf5a74a0b7877378f7461e2930b659bb349c)。实测来自已构建的实验环境。公开的一步式打包流程已做真实 GGUF 头部预检和合成参数单测，尚未在全新环境完整重编并重跑全部性能数据。

源码按 [Apache-2.0](LICENSE) 提供，包含保留原有 MIT 声明的 GGML 相关代码；参阅 [NOTICE](NOTICE) 和 [SealKV 算法归属](overlay/mlc-qwen4-exp/cpp/sealkv/codec_attribution.md)。模型与分词器适用各自的许可，须从发布方单独获取。欢迎提交带硬件、精度和延迟对照的 [贡献](CONTRIBUTING.md)。

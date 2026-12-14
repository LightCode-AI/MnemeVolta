<p align="center">
  <img src="assets/mnemevolta.svg" width="112" height="112" alt="MnemeVolta 的 MV 里拉琴标志">
</p>

<h1 align="center">MnemeVolta</h1>

<p align="center"><strong>在两张 16 GB V100 上运行 Qwen4-35B-A3B，为两路请求各保留 512K 上下文。</strong></p>

<p align="center">
  <a href="docs/BUILD.md">构建</a> · <a href="docs/DEPLOY.md">部署与 API</a> · <a href="docs/PERFORMANCE.md">性能实测</a> · <a href="docs/LLAMA.md">llama.cpp 对照</a> · <a href="docs/SEAL4.md">Seal4 原理</a>
</p>

MnemeVolta 是面向 NVIDIA Volta（SM70）的本地文本推理服务。它用双卡张量并行（TP2）运行一份模型，保留 `UD-Q4_K_M` 的原生 GGUF 量化块，提供 OpenAI 兼容的文本对话、补全和流式输出。

围绕同一份文档或代码追问时，服务可以从主机内存恢复已计算的前缀，只对未命中的部分做预填充。两个请求槽各自维护生成状态，轮流使用同一套计算资源。

## 与 llama.cpp 同机对比

同一台双 V100 主机、同源 `UD-Q4_K_M` 权重，两边均预留 **2 × 256K**，不复用前缀、不使用草稿。每路实际输入 8,192 个 token，随后解码 128 步。下表为三轮吞吐中位数，单位 tok/s。

| 工作负载 | MnemeVolta · TP2 + Seal4 | llama.cpp · 按层切分 + Q4_0 | MnemeVolta 相对提升 |
|---|---:|---:|---:|
| 单流预填充 | **2,342.55** | 1,762.54 | +32.91% |
| 单流解码 | **114.78** | 70.22 | **+63.45%** |
| 双流预填充（合计） | **2,312.09** | 1,800.22 | +28.43% |
| 双流解码（合计） | **114.93** | 113.01 | +1.70% |

单流解码差距最大。双流时，llama.cpp 将两路合批，MnemeVolta 逐槽轮转，两者的总解码吞吐接近。[测试配置、逐轮数据与双流复测方法](docs/LLAMA.md)

## 默认双槽 512K：上下文复用

在 **2 × V100-SXM2 16 GB、64 GiB 主存**的测试机上，关闭跨请求缓存后，默认引擎处理 8K 输入的单流预填充速度为 **2,317.74 tok/s**，解码速度为 **112.98 tok/s**。

重复发送同一份输入时，完整命中可以让客户端提前 **3.49 秒**看到正文。以下为本机 Chat Completions 流式请求，输入含模板共 8,192 个 token，输出 129 个 token。

| 上下文缓存状态 | 实际预填充 | 收到首段正文 | 收完回答 |
|---|---:|---:|---:|
| 关闭缓存 | 8,192 token | 3.557 秒 | 4.688 秒 |
| 开启，首次写入 | 8,192 token | 3.739 秒 | 4.868 秒 |
| 开启，完整命中 | 0 token | **0.064 秒** | **1.190 秒** |

关闭缓存与完整命中各取三次中位数；首次写入只测了一次。命中省去的是预填充，首个预测之后的 128 步仍由模型生成。**512K 是每槽预分配容量，不是本次输入长度。** [计时方法和 32K 测试](docs/PERFORMANCE.md) · [实验引擎结果（非默认构建）](docs/PERFORMANCE.md#实验引擎的独立测试)

## 快速开始

需要原生 Linux x86-64、两张可独占的 V100、支持 SM70 的 CUDA 12.x 和 NCCL。建议 64 GiB 主存、本地 SSD 和至少 100 GiB 可用空间。项目只支持指定的 Qwen4 文本模型，不是通用 GGUF 加载器。

**1. 构建。** 仓库不含权重或预编译库。克隆后按[构建指南](docs/BUILD.md)准备依赖、打包模型并编译运行库与计算图。旧版升级也需要重编译 C++ 运行库，不能只更新 Python 文件。

```bash
git clone https://github.com/LightCode-AI/MnemeVolta.git
cd MnemeVolta
```

**2. 启动。** 完成构建并确认两张卡空闲后，在仓库根目录执行：

```bash
bash deploy/serve.sh
```

**3. 验证并对话。** 另开终端进入同一目录，使用默认的本机无鉴权配置：

```bash
python3 deploy/check.py --wait 840 --smoke
curl -q --noproxy '*' -NfsS http://127.0.0.1:8092/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"用一句话解释张量并行。"}],"stream":true}'
```

将 `stream` 改为 `false` 即可一次返回完整回答。使用兼容客户端时，Base URL 填 `http://127.0.0.1:8092/v1`，模型填 `Qwen4-35B-A3B`，`temperature` 设为 `0` 或省略。当前使用非思考模板与贪心解码，不支持工具调用、随机采样和多模态输入。[Python SDK 示例与接口限制](docs/DEPLOY.md#http-接口与限制)

## 上下文如何保存与复用

**显存：两个独立的 512K 槽。** 模型的 40 层中，第 4、8、…、40 层使用 QSA 稀疏注意力，其余 30 层用 Gated DeltaNet 维护递归状态。QSA 决定每次查询读取哪些位置；Seal4 决定 K/V 怎么存。前 128 个位置和近期窗口保留 FP16，较早的历史按块压缩。

按完整历史块计算，Seal4 含元数据约 4.38 位/值，空间接近 INT4（`Q4_0`），比 INT8（`Q8_0`）少 48.44%。三组合成测试中，Seal4 的重建误差有两组低于 `Q4_0`，`Q8_0` 在三组中误差都最小。[查看格式、误差与测试边界](docs/SEAL4.md#重建精度对照)

**主机内存：默认合用 16 GiB 快照预算。** 服务按需分配，空间不足时先淘汰最久未使用的快照（LRU）。输入完全相同可恢复整段；追加内容时，复用已保存且按 512 token 对齐的最长匹配前缀。一次多轮测试中，客户端发送了完整的 8,337 个 token，模型只需预填充新增的 145 个。[配置与命中统计](docs/DEPLOY.md#上下文缓存)

服务只监听本机。可用 `QV_API_KEY` 启用 Bearer 鉴权，但同一实例的调用者共享缓存。处理敏感输入时，可在启动前设置 `QV_CONTEXT_CACHE_MIB=0` 关闭复用，或使用隔离实例。不要把服务直接暴露到公网。[安全说明](SECURITY.md)

## 项目与许可

MnemeVolta 得名于记忆缪斯 Mneme 与 NVIDIA Volta。项目基于 MLC、TVM 和 CUDA，借鉴 [Seppia](https://github.com/sfumato-ai/seppia) 的缓存分区设计，依据 [SealKV 论文](https://arxiv.org/abs/2612.02036)独立实现编解码器。项目原名 `qwen4-volta`，保留原 systemd 服务名和 `QV_*` 环境变量。

[Apache-2.0](LICENSE) · [第三方声明](NOTICE) · [算法归属](overlay/mlc-qwen4-exp/cpp/sealkv/codec_attribution.md) · [参与贡献](CONTRIBUTING.md)。模型和分词器遵循各自许可。

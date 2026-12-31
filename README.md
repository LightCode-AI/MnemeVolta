<p align="center">
  <img src="assets/mnemevolta.svg" width="88" height="88" alt="MnemeVolta">
</p>

<h1 align="center">MnemeVolta</h1>

<p align="center"><strong>让老显卡跑好新模型。</strong></p>

<p align="center">
  <a href="docs/GEMMA4.md">Gemma 4</a> · <a href="#性能对比">性能对比</a> · <a href="docs/PERFORMANCE.md#双路完整-512k">双路 512K</a> · <a href="docs/DECODE8.md">八路解码</a> · <a href="#快速开始">快速开始</a> · <a href="#单图对话">单图对话</a> · <a href="docs/BUILD.md">构建指南</a> · <a href="docs/DEPLOY.md">部署与 API</a>
</p>

MnemeVolta 是面向老一代 GPU 的本地推理引擎。我们希望你用手里的显卡和今天的小模型，就能完成几个月前还需要旗舰大模型的任务。

我们从 NVIDIA Volta（SM70）起步。两张 16 GB 的 Tesla V100 就能运行 **Qwen4-35B-A3B**，同时处理两路请求，每路保留 512K 上下文。通过 OpenAI 兼容接口，你可以在本地阅读长文档、分析代码、看图问答。

**[Gemma 4 26B-A4B](docs/GEMMA4.md)** 也可以在这两张卡上运行。MnemeVolta 直接加载 HauhauCS Balanced QAT 的 Q4_K_M GGUF。图文服务已验证 **四路并发，每路预留原生 256K**，单、双路另可选 MTP 草稿头。实验性 4× YaRN 已按单路 1M 和双路各 512K 两种容量验证长文检索。

接下来，我们计划适配 [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 等稠密模型，并持续跟进新一代小模型。

## 性能对比

### Gemma 4 的 8K 文本吞吐

双 V100 每路从空缓存读入 8,192 个 token，再贪心解码 128 步。每个槽预留 32K，预热后测 5 轮，表中是合计吞吐中位数，单位为 tok/s。每个输出位置都与本模型独立单路、关闭草稿的结果核对。数据来自开发期间的固定输入基准。

| 解码设置 | 单流预填充 | 单流解码 | 双流预填充 | 双流解码 |
|---|---:|---:|---:|---:|
| 主模型 | 4,002.84 | 156.11 | 3,948.35 | 257.92 |
| MTP 每次提议 3 个 token | 3,987.65 | **252.29** | 3,917.90 | **346.60** |

八路各 8K、关闭 MTP 的解码中位数为 **498.46 tok/s**。MTP 收益随文本和草稿接受率变化。另取同一批中文原文，两个模型各自分词后截到 8K、关闭 MTP，双流解码分别为 Gemma **242.93** 和 Qwen4 **243.90 tok/s**。预留容量、长文吞吐和服务验收见 [Gemma 4 实测与复现](docs/GEMMA4_PERFORMANCE.md)。

### Qwen4 双路长文本与八路生成

两张 V100-SXM2 16 GB 使用 Unsloth UD-Q4_K_M，读完两份各 **524,288 个 token** 的不同文本，双路预填充合计 **2,791.27 tok/s**。三轮中位耗时 **375.66 秒**，比同机未分片单轮（2,435.97 tok/s）节省 **54.79 秒**，吞吐提升 **14.59%**。

三轮合计吞吐范围为 2,754.75–2,917.55 tok/s，每轮 2,048 个块末预测均与对照一致。两个槽按 512 个 token 交替读入，双卡从每路 64K 开始分担稀疏注意力选组。填满时只测预填充，继续生成需要提前留出位置。

八路文本引擎支持请求换序、暂停、退出与补位。下表为各路实际输入后再生成 128 步的解码中位数，单位 tok/s。每个请求都有自己的 KV 与循环状态。

| 权重 | 每路输入 | 八路合计 | 平均每路 | 出字间隔 P95 |
|---|---:|---:|---:|---:|
| Unsloth UD-Q4_K_M | 512 | **505.93** | 63.24 | 16.65 ms |
| AtomicChat v6 AD-Q4_K_M | 512 | **505.33** | 63.17 | 16.68 ms |
| Unsloth UD-Q4_K_M | 8K | 463.03 | 57.88 | 18.02 ms |
| AtomicChat v6 AD-Q4_K_M | 8K | 467.05 | 58.38 | 17.89 ms |

同一套 Unsloth 权重，八路各 8K / 32K 的合计预填充三轮中位数为 **3,183 / 3,089 tok/s**。八路各 128K 实测一轮 **2,839 tok/s**。八路逐槽预填充，生成阶段合批。以上是 v2 文本引擎测量，默认 HTTP 服务仍使用原双槽图文配置。

[性能报告与逐轮数据](docs/PERFORMANCE.md#双路完整-512k) · [准备 v2 权重](docs/BUILD.md#可选的-v2-双分片文本构建) · [双槽预填充复测](docs/BUILD.md#双槽分片预填充) · [八路解码复测](docs/DECODE8.md)

### Qwen4 双槽图文配置的历史 8K 对照

以下沿用 2026-12-16 的 8K 基准。两套引擎的预留容量不同，表中没有用新版长输入速度与 llama.cpp 的短输入速度混算。

- **硬件**：2 × Tesla V100-SXM2 16 GB，64 GiB 主存
- **权重**：[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Unsloth GGUF `UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M)
- **并行与 KV**：MnemeVolta 使用双卡张量并行（TP2）和 [Seal4](docs/SEAL4.md)，llama.cpp 使用按层切分和 `Q4_0`
- **负载**：每路从空缓存读入 8,192 个文本 token，再贪心解码 128 步。MnemeVolta 加载 F16 视觉编码器，关闭前缀复用和草稿解码。

同机分次测量，取三轮中位数，单位 **tok/s**。双流为两路合计，提升以 llama.cpp 为基准。

| 引擎 | 预留上下文 | 单流 Prefill | 单流 Decode | 双流 Prefill | 双流 Decode |
|---|---:|---:|---:|---:|---:|
| **[MnemeVolta](docs/PERFORMANCE.md#双槽-512k-引擎性能)** | 2 × 512K | **3,212.54** | **152.43** | **3,185.70** | **241.62** |
| [llama.cpp `c0bdc41`](docs/LLAMA.md) | 2 × 256K | 1,763.25 | 70.33 | 1,756.26 | 112.17 |
| **吞吐提升** | — | **+82.19%** | **+116.74%** | **+81.39%** | **+115.41%** |

本表 MnemeVolta 的四列来自同一次[公开基准驱动](docs/PERFORMANCE.md#运行自己的输入)运行。同窗口用独立驱动复测，单流 Prefill 为 3,156.96 tok/s。

[测试方法与 32K 结果](docs/PERFORMANCE.md#双槽-512k-引擎性能) · [带图测试](docs/PERFORMANCE.md#带图如何计时) · [同容量对照](docs/LLAMA.md)

## 快速开始

以下步骤用于 Qwen4。使用 Gemma 4 时请直接按[原生 Gemma 4 构建和启动步骤](docs/GEMMA4.md)操作。

需要 Linux x86-64、支持 SM70 的 CUDA 12.x、NCCL 和两张空闲的 V100。建议准备 64 GiB 主存和 100 GiB 可用 SSD 空间。

### 1. 从源码构建

```bash
git clone https://github.com/LightCode-AI/MnemeVolta.git
cd MnemeVolta
```

按[构建指南](docs/BUILD.md)安装依赖、下载两份 GGUF 分片、打包权重并编译计算图。升级时请在新目录中重新构建。

### 2. 启动服务

```bash
bash deploy/serve.sh
```

在另一个终端进入仓库目录，等待模型就绪并发送一条测试请求：

```bash
python3 deploy/check.py --wait 840 --smoke
```

### 3. 开始对话

```bash
curl -q --noproxy '*' -NfsS http://127.0.0.1:8092/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "用一句话解释张量并行。"}],
    "reasoning_effort": "off",
    "stream": true
  }'
```

在 OpenAI 兼容客户端中，将 **Base URL** 设为 `http://127.0.0.1:8092/v1`，模型选 `Qwen4-35B-A3B`，温度设为 `0`。服务仅监听本机，默认关闭鉴权。可用 [`QV_API_KEY`](docs/DEPLOY.md#可选鉴权) 启用 Bearer 鉴权。

Chat 的 `low`、`medium`、`high`、`xhigh` 分别允许最多 **2,048、8,192、16,384、32,768** 个思考 token。默认档位为 `high`。思考和正文共享输出上限，省略时总共只有 128 个 token。需要长回答时显式设置 `max_completion_tokens`，最大为 **64,000**。

[思考预算](docs/DEPLOY.md#思考预算) · [Pi 与工具调用](docs/DEPLOY.md#pi-与函数调用) · [Python SDK 示例](docs/DEPLOY.md#openai-官方-python-sdk) · [HTTP 接口](docs/DEPLOY.md#http-接口与限制) · [systemd 部署](docs/DEPLOY.md#systemd)

## 单图对话

下载 [F16 视觉权重](docs/BUILD.md#可选的-f16-视觉权重)后，改用下面的命令启动。同一个服务可以同时处理文本和图片请求。

```bash
QV_VISION=1 bash deploy/serve.sh
```

每个请求（含历史）可在 `user` 消息中加入一张 PNG 或 JPEG。客户端用 `image_url` 发送内嵌的 Base64 数据。服务将图片等比缩放、补白到 512 × 512，占用 256 个视觉位置。

<details>
<summary>用 OpenAI Python SDK 发送一张图片</summary>

```python
import base64
from pathlib import Path
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8092/v1", api_key="local")
image = base64.b64encode(Path("photo.jpg").read_bytes()).decode("ascii")
reply = client.chat.completions.create(
    model="Qwen4-35B-A3B",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
        {"type": "text", "text": "这张图里有什么？"},
    ]}],
    temperature=0,
    extra_body={"reasoning_effort": "off"},
)
print(reply.choices[0].message.content)
```

示例使用默认的本机服务，`local` 是 SDK 占位值。发送 PNG 时将媒体类型改为 `image/png`。[图片大小限制与流式输出](docs/DEPLOY.md#单图输入)

</details>

## 部署案例：双 V100 上的 Qwen4-35B-A3B

- **权重**：两卡分摊一份模型，保留 GGUF 原生量化块。约 11.5 GB 的 n-gram 嵌入表（PLE）映射到主机内存，按需读取。
- **上下文**：每路独立保存 524,288 个位置。前 128 个位置和近期窗口使用 FP16，较早的历史用 [Seal4](docs/SEAL4.md) 压缩。含稀疏注意力索引，每卡每路长缓存约 1.69 GiB。
- **视觉**：F16 矩阵保存在主机内存，按块传给 GPU 0。两个缓冲区交替传输和计算，视觉工作区约 31 MiB。
- **多轮对话**：纯文本请求可复用已计算的前缀，默认共享 16 GiB 主机缓存。带图请求每次重新编码。[缓存设置与隐私](docs/DEPLOY.md#上下文缓存)

## 致谢与许可

MnemeVolta 基于 [MLC LLM](https://github.com/mlc-ai/mlc-llm) 和 [TVM](https://github.com/apache/tvm)，沿用 [llama.cpp](https://github.com/ggml-org/llama.cpp) 的 GGUF 量化格式。缓存分区借鉴 [Seppia](https://github.com/sfumato-ai/seppia)，编解码器依据 [SealKV 论文](https://arxiv.org/abs/2612.02036)独立实现。

代码采用 [Apache-2.0](LICENSE) 许可。模型及分词器遵循各自许可。[第三方声明](NOTICE) · [算法归属](overlay/mlc-qwen4-exp/cpp/sealkv/codec_attribution.md) · [安全说明](SECURITY.md) · [参与贡献](CONTRIBUTING.md)

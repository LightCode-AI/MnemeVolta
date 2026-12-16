<p align="center">
  <img src="assets/mnemevolta.svg" width="88" height="88" alt="MnemeVolta">
</p>

<h1 align="center">MnemeVolta</h1>

<p align="center"><strong>让老显卡跑好新模型。</strong></p>

<p align="center">
  <a href="#性能对比">性能对比</a> · <a href="#快速开始">快速开始</a> · <a href="#单图对话">单图对话</a> · <a href="docs/BUILD.md">构建指南</a> · <a href="docs/DEPLOY.md">部署与 API</a> · <a href="docs/ROADMAP.md#模型适配">模型路线图</a>
</p>

MnemeVolta 是面向老一代 GPU 的本地推理引擎。我们希望你用手里的显卡和今天的小模型，就能完成几个月前还需要旗舰大模型的任务。

我们从 NVIDIA Volta（SM70）起步。两张 16 GB 的 Tesla V100 就能运行 **Qwen4-35B-A3B**，同时处理两路请求，每路保留 512K 上下文。通过 OpenAI 兼容接口，你可以在本地阅读长文档、分析代码、看图问答。

接下来，我们计划适配 [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 等稠密模型，并持续跟进新一代小模型。

## 性能对比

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

MnemeVolta 的四列来自同一次[公开基准驱动](docs/PERFORMANCE.md#运行自己的输入)运行。同窗口用独立驱动复测，单流 Prefill 为 3,156.96 tok/s；以上是中位数，不是每轮的速度下限。

[测试方法与 32K 结果](docs/PERFORMANCE.md#双槽-512k-引擎性能) · [带图测试](docs/PERFORMANCE.md#带图如何计时) · [同容量对照](docs/LLAMA.md)

## 快速开始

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
    "stream": true
  }'
```

在 OpenAI 兼容客户端中，将 **Base URL** 设为 `http://127.0.0.1:8092/v1`，模型选 `Qwen4-35B-A3B`，温度设为 `0`。服务仅监听本机，默认关闭鉴权。可用 [`QV_API_KEY`](docs/DEPLOY.md#可选鉴权) 启用 Bearer 鉴权。

[Python SDK 示例](docs/DEPLOY.md#openai-官方-python-sdk) · [HTTP 接口](docs/DEPLOY.md#http-接口与限制) · [systemd 部署](docs/DEPLOY.md#systemd)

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

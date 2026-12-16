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

想试稠密模型？[Qwen3.8-27B](docs/DEPLOY.md#qwen38-27b) 同样使用 `UD-Q4_K_M`，支持双卡按层切分或张量并行，可选单图和 [Seal4 长缓存](docs/DEPLOY.md#27b-长缓存和单图)。双 V100 还可选 [TP2 加速模式](docs/DEPLOY.md#27b-双卡加速)。[27B 实测](docs/Q38_COMPARE.md)分开报告普通生成和原文摘录。

### Qwen3.8-27B · 原生 MTP=2 实测

双 V100-SXM2 16 GB，TP2，每槽预留 36,864 个位置，FP16 KV。单流是在同一个双槽实例上只运行第一个请求；双流是两路不同的代码审查提示，按共同墙钟计算合计吞吐。每路解码 128 步，单位为 tok/s，取三轮中位数。

| 每路实际输入 | 单流 Prefill | 单流 Decode | 双流 Prefill | 双流 Decode |
|---|---:|---:|---:|---:|
| 8,192 | 1,880.87 | 77.42 | 2,278.80 | 102.60 |
| 32,768 | 1,578.53 | 60.03 | 1,817.98 | 75.55 |

[实验配置和逐轮数据](docs/Q38_COMPARE.md#双流-mtp2) · 2,322 个预测位置均与独立单步生成一致。8K 单流达到 1,400 / 75 的目标，双流预填充达到 2,200，双流解码仍低于 120。32K 仅单流预填充达标。

### Qwen3.8-27B · 2 × 256K Seal4 实验基准

双 V100-SXM2 16 GB，TP2，实分配两个 262,144 位置的 Seal4 槽；每路实际输入 **8,192 token**、解码 **128 步**。单位为 tok/s，取三轮中位数；双流为两路合计。单流只激活第一个槽。下表的候选与对照均开启快速 Prefill 和原生 MTP=2，区别在于是否合并三行 KV 准备与收尾、是否复用每槽每层最多 2,048 个已封存的历史位置。

| 配置 | 单流 Prefill | 单流 Decode | 双流 Prefill | 双流 Decode |
|---|---:|---:|---:|---:|
| MnemeVolta，合并准备与历史复用 | **1,566.36** | **59.34** | **1,847.99** | **81.92** |
| MnemeVolta，同窗口关闭两项优化 | 1,565.70 | 57.56 | 1,785.21 | 79.11 |
| llama.cpp `c0bdc41`，历史数据，未启用 MTP | 351.23 | 35.02 | 350.43 | 59.41 |

相对同窗口对照，候选 Decode 分别提升 **3.10% / 3.56%**，两组各 1,161 个预测位置均匹配独立单步参考，接受计数不变。llama.cpp 为[同容量、同输入的历史基线](docs/Q38_COMPARE.md#双槽-256k-对照-llamacpp)，使用 `Q4_0` KV；候选所在窗口未重跑 llama.cpp，不能据此单独评估 KV 格式或 MTP 的收益。

[逐轮数据与复现命令](docs/Q38_COMPARE.md#seal4-decode-对照与当前结论)。双 256K Seal4 目前只接入实验基准，未接入 HTTP 服务，也未测试双槽满深度。下面的性能对比只针对 Qwen4。

## 性能对比

- **硬件**：2 × Tesla V100-SXM2 16 GB，64 GiB 主存
- **权重**：[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Unsloth GGUF `UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M)
- **并行与 KV**：MnemeVolta 使用双卡张量并行（TP2）和 [Seal4](docs/SEAL4.md)，llama.cpp 使用按层切分和 `Q4_0`
- **负载**：每路从空缓存读入 8,192 个文本 token，再贪心解码 128 步

同机分次测量，取三轮中位数，单位 **tok/s**。双流为两路合计，提升以 llama.cpp 为基准。

| 引擎 | 预留上下文 | 单流 Prefill | 单流 Decode | 双流 Prefill | 双流 Decode |
|---|---:|---:|---:|---:|---:|
| **[MnemeVolta](docs/PERFORMANCE.md#双槽-512k-引擎性能)** | 2 × 512K | **2,783.13** | **140.39** | **2,780.25** | **201.08** |
| [llama.cpp `c0bdc41`](docs/LLAMA.md) | 2 × 256K | 1,763.25 | 70.33 | 1,756.26 | 112.17 |
| **吞吐提升** | — | **+57.84%** | **+99.62%** | **+58.31%** | **+79.26%** |

[测试方法与 32K 结果](docs/PERFORMANCE.md#双槽-512k-引擎性能) · [带图测试](docs/PERFORMANCE.md#带图如何计时) · [同容量对照](docs/LLAMA.md)

## 快速开始

### 1. 选模型并准备权重

```bash
git clone https://github.com/LightCode-AI/MnemeVolta.git
cd MnemeVolta
```

下表是 Linux + CUDA 12.x 的部署入口。**先按第一列准备环境和权重，再从同一行选择启动、检查命令。** 不需要同时安装两个模型。

| 模型与准备步骤 | 运行方式 | 上下文 | 启动与验收 |
|---|---|---|---|
| [Qwen4-35B-A3B](docs/BUILD.md#qwen4-35b-a3b) | 双 V100，TP2，文本或单图 | 2 × 512K | [qwen4](docs/DEPLOY.md#qwen4-35b-a3b) |
| [Qwen3.8-27B](docs/BUILD.md#qwen38-27b) | 双卡各 32 层或 TP2，文本或单图 | 单槽默认 8K，加速 TP2 可选 64K FP16，原模式可选 256K Seal4 | [qwen38 / qwen38-tp](docs/DEPLOY.md#qwen38-27b) |
| [Qwen3.8-27B](docs/BUILD.md#qwen38-27b) | 双 V100，TP2 + 原生 MTP=2，纯文本 | 2 × 36K FP16 以内 | [实验性双流](docs/DEPLOY.md#27b-双流-mtp) |
| [Qwen3.8-27B](docs/BUILD.md#qwen38-27b) | 单卡，部分权重按需传输，较慢 | 1 × 8K | [qwen38-single](docs/DEPLOY.md#qwen38-27b) |

### 2. 启动服务

在仓库根目录开两个终端，**只运行一组**。不带参数的 `bash deploy/serve.sh` 仍启动 Qwen4。

| 终端 A：启动 | 终端 B：等待就绪并测试 |
|---|---|
| `CUDA_VISIBLE_DEVICES=0,1 bash deploy/serve.sh qwen4` | `python3 deploy/check.py --profile qwen4 --wait 840 --smoke` |
| `CUDA_VISIBLE_DEVICES=0,1 bash deploy/serve.sh qwen38` | `python3 deploy/check.py --profile qwen38 --wait 840 --smoke` |
| `CUDA_VISIBLE_DEVICES=0,1 bash deploy/serve.sh qwen38-tp` | `python3 deploy/check.py --profile qwen38-tp --wait 840 --smoke` |
| `CUDA_VISIBLE_DEVICES=0 bash deploy/serve.sh qwen38-single` | `python3 deploy/check.py --profile qwen38-single --wait 840 --smoke` |

### 3. 开始对话

在终端 B 读取当前模型 ID，再用它发送流式请求。以下命令使用默认端口、未启用鉴权。

```bash
model=$(curl -q --noproxy '*' -fsS http://127.0.0.1:8092/v1/models | \
  python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
curl -q --noproxy '*' -NfsS http://127.0.0.1:8092/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "'"$model"'",
    "messages": [{"role": "user", "content": "用一句话解释张量并行。"}],
    "stream": true
  }'
```

在 OpenAI 兼容客户端中，将 **Base URL** 设为 `http://127.0.0.1:8092/v1`，模型填 `Qwen4-35B-A3B` 或 `Qwen3.8-27B`，温度设为 `0`。一次只加载一个模型，[换模型要重启服务](docs/DEPLOY.md#切换模型)。可用 [`QV_API_KEY`](docs/DEPLOY.md#可选鉴权) 启用 Bearer 鉴权。

[Python SDK 示例](docs/DEPLOY.md#openai-官方-python-sdk) · [HTTP 接口](docs/DEPLOY.md#http-接口与限制) · [systemd 部署](docs/DEPLOY.md#systemd)

## 单图对话

下载与你的模型配套的 [Qwen4 视觉权重](docs/BUILD.md#可选的-f16-视觉权重)或 [27B 视觉权重](docs/BUILD.md#27b-单图权重)，再用下面**一条**命令启动。两份文件虽然同名，但不能互换。

```bash
QV_VISION=1 bash deploy/serve.sh qwen4
# 或者：QV_VISION=1 bash deploy/serve.sh qwen38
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
    model=client.models.list().data[0].id,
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

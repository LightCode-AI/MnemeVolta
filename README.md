<p align="center">
  <img src="assets/mnemevolta.svg" width="112" height="112" alt="MnemeVolta 的 MV 里拉琴标志">
</p>

<h1 align="center">MnemeVolta</h1>

<p align="center"><strong>在两张 16 GB V100 上运行 Qwen4-35B-A3B，为两路请求各保留 512K 上下文。</strong></p>

<p align="center">
  <a href="docs/BUILD.md">构建</a> · <a href="docs/DEPLOY.md">部署与 API</a> · <a href="docs/PERFORMANCE.md">性能实测</a> · <a href="docs/LLAMA.md">llama.cpp 对照</a> · <a href="docs/SEAL4.md">Seal4 原理</a>
</p>

MnemeVolta 是面向 NVIDIA Volta（SM70）的本地推理服务。它用双卡张量并行（TP2）运行一份模型，保留 `UD-Q4_K_M` 的原生 GGUF 量化块，提供 OpenAI 兼容的文本对话、补全和流式输出。启用 [F16 视觉编码器](#单图对话)后，Chat 还可接收一张 PNG 或 JPEG，两路各自保留 512K 上下文。

两个请求槽各自保存上下文。读入时，服务交替处理两路输入；生成时，如果两路都已就绪，就在一次前向中各生成一个 token。只有一路时直接解码，不等待第二路。纯文本请求还可以从主机内存恢复已计算的前缀。

**2 × 512K 图文服务已在双 V100 上验收。** 两个并发请求各带一张图、图片与文本混合并发、SSE 和取消后复用均通过。验收时两卡最低空余显存为 116 / 158 MiB。这里验证的是预分配容量和短请求，不是两路同时填满 512K。[验收记录与限制](docs/PERFORMANCE.md#双槽-512k-图文服务验收)

## 双 V100 直连实测：2 × 256K

在 **2 × V100-SXM2 16 GB、64 GiB 主存**上，8K 文本单流解码 **135.82 tok/s**，双流合批解码合计 **199.41 tok/s**。单流加入一张 512 × 512 图片后，预填充从 2,616.84 降至 **2,496.05 tok/s**，解码为 **135.50 tok/s**。

| 每路输入 | 场景 | Prefill（tok/s） | Decode（tok/s） | 其中视觉阶段¹ |
|---|---|---:|---:|---:|
| 8K | 文本单流 | 2,616.84 | 135.82 | — |
| 8K | 文本双流合计 | 2,577.60 | 199.41 | — |
| 8K | 单流带图（实验） | 2,496.05 | 135.50 | 137.79 ms |
| 32K | 文本单流 | 2,372.03 | 133.97 | — |
| 32K | 文本双流合计 | 2,372.02 | 196.02 | — |
| 32K | 单流带图（实验） | 2,351.28 | 134.32 | 155.85 ms |

**256K 是每槽预留容量，不是实际输入长度。** 单流也分配两个槽。每路预填充到首个预测，再逐步贪心解码 128 步。三轮分别取中位数，双流按两路合计；不复用前缀、不用草稿，不计加载、分词及 HTTP。

¹ **F16 指视觉权重直传**，语言模型仍为 `UD-Q4_K_M`，KV 用 Seal4。带图输入总长度已包含 256 个视觉位置。每轮重新处理一张合成柱状图，预处理、编码、传输与跨卡准备均已计入 Prefill。上表来自 2 × 256K 隔离构建，不是 2 × 512K 服务的 HTTP 延迟或视觉质量评测。

[逐轮数据与验证范围](docs/PERFORMANCE.md#双槽-256k-直连基准) · [默认 2 × 512K 文本性能](docs/PERFORMANCE.md#双流合批验收) · [构建与回退](docs/BUILD.md#5-在双卡上编图并核验)

## 与 llama.cpp 的同机对照：每路输入 8K

以下均为 **2 × 256K** 的纯文本测试，使用同源 `UD-Q4_K_M` 权重、相同输入和 128 步解码。单位 tok/s，双流为两路合计。MnemeVolta 使用 TP2 + Seal4，llama.cpp 使用按层切分 + `Q4_0` KV。

| 引擎与测试窗口 | 单流 Prefill | 单流 Decode | 双流 Prefill | 双流 Decode |
|---|---:|---:|---:|---:|
| **MnemeVolta · 本轮合批** | **2,616.84** | **135.82** | **2,577.60** | **199.41** |
| MnemeVolta · 历史轮转 | 2,208.75 | 123.33 | 2,210.00 | 123.36 |
| llama.cpp · 历史合批 | 1,763.25 | 70.33 | 1,756.26 | 112.17 |

只有后两行在同一窗口测得。本轮 llama.cpp 在加载权重时超时，没有产生新计时，因此不计算跨窗口加速比。[历史对照与复测方法](docs/LLAMA.md)

## 上下文复用

以下是合批前版本的本机 Chat Completions 流式计时，配置为 2 × 512K，输入含模板共 8,192 个 token，输出 129 个 token。完整命中时，约 **55 毫秒**看到首段正文。[合批验收](docs/PERFORMANCE.md#正确性和显存)另验证了缓存复用、并发对话和断开取消。本轮直连测试未重测此表的首段延迟。

| 上下文缓存状态 | 实际预填充 | 收到首段正文 | 收完回答 |
|---|---:|---:|---:|
| 开启，首次写入 | 8,192 token | 3.732 秒 | 4.829 秒 |
| 开启，完整命中 | 0 token | **0.055 秒** | **1.094 秒** |

首次写入测一次，完整命中取三次中位数。命中省去的是预填充，首个预测之后的 128 步仍由模型生成。[缓存计时与复测方法](docs/PERFORMANCE.md#复测首写和命中)

## 快速开始

需要原生 Linux x86-64、两张可独占的 V100、支持 SM70 的 CUDA 12.x 和 NCCL。建议 64 GiB 主存、本地 SSD 和至少 100 GiB 可用空间。项目只支持指定的 Qwen4 模型与配套 F16 视觉权重，不是通用 GGUF 加载器。

**1. 构建。** 仓库不含权重或预编译库。克隆后按[构建指南](docs/BUILD.md)准备依赖、打包模型并编译运行库与计算图。默认 `optimized` 已启用双流合批。**从旧版升级请在独立目录重新准备源码、运行库、图和服务脚本**，旧运行库没有图像绑定和位置编码入口。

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

将 `stream` 改为 `false` 即可一次返回完整回答。使用兼容客户端时，Base URL 填 `http://127.0.0.1:8092/v1`，模型填 `Qwen4-35B-A3B`，`temperature` 设为 `0` 或省略。当前使用非思考模板与贪心解码，不支持工具调用、随机采样、视频或音频。[Python SDK 示例与接口限制](docs/DEPLOY.md#http-接口与限制)

## 单图对话

按[构建指南](docs/BUILD.md#可选的-f16-视觉权重)准备 `mmproj-F16.gguf`，**用以下命令替代普通启动命令**。未设置 `QV_VISION=1` 时默认仅启用文本。不要在相同 GPU 上同时启动两份服务。

```bash
QV_VISION=1 bash deploy/serve.sh
# 在另一个终端检查两槽分配并实际发送一张测试图
python3 deploy/check.py --wait 840 --smoke --image
```

向 `POST /v1/chat/completions` 发送 OpenAI 格式的 `image_url`。下面是本机无鉴权示例，客户端读取 `photo.jpg`，服务端不访问外部网址或本地文件：

```python
import base64, json, pathlib, urllib.request

image = base64.b64encode(pathlib.Path('photo.jpg').read_bytes()).decode('ascii')
parts = [
    {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + image}},
    {'type': 'text', 'text': '这张图片里有什么？'},
]
body = {'model': 'Qwen4-35B-A3B', 'messages': [{'role': 'user', 'content': parts}]}
req = urllib.request.Request('http://127.0.0.1:8092/v1/chat/completions',
                             json.dumps(body).encode(), {'Content-Type': 'application/json'})
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with client.open(req, timeout=120) as response:
    print(json.load(response)['choices'][0]['message']['content'])
```

整段对话最多一张图，仅限 `user` 消息。PNG 请改用 `data:image/png;base64,`。服务等比缩放并补白到 512 × 512，产生 256 个视觉位置，支持 SSE。**带图请求不读写文本前缀缓存**。[大小限制与流式用法](docs/DEPLOY.md#单图输入)

## 上下文如何保存与复用

**显存：两个独立的 512K 槽。** 模型的 40 层中，第 4、8、…、40 层使用 QSA 稀疏注意力，其余 30 层用 Gated DeltaNet 维护递归状态。QSA 决定每次查询读取哪些位置；Seal4 决定 K/V 怎么存。前 128 个位置和近期窗口保留 FP16，较早的历史按块压缩。

按完整历史块计算，Seal4 含元数据约 4.38 位/值，空间接近 INT4（`Q4_0`），比 INT8（`Q8_0`）少 48.44%。三组合成测试中，Seal4 的重建误差有两组低于 `Q4_0`，`Q8_0` 在三组中误差都最小。[查看格式、误差与测试边界](docs/SEAL4.md#重建精度对照)

**主机内存：默认合用 16 GiB 快照预算。** 服务按需分配，空间不足时先淘汰最久未使用的快照（LRU）。输入完全相同可恢复整段；追加内容时，复用已保存且按 512 token 对齐的最长匹配前缀。一次多轮测试中，客户端发送了完整的 8,337 个 token，模型只需预填充新增的 145 个。[配置与命中统计](docs/DEPLOY.md#上下文缓存)

服务只监听本机。可用 `QV_API_KEY` 启用 Bearer 鉴权，但同一实例的调用者共享缓存。处理敏感输入时，可在启动前设置 `QV_CONTEXT_CACHE_MIB=0` 关闭复用，或使用隔离实例。不要把服务直接暴露到公网。[安全说明](SECURITY.md)

## 项目与许可

MnemeVolta 得名于记忆缪斯 Mneme 与 NVIDIA Volta。项目基于 MLC、TVM 和 CUDA，借鉴 [Seppia](https://github.com/sfumato-ai/seppia) 的缓存分区设计，依据 [SealKV 论文](https://arxiv.org/abs/2612.02036)独立实现编解码器。项目原名 `qwen4-volta`，保留原 systemd 服务名和 `QV_*` 环境变量。

[Apache-2.0](LICENSE) · [第三方声明](NOTICE) · [算法归属](overlay/mlc-qwen4-exp/cpp/sealkv/codec_attribution.md) · [参与贡献](CONTRIBUTING.md)。模型和分词器遵循各自许可。

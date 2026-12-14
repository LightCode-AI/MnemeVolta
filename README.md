<p align="center">
  <img src="assets/mnemevolta.svg" width="132" height="132" alt="MnemeVolta 的 MV 里拉琴标志">
</p>

<h1 align="center">MnemeVolta</h1>

<p align="center"><strong>两张 16 GB V100，一个 Qwen4-35B-A3B 实例，两路独立的 512K 上下文。</strong></p>

<p align="center">
  <a href="docs/BUILD.md">从源码构建</a> · <a href="docs/DEPLOY.md">部署与 API</a> · <a href="docs/LLAMA.md">对比 llama.cpp</a> · <a href="docs/SEAL4.md">Seal4</a> · <a href="CONTRIBUTING.md">参与贡献</a>
</p>

MnemeVolta 是为 NVIDIA Volta 优化的本地文本推理服务。一个模型实例可同时处理两份长文档或代码。支持 **OpenAI Chat Completions** 文本接口，可一次返回完整回答，也可用 SSE 边生成边显示。

[调用示例](#3-发送请求) · [流式与非流式实测](docs/PERFORMANCE.md#http-接口实测) · [可选密钥鉴权](docs/DEPLOY.md#可选鉴权)

## 流式输出要付出多少开销？

**默认引擎上，流式回答约早 1.09 秒开始显示。** 对同一份 8K 输入，Chat 非流式在 4.725 秒后返回完整回答；SSE 在 3.630 秒收到第一段正文，4.757 秒收完。开启流式后，解码吞吐比原生接口低约 1%。

| 单流，每路预留 512K | 原生 `/completion` | Chat 非流式 | Chat 流式 | 流式相对原生 |
|---|---:|---:|---:|---:|
| 默认引擎 · 解码 tok/s | 114.54 | 114.57 | **113.37** | −1.03% |
| 实验引擎 · 解码 tok/s | 123.73 | 123.95 | **122.72** | −0.81% |

双 V100、原生 `UD-Q4_K_M`、TP2、Seal4，无草稿。每种接口六轮，输入含模板共 8,192 token，输出 129 token。各引擎内三种接口返回的文本、用量与结束原因一致。吞吐只计首个预测后的 128 步，不是整次请求的平均速度。

实验引擎另测得 **8K 单流读入 2,346.08 tok/s、解码 123.74 tok/s**，32K 解码 123.02 tok/s。这是独立的引擎测试，实验内核尚未包含在默认构建中。[完整数据和复测方法](docs/PERFORMANCE.md)

## 与 llama.cpp 对比

**双流预填充吞吐比 llama.cpp 高 28.4%。** 同时读入两份 8K 文本，两路都得到首个预测的时间从 **9.10 秒缩短到 7.09 秒**。解码吞吐略高，提升 1.7%。

| 双 V100 · 同一套 Q4_K_M 权重 | 预填充（双流合计） | 解码（双流合计） |
|---|---:|---:|
| **MnemeVolta · Seal4** | **2,312.09 tok/s** | **114.93 tok/s** |
| llama.cpp · INT4 KV | 1,800.22 tok/s | 113.01 tok/s |

两边均配置 **2 × 256K**，每路实际输入 8,192 token、解码 128 步，无草稿，取三轮中位数。[测试方法与复跑命令](docs/LLAMA.md) · [默认 2 × 512K 部署性能](docs/PERFORMANCE.md)

## 为什么选 MnemeVolta？

- **保留原生权重**：按完整 GGUF 块切分 `UD-Q4_K_M` 主矩阵，不做二次量化。
- **两路独立的长上下文**：默认每槽预分配 524,288 个位置。Seal4 压缩较早的 K/V，QSA 按查询选择要读取的历史位置。
- **用好两张 V100**：基于 MLC、TVM 和 SM70 CUDA 算子做双卡张量并行，两个进程共享主机内存中的 PLE 查找表。

## Seal4 和 INT4、INT8：空间与精度怎么选？

**存储相同数量的历史 K/V，Seal4 比 INT8（`Q8_0`）节省 48.44% 空间，比 INT4（`Q4_0`）节省 2.60%。** MnemeVolta 借鉴 [Seppia](https://github.com/sfumato-ai/seppia/blob/2582038be933811be79ea593e87638ebe423ecee/docs/sealkv.md) 的分区设计，前 128 个位置和近期窗口保留 FP16。更早的历史每 16 个 token 封存一块：先提取各通道的共享均值，再用 4 位码联合表示每行与均值的差异。

下表右三列是三组**合成数据**相对原始 FP16 的 L2 重建误差，越低越好，**不是模型回答错误率**。

| KV 格式 | 位/值（含元数据） | 512K 每卡每槽 K/V | 近似正态 | 块内共享偏移 | 均匀分布 |
|---|---:|---:|---:|---:|---:|
| INT8 · `Q8_0` | 8.50 | 2,720 MiB | 0.53% | 0.53% | 0.38% |
| INT4 · `Q4_0` | 4.50 | 1,440 MiB | 8.46% | 8.53% | 6.50% |
| **Seal4** | **4.38** | **1,402.5 MiB** | 7.36% | 5.25% | 7.38% |

相邻 token 共享通道偏移时，Seal4 的重建误差比 `Q4_0` 低 **38.4%**；换成均匀分布，`Q4_0` 反而更准。`Q8_0` 在三组中误差都最低，但存储成本接近 Seal4 的两倍。

表中容量只算完整 K/V 块；加上 QSA 索引与 FP16 缓冲，Seal4 实际每卡每槽约 **1.69 GiB**。[查看精度测试与复测命令](docs/SEAL4.md#重建精度对照)

## 快速开始

需要原生 Linux x86-64、两张可独占的 V100（SM70）、CUDA 12.x 和 NCCL。建议 64 GiB 内存、本地 SSD 及至少 100 GiB 可用空间。已验证的硬件是 **2 × V100-SXM2 16 GB**。

### 1. 获取源码

```bash
git clone https://github.com/LightCode-AI/MnemeVolta.git
cd MnemeVolta
```

按[构建指南](docs/BUILD.md)安装依赖、准备固定版本的 MLC/TVM、下载两份 GGUF 和分词器，并完成打包与编图。仓库不附带模型或预编译库。要使用开机自启，请先按 [systemd 安装说明](docs/DEPLOY.md#systemd)选定安装目录。

### 2. 启动服务

```bash
bash deploy/serve.sh
```

在另一个终端进入同一目录，等待模型就绪并验证一次补全：

```bash
python3 deploy/check.py --wait 840 --smoke
```

### 3. 发送请求

将 OpenAI 兼容客户端的 **Base URL** 设为 `http://127.0.0.1:8092/v1`，模型选择 `Qwen4-35B-A3B`。服务只监听本机，以下示例使用默认的无鉴权配置：

```bash
# 非流式：读取 choices[0].message.content
curl -q --noproxy '*' -fsS http://127.0.0.1:8092/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"介绍一下 KV 缓存。"}],"max_tokens":128}'

# 流式：-N 关闭 curl 输出缓冲，逐段读取 delta.content，直到 [DONE]
curl -q --noproxy '*' -NfsS http://127.0.0.1:8092/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"介绍一下 KV 缓存。"}],"stream":true}'
```

支持 `system`、`user`、`assistant` 多轮文本，使用 Qwen4 非思考模板，`temperature` 设为 `0` 或省略。另有 `GET /v1/models`、`POST /v1/completions`、原生 `POST /completion` 和 `GET /health`。不支持随机采样、工具调用或多模态输入。可用 `QV_API_KEY` 启用本地 Bearer 鉴权，不要直接暴露到公网。

[官方 Python SDK 示例](docs/DEPLOY.md#openai-官方-python-sdk) · [已有安装升级与请求限制](docs/DEPLOY.md)

## 兼容性

本项目针对 Qwen4-35B-A3B 的指定量化版本，不是通用 GGUF 加载器。原仓库名为 `qwen4-volta`；现有用户只需更新 Git 远端，服务名、部署目录和 `QV_*` 环境变量不变。

```bash
git remote set-url origin https://github.com/LightCode-AI/MnemeVolta.git
```

## 许可与致谢

项目名来自古希腊神话中代表记忆的缪斯 [Mneme](https://www.theoi.com/Ouranios/Mousai.html) 和 NVIDIA Volta 架构。感谢 MLC、TVM、llama.cpp 和 Seppia 社区。MnemeVolta 的 CUDA 编解码器依据 [SealKV 论文](https://arxiv.org/abs/2612.02036)独立实现。

源码按 [Apache-2.0](LICENSE) 发布，第三方声明见 [NOTICE](NOTICE) 和[算法归属](overlay/mlc-qwen4-exp/cpp/sealkv/codec_attribution.md)。模型及分词器适用各自许可。

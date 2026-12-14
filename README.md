<p align="center">
  <img src="assets/mnemevolta.svg" width="112" height="112" alt="MnemeVolta 的 MV 里拉琴标志">
</p>

<h1 align="center">MnemeVolta</h1>

<p align="center"><strong>在两张 16 GB V100 上运行 Qwen4-35B-A3B，为两路请求各保留 512K 上下文。</strong></p>

<p align="center">
  <a href="docs/BUILD.md">构建</a> · <a href="docs/DEPLOY.md">部署与 API</a> · <a href="docs/PERFORMANCE.md">性能实测</a> · <a href="docs/LLAMA.md">llama.cpp 对照</a> · <a href="docs/SEAL4.md">Seal4 原理</a>
</p>

MnemeVolta 是面向 NVIDIA Volta（SM70）的本地文本推理服务。它用双卡张量并行（TP2）运行一份模型，保留 `UD-Q4_K_M` 的原生 GGUF 量化块，提供 OpenAI 兼容的文本对话、补全和流式输出。

两个请求槽各自保存上下文。读入时，服务交替处理两路输入；生成时，如果两路都已就绪，就在一次前向中各生成一个 token。只有一路时直接解码，不等待第二路。围绕同一份文档或代码追问时，还可以从主机内存恢复已计算的前缀。

## 双 V100 实测：单流 136.29，双流合计 199.95 tok/s

在 **2 × V100-SXM2 16 GB、64 GiB 主存**上，两个槽各预分配 512K。每路读入下表所列长度，再逐步贪心解码 128 步，不复用前缀、不用草稿模型。下表是三轮中位数，单位 tok/s；双流两列均为两路合计。

| 每路输入 | 单流预填充 | 单流解码 | 双流预填充 | 双流合批解码 |
|---|---:|---:|---:|---:|
| 8K | 2,607.54 | **136.29** | 2,634.94 | **199.95** |
| 32K | 2,402.85 | **134.53** | 2,416.51 | **196.97** |

同一进程内，8K 双流解码从逐槽轮转的 136.67 提升到合批的 **199.95 tok/s（+46.30%）**。两路各生成 128 步的时间从 1.873 秒降至 1.280 秒。24 条固定输入的生成序列全部匹配参考结果。

这些数据来自本次合入内核的隔离构建，使用离线 SM70 图和增量链接的运行库。**512K 是每槽预留容量，不是实测输入深度。** [逐轮数据与验证范围](docs/PERFORMANCE.md#双流合批验收) · [脱敏计时](benchmarks/results.json) · [构建与回退](docs/BUILD.md#5-在双卡上编图并核验)

## 历史对照：与 llama.cpp 同机测试

以下对照早于双流合批，MnemeVolta 使用逐槽轮转，llama.cpp 将两路合批。两边同一测试窗口、同源 `UD-Q4_K_M` 权重，均预留 **2 × 256K**，不复用前缀、不使用草稿。每路输入 8,192 个 token，随后解码 128 步。三轮吞吐中位数，单位 tok/s。

| 工作负载 | MnemeVolta · TP2 + Seal4 | llama.cpp · 按层切分 + Q4_0 | MnemeVolta 相对提升 |
|---|---:|---:|---:|
| 单流预填充 | **2,208.75** | 1,763.25 | +25.27% |
| 单流解码 | **123.33** | 70.33 | **+75.36%** |
| 双流预填充（合计） | **2,210.00** | 1,756.26 | +25.84% |
| 双流解码（合计） | **123.36** | 112.17 | +9.98% |

本轮没有重跑 llama.cpp，不能用新的 2 × 512K 结果与这张表混算增幅。[历史测试配置与双流复测方法](docs/LLAMA.md)

## 上下文复用

以下是合批前版本的本机 Chat Completions 流式计时，配置为 2 × 512K，输入含模板共 8,192 个 token，输出 129 个 token。完整命中时，约 **55 毫秒**看到首段正文。本轮另验证了合批时的缓存复用、并发对话和断开取消，未重测此表的首段延迟。

| 上下文缓存状态 | 实际预填充 | 收到首段正文 | 收完回答 |
|---|---:|---:|---:|
| 开启，首次写入 | 8,192 token | 3.732 秒 | 4.829 秒 |
| 开启，完整命中 | 0 token | **0.055 秒** | **1.094 秒** |

首次写入测一次，完整命中取三次中位数。命中省去的是预填充，首个预测之后的 128 步仍由模型生成。[缓存计时与复测方法](docs/PERFORMANCE.md#复测首写和命中)

## 快速开始

需要原生 Linux x86-64、两张可独占的 V100、支持 SM70 的 CUDA 12.x 和 NCCL。建议 64 GiB 主存、本地 SSD 和至少 100 GiB 可用空间。项目只支持指定的 Qwen4 文本模型，不是通用 GGUF 加载器。

**1. 构建。** 仓库不含权重或预编译库。克隆后按[构建指南](docs/BUILD.md)准备依赖、打包模型并编译运行库与计算图。默认 `optimized` 已启用双流合批。**从旧版升级请在独立目录重新准备源码、运行库、图和服务脚本**，旧的跨卡交换区与本版不兼容。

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

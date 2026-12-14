<p align="center">
  <img src="assets/mnemevolta.svg" width="132" height="132" alt="MnemeVolta 的 MV 里拉琴标志">
</p>

<h1 align="center">MnemeVolta</h1>

<p align="center"><strong>两张 16 GB V100，一个 Qwen4-35B-A3B 实例，两路独立的 512K 上下文。</strong></p>

<p align="center">
  <a href="docs/BUILD.md">从源码构建</a> · <a href="docs/DEPLOY.md">部署与 API</a> · <a href="docs/LLAMA.md">对比 llama.cpp</a> · <a href="docs/SEAL4.md">Seal4</a> · <a href="CONTRIBUTING.md">参与贡献</a>
</p>

MnemeVolta 是为 NVIDIA Volta 优化的本地文本推理服务。用 HTTP 同时提交两份长文档或代码，无需加载两份模型。

**双流预填充吞吐比 llama.cpp 高 28.4%。** 同时读入两份 8K 文本，两路都得到首个预测的时间从 **9.10 秒缩短到 7.09 秒**。解码吞吐略高，提升 1.7%。

| 双 V100 · 同一套 Q4_K_M 权重 | 预填充（双流合计） | 解码（双流合计） |
|---|---:|---:|
| **MnemeVolta · Seal4** | **2,312.09 tok/s** | **114.93 tok/s** |
| llama.cpp · INT4 KV | 1,800.22 tok/s | 113.01 tok/s |

两边均配置 **2 × 256K**，每路实际输入 8,192 token、解码 128 步，无草稿，取三轮中位数。[测试方法与复跑命令](docs/LLAMA.md) · [默认 2 × 512K 部署性能](docs/PERFORMANCE.md)

## 为什么选 MnemeVolta？

- **保留原生权重**：按完整 GGUF 块切分 `UD-Q4_K_M` 主矩阵，不做二次量化。
- **为长文本留出显存**：默认每槽预分配 524,288 个位置。Seal4 压缩较早的 K/V，前缀和近期窗口保留 FP16；QSA 按查询选择历史位置。
- **用好两张 V100**：基于 MLC、TVM 和 SM70 CUDA 算子做双卡张量并行，两个进程共享主机内存中的 PLE 查找表。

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

```bash
curl -fsS http://127.0.0.1:8092/completion \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"def fibonacci(n):\n","max_tokens":128}'
```

从返回的 `text` 读取补全内容；`slot` 表示处理请求的槽位，`prompt_tokens` 和 `completion_tokens` 分别是输入、输出长度。使用 `GET /health` 查看服务状态。

服务默认仅监听本机，采用贪心解码，一次返回完整结果。它不提供聊天模板、流式输出或鉴权，请勿直接暴露到公网。参阅 [HTTP 接口、请求限制和故障排查](docs/DEPLOY.md)。

## 兼容性

本项目针对 Qwen4-35B-A3B 的指定量化版本，不是通用 GGUF 加载器。原仓库名为 `qwen4-volta`；现有用户只需更新 Git 远端，服务名、部署目录和 `QV_*` 环境变量不变。

```bash
git remote set-url origin https://github.com/LightCode-AI/MnemeVolta.git
```

## 许可与致谢

项目名来自古希腊神话中代表记忆的缪斯 [Mneme](https://www.theoi.com/Ouranios/Mousai.html) 和 NVIDIA Volta 架构。感谢 MLC、TVM、llama.cpp 和 Seppia 社区。Seal4 借鉴了 Seppia 的分区思路，编解码器依据 SealKV 论文独立实现。[了解 Seal4 与 INT4、INT8 的区别](docs/SEAL4.md)。

源码按 [Apache-2.0](LICENSE) 发布，第三方声明见 [NOTICE](NOTICE) 和[算法归属](overlay/mlc-qwen4-exp/cpp/sealkv/codec_attribution.md)。模型及分词器适用各自许可。

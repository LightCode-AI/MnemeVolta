# 在双 V100 上运行 Gemma 4 26B-A4B

MnemeVolta 为 [HauhauCS Balanced QAT MTP](https://huggingface.co/HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP/tree/f9093662a2e7ae0503f637088bc96f77a1a70c83) 提供原生双卡后端。它直接读取主模型的 Q4_K_M GGUF，可选同仓库的 MTP 草稿头和 BF16 视觉投影器。模型采用固定版本，其他转换或量化需要单独验证。

[双 V100 性能与检索结果](GEMMA4_PERFORMANCE.md) · [配置选择](#配置选择) · [如何复测](#如何复测)

## 快速开始

在 Linux x86-64 上准备两张独占的 V100-SXM2 16 GB、CUDA 12.8、cuBLAS、GCC 12 和 Python 3.11。测试机有约 31 GiB 可见主存。模型文件合计约 18.24 GB，此外还需为虚拟环境、编译和缓存留出空间。CUDA 需要能锁定主存，尤其是长上下文配置。

在仓库根目录执行下面的命令。已有第三方依赖可用 `MV_PYTHON` 指定解释器，已有权重可用 `MV_G4_GGUF` 指定 GGUF 所在目录。先阅读并遵守模型仓库中的使用条款。

```bash
set -e
python3 -m venv .venv
.venv/bin/python -m pip install -r build/requirements-gemma4.txt
export CUDA_HOME=/usr/local/cuda CUDA_VISIBLE_DEVICES=0,1
export MV_MODEL=gemma4
export MV_G4_GGUF="$PWD/work/input/gguf"
mkdir -p "$MV_G4_GGUF"
repo=HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP
rev=f9093662a2e7ae0503f637088bc96f77a1a70c83
for name in Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf \
            mtp-gemma-4-26B-A4B-it.gguf \
            mmproj-Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf
do
    curl --fail --location --continue-at - --output "$MV_G4_GGUF/$name" \
      "https://huggingface.co/$repo/resolve/$rev/$name"
done

bash build/runtime.sh
bash build/pack.sh --roles main mtp vision
MV_G4_MTP=1 MV_G4_VISION=1 bash deploy/serve.sh --context 32768 --slots 2
```

`MV_MODEL=gemma4` 让通用的构建、打包和服务入口选择 Gemma。单独使用 `bash build/gemma4.sh build`、`bash build/gemma4.sh check --roles main mtp vision`、`bash deploy/gemma4.sh serve` 也可以。对于仅使用文本主模型的场景，只下载第一个文件、仅校验 `--roles main` 并省略 MTP 和视觉开关。运行时无需另外安装 llama.cpp 或编译 Qwen 的图。

[打包脚本](../overlay/mlc-qwen4-exp/scripts/gemma4_gguf.py) 校验文件长度、SHA-256、架构和张量目录，写入索引和分词器元数据。它保留 GGUF 原文件。默认目录是 `work/gemma4`，可用 `MV_G4_WORK` 更改。请保持源文件和索引不变。移动、修改或重新下载后，重新校验。启动器检查计算进程并持有本项目的推理锁。

## 连接

默认地址为 `http://127.0.0.1:8094/v1`，模型 ID 为 `Gemma4-26B-A4B-QAT-HauhauCS-Balanced`。等 `/health` 返回 200 再发请求。需要认证时将专用密钥放在 `QV_API_KEY` 环境变量中，客户端用 Bearer 请求头。可用 `QV_PORT` 改端口。显式指定 `--host` 在非回环地址监听时，密钥必须有至少 32 个可见 ASCII 字符，远程健康检查也要认证。只在[受信任网络](../SECURITY.md)内使用并自行配置 TLS。以下例子使用默认的本机无密钥配置。

```bash
curl -fsS http://127.0.0.1:8094/health
curl -fsS http://127.0.0.1:8094/v1/models
curl -fsS -N http://127.0.0.1:8094/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Gemma4-26B-A4B-QAT-HauhauCS-Balanced","messages":[{"role":"user","content":"七乘九等于几？只回答数字。"}],"temperature":0,"max_completion_tokens":64,"stream":true}'
```

进程先绑定端口，再加载两个分片和 KV 缓存，冷启动可能需要几分钟。就绪前，`GET /health`、鉴权通过的 `GET /v1/models` 和推理请求会返回 503 与 `model not ready`。就绪后，`/v1/models` 返回 200 及模型 ID。若返回 401，请核对 Bearer 请求头。客户端的 Base URL 应是服务器地址加 `/v1`，不要填写监听通配符或附加 `/models`。

- 使用项目现有的 OpenAI 兼容调度器、贪心解码、SSE、函数调用和图文入口。只接受一张内联 PNG 或 JPEG。每个请求独立分配 KV，模型只能建议函数调用，函数由客户端决定是否执行。
- Pi 可选 `openai-completions`，将 `contextWindow` 设为实际的 `--context`，将 `maxTokens` 设为给当前请求预留的生成空间。总输出上限为 64,000，且输入、历史、图像和生成必须装入同一个槽。短配置不要把输出上限设成超过槽容量的值。
- 默认关闭思考。显式启用后使用 Gemma 的思考通道，`low`、`medium`、`high`、`xhigh` 的上限分别为 2,048、8,192、16,384 和 32,768 个 token。可用 `reasoning_budget_tokens` 调整。预算包含在总输出中，过短的预算可能导致回答不完整。思考开启时，调度器逐步检查关闭标记并停用草稿路径。
- 迁移已有客户端时，可显式传入 `--accept-model-id 旧模型名`。旧名仅用于匹配请求，返回的模型名和 `/v1/models` 始终标明实际使用的 Gemma。未声明的名字返回 404。
- 只使用文本主模型时支持 1 至 8 个槽。动态批处理按实际有输入的槽调度。预填充按槽交替推进，每次最多 512 个 token。无需为了凑满批次而复制请求。

## 配置选择

以下命令分别启动独立实例，每次只运行一个。

```bash
# 两路普通对话，启用独立草稿模型和图文
MV_G4_MTP=1 MV_G4_VISION=1 bash deploy/gemma4.sh serve --slots 2 --context 65536
# 多请求吞吐
bash deploy/gemma4.sh serve --slots 8 --context 10240
# 原生 256K
bash deploy/gemma4.sh serve --slots 2 --context 262144
# 四路各 256K，原生位置编码，保留单图
MV_G4_VISION=1 MV_G4_MTP=0 bash deploy/gemma4.sh serve --slots 4 --context 262144 --rope native
# 双路各 512K，保留单图，关闭 MTP
MV_G4_VISION=1 MV_G4_MTP=0 bash deploy/gemma4.sh serve --slots 2 --context 524288 --rope retuned
# 单路 1M
bash deploy/gemma4.sh serve --slots 1 --context 1048576 --rope retuned
```

`MV_G4_MTP=0` 是默认值。设为 `1` 或 `3` 时，每次分别提出一个或三个后继 token，主模型并行校验。首个不一致处使用主模型的选择，仅提交匹配的前缀和一个主模型选择。接近输出上限时回到逐步解码。草稿头共享最后一层滑窗和全局注意力的 KV，支持一至两槽。压缩 KV 的配置把草稿验证限制在前 65,536 个位置内，超出后仍可使用主模型生成。独立视觉开关为 `MV_G4_VISION=1`。不同选项的显存成本会叠加。

可在同机另一个终端检查启动结果。若启用了密钥，请给检查进程提供相同的 `QV_API_KEY`。下面的参数用于双路 512K 图文实例。省略 `--probe` 只检查就绪、模型和鉴权状态，带上时会实际发送两路流式请求、无效参数和单图请求。

```bash
.venv/bin/python -B deploy/check_gemma4.py --wait 720 --slots 2 --context 524288 \
    --rope retuned --proposals 0 --vision --probe
```

## 实现与边界

- [原生后端](../overlay/mlc-qwen4-exp/cpp/gemma4/runtime.cu) 使用 TP2。每卡保留八个查询头，每层路由到 128 个专家中的八个，专家中间维度按两卡切分。稠密投影为 FP16 输入与 FP32 累加，路由保留 FP32，Q4_K 码字和 Q5_0、Q8_0 下投影按原组尺度读取。Q6_K 词表输出用双字节分解的激活做整数点积。不同后端的数值舍入可能改变贪心序列。
- 25 层局部注意力使用 1,024 的可见窗口和 2,048 位置的环形区。5 层全局注意力会扫描完整可见前缀。小配置使用 FP16 KV。总容量超过 131,072 或启用扩展时，全局 KV 使用带符号的 Hadamard 变换和分组四位存储。预填充按 8,192 个历史位置分块做在线归一化。上下文越长，全局注意力成本越高。
- 配套视觉塔按 16×16 像素分块，27 层编码，3×3 池化为 256 个图像位置。框架按 EXIF 方向解码，将图片等比缩放并居中补白至 768×768。视觉权重按矩阵从 BF16 转为 FP16 参与计算。图像区域内的局部注意力双向可见，调度器避免切开图像块。
- 原生上限是每槽 262,144。实验性 `--rope yarn` 和 `--rope retuned` 允许合计最多 1,048,576 个位置。该 GGUF 的全局头有 256 对维度，仅前 64 对有效。按原始长度、基数和默认 YaRN 参数，过渡起点约在第 132 对，默认缩放主要改变注意力幅度。`retuned` 将过渡区放到零起算的 40 至 63 对，把最低有效频率降至原来的四分之一。两种扩展都只改变全局层，并使用 1.138629 的幅度系数。扩展不是模型原生训练长度的声明。

## 如何复测

准备两份不同的 UTF-8 长文。驱动用本模型分词器分别取前 8,192 个 token，包含开头的 BOS。也可以把 `--text` 换成 `--input`，提供空白分隔的十进制 Gemma 词号文件，此时不会再加 BOS。输入文件只在本机保存。

```bash
MV_G4_MTP=3 bash deploy/gemma4.sh bench --text work/a.txt work/b.txt \
    --widths 1 2 --slots 2 --context 32768 --depth 8192 --steps 128 --rounds 5 --verify
MV_G4_VISION=1 bash deploy/gemma4.sh bench --text work/a.txt work/b.txt \
    --widths 1 2 --slots 2 --context 524288 --rope retuned --depth 8192 --steps 128 --rounds 5 --verify
MV_G4_VISION=1 bash deploy/gemma4.sh retrieval --text work/a.txt work/b.txt \
    --slots 2 --context 524288 --depth 8192 523776 --rope retuned
bash deploy/gemma4.sh retrieval --text work/a.txt work/b.txt \
    --context 1048576 --depth 8192 32768 262144 1048064 --rope retuned
```

[测速驱动](../tools/gemma4_bench.py) 分别计时预填充和解码，排除加载、分词和 HTTP。每种宽度、每个草稿设置先预热一轮，再按实际输入清空状态重测。计时包含同步和获取生成结果，`--verify` 用独立单路、关闭草稿的输出核对每一路。解码固定步数，遇到停止符仍继续，以便比较吞吐。实际服务遇到停止符就会结束。

[检索驱动](../tools/gemma4_retrieval.py) 在约 1%、48%、90% 处插入不同代码，连续读到指定深度后要求按顺序返回。单槽会串联输入文件，双槽每个文件都要有足够的独立填充文本。双槽使用相同的项目名称、不同的代码，同时检查是否混入另一路的答案。仅报告位置、匹配情况和计时，不输出原文或生成链。

### 内核与离线检查

安装好 CUDA 后，在 GPU 空闲时运行 `bash build/gemma4.sh test`。测试使用合成张量，在单卡上逐位核对四位 KV 解码，覆盖所有非负有限 FP16 缩放值和所有打包字节。再用 9 组长短不一的请求比较完整 FP16 展开和按块展开。直接合并要求逐位相同，分级合并的最大绝对误差和相对 L2 误差都须小于或等于 0.001。无需加载模型。

```bash
python3 -B tools/check_public.py
python3 -B benchmarks/validate_gemma4.py
MNEME_GEMMA_META="$PWD/work/gemma4/tokenizer-meta.json" \
    .venv/bin/python -B -m unittest discover -s tools -p 'test_gemma4.py'
```

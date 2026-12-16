# MnemeVolta：本机部署、验收与停用

**先选模型，再按对应链接准备文件。** 一次只加载一个模型。`serve.sh` 接受的是启动配置名，客户端传的是模型 ID；不能用一条 HTTP 请求切换权重。

| 客户端 `model` | 首次准备 | 启动与验收 | 服务能力 |
|---|---|---|---|
| `Qwen3.8-27B` | [独立环境、单个 GGUF 和 tokenizer](BUILD.md#qwen38-27b) | [双卡按层、TP2 或单卡](#qwen38-27b) | 单槽文本或单图，双卡可选 Seal4 至 256K；另有 [MTP 双流纯文本](#27b-双流-mtp) |
| `Qwen4-35B-A3B` | [编译、两份分片、打包和编图](BUILD.md#qwen4-35b-a3b) | [双卡 `qwen4`（默认）](#qwen4-35b-a3b) | 文本、可选单图，双槽各 512K，Seal4 |

以下命令在仓库根目录、普通用户的两个 Bash 终端中运行。两边均用 `QV_PORT=8092`，更换端口时两端一起改（1024–65535）。仅监听 `127.0.0.1`，默认不鉴权；需要密钥时先读[可选鉴权](#可选鉴权)。两种服务共用 `work/inference.lock`，启动时还会检查 `nvidia-smi` 报告的所有计算进程，发现占用便退出，不会替你停机。不要同时启动两个服务或在同一批 GPU 上跑基准。

## Qwen3.8-27B

先完成[下载与 CPU 校验](BUILD.md#qwen38-27b)，不用编译 Qwen4。三种模式都读同一份 `work/qwen38/Qwen3.8-27B-UD-Q4_K_M.gguf`。先用默认 8K 文本配置检查，再按需启用[长缓存和单图](#27b-长缓存和单图)。

**终端 A**：用干净的会话，按本机路径设置 CUDA 12.x。不要加载 `build/env.sh`。

```bash
export CUDA_PATH=/usr/local/cuda QV_PORT=8092
export PATH="$CUDA_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUPY_CACHE_DIR="$PWD/work/cupy-q38"
unset QV_VISION QV_KERNELS QV_CONTEXT_CACHE_MIB QV_KV QV_CONTEXT QV_Q38_MODE
nvidia-smi --query-gpu=index,name,memory.free --format=csv
```

按显卡数量选择一行，在终端 A 启动，再在终端 B 验收。终端 B 也从仓库根目录运行，只需要系统 Python 3。

下表是默认的 `original` 模式。在 [512 个输入 token、32 步解码的同机测试](Q38_COMPARE.md#双-v100-实测)中，按层生成速度为 16.90 tok/s，原版 TP2 为 8.69 tok/s。双 V100 长文本请另看 [TP2 加速模式](#27b-双卡加速)。

| 模式 | 终端 A：启动 | 终端 B：等待并验收 |
|---|---|---|
| 双卡按层 | `CUDA_VISIBLE_DEVICES=0,1 bash deploy/serve.sh qwen38` | `QV_PORT=8092 python3 deploy/check.py --profile qwen38 --wait 840 --smoke` |
| 双卡 TP2 | `CUDA_VISIBLE_DEVICES=0,1 bash deploy/serve.sh qwen38-tp` | `QV_PORT=8092 python3 deploy/check.py --profile qwen38-tp --wait 840 --smoke` |
| 单卡 | `CUDA_VISIBLE_DEVICES=0 bash deploy/serve.sh qwen38-single` | `QV_PORT=8092 python3 deploy/check.py --profile qwen38-single --wait 840 --smoke` |

- **按层**：第 0–31 层在第一张卡，第 32–63 层及输出头在第二张卡。每块输入经主机传一次隐藏状态。
- **TP2**：每层的注意力头、前馈矩阵以及词表输出头按两卡切分，用锁页主存和 CUDA 事件交换 FP32 部分和。不要求 NVLink。归约次序不同，不能假定与按层输出逐 token 相同。
- **单卡**：最后 16 层的量化矩阵按需从主机传输，生成较慢。只接受 8K 容量。

以上都映射输入词嵌入，不依赖 PLE。启动会校验完整文件、编译 CUDA 内核、预热预填充和解码。`Listening` 仅表示已绑定端口，等到 `QWEN38_SERVER_READY` 或上方检查通过才算就绪。

就绪探测不传密钥；确认端口归属后，`--smoke` 用可选的 `QV_API_KEY` 测一次原生补全和一次 Chat。

应看到 `Completion OK` 和 `Chat OK, model Qwen3.8-27B`。默认 `/health` 显示 `slots=1`、`context_per_slot=8192`、`kv=fp16`。按层为 `tp=1, placement=layers-32+32`，TP2 为 `tp=2, placement=tensor`，单卡为 `tp=1, placement=host-staged`。冒烟检查只验证响应格式和非空回答，不验证答案质量。

**试发一条消息**（未鉴权；启用密钥请用[下方的 `qv` 函数](#curl)或 [Python SDK](#openai-官方-python-sdk)）：

```bash
export QV_PORT=8092
base="http://127.0.0.1:${QV_PORT}"
curl -q --noproxy '*' -fsS "$base/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-27B","messages":[{"role":"user","content":"请用一句话介绍你自己。"}],"temperature":0,"max_tokens":64}'
```

支持多轮、流式输出和贪心解码。使用 [Qwen3.8 非思考模板](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/chat_template.jinja)，`system` 只能放在开头，至少有一条 `user` 消息。每轮重发完整历史。仅实验性[双流模式](#27b-双流-mtp)使用原生 MTP。不支持工具调用、跨请求前缀缓存或 Qwen4 的 `optimized` 开关。[验证范围](ROADMAP.md#qwen38-27b-的验证范围) · [接口限制](#http-接口与限制) · [切换模型](#切换模型)

### 27B 双卡加速

仅适用于 `qwen38-tp`、两张可见的 SM70 GPU 和 FP16 KV，实测硬件是双 V100-SXM2 16 GB。启动前停止旧实例。以下示例为单槽 **65,536 个位置**，支持 32,768 个实际输入 token 后继续生成。也可以在两端同时改为 `8192` 或 `32768`。64K 容量仅 KV 就需要每卡 2 GiB，还要给权重、GDN、CUDA 图和预填充工作区留出空间。

```bash
# 终端 A：沿用上方 CUDA 环境
CUDA_VISIBLE_DEVICES=0,1 QV_Q38_MODE=fast QV_CONTEXT=65536 QV_KV=fp16 bash deploy/serve.sh qwen38-tp
```

```bash
# 终端 B
QV_PORT=8092 python3 deploy/check.py --profile qwen38-tp --execution fast --context 65536 --kv fp16 --wait 840 --smoke
```

- `fast` 用 2,048 行输入块和 512 行流水分块，单步生成使用 CUDA 图。跨卡部分和先舍入到 FP16，残差仍为 FP32。它与 `original` 不是相同的浮点实现。
- 原文摘录等高重复任务可把两端的 `fast` **都改为** `lookup`。候选只来自本请求已处理的 token。每次用主模型验证四行，仅提交截至首个不匹配位置或 EOS 的真实预测。没有可靠候选就走单步，不保证普通问答加速。这不是 MTP，也不需要另一份草稿模型。
- 单图仍需 `QV_VISION=1` 和检查参数 `--image`。有图的请求不走前瞻。`/health` 应显示 `execution` 与所选模式相同、`decode_graph=true`、`prefill_chunk=2048`，仅 `lookup` 报告 `prompt_lookup=true`。这表示支持此模式，不表示每条请求都能命中。
- 回退时停止服务，取消 `QV_Q38_MODE` 和 `QV_CONTEXT`，按上表重启，检查端同时去掉 `--execution` 和 `--context`。不要在同一进程中切换执行模式。详见[长输入实测与复现](Q38_COMPARE.md#加速模式长输入)。

### 27B 双流 MTP

`mtp2` 是单独选择的双 V100 纯文本模式，不改变默认服务。两路分别接收请求、维护历史和完成计数。两个槽都处于解码阶段且各至少还可输出三个 token 时，共用主干核验每路两个候选；单路、错开到达或接近长度上限时可以走逐步解码，不等待第二个请求。客户端仍然使用 `Qwen3.8-27B`。要测试双流，需从两个客户端并发发送请求，而非把一个请求的 `n` 改为 2。

```bash
# 终端 A：先停止旧实例；不要启用图像或 Seal4
CUDA_VISIBLE_DEVICES=0,1 QV_VISION=0 QV_Q38_MODE=mtp2 QV_CONTEXT=36864 QV_KV=fp16 bash deploy/serve.sh qwen38-tp
```

```bash
# 终端 B
QV_PORT=8092 python3 deploy/check.py --profile qwen38-tp --execution mtp2 --context 36864 --kv fp16 --wait 840 --smoke
```

`/health` 应显示 `slots=2`、`execution=mtp2`、`draft=true`、`mtp_width=2` 和 `prompt_lookup=false`。每槽容量可选 8,192、32,768 或 36,864。36,864 容量下，`kv_bytes_by_gpu` 只统计两路主干 KV，每卡 2,415,919,104 字节；另有 GPU 0 上的 NextN 层、草稿 KV、输出头补充分片和两卡的递推快照。它使用 GGUF 自带的第 65 层，不下载额外模型。见[双流计时口径](Q38_COMPARE.md#双流-mtp2)。要使用图片或更长的 Seal4 上下文，请停服并切回相应单槽模式。

可在启动前设置 `Q38_MTP_SINGLE=1`。这仍是双槽服务，但当另一槽空闲且剩余输出预算至少为三个 token 时，当前请求也能用原生 MTP=2。两个槽各自预热一张三行验证图，会占用额外显存。若另一槽仍在预填充，或预算不足，则回退到逐步解码。`Q38_NEXTN_TP_HEAD=1` 让 NextN 使用两张卡上已有的输出头分片，不再把第二个分片额外复制到 GPU 0。两项均默认关闭，回退时取消对应环境变量并重启该服务。

**双槽 256K Seal4 + MTP=2 是[命令行实验基准](Q38_COMPARE.md#seal4-decode-对照与当前结论)，不是服务配置。** HTTP `mtp2` 仍只接受上文的 FP16 容量；HTTP 的 256K Seal4 仍是下文的单槽模式。

### 27B 长缓存和单图

先停下旧实例，沿用终端 A 的 CUDA 环境。下例同时开启 256K Seal4 和单图，需先下载 [27B 专用 F16 投影器](BUILD.md#27b-单图权重)。不需要图片时同时去掉 `QV_VISION=1` 和 `--image`；按层运行时两端都把 `qwen38-tp` 换成 `qwen38`。

```bash
# 终端 A
CUDA_VISIBLE_DEVICES=0,1 QV_KV=seal4 QV_CONTEXT=262144 QV_VISION=1 bash deploy/serve.sh qwen38-tp
```

```bash
# 终端 B
QV_PORT=8092 python3 deploy/check.py --profile qwen38-tp --kv seal4 --context 262144 --wait 840 --smoke --image
```

`QV_CONTEXT` 与 `--context` 填相同的十进制位置数。`QV_KV` 与 `--kv` 默认为 `fp16`，在 `original` 模式超过 8K 时都要显式选 `seal4`。**这是预留容量，不代表实测输入深度。** 每卡常驻 KV 由 16 层全注意力的实际数组求和，检查程序另行核对 `kv_bytes_by_gpu`；不包括权重、递推状态、工作区或 CUDA 库。

| 双卡每槽容量 | `QV_CONTEXT` | Seal4 每卡 KV 字节数 |
|---|---:|---:|
| 8K | 8192 | 90,308,608 |
| 32K | 32768 | 310,902,784 |
| 128K | 131072 | 1,193,279,488 |
| 256K | 262144 | 2,369,781,760 |

Seal4 保留前 128 个位置和近期 FP16 窗口，每 16 个位置封存历史。读取时分段解压并累积同一因果 softmax，不使用 Qwen4 的稀疏选块。压缩有损，历史始终参与计算，深位置会更慢。[双 V100 验收](Q38_COMPARE.md#图文和缓存验收)中最长实际输入为 32,732 个 token，128K 和 256K 未测满。图像遵循[单图输入](#单图输入)，客户端模型 ID 仍为 `Qwen3.8-27B`。

<details>
<summary>可选：Windows 单卡启动示例（PowerShell，Qwen3.8 文本）</summary>

以下为 Windows、Python 3.13 和 CUDA 12.x Toolkit 的示例，从仓库根目录开始，使用独立环境和同一组固定文件。**直接启动 Python 后端不经过 Linux 的文件锁和 GPU 占用检查**，应先用 `nvidia-smi` 确认有独占的空闲显卡，不要与其他推理作业并行。确保使用兼容驱动，并能从 `CUDA_PATH` 找到 Toolkit。

```powershell
# 终端 A：首次安装。若已有通过 --check 的两份文件，可跳过两条下载命令。
py -3.13 -m venv work/venv-q38-win
work/venv-q38-win/Scripts/python.exe -m pip install -r build/qwen38.txt
work/venv-q38-win/Scripts/hf.exe download Qwen/Qwen3.8-27B tokenizer.json --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir work/qwen38
work/venv-q38-win/Scripts/hf.exe download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_M.gguf --revision 4af51b3542f775b0a8e4b310bfb3f17e01c306c9 --local-dir work/qwen38
work/venv-q38-win/Scripts/python.exe overlay/mlc-qwen4-exp/scripts/q38_serve.py --check
```

```powershell
# 终端 A：前台启动，退出时按 Ctrl+C。
$env:CUDA_VISIBLE_DEVICES = '0'
$env:CUPY_CACHE_DIR = Join-Path $PWD 'work/cupy-q38-win'
work/venv-q38-win/Scripts/python.exe -Bu overlay/mlc-qwen4-exp/scripts/q38_serve.py --single-gpu --port 8092
```

```powershell
# 终端 B
$env:QV_PORT = '8092'
py -3.13 deploy/check.py --profile qwen38-single --wait 840 --smoke
```

</details>

## Qwen4-35B-A3B

先按 [Qwen4 构建指南](BUILD.md#qwen4-35b-a3b)准备原生 TP2 图与权重，再按[前台运行](#前台运行)启动。可选[单图输入](#单图输入)。需要开机自启时，先读 [systemd](#systemd) 的目录与账号要求，避免重复构建。

### 启动前检查

- 默认 `optimized` 支持双行解码，跨卡交换区为 64 KiB。升级时必须在独立目录重建，`work/graph/runtime-abi` 应为 `paired-tp2-boost1`。不要混用旧图、运行库和脚本，也不要手工补写标记。[构建与回退](BUILD.md#5-在双卡上编图并核验)
- 从同一个仓库根目录执行。使用非 root 账号，确保能读取本次构建的模型、图和运行库，能执行 `.venv/bin/python`、访问 NVIDIA 设备及 `/dev/shm`，能创建或写入 `work/inference.lock`。不需要给模型写权限。
- 预留同机两张空闲 V100，确认剩余显存与主机内存。文件锁只约束同一工作区，不能替代 GPU 调度。
- 不要在运行中替换图、库、分片或截断 PLE 硬链接的任何一端。改变代码、布局或编译选项时使用独立构建，停止旧实例后再切换。
- **升级时注意**：[准备脚本](../tools/prepare.py) 只在初次检出时复制 overlay。启动器执行的是 `work/mlc-llm/scripts/` 中的服务。只更新仓库不会升级已有实例；旧版可能忽略密钥。上下文快照还改动了 C++ 运行库，**不能只复制 Python 脚本**。请在独立工作区按[构建指南](BUILD.md)重新准备源码、编译运行库和配套图，再核对下方的鉴权和缓存状态。即使禁用缓存，启动脚本也会检查 `mneme_cache.py` 是否可读。

## 可选鉴权

两种模型都适用。启动前设置，重启后核对 `authentication=on`。

默认不设 `QV_API_KEY`，同机其他用户也可调用。若启用，请在**终端 A 和 B 各自**安全地导入同一把本地专用随机密钥，不要使用云服务密钥。例如在 Bash 中关闭跟踪后交互输入：

```bash
set +x
IFS= read -r -s -p '本地服务密钥: ' QV_API_KEY
printf '\n'
export QV_API_KEY
```

值须为 1–512 个可见 ASCII 字符（`!` 至 `~`，不含空格）。**已设置但为空或非法会拒绝启动**；要关闭鉴权，必须 `unset QV_API_KEY` 并重启。不要把密钥放入命令行、URL、代码、共享配置或日志。启用后，只有 `GET /health` 免鉴权，其他接口（包括 `/completion` 和 `/v1/models`）都需要单个 `Authorization: Bearer <密钥>` 请求头。该服务不提供 TLS、用户隔离或限流，即使启用密钥也只应在受信任主机上运行，不要映射到公网。参阅[安全说明](../SECURITY.md)。

## 上下文缓存

**仅 Qwen4。** Qwen3.8 不创建跨请求快照，启动时请不设 `QV_CONTEXT_CACHE_MIB` 或置 `0`。

启动服务时用环境变量 `QV_CONTEXT_CACHE_MIB` 设置主机内存预算。未设置时默认 `16384` MiB（16 GiB），`0` 禁用。取值为 `0` 至 `1048576` 的十进制整数，不要留空或附加单位。比如在终端 A 启动前执行 `export QV_CONTEXT_CACHE_MIB=4096` 限为 4 GiB，或 `export QV_CONTEXT_CACHE_MIB=0` 关闭；`unset QV_CONTEXT_CACHE_MIB` 恢复默认。改动后须重启服务。

预算按**同一服务的快照有效载荷与索引合计**计算，按需分配，不是每槽或每张卡各 16 GiB。它不限制显存、进程 RSS 或整机内存。请给 PLE、推理工作区、临时拷贝和系统留出余量，必要时调低预算。空间不足时优先淘汰最久未使用的条目（LRU）。服务不把缓存写入文件，重启后清空。

缓存仅用于纯文本。**带图请求不读取或写入快照**，避免同一占位序列引用不同图像时串用上下文。文本缓存保存完整输入预填充后的状态和首个预测 token，不保存整段生成结果。命中按分词后的 token ID 逐个严格比对，不按文本相似度判断：

- 输入完全相同可直接复用，即使不足一块或长度不是整块；后续 token 仍需解码。
- 追加内容时，只复用已保存、逐 token 匹配且按 512 token 对齐的最长前缀。服务最多为一次输入保存两个快照：最后一个完整块结束时的状态，以及整段输入结束时的状态。例如 513 token 输入可留下 512 和 513 两个快照；更长的请求只能复用其中的 512 个位置。并非每隔 512 个位置就保存一份。聊天请求按套用模板后的序列比较，每轮仍须发送完整历史。
- 保存新条目前，服务按双卡快照的字节数和索引开销预估占用。放不下时按最近使用顺序淘汰，必要时连续淘汰多条；单条已超预算则跳过，不清空其他条目。命中时 `usage.prompt_tokens` 仍按完整请求计数，实际复用量见 `/health` 的 `context_cache.reused_tokens` 增量。[缓存复测方法](PERFORMANCE.md#复测首写和命中)

**同一服务的所有调用者共享缓存**，`user` 和鉴权密钥都不隔离条目。响应时间与免鉴权的 `/health` 计数可能透露某段前缀是否被使用过。处理敏感输入或调用者之间不互信时，应禁用缓存或隔离服务实例。详见[安全说明](../SECURITY.md)。

## 前台运行

以下是 **Qwen4** 的命令，省略 `qwen4` 和 `--profile qwen4` 仍使用原默认配置。27B 请用[上面的独立入口](#qwen38-27b)。

**终端 A**，沿用构建时的 `CUDA_HOME` 和可选的 `NCCL_HOME`。

```bash
export CUDA_VISIBLE_DEVICES=0,1 QV_PORT=8092
nvidia-smi --query-compute-apps=pid --format=csv,noheader
df -h /dev/shm
bash deploy/serve.sh qwen4
```

[启动脚本](../deploy/serve.sh) 加载 [ram64-512k 配置](../deploy/profile.sh)，获取锁、校验 `work/graph/BUILD.sha256` 和模型结构，再启动 TP2。看到 `Listening` 仅表示端口已绑定；检查 `authentication=on` 或 `off` 是否符合预期，等 `QWEN4_SERVER_READY` 或下方检查通过。冷启动期间 `/health` 可能返回 503。

**终端 B**，进入同一仓库，端口与终端 A 保持一致。无需加载 CUDA 或激活 venv。

```bash
export QV_PORT=8092
base="http://127.0.0.1:${QV_PORT}"
python3 deploy/check.py --profile qwen4 --wait 840
curl -q --noproxy '*' -fsS "$base/health"
# 故意不发密钥：启用鉴权应为 401；未启用时应为 200。
curl -q --noproxy '*' -sS -o /dev/null -w '%{http_code}\n' "$base/v1/models"
# 仅在确认端口归属和鉴权状态正确后，发送短补全：
python3 deploy/check.py --profile qwen4 --smoke
```

[检查程序](../deploy/check.py) 不用代理、不跟随重定向。`--wait 840` 等待就绪最多约 840 秒，核对服务配置和实际槽分配。`--smoke` 会在检查就绪后请求原 `POST /completion`，仅此请求在变量存在时携带密钥；检查返回的 token 数为 1–16 且与 ID 数量相同。两项可合用：`python3 deploy/check.py --wait 840 --smoke`。看到 `Completion OK` 不代表已验证鉴权、聊天模板、并发、满深度或回答质量。

**核对缓存**：在没有其他流量时，再运行一次 `python3 deploy/check.py --smoke`，随后执行 `curl -q --noproxy '*' -fsS "$base/health"`。检查程序打印的是请求前的状态。若首个请求已存入缓存，第二次相同请求后，`context_cache.hits` 和 `reused_tokens` 应增加。禁用时核对 `budget_bytes`、`used_bytes` 和 `entries` 均为 0。

**停机**：停止发送请求，在终端 A 按 `Ctrl+C`，等待进程退出并检查 `nvidia-smi`，再交接 GPU。不要删除锁文件来绕过占用。用完后在两端 `unset QV_API_KEY`。

## 切换模型

1. 先准备目标模型的文件。两套配置可以放在同一仓库：Qwen4 用 `.venv/`、`work/model/` 和 `work/graph/`，27B 用 `work/venv-q38/` 和 `work/qwen38/`。不改名、不覆盖、不共用 tokenizer。
2. 停止接收新请求。前台实例按 `Ctrl+C` 等待退出；若 Qwen4 由本仓库的 systemd 单元管理，在维护窗口执行 `sudo systemctl stop qwen4-volta.service`，不要直接杀 worker。确认 `nvidia-smi --query-compute-apps=pid --format=csv,noheader` 无输出。
3. 在新终端按 [27B](#qwen38-27b) 或 [Qwen4](#前台运行) 的步骤启动，使用同名 `--profile` 验收，再把客户端模型名改为 `/v1/models` 返回的 `id`。HTTP 404 时先检查模型 ID 与端口。三种 27B 配置的客户端 ID 相同。回到 Qwen4 前 `unset QV_KV QV_CONTEXT QV_Q38_MODE`，不要沿用 27B 的缓存和执行参数。
4. 回到原服务时同样先释放 GPU。原先由 systemd 管理的 Qwen4 用 `sudo systemctl start qwen4-volta.service` 恢复，再以原端口、密钥和 `--profile qwen4` 验收。临时 `stop` 不会取消开机自启。

## HTTP 接口与限制

| 路径 | 请求与返回 |
|---|---|
| `GET /health` | 就绪时 200，加载中 503。27B 的字段见[上文](#qwen38-27b)。Qwen4 检查 `profile=ram64-512k`、`tp=2`、`slots=2`、`context_per_slot=524288`、`kv=seal4`、`mapped_ple=true`，以及 `slot_bytes_by_rank` 中每槽每秩均为 1,813,176,320 字节。`switches_sha256` 只适合同机同路径比较。 |
| `GET /v1/models` | 仅返回当前实例加载的模型，`data[0].id` 为 `Qwen4-35B-A3B` 或 `Qwen3.8-27B`。 |
| `POST /v1/chat/completions` | 传 `model` 和非空 `messages`；应用当前模型的非思考模板。非流式读取 `choices[0].message.content`。 |
| `POST /v1/completions` | 传 `model` 和单个非空 `prompt` 字符串；不套聊天模板，不支持数组、token ID 输入。读取 `choices[0].text`。 |
| `POST /completion` | 原接口：`prompt` 为非空字符串，`max_tokens` 可选。不套模板、不流式，一次返回 `text`、`token_ids`、`slot`、`finish_reason`、`prompt_tokens`、`completion_tokens`。 |

### 核对优化内核

本节和下一节的统计仅适用于 Qwen4。

`GET /health` 应显示 `kernels=optimized` 和 `scheduler=paired decode / chunk prefill`。服务按槽轮流预填充，只有两个请求都已取得首个预测并需要继续生成时才合批解码。一方结束或取消后，另一方直接走单流路径。`baseline` 显示 `scheduler=round-robin slot interleave`，不使用双行解码。

默认配置的 NCCL 使用 Simple 协议和 6 个通道，回退配置使用 LL 协议和 4 个通道。图文模式下两张 16 GB 卡的余量很小，请独占双卡。[性能与显存记录](PERFORMANCE.md#双槽-512k-引擎性能)

`optimized` 先分配两槽，再借用尚未填充的 Q8 工作区重排显卡上的词表输出矩阵，随后对 70 个投影矩阵分离量化码和尺度。`q8_plane_bytes_per_rank` 应为 `581427200`（约 554.49 MiB/卡）。不重新量化，不改磁盘分片。输入词嵌入使用主机映射，Seal4 的选组与注意力复用临时区。

若重排前任一秩无法在分配工作区后额外保留 290 MiB，两秩都跳过重排，该字段为 `0`。不要把这种运行记为完整优化路径的测速。`baseline` 不启用预排，正常也是 `0`。**设备词表重排后若描述符校验失败，必须退出并重新加载权重**，不能再将重排后的设备内存当作原始矩阵。不要靠缩减槽容量掩盖显存不足。

### 核对缓存统计

`GET /health` 的 `context_cache` 只报告服务级配置和汇总统计，不返回输入或 token ID：

| 字段 | 含义 |
|---|---|
| `policy` | 淘汰策略 `"lru"`。 |
| `budget_bytes`、`used_bytes`、`entries` | 预算（默认 17,179,869,184 字节）、当前计入预算的字节数和条目数。 |
| `hits`、`misses`、`reused_tokens` | 累计命中次数、未命中次数和复用的输入 token 总数。 |
| `evictions`、`skipped` | 累计淘汰条目数和跳过缓存的次数。 |

### 两种模型的请求参数

POST 发送 UTF-8 JSON 对象，带 `Content-Length`，不支持分块上传；请求体上限 16 MiB。`max_tokens` 默认 128，须为 1–4096 的整数；仅 Chat 可用 `max_completion_tokens` 替代，两者不能并传。分词后必须满足 `prompt_tokens + 输出上限 - 1 <= context_per_slot`（Chat 包括模板和历史）。**Qwen3.8 默认为 8,192，双卡 Seal4 最高可配置 262,144；Qwen4 为 524,288**，这是每槽容量，不是单次输出上限。

两个 `/v1/` 生成接口支持以下 OpenAI 兼容子集：

- `model` 必须等于 `/v1/models` 返回的 ID。Chat 每次发送完整多轮历史，角色仅 `system`、`user`、`assistant`；`content` 为字符串或非空片段数组，如 `[{"type":"text","text":"你好"}]`。开启视觉后可在 `user` 中传单个 `image_url` 片段。不要手拼模板或在内容中嵌入保留控制标记。`reasoning_effort` 仅 Chat 可用，省略或为 `"off"`。
- 只做贪心解码。以下字段可省略，若传入则必须是 `n=1`、`temperature=0`、`top_p=1`、`frequency_penalty=0`、`presence_penalty=0`。顶层 `user` 可为字符串，但不用于会话或鉴权。不要传 `tools`、`logprobs`、`stop` 等不支持的参数（即使为 `null`）；无视频、音频或 Responses API。
- 默认整包返回，含 `usage`。`stream:true` 开启 SSE，Chat 按序拼接 `choices[0].delta.content`（首块可能只有角色），文本补全拼接 `choices[0].text`。`finish_reason` 为 `stop`（EOS）或 `length`（达到上限）。仅流式可传 `stream_options:{"include_usage":true}`，在 `data: [DONE]` 前追加一个 `choices:[]` 的用量块。用量按 token 而非块计，包含预填充产生的首个 token 及实际生成的 EOS。
- 400 表示请求无效，401 表示鉴权失败，404 表示路径或模型不匹配，429 表示队列已满，503 表示后端未就绪或不可用。长输入要为预填充留足超时；流开始后 HTTP 状态已发送，若出现 `error` 事件或未收到 `[DONE]` 就断开，不要把结果当成完整回答。不再需要时主动关闭流。

### 单图输入

**Qwen3.8** 请按[27B 长缓存和单图](#27b-长缓存和单图)启动和检查。**Qwen4** 先按[构建指南](BUILD.md#可选的-f16-视觉权重)准备专用 F16 投影器。前台启动时用 `QV_VISION=1 bash deploy/serve.sh qwen4`；使用 systemd 时将 `QV_VISION=1` 加入服务环境文件并在维护窗口重启。两种模型默认值 `0` 只启用文本。显式启用后缺少库、权重不匹配或预热失败会阻止就绪，不会静默退回文本模式。`/health` 的 `vision` 应为 `true`，`image_input` 报告精度、边长和视觉位置数。

```bash
# Qwen4 客户端终端。发送内存生成的 PNG，不上传本地数据。
python3 deploy/check.py --wait 840 --smoke --image
```

- 仅 `POST /v1/chat/completions` 接收图片。将 `{"type":"image_url","image_url":{"url":"data:image/png;base64,…"}}` 放在 `user.content` 数组中，文字用 `type=text`。片段按顺序编码。允许 `detail` 省略或为 `auto`。完整请求（含历史）限一张静态图；多轮追问仍须带上该图。见[客户端示例](../README.md#单图对话)。
- 只接受 `data:image/png;base64,` 或 `data:image/jpeg;base64,` 加标准、无换行 Base64。服务不拉取 URL，不接受路径。文件解码后最多 8 MiB、单边最多 8,192 像素、总像素最多 16,777,216。JSON 请求体限制仍为 16 MiB。格式不符、多图、禁用时传图返回 400；同时解码文件的 HTTP 线程达到两个或推理队列已满时返回 429。
- 按 EXIF 方向校正，等比缩放、居中补白到 512 × 512；透明区域使用白底。每张图计入 256 个视觉位置，另计两枚边界标记、文字和聊天模板。`stream:true`、`stream_options`、贪心解码及用量规则同文本。图片每次重新编码，处理过程中可能延迟另一槽的下一步。不要把 512K 容量理解为图片分辨率或实测输入深度。

### curl

在上述终端 B 使用 Bash、curl 7.55+。只把 `qv` 用于下列本机 URL，不要传入外部地址。示例关闭代理和默认配置，**不跟随重定向**。内建 `printf` 将可选请求头送到 curl 标准输入，不把密钥放在进程参数里；不要启用 `set -x`、`curl -v` 或 trace。

```bash
base="http://127.0.0.1:${QV_PORT:-8092}"
qv() {
  local LC_ALL=C
  if [[ -v QV_API_KEY && ! $QV_API_KEY =~ ^[[:graph:]]{1,512}$ ]]; then
    printf 'Invalid QV_API_KEY\n' >&2
    return 2
  fi
  { if [[ -v QV_API_KEY ]]; then printf 'Authorization: Bearer %s\n' "$QV_API_KEY"; fi; } |
    curl -q --noproxy '*' -fsS -H @- -H 'Content-Type: application/json' "$@"
}
qv "$base/v1/models"
model=Qwen4-35B-A3B  # 27B 的三种配置都改为 model=Qwen3.8-27B
qv "$base/v1/chat/completions" -d '{"model":"'"$model"'","messages":[{"role":"user","content":"1+1 等于几？"}],"max_tokens":32}'
qv -N "$base/v1/chat/completions" -d '{"model":"'"$model"'","messages":[{"role":"user","content":"1+1 等于几？"}],"stream":true,"stream_options":{"include_usage":true}}'
qv "$base/v1/completions" -d '{"model":"'"$model"'","prompt":"1 + 1 = ","max_tokens":8}'
qv "$base/completion" -d '{"prompt":"1 + 1 = ","max_tokens":8}'
```

### OpenAI 官方 Python SDK

在单独的客户端环境用 `python3 -m pip install openai httpx` 安装近期版本，无需改动推理环境。显式设置本地 `base_url`（含 `/v1`），不要使用云端密钥。未启用鉴权时仅为满足 SDK 构造要求传入占位值。以下例子关闭环境代理、重定向和自动重试，避免同一生成请求重复入队。

```python
import os
import httpx
from openai import OpenAI

port = int(os.environ.get('QV_PORT') or 8092)
token = os.environ.get('QV_API_KEY', 'unused')
if not (1 <= len(token) <= 512 and all('!' <= c <= '~' for c in token)):
    raise ValueError('Invalid QV_API_KEY')
messages = [{'role': 'system', 'content': '只答数字。'},
            {'role': 'user', 'content': '1+1 等于几？'}]
with OpenAI(base_url=f'http://127.0.0.1:{port}/v1',
            api_key=token,
            http_client=httpx.Client(trust_env=False, follow_redirects=False),
            timeout=300, max_retries=0) as client:
    model = client.models.list().data[0].id
    print(model)
    reply = client.chat.completions.create(model=model, messages=messages, max_tokens=32)
    answer = reply.choices[0].message.content
    print(answer)
    messages.extend([{'role': 'assistant', 'content': answer},
                     {'role': 'user', 'content': [{'type': 'text', 'text': '再加一呢？'}]}])
    with client.chat.completions.create(model=model, messages=messages, stream=True,
                                        stream_options={'include_usage': True}) as stream:
        for chunk in stream:
            if chunk.choices:
                print(chunk.choices[0].delta.content or '', end='', flush=True)
            elif chunk.usage:
                print('\nTokens:', chunk.usage.total_tokens)
    text = client.completions.create(model=model, prompt='1 + 1 = ', max_tokens=8)
    print(text.choices[0].text)
```

## systemd

**现有安装和回退脚本仅适用于 Qwen4**，会校验其编译图。Qwen3.8 请先使用[前台命令](#qwen38-27b)，不要套用 Qwen4 的服务单元或向其环境文件写入另一个模型名。

以下可选步骤适用于专用 Linux 主机。**为兼容已有部署**，[模板](../deploy/qwen4-volta.service) 保留原描述、工作目录 `/opt/qwen4-volta`、服务账号 `qwenvolta`、服务名 `qwen4-volta.service` 和配置文件 `/etc/default/qwen4-volta`。项目改名不要求迁移现有部署。安装与停用脚本会检查工作目录；回退还会逐字节比较单元文件，不能只重命名模板。

### 1. 首次安装前选定目录

以下示例由受信任的普通管理员执行，假定目录和账号尚不存在、系统支持 POSIX ACL（`setfacl`）。已有账号或目录请先核对归属与用途，不要重复创建、覆盖或改动在用环境。账号无需交互式登录，须有独立可写的缓存位置，并按本机策略授予 GPU 访问权。

```bash
sudo useradd --system --create-home --home-dir /var/lib/qwenvolta --shell /usr/sbin/nologin qwenvolta
sudo mkdir /opt/qwen4-volta && sudo chown "$(id -un)" /opt/qwen4-volta
umask 027
git clone https://github.com/LightCode-AI/MnemeVolta.git /opt/qwen4-volta
cd /opt/qwen4-volta
```

现在由这个普通管理员在原位完成[构建指南](BUILD.md)，跳过其中的克隆步骤。不要移动其他目录的 venv，不要让运行账号改写将由管理员执行的安装脚本。

### 2. 验证运行账号

只给服务账号授予所需的读取、目录遍历及锁文件写权限。下例针对全新构建；`work/model` 内的 PLE 硬链接与输入共享同一份文件权限。非标准 CUDA、NCCL、Python 安装目录也需允许该账号访问。

```bash
cd /opt/qwen4-volta
touch work/inference.lock
setfacl -m u:qwenvolta:rx . work work/mlc-llm work/mlc-llm/3rdparty work/mlc-llm/3rdparty/tvm
setfacl -R -P -m u:qwenvolta:rX build deploy .venv work/{model,graph,tvm-build,mlc-build} \
  work/mlc-llm/{python,scripts,3rdparty/tvm/python}
setfacl -m u:qwenvolta:rw work/inference.lock
sudo -u qwenvolta -H nvidia-smi
sudo -u qwenvolta -H env CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" NCCL_HOME="${NCCL_HOME:-}" \
  CUDA_VISIBLE_DEVICES=0,1 QV_PORT=8092 bash deploy/serve.sh
```

上面的 `sudo` 试运行默认不传密钥，仅适合可信独占环境；不要向 `env` 命令行追加密钥。重复前台运行的终端 B 检查，然后停止前台进程。`systemd` 不继承交互式 shell 的导出变量。若需覆盖默认值，请由管理员通过 `sudoedit /etc/default/qwen4-volta` 写入实际配置，例如：

```ini
CUDA_VISIBLE_DEVICES=0,1
CUDA_HOME=/usr/local/cuda
QV_PORT=8092
QV_CONTEXT_CACHE_MIB=16384
```

如需禁用缓存，改为 `QV_CONTEXT_CACHE_MIB=0`，重启后核对 `/health` 的 `context_cache.budget_bytes` 为 0。环境文件缺失或省略该变量会恢复默认的 16 GiB 预算。

非标准 NCCL 可追加 `NCCL_HOME` 的绝对路径。使用 `KEY=value`，不要写 `export` 或 shell 展开式。需要鉴权时，先确认环境文件为 root 所有、权限 `0600` 且无其他读权限，再由管理员安全写入 `QV_API_KEY`（宜用高熵十六进制值，避免引号和转义）。不要写进公开单元或仓库。**模板的 `EnvironmentFile=-...` 是可选的，文件缺失或漏写变量时服务将无鉴权启动**。若鉴权为硬性要求，须另行强制检查文件及变量存在，不能只依赖默认模板。变更密钥须重启服务，再核对 `authentication=on` 和无凭证 401；手工 `--smoke` 要在客户端另行设置相同密钥和端口。

### 3. 安装与验证

确认 `/usr/bin/python3`、`/bin/bash` 和 `systemd-analyze` 可用，检查模板、脚本和环境文件来自可信来源，再执行：

```bash
cd /opt/qwen4-volta
systemd-analyze verify deploy/qwen4-volta.service
sudo bash deploy/install.sh
systemctl is-enabled qwen4-volta.service
systemctl status qwen4-volta.service --no-pager
sudo journalctl -u qwen4-volta.service -n 40 --no-pager
QV_PORT=8092 python3 deploy/check.py --smoke
```

[安装脚本](../deploy/install.sh) 拒绝覆盖同名单元。`ExecStartPost` 只检查就绪，不做补全；启动总超时为 900 秒，异常退出由 systemd 限频重启。若 `enable --now` 失败，脚本会尝试停用本次安装的单元，保留单元文件、配置和模型。先查日志，再按下节恢复；不要重复安装。

## 停用、回退与恢复

- 临时停机：`sudo systemctl stop qwen4-volta.service`；该操作不会取消开机自启。
- 停机并取消自启：在 `/opt/qwen4-volta` 执行下列命令。预期状态为 `disabled` 和 `inactive`，查询命令在这两种状态下会返回非零退出码。

```bash
sudo bash deploy/rollback.sh
systemctl is-enabled qwen4-volta.service
systemctl is-active qwen4-volta.service
```

[回退脚本](../deploy/rollback.sh) 只停用与仓库模板内容一致的单元，不删除构建、模型、配置或单元，也不恢复旧版本或第三方服务。若模板已改动，脚本会拒绝，管理员需用 `systemctl cat qwen4-volta.service` 核实实际配置和覆盖项。确认故障已排除、两卡空闲且单元仍受信任后，使用 `sudo systemctl enable --now qwen4-volta.service` 恢复，再跑同端口的 `--smoke`。若已触发启动频率限制，修复后先用 `sudo systemctl reset-failed qwen4-volta.service` 清除失败状态。

## 常见故障

| 现象 | 先查什么 |
|---|---|
| 锁被占用或发现 GPU 任务 | 核实前台、systemd 和其他工作区是否还有进程；等待资源释放，不要强行接管。 |
| `Unexpected profile`、`Unexpected model` 或 404 | 核对 `QV_PORT`、启动配置、`--profile` 和客户端模型 ID。省略配置时启动器与检查器都按 Qwen4 处理。 |
| 27B 缺文件、摘要错误、CUDA 库或头文件找不到 | 回到 [27B 准备步骤](BUILD.md#qwen38-27b)，核对固定版本、独立 venv 和 `CUDA_PATH`。不要拿 Qwen4 的分片或编译图来补。 |
| 27B 首次编译报 `PermissionError`，路径含 `kernel_cache` | 在启动终端设置 `CUPY_CACHE_DIR` 为当前账号独占且可写的目录，参见上方示例。不要与其他用户共享可写的内核缓存。 |
| 27B `Expected exactly … visible GPU(s)` | 双卡只暴露两张卡，单卡只暴露一张并选 `qwen38-single`。主机上其他 GPU 有计算任务时，启动器仍会拒绝运行。 |
| 校验失败或加载了错误的库 | 从仓库根目录运行 `sha256sum -c work/graph/BUILD.sha256` 和 `.venv/bin/python build/prepare.py --verify-model`，核对路径与权限；这两项不会重算全部参数的摘要。 |
| 检查超时或持续 503 | 核对两端 `QV_PORT`、`Listening` 后的异常、两卡空闲显存、NCCL、`/dev/shm` 及服务账号权限。默认模板用 `/usr/bin/python3` 检查，模型进程用项目 venv。 |
| `mapped_ple` 为假 | 检查物理内存、容器限制、4 KiB 页、编译头文件和内核的 `MADV_POPULATE_READ` 支持，以及 PLE 文件大小和可读性。不要修改预期值来绕过就绪检查。 |

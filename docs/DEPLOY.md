# MnemeVolta：本机部署、验收与停用

本页介绍 Qwen4。另见 [Gemma 4 的启动参数、端口和验证方法](GEMMA4.md)。

> 本页的双槽服务使用默认打包流程。显式传入 `--weights` 生成的 v2 布局供[独立文本基准](BUILD.md#双槽分片预填充)使用，服务启动器会拒绝该布局。双槽分片和八路调度的引擎结果不能作为 HTTP 延迟承诺。

这是非官方实验服务，只在 `127.0.0.1` 提供文本补全和 OpenAI 兼容的对话，可选[单图输入](#单图输入)。**首次试跑先按[构建指南](BUILD.md)克隆并编译，再在两个终端分别启动和检查。** 需要开机自启时，先读 [systemd](#systemd) 的目录与账号要求，避免重复构建。

## 启动前检查

- 默认 `optimized` 支持双行解码。请为两秩共享的跨卡交换区在 `/dev/shm` 留出至少 13 MiB，并允许 CUDA 锁页。升级时必须在独立目录重建，`work/graph/runtime-abi` 应为 `qwen4-tp2-wide-v2`。不要混用旧图、运行库和脚本，也不要手工补写标记。[构建与回退](BUILD.md#5-在双卡上编图并核验)
- 从同一个仓库根目录执行。使用非 root 账号，确保能读取本次构建的模型、图和运行库，能执行 `.venv/bin/python`、访问 NVIDIA 设备及 `/dev/shm`，能创建或写入 `work/inference.lock`。不需要给模型写权限。
- 预留同机两张空闲 V100，确认剩余显存与主机内存；不要在服务运行时同时跑基准。启动器会检查 `nvidia-smi` 报告的**所有计算进程**，不只检查 `CUDA_VISIBLE_DEVICES` 指定的两张卡。检测到占用就退出，不会停止其他服务。文件锁只约束同一工作区，不能替代 GPU 调度。
- 不要在运行中替换图、库、分片或截断 PLE 硬链接的任何一端。改变代码、布局或编译选项时使用独立构建，停止旧实例后再切换。
- **升级时注意**：[准备脚本](../tools/prepare.py) 只在初次检出时复制 overlay。启动器执行的是 `work/mlc-llm/scripts/` 中的服务。只更新仓库不会升级已有实例；旧版可能忽略密钥。上下文快照还改动了 C++ 运行库，**不能只复制 Python 脚本**。请在独立工作区按[构建指南](BUILD.md)重新准备源码、编译运行库和配套图，再核对下方的鉴权和缓存状态。即使禁用缓存，启动脚本也会检查 `mneme_cache.py` 是否可读。

## 可选鉴权

默认不设 `QV_API_KEY`，同机其他用户也可调用。若启用，请在**终端 A 和 B 各自**安全地导入同一把本地专用随机密钥，不要使用云服务密钥。例如在 Bash 中关闭跟踪后交互输入：

```bash
set +x
IFS= read -r -s -p '本地服务密钥: ' QV_API_KEY
printf '\n'
export QV_API_KEY
```

值须为 1–512 个可见 ASCII 字符（`!` 至 `~`，不含空格）。**已设置但为空或非法会拒绝启动**；要关闭鉴权，必须 `unset QV_API_KEY` 并重启。不要把密钥放入命令行、URL、代码、共享配置或日志。启用后，只有 `GET /health` 免鉴权，其他接口（包括 `/completion` 和 `/v1/models`）都需要单个 `Authorization: Bearer <密钥>` 请求头。该服务不提供 TLS、用户隔离或限流，即使启用密钥也只应在受信任主机上运行，不要映射到公网。参阅[安全说明](../SECURITY.md)。

## 上下文缓存

启动服务时用环境变量 `QV_CONTEXT_CACHE_MIB` 设置主机内存预算。未设置时默认 `16384` MiB（16 GiB），`0` 禁用。取值为 `0` 至 `1048576` 的十进制整数，不要留空或附加单位。比如在终端 A 启动前执行 `export QV_CONTEXT_CACHE_MIB=4096` 限为 4 GiB，或 `export QV_CONTEXT_CACHE_MIB=0` 关闭；`unset QV_CONTEXT_CACHE_MIB` 恢复默认。改动后须重启服务。

预算按**同一服务的快照有效载荷与索引合计**计算，按需分配，不是每槽或每张卡各 16 GiB。它不限制显存、进程 RSS 或整机内存。请给 PLE、推理工作区、临时拷贝和系统留出余量，必要时调低预算。空间不足时优先淘汰最久未使用的条目（LRU）。服务不把缓存写入文件，重启后清空。

缓存仅用于纯文本。**带图请求不读取或写入快照**，避免同一占位序列引用不同图像时串用上下文。文本缓存保存完整输入预填充后的状态和首个预测 token，不保存整段生成结果。命中按分词后的 token ID 逐个严格比对，不按文本相似度判断：

- 输入完全相同可直接复用，即使不足一块或长度不是整块；后续 token 仍需解码。
- 追加内容时，只复用已保存、逐 token 匹配且按 512 token 对齐的最长前缀。服务最多为一次输入保存两个快照：最后一个完整块结束时的状态，以及整段输入结束时的状态。例如 513 token 输入可留下 512 和 513 两个快照；更长的请求只能复用其中的 512 个位置。并非每隔 512 个位置就保存一份。聊天请求按套用模板后的序列比较，每轮仍须发送完整历史。
- 保存新条目前，服务按双卡快照的字节数和索引开销预估占用。放不下时按最近使用顺序淘汰，必要时连续淘汰多条；单条已超预算则跳过，不清空其他条目。命中时 `usage.prompt_tokens` 仍按完整请求计数，实际复用量见 `/health` 的 `context_cache.reused_tokens` 增量。[缓存复测方法](PERFORMANCE.md#复测首写和命中)

**同一服务的所有调用者共享缓存**，`user` 和鉴权密钥都不隔离条目。响应时间与免鉴权的 `/health` 计数可能透露某段前缀是否被使用过。处理敏感输入或调用者之间不互信时，应禁用缓存或隔离服务实例。详见[安全说明](../SECURITY.md)。

## 前台运行

**终端 A**，沿用构建时的 `CUDA_HOME` 和可选的 `NCCL_HOME`。用 `QV_PORT` 选择空闲端口（1024–65535，默认 8092）。

```bash
export CUDA_VISIBLE_DEVICES=0,1 QV_PORT=8092
nvidia-smi --query-compute-apps=pid --format=csv,noheader
df -h /dev/shm
bash deploy/serve.sh
```

[启动脚本](../deploy/serve.sh) 加载 [ram64-512k 配置](../deploy/profile.sh)，获取锁、校验 `work/graph/BUILD.sha256` 和模型结构，再启动 TP2。看到 `Listening` 仅表示端口已绑定；检查 `authentication=on` 或 `off` 是否符合预期，等 `QWEN4_SERVER_READY` 或下方检查通过。冷启动期间 `/health` 可能返回 503。

**终端 B**，进入同一仓库，端口与终端 A 保持一致。无需加载 CUDA 或激活 venv。

```bash
export QV_PORT=8092
base="http://127.0.0.1:${QV_PORT}"
python3 deploy/check.py --wait 840
curl -q --noproxy '*' -fsS "$base/health"
# 故意不发密钥：启用鉴权应为 401；未启用时应为 200。
curl -q --noproxy '*' -sS -o /dev/null -w '%{http_code}\n' "$base/v1/models"
# 仅在确认端口归属和鉴权状态正确后，发送短补全：
python3 deploy/check.py --smoke
```

[检查程序](../deploy/check.py) 不用代理、不跟随重定向。`--wait 840` 等待就绪最多约 840 秒，核对服务配置和实际槽分配。`--smoke` 会在检查就绪后请求原 `POST /completion`，仅此请求在变量存在时携带密钥；检查返回的 token 数为 1–16 且与 ID 数量相同。两项可合用：`python3 deploy/check.py --wait 840 --smoke`。看到 `Completion OK` 不代表已验证鉴权、聊天模板、并发、满深度或回答质量。

**核对缓存**：在没有其他流量时，再运行一次 `python3 deploy/check.py --smoke`，随后执行 `curl -q --noproxy '*' -fsS "$base/health"`。检查程序打印的是请求前的状态。若首个请求已存入缓存，第二次相同请求后，`context_cache.hits` 和 `reused_tokens` 应增加。禁用时核对 `budget_bytes`、`used_bytes` 和 `entries` 均为 0。

**停机**：停止发送请求，在终端 A 按 `Ctrl+C`，等待进程退出并检查 `nvidia-smi`，再交接 GPU。不要删除锁文件来绕过占用。用完后在两端 `unset QV_API_KEY`。

## HTTP 接口与限制

| 路径 | 请求与返回 |
|---|---|
| `GET /health` | 正常时 200。检查 `profile=ram64-512k`、`tp=2`、`slots=2`、`context_per_slot=524288`、`kv=seal4`、`mapped_ple=true`，以及 `slot_bytes_by_rank` 中每槽每秩均为 1,813,176,320 字节。`switches_sha256` 的计算包含本地路径，只适合同机同路径比较。 |
| `GET /v1/models` | 返回模型列表，当前唯一的 `data[0].id` 为 `Qwen4-35B-A3B`。 |
| `POST /v1/chat/completions` | 传 `model` 和非空 `messages`；应用 Qwen4 非思考模板。非流式读取 `choices[0].message.content`。 |
| `POST /v1/completions` | 传 `model` 和单个非空 `prompt` 字符串；不套聊天模板，不支持数组、token ID 输入。读取 `choices[0].text`。 |
| `POST /completion` | 原接口：`prompt` 为非空字符串，`max_tokens` 可选。不套模板、不流式，一次返回 `text`、`token_ids`、`slot`、`finish_reason`、`prompt_tokens`、`completion_tokens`。 |

### 核对优化内核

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

POST 发送 UTF-8 JSON 对象，带 `Content-Length`，不支持分块上传；请求体上限 16 MiB。`max_tokens` 默认 128，须为 1–64000 的整数；仅 Chat 可用 `max_completion_tokens` 替代，两者不能并传。分词后必须满足 `prompt_tokens + 输出上限 - 1 <= 524288`（Chat 包括模板和历史）。两个槽共享一个模型实例；**512K 是每槽容量，不是单次输出上限**。

两个 `/v1/` 生成接口支持以下 OpenAI 兼容子集：

- `model` 必须是 `Qwen4-35B-A3B`。Chat 每次发送完整多轮历史，支持 `system`、`user`、`assistant`、`tool`。将 `developer` 映射为 `system`。普通消息的 `content` 为字符串或非空片段数组，如 `[{"type":"text","text":"你好"}]`。开启视觉后 `user` 可传单个 `image_url` 片段。不要手拼模板或在内容中嵌入保留控制标记。`reasoning_effort` 仅 Chat 可用，可选 `off`、`none`、`minimal`、`low`、`medium`、`high`、`xhigh`、`max`，省略时默认 `high`。
- 只做贪心解码。以下字段可省略，若传入则必须是 `n=1`、`temperature=0`、`top_p=1`、`frequency_penalty=0`、`presence_penalty=0`。顶层 `user` 可为字符串，但不用于会话或鉴权。Chat 接受 `store:false`。不支持 `logprobs`、`stop`、视频、音频或 Responses API。
- 默认整包返回，含 `usage`。`stream:true` 开启 SSE，Chat 按序拼接 `choices[0].delta.content`（首块可能只有角色），文本补全拼接 `choices[0].text`。`finish_reason` 为 `stop`（EOS）或 `length`（达到上限）。仅流式可传 `stream_options:{"include_usage":true}`，在 `data: [DONE]` 前追加一个 `choices:[]` 的用量块。用量按 token 而非块计，包含预填充产生的首个 token 及实际生成的 EOS。
- 400 表示请求无效，401 表示鉴权失败，404 表示路径或模型不匹配，429 表示队列已满，503 表示后端未就绪或不可用。长输入要为预填充留足超时；流开始后 HTTP 状态已发送，若出现 `error` 事件或未收到 `[DONE]` 就断开，不要把结果当成完整回答。不再需要时主动关闭流。

### 思考预算

`/v1/chat/completions` 按请求限制思考 token。两个槽各自计数。表中是 MnemeVolta 的默认预算，Qwen4 模板只接收第三列的原生档位。

| 客户端 `reasoning_effort` | 思考上限（token） | Qwen4 模板 |
|---|---:|---|
| `off`、`none` | 0 | `off` |
| `minimal`、`low` | 2,048 | `low` |
| `medium` | 8,192 | `high` |
| `high`（默认） | 16,384 | `high` |
| `xhigh`、`max` | 32,768 | `xhigh` |

可用整数 `reasoning_budget_tokens` 覆盖本次预算，或用兼容字段 `thinking_budget_tokens`。同时提供时前者优先。`-1` 沿用该档默认值，`0` 直接关闭思考，正值最大 64,000。`off`、`none` 和 `enable_thinking: false` 优先关闭思考。也可在 `chat_template_kwargs` 中指定 `reasoning_effort`、`enable_thinking`、`preserve_thinking`。顶层档位优先，开关以模板参数为先。

思考与正文共享 `max_completion_tokens`（或 `max_tokens`）。省略输出上限时默认总共 128 个 token。实际思考上限取配置值和总上限减 2 的较小值，为结束标记和至少一个回答 token 留出位置。总上限小于 3 时直接关闭思考。要给长回答留出更多空间，可以指定更小的思考预算。

例如，总上限 64,000、指定 `medium` 且不另设预算时，思考最多 8,192 个 token。如果模型提前结束思考，剩余额度可继续用于回答。用完预算时，调度器把下一次预测替换为 `</think>` 并将它送回模型。跨块累计计数，预算不会因再次出现 `<think>` 而重置。边界处未组成完整 UTF-8 字符的尾部字节会被丢弃。

整包响应把思考文本放在 `message.reasoning_content`，正文放在 `message.content`。SSE 分别使用 `delta.reasoning_content` 和 `delta.content`。实际思考 token 数见 `usage.completion_tokens_details.reasoning_tokens`，它包含在 `completion_tokens` 内。生成的结束标记计入总输出，思考计数不含该标记。多轮请求可原样回传助手的 `reasoning_content`。若设置 `chat_template_kwargs.preserve_thinking: false`，最后一条用户消息之前的历史思考将被省略。

### Pi 与函数调用

将下列提供商合并到 Pi 的 `models.json`。示例使用 Pi 1.10.0 的环境变量写法，运行前设置本机专用的 `QV_API_KEY`。将 `baseUrl` 换成可访问的地址，保留末尾的 `/v1`。显式映射 `off` 可以避免 Pi 省略档位后触发默认的 `high`。显式映射 `xhigh` 和 `max` 才能在 Pi 中选择它们。

```json
{
  "providers": {
    "mnemevolta": {
      "baseUrl": "http://127.0.0.1:8092/v1",
      "api": "openai-completions",
      "apiKey": "$QV_API_KEY",
      "models": [{
        "id": "Qwen4-35B-A3B",
        "reasoning": true,
        "contextWindow": 524288,
        "maxTokens": 64000,
        "input": ["text", "image"],
        "thinkingLevelMap": {
          "off": "off", "minimal": "minimal", "low": "low", "medium": "medium",
          "high": "high", "xhigh": "xhigh", "max": "max"
        },
        "compat": {"thinkingFormat": "openai", "supportsReasoningEffort": true}
      }]
    }
  }
}
```

纯文本服务可将 `input` 改成 `["text"]`。先用 `--thinking medium --no-tools` 检查文本，再用 `--tools read` 测试读取临时文件。若希望沿用上表预算，无需设置 Pi 的 `thinkingTokenBudgetField`。

Chat 接受 OpenAI 格式的 `tools`（非严格函数定义）和 `tool_choice: "auto"` 或 `"none"`。完整调用以 `finish_reason: "tool_calls"` 结束，参数为 JSON 字符串。SSE 在工具参数完整后发送带 `index` 的 `delta.tool_calls`。客户端执行工具，并在下一轮保留助手的 `tool_calls` 和每个对应的 `role: "tool"`、`tool_call_id`、文本结果。服务端不会执行命令或读写客户端文件。客户端应按工具定义校验参数和权限。仅接受声明过的函数名，截断或无法解析的调用按文本返回。

### 单图输入

先按[构建指南](BUILD.md#可选的-f16-视觉权重)准备 F16 投影器。前台启动时用 `QV_VISION=1 bash deploy/serve.sh`；使用 systemd 时将 `QV_VISION=1` 加入服务环境文件并在维护窗口重启。默认值 `0` 只启用文本。显式启用后缺少库、权重不匹配或预热失败会阻止就绪，不会静默退回文本模式。`/health` 的 `vision` 应为 `true`，`image_input` 报告精度、边长、视觉位置数和 GPU 0 显式工作区大小。

```bash
# 在客户端终端执行。发送内存生成的 PNG，不上传本地数据。
python3 deploy/check.py --wait 840 --smoke --image
```

- 仅 `POST /v1/chat/completions` 接收图片。将 `{"type":"image_url","image_url":{"url":"data:image/png;base64,…"}}` 放在 `user.content` 数组中，文字用 `type=text`。片段按顺序编码。允许 `detail` 省略或为 `auto`。完整请求（含历史）限一张静态图；多轮追问仍须带上该图。见[客户端示例](../README.md#单图对话)。
- 只接受 `data:image/png;base64,` 或 `data:image/jpeg;base64,` 加标准、无换行 Base64。服务不拉取 URL，不接受路径。文件解码后最多 8 MiB、单边最多 8,192 像素、总像素最多 16,777,216。JSON 请求体限制仍为 16 MiB。格式不符、多图、禁用时传图返回 400；同时解码文件的 HTTP 线程达到两个或推理队列已满时返回 429。
- 按 EXIF 方向校正，等比缩放、居中补白到 512 × 512；透明区域使用白底。每张图计入 256 个视觉位置，另计两枚边界标记、文字和聊天模板。`stream:true`、`stream_options`、贪心解码及用量规则同文本。图片每次重新编码，处理过程中可能延迟另一槽的下一步。不要把 512K 容量理解为图片分辨率或实测输入深度。

### curl

在上述终端 B 使用 Bash、curl 7.55+。只把 `qv` 用于下列本机 URL，不要传入外部地址。示例关闭代理和默认配置，**不跟随重定向**。内建 `printf` 将可选请求头送到 curl 标准输入，不把密钥放在进程参数里；不要启用 `set -x`、`curl -v` 或 trace。

```bash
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
qv "$base/v1/chat/completions" -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"1+1 等于几？"}],"max_tokens":32,"reasoning_effort":"off"}'
qv -N "$base/v1/chat/completions" -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"1+1 等于几？"}],"reasoning_effort":"medium","reasoning_budget_tokens":256,"max_completion_tokens":1024,"stream":true,"stream_options":{"include_usage":true}}'
qv "$base/v1/completions" -d '{"model":"Qwen4-35B-A3B","prompt":"1 + 1 = ","max_tokens":8}'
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
model = 'Qwen4-35B-A3B'
messages = [{'role': 'system', 'content': '只答数字。'},
            {'role': 'user', 'content': '1+1 等于几？'}]
with OpenAI(base_url=f'http://127.0.0.1:{port}/v1',
            api_key=token,
            http_client=httpx.Client(trust_env=False, follow_redirects=False),
            timeout=300, max_retries=0) as client:
    print(client.models.list().data[0].id)
    reply = client.chat.completions.create(model=model, messages=messages, max_tokens=32,
                                           extra_body={"reasoning_effort": "off"})
    answer = reply.choices[0].message.content
    print(answer)
    messages.extend([{'role': 'assistant', 'content': answer},
                     {'role': 'user', 'content': [{'type': 'text', 'text': '再加一呢？'}]}])
    with client.chat.completions.create(model=model, messages=messages, stream=True,
                                        reasoning_effort="medium", max_completion_tokens=64000,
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
| 校验失败或加载了错误的库 | 从仓库根目录运行 `sha256sum -c work/graph/BUILD.sha256` 和 `.venv/bin/python build/prepare.py --verify-model`，核对路径与权限；这两项不会重算全部参数的摘要。 |
| 检查超时或持续 503 | 核对两端 `QV_PORT`、`Listening` 后的异常、两卡空闲显存、NCCL、`/dev/shm` 及服务账号权限。默认模板用 `/usr/bin/python3` 检查，模型进程用项目 venv。 |
| `mapped_ple` 为假 | 检查物理内存、容器限制、4 KiB 页、编译头文件和内核的 `MADV_POPULATE_READ` 支持，以及 PLE 文件大小和可读性。不要修改预期值来绕过就绪检查。 |

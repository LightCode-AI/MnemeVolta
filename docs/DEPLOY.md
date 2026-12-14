# MnemeVolta：本机部署、验收与停用

这是非官方实验服务，只在 `127.0.0.1` 提供文本补全。**首次试跑先按[构建指南](BUILD.md)克隆并编译，再在两个终端分别启动和检查。** 需要开机自启时，先读 [systemd](#systemd) 的目录与账号要求，避免重复构建。

## 启动前检查

- 从同一个仓库根目录执行。使用非 root 账号，确保能读取本次构建的模型、图和运行库，能执行 `.venv/bin/python`、访问 NVIDIA 设备及 `/dev/shm`，能创建或写入 `work/inference.lock`。不需要给模型写权限。
- 预留同机两张空闲 V100，确认剩余显存与主机内存；不要在服务运行时同时跑基准。启动器会检查 `nvidia-smi` 报告的**所有计算进程**，不只检查 `CUDA_VISIBLE_DEVICES` 指定的两张卡。检测到占用就退出，不会停止其他服务。文件锁只约束同一工作区，不能替代 GPU 调度。
- 不要在运行中替换图、库、分片或截断 PLE 硬链接的任何一端。改变代码、布局或编译选项时使用独立构建，停止旧实例后再切换。

## 前台运行

**终端 A**，沿用构建时的 `CUDA_HOME` 和可选的 `NCCL_HOME`。用 `QV_PORT` 选择空闲端口（1024–65535，默认 8092）。

```bash
export CUDA_VISIBLE_DEVICES=0,1 QV_PORT=8092
nvidia-smi --query-compute-apps=pid --format=csv,noheader
df -h /dev/shm
bash deploy/serve.sh
```

[启动脚本](../deploy/serve.sh) 加载 [ram64-512k 配置](../deploy/profile.sh)，获取锁、校验 `work/graph/BUILD.sha256` 和模型结构，再启动 TP2。看到 `Listening` 仅表示端口已绑定；等 `QWEN4_SERVER_READY` 或下方检查通过。冷启动期间 `/health` 可能返回 503。

**终端 B**，进入同一仓库，端口与终端 A 保持一致。无需加载 CUDA 或激活 venv。

```bash
export QV_PORT=8092
python3 deploy/check.py --wait 840 --smoke
base="http://127.0.0.1:${QV_PORT}"
curl -q --noproxy '*' -fsS "$base/health"
curl -q --noproxy '*' -fsS "$base/completion" \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"def fibonacci(n):\n","max_tokens":48}'
```

[检查程序](../deploy/check.py) 不用代理、不跟随重定向。它等待就绪最多约 840 秒，核对服务配置和实际槽分配；`--smoke` 再发一次短补全，检查返回的 token 数为 1–16 且与 ID 数量相同。看到 `Completion OK` 才表示短请求通过，不代表两路并发、满深度或回答质量通过。`curl` 是可选的手工检查。

**停机**：停止发送请求，在终端 A 按 `Ctrl+C`，等待进程退出并检查 `nvidia-smi`，再交接 GPU。不要删除锁文件来绕过占用。此服务无鉴权、TLS 或限流，同机其他用户也可能访问；仅在受信任主机运行，不要把端口直接映射到外网或经未受保护的代理转发。参阅[安全说明](../SECURITY.md)。

## HTTP 接口与限制

| 路径 | 请求与返回 |
|---|---|
| `GET /health` | 正常时 200。检查 `profile=ram64-512k`、`tp=2`、`slots=2`、`context_per_slot=524288`、`kv=seal4`、`mapped_ple=true`，以及 `slot_bytes_by_rank` 中每槽每秩均为 1,813,176,320 字节。`switches_sha256` 的计算包含本地路径，只适合同机同路径比较。 |
| `POST /completion` | 发送 JSON 对象，`prompt` 为非空字符串，`max_tokens` 为可选整数（默认 128，范围 1–4096）。一次返回 `text`、`token_ids`、`slot`、`finish_reason`、`prompt_tokens`、`completion_tokens`。输出包含预填充产生的首个 token，遇 EOS 可提前停止。 |

接口使用贪心生成，不套用聊天模板、不流式返回，也不是 OpenAI Chat Completions API。请求体上限 16 MiB；分词后必须满足 `prompt_tokens + max_tokens - 1 <= 524288`。两个槽轮转执行，不是两个模型副本；**512K 是每槽容量，不是单次 HTTP 输出上限**。错误输入返回 400，队列已满返回 429，后端未就绪或不可用时返回 503。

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

重复前台运行的终端 B 检查，然后停止前台进程。`systemd` 不继承交互式 shell 的导出变量。若需覆盖默认值，请由管理员通过 `sudoedit /etc/default/qwen4-volta` 写入实际配置，例如：

```ini
CUDA_VISIBLE_DEVICES=0,1
CUDA_HOME=/usr/local/cuda
QV_PORT=8092
```

非标准 NCCL 可追加 `NCCL_HOME` 的绝对路径。使用 `KEY=value`，不要写 `export`、shell 展开式或凭据。手工运行 `deploy/check.py` 时同样要显式设置非默认端口。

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

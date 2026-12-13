# 部署与回退

先完成[构建](BUILD.md)。公开脚本面向拥有两张空闲 SM70 的 Linux 主机；不会停止或更改其他服务。独占两张卡，留出足够的 `/dev/shm`，并确保服务用户对模型目录只需读权限、对 `work/` 下的锁文件有写权限。不要在生产服务旁边启动基准。

## 前台运行

```bash
export CUDA_VISIBLE_DEVICES=0,1
bash deploy/serve.sh
```

另开终端，在同一目录验证：

```bash
python3 deploy/check.py --wait 840 --smoke
curl -fsS http://127.0.0.1:8092/health
curl -fsS http://127.0.0.1:8092/completion \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"def fibonacci(n):\n","max_tokens":48}'
```

`QV_PORT` 可设置为 1024–65535 的空闲本机端口；启动器和检测程序须使用相同值。服务只绑定 `127.0.0.1`，无认证、TLS 或限流，不能直接对外开放。需要远程调试时可在客户端执行 `ssh -N -L 18092:127.0.0.1:8092 <your-host>`，然后访问本机端口 18092。

| 路径 | 请求与返回 |
|---|---|
| `GET /health` | 加载中返回 503；就绪后检查 `profile=ram64-512k`、`tp=2`、`slots=2`、`context_per_slot=524288`、`mapped_ple=true` 和各槽实际字节数。`switches_sha256` 包含本机构建路径，仅适合同机同路径核验。 |
| `POST /completion` | 发送非空字符串 `prompt`，可选整数 `max_tokens`（默认 128，范围 1–4096）。返回 `text`、`token_ids`、`slot`、`finish_reason`、`prompt_tokens`、`completion_tokens`。输出包含预填充生成的第一个 token，遇 EOS 可提前停止。 |

接口不会自动应用聊天模板。请求体上限 16 MiB；`prompt_tokens + max_tokens - 1` 不得超过槽容量。错误输入返回 400，排队已满返回 429。两个槽交替处理，**单次 HTTP 输出上限不是 512K**。

## 可选 systemd 模板

示例固定在 `/opt/qwen4-volta`，服务账号为非 root 的 `qwenvolta`。先创建该账号并在此目录以该用户构建，确认可访问 NVIDIA 设备及依赖。不要直接搬移已创建的 venv。非标准安装位置请自行审阅并调整模板和路径检查。可在管理员维护的 `/etc/default/qwen4-volta` 中设置 `CUDA_HOME`、`NCCL_HOME`、`CUDA_VISIBLE_DEVICES`、`QV_PORT`，使用 `KEY=value`，不要写凭据。

确保已停止前台进程，先检查模板再安装：

```bash
cd /opt/qwen4-volta
systemd-analyze verify deploy/qwen4-volta.service
sudo bash deploy/install.sh
systemctl is-enabled qwen4-volta.service
systemctl status qwen4-volta.service --no-pager
journalctl -u qwen4-volta.service -n 40 --no-pager
python3 deploy/check.py --smoke
```

安装脚本拒绝覆盖同名服务。`ExecStartPost` 检查就绪状态，失败时安装器会尝试停用这次装入的单元；配置文件和模型保留。服务运行中异常退出由 systemd 限频重启。`mapped_ple` 为假时先查物理内存、容器限制、页大小、Linux 内核与 `MADV_POPULATE_READ`；不要为通过检查而伪造开关。

临时停机用 `sudo systemctl stop qwen4-volta.service`。要同时取消自启：

```bash
sudo bash deploy/rollback.sh
```

回退只停用与仓库模板相同的单元，不删除数据或恢复第三方服务。已改过单元时脚本会拒绝，需管理员确认实际内容后手工操作。线上环境的 GPU 交接规则、绝对路径和其他服务名不属于本仓库。

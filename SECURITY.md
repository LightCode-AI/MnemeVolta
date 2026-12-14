# Security and host safety

- The sample daemon binds to `127.0.0.1` only. Other local users can reach it.
  There is no TLS, per-user isolation or rate limiting. Use a trusted host;
  never expose this listener to the internet, even with authentication enabled.
- Authentication is **off** when `QV_API_KEY` is unset. If present it must be
  1–512 visible ASCII characters (`!` through `~`, no spaces); an empty or
  invalid value prevents startup. Use a random, local-only key. All endpoints
  except `GET /health` require `Authorization: Bearer <key>` when enabled,
  including `/completion` and `/v1/models`. Health exposes runtime metadata.
- Follow the [deployment guide](docs/DEPLOY.md) to supply the environment
  without putting secrets in command arguments, URLs, shell history or logs.
  Avoid shell tracing, HTTP debug output, proxies and redirects. Environment
  variables are not a secret store: isolate the service account and restrict
  access to its processes and any environment file (root only, mode `0600`).
  The sample systemd environment file is optional; if missing, authentication
  can be off. Restart after rotating the key and verify a request without a
  key to `GET /v1/models` returns 401 before sending credentials. Updating the
  repository alone does not refresh the prepared service scripts under `work/`.
- The public installer never stops other workloads. Reserve both GPUs first.
  Rollback disables only the unmodified sample unit. Do not run installation
  scripts from an untrusted location or run the inference process as root.
- The shared PLE mapping requires an immutable local file. Do not truncate,
  modify, or replace a checkpoint while the service is running.
- The service requests a 512K context window on each of two slots. A normal
  prompt can still consume only a fraction of that capacity.
- Model weight bytes are never re-quantized by the native-loader path.
- Start only after confirming that no other GPU workload is running.
- Keep private model downloads, prompts, API keys and host-specific config out
  of issue reports. Run `python3 tools/check_public.py` before publication.

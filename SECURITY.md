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
  Context snapshots require a matching rebuilt C++ runtime, not just new Python files.
- The context cache is **shared by all callers of one service**, even with
  authentication enabled. Neither the API key nor the `user` field partitions
  it. The service keeps prompt token IDs, prefill state and the first prediction
  in host memory, not entire generated replies. It writes no cache files and
  starts with an empty cache after a restart. Protect process memory, swap and
  crash dumps as you would the prompts themselves.
- Unauthenticated `GET /health` exposes aggregate `context_cache` statistics,
  not prompts or token IDs. Changes in the counters and differences in response
  time can still reveal prior use of a prefix. For sensitive workloads or
  mutually untrusted users, isolate service instances or set
  `QV_CONTEXT_CACHE_MIB=0`, restart and verify `context_cache.budget_bytes` is
  zero. Omitting the variable (including a missing systemd environment file)
  restores the default 16 GiB budget. This on-demand budget covers snapshot
  payloads and indexes, not GPU memory or total RSS. Leave host memory headroom.
- The public installer never stops other workloads. Reserve both GPUs first.
  Rollback disables only the unmodified sample unit. Do not run installation
  scripts from an untrusted location or run the inference process as root.
- Optional image chat accepts only inline base64 PNG/JPEG data. Never add a
  remote fetcher or filesystem reader to handle `image_url`. Keep Pillow and
  its codecs patched. Images are decoded in memory and bypass the text prefix
  cache, but process memory can still contain image data after the request.
- The shared PLE mapping requires an immutable local file. Do not truncate,
  modify, or replace a checkpoint while the service is running.
- The service requests a 512K context window on each of two slots. A normal
  prompt can still consume only a fraction of that capacity.
- Model weight bytes are never re-quantized by the native-loader path.
- Start only after confirming that no other GPU workload is running.
- Keep private model downloads, prompts, API keys and host-specific config out
  of issue reports. Run `python3 tools/check_public.py` before publication.

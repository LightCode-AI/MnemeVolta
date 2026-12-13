# Security and host safety

- The sample daemon binds to `127.0.0.1` only. Do not expose it on a public
  interface or forward an unauthenticated inference endpoint to the internet.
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

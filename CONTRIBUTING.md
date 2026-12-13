# Contributing

Please include a repeatable validation recipe and report accuracy checks along
with speed claims. Keep licensed third-party code and attribution intact.

For a GPU dispatch change, include:

1. the target architecture and input shapes;
2. exact or tolerance criteria and a runnable comparison test;
3. warm-up policy, repetitions, median and range;
4. GPU model, VRAM, context depth, cache format, parallelism and graph mode;
5. memory use and output/token-chain validation.

Do not upload model checkpoints, GGUF weights, prompt text, generated text,
tokenizer payloads, local credentials, or server-internal logs.

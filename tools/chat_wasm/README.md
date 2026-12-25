# CrowdGPT chat WASM engine

CPU fallback for the `/chat/` page when the browser has no usable WebGPU adapter.

Build:

```sh
RUSTFLAGS='-C target-feature=+simd128' cargo build --target wasm32-unknown-unknown --release
cp target/wasm32-unknown-unknown/release/crowdgpt_chat_wasm.wasm ../../docs/static/chat/crowdgpt_chat.wasm
```

The engine reads the same Crowd-v1.7 BF16 weights as the WebGPU page, keeps a per-layer cache, and returns the full 65,536-token logits for one new token per `step_token` call.

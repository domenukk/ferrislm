# `flm-fuzz`

 <img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

`#![forbid(unsafe_code)]` coverage-guided `LibAFL` (`CoverageRecorder`, `SyncedHitcountsMapObserver`, `StdMapObserver`, `MaxMapFeedback`, `IndexesLenTimeMinimizerScheduler`), `Autarkie` structure-aware (`#[derive(Autarkie)]`, random/splice mutators), and `LibAFL Nautilus` context-free grammar fuzzing harnesses for `ferrisLM`.

## Harnesses

- **Security, Wire & Grammar Harnesses (`L182.A`, `harnesses/`)**: `flm_box_containment_fuzz` (`flm-box` shell/path containment & `CommandSafetyPolicy`), `safetensors_gguf_header_fuzz` (`SafeTensors` & `GGUF` malformed header hardening), `mcp_sse_wire_fuzz` (MCP JSON-RPC 2.0 & chunk-split `SSE` invariance), and `tool_call_stream_grammar_fuzz` (`QwenXml`, `ChatMlJson`, `Ministral`, `Gemma4`, `DeepSeek3`, and `Harmony` streaming vs batch tool-call equivalence).
- **Engine, SIMD, KV & Lifecycle Harnesses**: `l110_quant_simd_and_flash_attn`, `l110_grammar_thinking_rollback`, `l110_kv_shift_and_swa_ring`, `l137_llama_cpp_parity_fuzz` (7 harnesses), `l141_int_dot_fuzz`, `parser_stream_fuzz`, `async_lifecycle_fuzz`, and `linkifier_fuzz`.

Run bounded campaigns with `cargo run -p flm-fuzz -- --iterations 256` or `cargo run -p flm-fuzz -- run <target>`.

## Example

```rust
use flm_fuzz::autarkie::{Autarkie, AutarkieCursor};

let mut tape = Vec::new();
0x1337_u16.encode_tape(&mut tape);
let mut cursor = AutarkieCursor::new(&tape);
assert_eq!(u16::autarkie_generate(&mut cursor), 0x1337);
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.

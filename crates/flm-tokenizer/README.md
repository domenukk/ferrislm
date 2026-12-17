# `flm-tokenizer`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Multi-family text tokenizers, `md-tmpl` chat template rendering, and multimodal prompt planning for `ferrisLM`.

## Overview

`flm-tokenizer` is GPU-free and loads tokenizers and chat templates from Hugging Face `tokenizer.json` / `config.json` files and embedded `GGUF v3` metadata with fail-loud schema validation:

- **Four tokenizer engines**: Byte-level `BpeTokenizer` (with precomputed `.flmtok` binary cache), Viterbi `UnigramTokenizer` (`SentencePiece`), zero-allocation `PopcountTrie` `WordPieceTokenizer` (BERT), and `RwkvTrieTokenizer`.
- **Zero-allocation & untrusted-span encoding**: `encode_into` and `encode_into_sink` reuse `EncodeScratch` without steady-state heap allocations; `encode(text, false)` disables control-token synthesis on untrusted tool and network spans.
- **`ChatTemplate` over `md-tmpl` (`chat_template.rs`, `chat_template_md_tmpl.rs`, `chat_template_ollama.rs`)**: Translates Hugging Face Jinja and Ollama Go templates to `md-tmpl` with dialect-aware `<think>` reasoning controls (`ThinkingOption`), `ToolSpec` schema sanitization, and `TemplateCaps` validation.
- **Multimodal `PromptPlan` & audio STFT (`plan/`, `processor/`, `audio.rs`)**: Plans interleaved text and media spans with 3D `M-RoPE` coordinates and extracts Mel-spectrograms via `rustfft` (plus `symphonia` and `hound` when the default `media` feature is enabled).

## Feature Flags

- `media` _(enabled by default)_: Enables `hound` (WAV) and `symphonia` (MP3, FLAC, OGG, M4A/MP4, AAC, Vorbis, ALAC) container decoding. Disabling default features (`default-features = false`) keeps raw PCM16 decoding (`decode_pcm16_le`) and all text tokenizers with zero audio-codec dependencies.

## Getting Started

```rust
use flm_tokenizer::{BpeTokenizer, ChatMessage, ChatRole, ChatTemplate, Tokenizer};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let tokenizer = BpeTokenizer::dummy();

assert_eq!(tokenizer.token_to_id("<s>"), Some(1));
assert_eq!(tokenizer.token_to_id("</s>"), Some(2));
assert_eq!(tokenizer.id_to_token(1), Some("<s>"));

let messages = [
    ChatMessage::new(ChatRole::System, "You are a helpful assistant."),
    ChatMessage::new(ChatRole::User, "Explain quicksort."),
];
let formatted_prompt = ChatTemplate::default().render(&messages, true)?;
assert!(formatted_prompt.contains("Explain quicksort."));
# Ok(())
# }
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.

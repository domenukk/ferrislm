# `llama.cpp` & Ollama Ecosystem Parity: Model Acquisition & GGUF Import, Chat Templates & Tool Parsers, Grammars, Tokenizers, Multimodal Projectors, Adapters, Server Operations, Eval & Bench Tooling, and Verification Levels (`Tracks L143`–`L146`)

> **Status.** Normative for `Track L143`–`L146` in `TODO.md`. Companion to [`llama_cpp_parity.md`](llama_cpp_parity.md), which owns the engine scope (`L137`, §1–§9), the post-`L137` reachability audit (§10, `L140`), CPU backend parity (§11, `L141`), and GPU dispatch overhead, vendor tuning and op/arch harnesses (§12, `L142`). This document owns everything around the forward pass: getting weights, rendering prompts, constraining and parsing output, tokenizing, projecting media, steering with adapters, operating the server, and measuring quality and speed. Audited sources: `llama.cpp` `057494f93` (2026-09-23), Ollama `c1737589` (2026-09-22), `ferrisLM` `818b1cec` (2026-09-28). Every "absent" claim was re-grepped in `crates/` at that commit. Upstream paths carry a `llama.cpp/` or `ollama/` prefix.

| Status           | Meaning                                                                                       |
| :--------------- | :-------------------------------------------------------------------------------------------- |
| **Parity**       | Same user-visible capability and semantics as upstream.                                       |
| **Ahead**        | `ferrisLM` exceeds upstream; keep it and do not regress.                                      |
| **Partial**      | Part of the capability is reachable from a product entry point; the missing pieces are named. |
| **Library-only** | Code and unit tests are present, but no `flm run`, `flm serve`, or FFI path reaches them.     |
| **Missing**      | Neither the mechanism nor its data structure is present.                                      |
| **N/A**          | Deliberately out of scope; the reason is stated in the row.                                   |

---

## 1. Model Acquisition, GGUF Import & Quantization Presets

### 1.1 Upstream Behaviour

- **`llama.cpp` Hub pulls.** `-hf <user>/<repo>[:<quant>]` (and `-hff <file>`) resolve a Hub repo to one GGUF or split set, download it into a local cache, and fetch a matching `mmproj` file (`llama.cpp/common/arg.cpp`).
- **Self-describing GGUF.** `general.architecture`, `<arch>.context_length`, `<arch>.embedding_length`, `<arch>.block_count`, `<arch>.attention.head_count[_kv]`, `<arch>.rope.freq_base`, `tokenizer.ggml.model`, `tokenizer.ggml.pre`, token/score/merge arrays, special-token ids, and `tokenizer.chat_template` travel inside the file. Vision and audio projectors ship as a separate GGUF keyed by `clip.projector_type`, `clip.has_vision_encoder`, and `clip.has_audio_encoder` (`llama.cpp/tools/mtmd/clip-impl.h`).
- **Quantization presets.** `llama.cpp/tools/quantize/quantize.cpp` exposes presets (`Q4_K_M`, `Q5_K_S`, `IQ4_XS`, …) whose per-tensor types come from `llama_tensor_get_type_impl` in `llama.cpp/src/llama-quant.cpp`: `output.weight` becomes `Q6_K`; for `Q4_K_M`/`Q5_K_M`, `attn_v` and `ffn_down` become `Q6_K` on layers where `use_more_bits(i, n) = i < n/8 || i >= 7n/8 || (i - n/8) % 3 == 2`; `Q4_K_S` and imatrix-less `IQ4_*` bump the first eighth of layers. Flags include `--imatrix`, `--include-weights`, `--exclude-weights`, `--output-tensor-type`, `--token-embedding-type`, `--tensor-type PATTERN=TYPE`, `--leave-output-tensor`, `--pure`, `--allow-requantize`, `--keep-split`, `--override-kv`, `--prune-layers`, and `--dry-run`.
- **Ollama registry.** Names `[host/][namespace/]model[:tag]` (`ollama/types/model/name.go`) resolve through `ollama/server/model_resolver.go` to a manifest whose layers carry 14 media types, `application/vnd.ollama.image.{model, adapter, projector, embed, template, system, params, prompt, messages, license, config, draft, json, tensor}`. Blobs are content-addressed (`sha256-<hex>`), move in parallel chunks (`ollama/x/transfer`), and split GGUF input is handled by `ollama/server/create_split_gguf.go`.

### 1.2 `ferrisLM` Status

| Capability                                                     | `ferrisLM` at `818b1cec`                                                                                                                                                                                                                                                                                                                                                                                         | Status                                       |
| :------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------- |
| GGUF container parse, split-shard discovery, zero-copy mapping | `crates/flm-safetensors/src/gguf/mod.rs` (`GgufMappedStore`, `discover_split_gguf_shards`)                                                                                                                                                                                                                                                                                                                       | Parity                                       |
| GGUF tensor types                                              | `GgufTensorType` covers `F32`, `F16`, `BF16`, `Q8_0`, `Q2_K`–`Q6_K`, `IQ4_NL`, `IQ4_XS`, `TQ1_0`, `TQ2_0`; `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `MXFP4` and `IQ1_S`–`IQ3_S` are absent                                                                                                                                                                                                                                | Partial                                      |
| GGUF to runnable model                                         | `load_gguf_quant_projection` (`crates/flm-model/src/loader/layers/mod.rs`) has one caller, `flm quantize` (`crates/flm-cli/src/cmd/quantize_eval/mod.rs`); the loader has no GGUF model source, yet `.gguf` is listed as runnable in `crates/flm-cli/src/backend/mod.rs` and `crates/flm-cli/src/cmd/models_cmd/mod.rs`, and a doc comment in `crates/flm-config/src/os_models.rs` says the engine loads `.gguf` | Library-only, plus three misleading surfaces |
| Hub download                                                   | `flm download` (alias `pull`, `crates/flm-cli/src/cmd/download/mod.rs`) over `crates/flm-get/src/` with ranged resume, `.part.meta`, retry and live status; no `repo:QUANT` selection, no `mmproj` pairing                                                                                                                                                                                                       | Ahead on resilience, Partial on selection    |
| Ollama registry pull                                           | 0 hits for `registry.ollama.ai` or `application/vnd.ollama` in `crates/`                                                                                                                                                                                                                                                                                                                                         | Missing                                      |
| Modelfile create                                               | `flm create` (`crates/flm-cli/src/cmd/create.rs`); `/api/create` is `L137.F.2` (in progress)                                                                                                                                                                                                                                                                                                                     | Partial                                      |
| Quantization presets                                           | `flm quantize --scheme q4_k` (or `iq4_nl`) applies one scheme to every eligible tensor; no per-tensor rules and no `--dry-run` plan                                                                                                                                                                                                                                                                              | Partial                                      |
| GGUF export                                                    | No writer for model tensors; only the importance-matrix writer (`ImportanceMatrix::write_imatrix_gguf`)                                                                                                                                                                                                                                                                                                          | Missing                                      |
| One weight-scheme type                                         | Three `WeightScheme` enums (`crates/flm-common/src/policy/mod.rs`, `crates/flm-quant/src/policy.rs`, `crates/flm-quant/src/plane_split/mod.rs`) plus `QuantScheme` (`crates/flm-common/src/spec/mod.rs`)                                                                                                                                                                                                         | Defect (single source of truth)              |

### 1.3 Design — GGUF as a First-Class Model Source

A GGUF file becomes a model source next to safetensors directories (`L144.A.1`). Proposed type names are given in parentheses.

1. **Architecture table.** `ArchRegistry` (`crates/flm-model/src/arch/registry/mod.rs`) gains a GGUF architecture-string column (`llama`, `qwen3`, `gemma3`, `deepseek2`, …) beside the Hugging Face `model_type` column, so one table maps both formats to one adapter. An unknown `general.architecture` is a typed error that lists the supported strings.
2. **Typed hyper-parameter keys** (`GgufHparamKey`). Each `<arch>.*` key maps to a `Dims` field and is marked required or optional, with any default written in the table itself. A missing required key fails the load; nothing is guessed.
3. **Tensor names.** Every arch namer gains a GGUF name column (`token_embd.weight`, `blk.{i}.attn_q.weight`, `blk.{i}.ffn_gate_exps.weight`, `output.weight`, …). The same column drives import and export (§1.5), so one round-trip test pins both directions.
4. **Weights.** Block types with host and GPU kernels (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `TQ1_0`, `TQ2_0`) map zero-copy through `GgufMappedStore`. A type without kernels fails the load with the tensor name and type; there is no silent dequantization. `L144.A.2` adds the missing kernels plus a gate that every `GgufTensorType` variant has host and GPU dispatch.
5. **Tokenizer.** `tokenizer.ggml.model` selects the algorithm (`gpt2` BPE, `llama` SentencePiece-style, `bert` WordPiece, `t5` Unigram, `rwkv` trie) and `tokenizer.ggml.pre` selects a `PreTokenizerKind` (§4.3). Unknown values are errors, never a default regex.
6. **Chat template.** `tokenizer.chat_template` enters the template resolver at its precedence slot (§2.3).
7. **Projector.** A sibling `mmproj-*.gguf` loads through the projector registry (§5.3).
8. **Admission.** GGUF loads pass the same pre-load `FitPlan::solve` gate as safetensors loads (`llama_cpp_parity.md` §10, `L140.A.3`).

### 1.4 Design — Registry-Aware `flm pull`

`flm download` keeps its name and `pull` alias and gains two source schemes, parsed into one enum (`ModelSourceUri`):

- **`hf://<org>/<repo>[:<QUANT>]`.** List the repo files through the Hub API, select the GGUF whose file-type tag equals `<QUANT>` (case-insensitive, matched against canonical file-type names), fetch every shard of a split set, and fetch `mmproj-*.gguf` when present. Zero or several matches is an error that lists the candidates; there is no best guess.
- **`ollama://[<host>/][<namespace>/]<model>[:<tag>]`.** Fetch the manifest (`/v2/<namespace>/<model>/manifests/<tag>`), map each layer's media type to an enum with 14 variants (`OllamaLayerKind`), download blobs through the existing resumable `flm-get` transfer, verify SHA-256 before a blob becomes visible, and skip blobs already in the store. `template` layers go through the Go-template translator (§2.3 item 2); `params` become sampling defaults; `system` becomes the default system prompt; `projector` and `adapter` layers become the imported model's projector and LoRA.
- **`--offline`** never opens a socket; a missing blob is an error naming its digest.

### 1.5 Design — Quantization Mix Presets & GGUF Export

- **Presets** (`QuantMixPreset`: `Q4KM`, `Q4KS`, `Q5KM`, `Q5KS`, `Q6K`, `Q80`, `Iq4Xs`, `Iq4Nl`, `Mxfp4Moe`) expand to ordered rules (`TensorTypeRule { role: TensorRole, layers: LayerPredicate, scheme: WeightScheme }`), where the layer predicate is `All`, `FirstEighth`, `LastEighth`, `UseMoreBits`, or `Range(start, end)`. `UseMoreBits` is the exact upstream predicate quoted in §1.1, so a preset yields the same per-tensor plan as `llama-quantize` for the same tensor list.
- **CLI.** `flm quantize --preset q4_k_m [--imatrix FILE] [--tensor-type PATTERN=TYPE]... [--output-tensor-type T] [--token-embedding-type T] [--leave-output-tensor] [--pure] [--dry-run]`. `--dry-run` prints the per-tensor plan, total bytes and bits per weight without writing. `--scheme` stays for single-scheme runs; passing both is an error.
- **One weight-scheme type.** The `WeightScheme` in `crates/flm-common/src/policy/mod.rs` is the only enum with that name. The `flm-quant` copies are deleted or renamed to the distinct concept they model (the plane-split one becomes `PlaneSplitScheme`), and `QuantScheme` is merged or documented as a different concept.
- **Export.** `flm export --format gguf` writes GGUF v3 using the name column of §1.3 item 3 plus the hyper-parameter and tokenizer keys, so `import(export(m))` is bit-exact.

### 1.6 Test Plan

| Test (new)                                           | Level | What it proves                                                                                                                                                               |
| :--------------------------------------------------- | :---- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_l144_gguf_arch_table_complete`                 | V0    | Every `ArchRegistry` entry has a GGUF architecture string and a name column; an unknown string errors.                                                                       |
| `test_l144_gguf_import_matches_safetensors`          | V3    | A tiny model written as GGUF by a testkit fixture writer loads through `flm run` with logits bit-identical to the safetensors load.                                          |
| `test_l144_gguf_upstream_fixture_decode`             | V4    | A tiny GGUF produced by `llama.cpp/convert_hf_to_gguf.py` loads and matches `llama.cpp` top-1 tokens through `crates/flm-testkit/src/llama_cpp_oracle/mod.rs`.               |
| `test_l144_gguf_unsupported_type_fails_loud`         | V0    | A tensor type without kernels fails with the tensor name and type; no dequantized substitute is produced.                                                                    |
| `test_l144_hf_quant_tag_resolution`                  | V5    | Against a local fixture server: exact tag match, split shards, `mmproj` pairing, and an ambiguous-tag error listing candidates.                                              |
| `test_l144_ollama_registry_pull`                     | V5    | Against a local fixture registry: all 14 media types map to layer kinds; a SHA-256 mismatch deletes the blob and errors; a re-pull downloads nothing.                        |
| `test_l144_quant_preset_plan_matches_llama_quantize` | V4    | For a synthetic 32-layer tensor list, `flm quantize --dry-run` equals the checked-in `llama-quantize --dry-run` plan for `Q4_K_M`, `Q4_K_S`, `Q5_K_M`, `Q6_K`, and `IQ4_XS`. |
| `test_l144_gguf_export_import_bit_exact`             | V3    | Export, re-import, and compare logits bit-for-bit.                                                                                                                           |
| `gguf_kv_fuzz`                                       | V1    | Nautilus/autarkie fuzzing of GGUF headers, KV arrays and tensor tables never panics and never allocates beyond the declared file size.                                       |

---

## 2. Chat Templates & Tool-Call Parsers

### 2.1 Upstream Behaviour

- **`llama.cpp`.** An in-tree Jinja engine (`llama.cpp/common/jinja/`: lexer, parser, runtime, value model, capability probe) renders 71 reference templates (`llama.cpp/models/templates/`). Output parsing is PEG-based, with chat formats `COMMON_CHAT_FORMAT_{CONTENT_ONLY, PEG_SIMPLE, PEG_NATIVE, PEG_GEMMA4, PEG_MINIMAX_M3}`. An automatic parser generator (`llama.cpp/common/chat-auto-parser-generator.cpp`, `llama.cpp/common/chat-diff-analyzer.cpp`) renders a template with and without a tool call or reasoning block, diffs the renderings to find the markers, and builds the parser from them. `chat_template_kwargs` passes template variables such as `enable_thinking`. Tests: `llama.cpp/tests/test-chat-template.cpp`, `llama.cpp/tests/test-chat.cpp`.
- **Ollama.** Go templates (`ollama/template/`) plus 19 hand-written output parsers in `ollama/model/parsers/` (`cogito`, `cohere`, `deepseek3`, `functiongemma`, `gemma4`, `glimmer`, `glm46`, `glm47`, `glmocr`, `laguna`, `lfm2`, `ministral`, `nemotron3nano`, `olmo3`, `olmo3_think`, `qwen3`, `qwen35`, `qwen3coder`, `qwen3vl`) with matching renderers in `ollama/model/renderers/`.

### 2.2 `ferrisLM` Status

- Seven hand-written `ChatTemplateStyle` variants (`Bailing`, `ChatMl`, `Gemma4`, `Qwen3Coder`, `DeepSeek3`, `Ministral`, `Harmony`) live in `crates/flm-tokenizer/src/chat_template.rs`; no `Cargo.toml` in the workspace depends on a Jinja engine. [`context_and_sampling.md`](context_and_sampling.md) §25.5 makes the on-disk template authoritative, but without an engine that rule can only be honoured for these seven families.
- Output parsing lives in `crates/flm-agent/src/parsing/` (`parser_harmony.rs`, `parser_dialects.rs`, `parser_json_repair.rs`, `stream.rs`, `grammar_automaton.rs`), hand-written per family.
- **Status: Partial.** Known families parse well; every new family needs new Rust before it can chat.

### 2.3 Design — One Template Engine, Generated Parsers

1. **Engine.** `minijinja` (with the `minijinja-contrib` Python-compatibility methods) renders every template. Hugging Face extensions are registered once: `raise_exception`, `strftime_now`, `tojson` with `ensure_ascii` and `indent`, `namespace`, and loop controls. Rendering runs under explicit limits (fuel, recursion depth, output bytes); exceeding a limit is an error.
2. **Source precedence.** `--chat-template-file` → `chat_template.jinja` → `tokenizer_config.json` `chat_template` (a string, or the named list's `default` and `tool_use` entries) → GGUF `tokenizer.chat_template` → an Ollama `template` layer translated from Go-template syntax. The translator supports variables, `if`/`range`/`with`, `.Messages`, `.Tools`, `.System`, `.Prompt`, and `json`; anything else is a translation error naming the construct. With no source, resolution returns `UnknownChatTemplate` (rule 3 of §25.5). The chosen source is recorded in the load report.
3. **Hand-written styles become fast paths.** Each `ChatTemplateStyle` must render byte-identically to the Jinja reference on the golden corpus (§2.4); a style that cannot is deleted. Jinja is the single source of truth.
4. **Capability probe** (`TemplateCaps`). Computed once per template by rendering probe conversations: system role, tools, tool calls, parallel tool calls, typed content parts, `reasoning_content`. Request validation uses it: `tools` on a template that cannot render tools is a `400`, not a silent drop.
5. **Parser generation** (`TemplateDiffAnalyzer` producing a `ToolCallParserSpec`). Rendering pairs (with and without a tool call, with and without reasoning) yields the marker strings: call open/close, name and argument keys, reasoning open/close. One streaming engine in `crates/flm-agent/src/parsing/` consumes the spec. Hand-tuned dialects stay only where they agree with the generated spec on the corpus.
6. **Streaming contract.** Lazy grammar triggers come from the spec; tool arguments stream incrementally through `parser_json_repair.rs`; reasoning markers drive `ThinkingDfa` and `ReasoningBudget` (`llama_cpp_parity.md` §5.3).
7. **Template kwargs.** `chat_template_kwargs` (OpenAI and `llama.cpp` surfaces) and `think` (Ollama) are accepted for variables the template actually reads, collected from its AST; an unknown kwarg is a `400`.

### 2.4 Test Plan

| Test (new)                                             | Level | What it proves                                                                                                                                                                                                                                                        |
| :----------------------------------------------------- | :---- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_l143_jinja_templates_match_transformers_goldens` | V4    | At least 30 templates (the `llama.cpp/models/templates/` files for supported architectures) times at least 8 conversations render byte-identically to Hugging Face `apply_chat_template` output, generated once by a dev-time script under `scripts/` and checked in. |
| `test_l143_fast_path_styles_match_jinja`               | V0    | Every `ChatTemplateStyle` equals the Jinja rendering on the corpus.                                                                                                                                                                                                   |
| `test_l143_template_caps_and_kwargs`                   | V5    | Capability table per golden template; `tools` on an incapable template and unknown kwargs return `400` through `flm serve`.                                                                                                                                           |
| `test_l143_generated_parser_matches_dialects`          | V0    | The generated parser spec parses every dialect corpus message exactly like the hand-tuned parser.                                                                                                                                                                     |
| `test_l143_parser_chunk_split_invariance`              | V1    | For every corpus message and every split point, the streaming parse equals the whole-message parse.                                                                                                                                                                   |
| `test_l143_jinja_sandbox_limits`                       | V0    | A non-terminating template errors within the fuel budget.                                                                                                                                                                                                             |
| `test_l143_go_template_translation`                    | V0    | Ollama templates for supported families render identically to their Hugging Face Jinja counterparts; unsupported constructs error.                                                                                                                                    |
| `jinja_template_fuzz`, `parser_stream_fuzz`            | V1    | Nautilus grammars for the Jinja subset and for model-output streams: no panic, bounded time and output.                                                                                                                                                               |

---

## 3. Grammars & Structured Output

### 3.1 Upstream Behaviour

- **`llama.cpp`.** GBNF parser and sampler (`llama.cpp/src/llama-grammar.cpp`), example grammars (`llama.cpp/grammars/`), JSON Schema to GBNF (`llama.cpp/common/json-schema-to-grammar.cpp`), and an optional `llguidance` backend (`llama.cpp/common/llguidance.cpp`). Server request fields: `grammar`, `json_schema`, `response_format`, `grammar_lazy`, `grammar_triggers`, `preserved_tokens`. Tests: `llama.cpp/tests/test-grammar-parser.cpp`, `llama.cpp/tests/test-json-schema-to-grammar.cpp`.
- **Ollama.** `format` (`"json"` or a JSON Schema) compiles through the vendored `llama.cpp` grammar code, plus a thinking-aware grammar gate.

### 3.2 `ferrisLM` Status

- JSON Schema constrained decoding is reachable: `crates/flm-agent/src/parsing/schema_validator.rs`, `crates/flm-agent/src/parsing/grammar_automaton.rs`, vocabulary-mask compilation overlapped with prefill (`crates/flm-engine/src/prefill/mod.rs`), and `ThinkingDfa` gating (`crates/flm-engine/src/constrained/thinking_dfa.rs`).
- GBNF is absent; the only mention is a doc comment in `crates/flm-engine/src/prefill/mod.rs`. The `grammar`, `grammar_triggers`, and `preserved_tokens` request fields are absent.
- **Status: Partial.**

### 3.3 Design

1. **One IR.** A GBNF front-end (`GbnfGrammar`) parses GBNF text into the same automaton IR the JSON Schema compiler emits: one IR, one vocabulary-mask compiler, one sampler stage (`GrammarLazy` in the `L137` chain).
2. **Request fields** on `/completion`, `/v1/completions`, and `/v1/chat/completions`: `grammar` (GBNF text), `json_schema`, `response_format`, `grammar_triggers` (each `{type: word|pattern|token, value}`), and `preserved_tokens`. `grammar` together with `json_schema` is a `400`.
3. **Normative JSON Schema keyword table.** Supported: `type`, `properties`, `required`, `additionalProperties` (boolean or schema), `items`, `prefixItems`, `minItems`, `maxItems`, `enum`, `const`, `anyOf`, `oneOf`, `allOf` (merged), local `$ref`/`$defs`, `minLength`, `maxLength`, integer `minimum`/`maximum`, `pattern` (regex subset: literals, classes, groups, alternation, bounded repetition), and `format` (`date`, `time`, `date-time`, `uuid`). Any other keyword is a `400` naming it; nothing is silently ignored.
4. **Lazy grammars.** The grammar stays inactive until a trigger matches the generated text; tokens before the trigger are unconstrained, and `preserved_tokens` are never split by the mask.

### 3.4 Test Plan

| Test (new)                                   | Level | What it proves                                                                                                                              |
| :------------------------------------------- | :---- | :------------------------------------------------------------------------------------------------------------------------------------------ |
| `test_l143_gbnf_parser_upstream_cases`       | V4    | Every accept/reject case from `llama.cpp/tests/test-grammar-parser.cpp`, ported as fixtures.                                                |
| `test_l143_json_schema_keyword_table`        | V0    | Each supported keyword compiles; each unsupported keyword yields a `400` naming it.                                                         |
| `test_l143_json_schema_matches_upstream`     | V4    | For the schemas in `llama.cpp/tests/test-json-schema-to-grammar.cpp`, the accepted language equals the upstream grammar on sampled strings. |
| `test_l143_constrained_output_always_parses` | V1    | 1,000 generations with random logits under random grammars; every output is accepted by its grammar.                                        |
| `test_l143_lazy_grammar_trigger`             | V5    | Through `flm serve`: text before the trigger is free, output after it conforms.                                                             |
| `gbnf_grammar_fuzz`                          | V1    | Nautilus grammar-of-GBNF fuzzing: the parser never panics and compiled masks agree with the reference matcher.                              |

---

## 4. Tokenizers

### 4.1 Upstream Behaviour

`llama.cpp/src/llama-vocab.cpp` implements vocab types SPM, BPE, WPM (WordPiece), UGM (Unigram), RWKV, and PLaMo-2, with about 60 `LLAMA_VOCAB_PRE_TYPE_*` pre-tokenizers selected by `tokenizer.ggml.pre`. Fifteen vocab goldens (`llama.cpp/models/ggml-vocab-*.gguf` with `.inp`/`.out` pairs) are exercised by `llama.cpp/tests/test-tokenizer-0.cpp`.

### 4.2 `ferrisLM` Status

- BPE (`crates/flm-tokenizer/src/bpe/`), Unigram (`crates/flm-tokenizer/src/unigram.rs`), pre-tokenizers (`crates/flm-tokenizer/src/pre_tokenizer.rs`), and normalizers (`crates/flm-tokenizer/src/normalizer.rs`).
- **WordPiece is absent.** The eleven encoder architectures from `L137.G.1` (BERT family) cannot tokenize their own vocabularies, so `/v1/embeddings` and `/v1/rerank` are unreachable end-to-end for those checkpoints.
- **Silent pre-tokenizer default.** `PreTokenizerConfig::resolve_kind` (`crates/flm-tokenizer/src/schema.rs`) maps `ByteLevel`, `Digits`, `Whitespace`, `WhitespaceSplit`, and `Punctuation` to `PreTokenizerKind::Cl100k`, and an absent pre-tokenizer also resolves to `Cl100k`; `PreTokenizerKind` itself carries `#[default]` on `Cl100k`. A checkpoint with any of those pre-tokenizers is tokenized with the wrong split pattern and no error.
- The RWKV tokenizer is present only inside the test oracle (`crates/flm-testkit/src/llama_cpp_oracle/mod.rs`).
- **Status: Partial.**

### 4.3 Design

1. **WordPiece** (`WordPieceTokenizer`) with `BertTokenizerFast` semantics: basic tokenizer (lower-casing and accent stripping per config, CJK character split, punctuation split), greedy longest-match-first with `##` continuations, `[UNK]` for words longer than `max_input_chars_per_word`. Selected by `tokenizer.json` `model.type = "WordPiece"` and GGUF `tokenizer.ggml.model = "bert"`.
2. **RWKV trie** (`RwkvTrieTokenizer`): greedy longest match over a byte trie built from the vocab.
3. **Exact pre-tokenizers.** `PreTokenizerKind` gains one variant per Hugging Face pre-tokenizer type and per `tokenizer.ggml.pre` value used by a supported architecture, each with its exact split pattern. `#[default]` is removed; an unknown value, or an absent pre-tokenizer where the model type requires one, is `Error::Config`.
4. **One resolver** (`TokenizerSource`): `tokenizer.json`, then GGUF arrays, then an error.

### 4.4 Test Plan

| Test (new)                                      | Level | What it proves                                                                                                                                                                                   |
| :---------------------------------------------- | :---- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_l143_llama_cpp_vocab_goldens`             | V4    | The 15 upstream vocab goldens tokenize identically: embedded goldens by default, the full upstream files when `FLM_LLAMA_CPP_DIR` is set (the oracle's `from_env` resolution).                   |
| `test_l143_wordpiece_matches_hf`                | V4    | WordPiece output equals `BertTokenizerFast` goldens produced by `scripts/dump_tokenizer_golden.py`.                                                                                              |
| `test_l143_pre_tokenizer_resolution_fails_loud` | V0    | Each Hugging Face pre-tokenizer type resolves to its exact variant; unknown or missing-but-required configs error.                                                                               |
| `test_l143_bpe_roundtrip_property`              | V1    | `decode(encode(s)) == normalize(s)` for generated Unicode strings (autarkie).                                                                                                                    |
| `test_l143_bert_embeddings_and_rerank_e2e`      | V5    | A tiny BERT checkpoint served by `flm serve` returns `/v1/embeddings` vectors with cosine similarity of at least 0.999 against sentence-transformers goldens, and `/v1/rerank` ordering matches. |

---

## 5. Multimodal Projectors

### 5.1 Upstream Behaviour

`llama.cpp/tools/mtmd/` (libmtmd) supports 64 `PROJECTOR_TYPE_*` values (`llama.cpp/tools/mtmd/clip-impl.h`) across vision and audio encoders, loaded from a separate mmproj GGUF. Ollama implements its vision models natively in Go.

### 5.2 `ferrisLM` Status

Vision towers `Qwen2Vl`, `Qwen3Vl`, `SigLip`, `Gemma3`, `Gemma4v`, `Pixtral`, and `Llama4Vision` live in `crates/flm-model/src/modules/vision/mod.rs`; audio uses `AudioEncoder` and `AudioEncoderProjector` in `crates/flm-model/src/modules/audio/mod.rs`; video frames feed tubelet M-RoPE. There is no mmproj GGUF path. **Status: Partial.**

### 5.3 Design

1. **Registry** (`ProjectorKind`). One entry per supported projector maps Hugging Face `vision_config.model_type` / `audio_config.model_type` and GGUF `clip.projector_type` strings to a tower builder. An unknown kind is an error.
2. **Generic tower spec** (`VisionTowerSpec`). Towers are assembled from enums for patch embedding (conv2d, conv3d), blocks (ViT, windowed ViT), and merger (MLP, pixel-shuffle, average pooling, resampler, Q-former), so a new projector is mostly a table row rather than new kernels.
3. **Priority order** for new towers, by upstream usage and `ferrisLM` architecture coverage: InternViT, the MiniCPM-V resampler, MoonViT, GLM-4V, Phi-4-multimodal, LFM2-VL, OCR-specialised towers, then Whisper-style, Ultravox-style, and Voxtral-style audio encoders.
4. **mmproj GGUF.** Projector tensors map through the same name-column mechanism as §1.3 item 3.

### 5.4 Test Plan

| Test (new)                                | Level | What it proves                                                                                                                                               |
| :---------------------------------------- | :---- | :----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_l145_projector_registry_and_parity` | V3    | Every projector kind builds with random weights, emits the documented token count, and matches Hugging Face reference embeddings on tiny random checkpoints. |
| `test_l145_mmproj_gguf_load`              | V4    | An mmproj produced by `llama.cpp` for a supported tower loads and matches `llama.cpp` embeddings through the oracle.                                         |
| `test_l145_vlm_image_chat_e2e`            | V5    | `flm serve` accepts an image part on a tiny VLM and the projector output reaches prefill (asserted on the prefill token plan).                               |
| `test_l145_audio_projector_parity`        | V3    | Whisper-style encoder and projector outputs match reference goldens.                                                                                         |

---

## 6. Adapters: Control Vectors, aLoRA & Per-Request LoRA

### 6.1 Upstream Behaviour

- **Control vectors.** `--control-vector FILE`, `--control-vector-scaled FILE SCALE`, and `--control-vector-layer-range START END` (`common_control_vector_load` in `llama.cpp/common/common.cpp`; `llama_adapter_cvec` in `llama.cpp/src/llama-adapter.cpp` adds a per-layer direction to the residual stream).
- **Activated LoRA (aLoRA).** `llama_adapter_get_alora_invocation_tokens` and `llama_adapter_get_alora_n_invocation_tokens`: the adapter applies only after an invocation token sequence, so KV computed before it is shared with the base model.
- **Per-request adapters.** A `lora` list of `{id, scale}` in server requests (`llama.cpp/tools/server/server-task.cpp`), plus `--lora-init-without-apply`.

### 6.2 `ferrisLM` Status

LoRA hot-swap through `/v1/lora/*` and `llama.cpp`-style `GET`/`POST /lora-adapters` with global scales (`crates/flm-serve/src/api/lora.rs`) is at Parity. A per-request `lora` field, control vectors, and aLoRA are absent.

### 6.3 Design

1. **Control vectors** add `s · v_l` to the residual after layer `l` as an optional bias operand of the fused add + RMSNorm epilogue (`crates/flm-ops/src/kernels/norm.rs`), so they cost no extra dispatch. Sources: GGUF control-vector files (`direction.<l>` tensors) and safetensors. Several vectors sum with their scales, a layer range limits them, and a hidden-size mismatch is a load error. Config: `[adapters] control_vectors = [{ path, scale }]` and `control_vector_layers = [start, end]`.
2. **aLoRA.** An activation mode read from adapter metadata (`LoraActivation::{Always, AfterInvocation}`). Positions before the invocation run base weights, so their prefix-cache entries are shared with the base model.
3. **Per-request adapters.** A `lora` list of `{ id, scale }` on `/completion`, `/v1/completions`, and `/v1/chat/completions`. Requests with different adapter sets are never coalesced into one decode batch unless the multi-LoRA kernel supports mixed sets.

### 6.4 Test Plan

| Test (new)                             | Level | What it proves                                                                                                                                                           |
| :------------------------------------- | :---- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_l145_control_vectors`            | V3    | A zero vector leaves logits bit-identical; small scales act linearly; layers outside the range are untouched; a hidden-size mismatch errors.                             |
| `test_l145_alora_and_per_request_lora` | V5    | Pre-invocation logits equal the base model and share its prefix-cache entry; `scale = 0` equals the base; concurrent requests with different adapters are not coalesced. |

---

## 7. Server Operations

### 7.1 Prompt-Cache Reuse & Context Checkpoints

| `llama.cpp` flag                             | Semantics                                                                                                                            | `ferrisLM`                                                                                                                              | Status          |
| :------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------- | :-------------- |
| `--cache-reuse N`                            | Reuse non-prefix chunks of at least `N` tokens by shifting their KV (`n_cache_reuse` in `llama.cpp/tools/server/server-context.cpp`) | Prefix-only radix reuse                                                                                                                 | Missing         |
| `--cache-ram MiB`                            | Host-RAM prompt cache across slots                                                                                                   | Tiered radix prefix cache with cold spill (`crates/flm-runtime/src/prefix_cache/`, `crates/flm-runtime/src/tiered_state/cold_spill.rs`) | Ahead           |
| `--ctx-checkpoints N`, `--swa-checkpoints N` | Periodic recurrent/SWA state snapshots, so a divergent prompt restores instead of re-prefilling                                      | KDA anchors and ring-window metadata for park/resume; no periodic checkpoints during prefill                                            | Partial         |
| `--slot-prompt-similarity F`                 | Pick the slot whose cached prompt is most similar                                                                                    | One global radix cache always selects the longest cached prefix across sessions                                                         | N/A (by design) |
| `--sleep-idle-seconds N`                     | Unload after idling                                                                                                                  | Idle unload through keep-alive residency                                                                                                | Parity          |

1. **Chunk reuse** (`[serve] cache_reuse_min_tokens`, `0` disables). After the radix prefix match, cached chunks of at least the threshold that reappear in the new prompt at another offset are reused by rotating their cached K by the position delta through the context-shift RoPE path (`crates/flm-engine/src/context_shift.rs`). Full-attention layers only; recurrent and SWA layers use checkpoints. Reused tokens count as cached.
2. **Context checkpoints** (`[serve] ctx_checkpoints`). During prefill, recurrent and SWA ring state is snapshotted every `N` tokens into the tiered cache. A prompt that diverges at position `p` restores the newest checkpoint at or before `p` and prefills only the suffix.

Tests (new): `test_l145_cache_reuse_shifted_chunks` (V5: a moved 64-token chunk is reused, the cached-token counter grows by 64, and logits equal a full prefill within the RoPE tolerance in [`numerics_and_quant.md`](numerics_and_quant.md)); `test_l145_ctx_checkpoint_restore_equivalence` (V3: restore plus suffix prefill equals full prefill on a tiny hybrid recurrent model).

### 7.2 Metrics & `timings`

Upstream exposes 16 `llamacpp:*` series (`prompt_tokens_total`, `prompt_seconds_total`, `tokens_predicted_total`, `tokens_predicted_seconds_total`, `prompt_tokens_seconds`, `predicted_tokens_seconds`, `prompt_tokens_cached_total`, `requests_processing`, `requests_deferred`, `n_decode_total`, `n_busy_slots_per_decode`, `n_tokens_max`, `spec_decode_num_draft_tokens_total`, `spec_decode_num_accepted_tokens_total`, `spec_decode_num_drafts_total`, `spec_decode_num_accepted_tokens_per_pos_total`; `llama.cpp/tools/server/server-task.cpp`) and a per-response `timings` object (`cache_n`, `prompt_n`, `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`, `predicted_per_second`, `draft_n`, `draft_n_accepted`; `llama.cpp/tools/server/server-common.cpp`).

`ferrisLM` (`crates/flm-serve/src/names/metrics.rs`) exposes `flm_up`, `flm_requests_total`, `flm_active_requests`, `flm_queue_depth`, `flm_sessions_active`, `flm_prompt_tokens_total`, `flm_tokens_generated_total`, and three prefix-cache counters (`flm_prefix_cache_hits_total`, `flm_prefix_cache_misses_total`, `flm_prefix_cache_reused_tokens_total`), plus Ollama-style durations. There is no `timings` object, no latency histogram, and no speculative counter. **Status: Partial.**

1. **One metric-name enum** (`MetricName`) replaces the string constants. Each variant carries its Prometheus type, help text, and its `llamacpp:` counterpart if any, so both families are emitted from one table; `[serve.metrics] llamacpp_names = true` adds the `llamacpp:*` series for dashboards built against `llama-server`.
2. **New series.** Time-to-first-token, inter-token latency, and queue-wait histograms; prompt and decode seconds; cached prompt tokens; deferred requests; decode calls and busy sessions per decode; drafted and accepted tokens per drafter kind.
3. **`timings`** on `/completion`, `/v1/completions`, and `/v1/chat/completions` (per streamed chunk with `timings_per_token`), computed from the same counters as the metrics.

Test (new): `test_l145_metrics_and_timings` (V5: the exposition parses, the `llamacpp:` name set equals the upstream list, `prompt_n + cache_n == usage.prompt_tokens`, and `predicted_n == usage.completion_tokens`).

### 7.3 Ollama Operational Semantics

| `OLLAMA_*` variable                                                        | `ferrisLM` setting                                           |
| :------------------------------------------------------------------------- | :----------------------------------------------------------- |
| `OLLAMA_HOST`                                                              | `[serve] host`, `port`                                       |
| `OLLAMA_ORIGINS`                                                           | `[serve] cors_origins`                                       |
| `OLLAMA_MODELS`                                                            | `models_dir`                                                 |
| `OLLAMA_CONTEXT_LENGTH`                                                    | `max_context`                                                |
| `OLLAMA_NUM_PARALLEL`                                                      | `[serve] max_sessions`                                       |
| `OLLAMA_MAX_QUEUE`                                                         | `[serve] max_queue_depth`                                    |
| `OLLAMA_KEEP_ALIVE`                                                        | default `keep_alive` (proposed `[serve] keep_alive`)         |
| `OLLAMA_MAX_LOADED_MODELS`                                                 | resident-model cap (proposed `[serve] max_loaded_models`)    |
| `OLLAMA_KV_CACHE_TYPE`                                                     | KV precision in `ExecutionPolicy`                            |
| `OLLAMA_FLASH_ATTENTION`                                                   | N/A: fused attention is always on                            |
| `OLLAMA_SCHED_SPREAD`                                                      | device placement policy (`DevicePlacementPlan`, `L140.A.2`)  |
| `OLLAMA_GPU_OVERHEAD`                                                      | memory reserve in the memory config                          |
| `OLLAMA_LOAD_TIMEOUT`                                                      | model load timeout (proposed)                                |
| `OLLAMA_NOPRUNE`                                                           | blob garbage-collection policy of the registry store (§1.4)  |
| `OLLAMA_MAX_TRANSFER_STREAMS`                                              | parallel range streams in `flm-get`                          |
| `OLLAMA_DEBUG`, `OLLAMA_DEBUG_LOG_REQUESTS`                                | log level; `[serve.logging] inference_requests` (`L137.F.2`) |
| `OLLAMA_VULKAN`, `OLLAMA_IGPU_ENABLE`, `OLLAMA_LLM_LIBRARY`                | device selection                                             |
| `OLLAMA_AUTH`, `OLLAMA_REMOTES`, `OLLAMA_NO_CLOUD`, `OLLAMA_CREATE_REMOTE` | remote-provider and cloud policy                             |
| `OLLAMA_NOHISTORY`, `OLLAMA_EDITOR`, `OLLAMA_GO_TEMPLATE`                  | N/A: CLI conveniences and template-engine choice             |

1. **Translate once.** `flm config import-ollama-env` maps the 27 variables through an exhaustive enum (`OllamaEnvVar`) into the canonical keys above, prints the diff, and writes it on confirmation. `flm serve` never reads `OLLAMA_*` at runtime: one canonical key per setting.
2. **Busy semantics per surface.** When the queue is full, `/api/*` returns `503` with an Ollama JSON error, while `/v1/*` keeps `429` with an OpenAI error body and `Retry-After`. Today `crates/flm-serve/src/middleware/ratelimit.rs` returns `429` on every surface.
3. **`keep_alive`** accepts a duration string or integer seconds; a negative value keeps the model loaded, and `0` unloads it after the response. It applies per model.

Tests (new): `test_l145_ollama_operational_semantics` (V5: `503` on `/api/chat` and `429` on `/v1/chat/completions` under the same saturation; `keep_alive` cases) and `test_l145_ollama_env_import_table` (V0: every enum variant maps to one key or an explicit N/A reason).

---

## 8. Evaluation & Benchmark Tooling

### 8.1 Upstream Behaviour

- **`llama-perplexity`** (`llama.cpp/tools/perplexity/perplexity.cpp`): `--kl-divergence-base FILE` saves base logits; `--kl-divergence` reports mean, median and percentile KLD, top-1 agreement ("same top p"), RMS Δp and Δp percentiles, and `ln(PPL(Q)/PPL(base))` with uncertainties; task modes `--hellaswag`, `--winogrande`, and `--multiple-choice` (with `-tasks` counts); `--ppl-stride`; `--save-all-logits`.
- **`llama-bench`** (`llama.cpp/tools/llama-bench/llama-bench.cpp`): `-p`, `-n`, `-pg`, `-d/--n-depth`, `-r`, and `-o csv|json|jsonl|md|sql`. **`llama-batched-bench`** (`llama.cpp/tools/batched-bench/`): `-npp`, `-ntg`, `-npl` aggregate throughput.

### 8.2 `ferrisLM` Status

- `flm eval --metric ppl,kl` (`crates/flm-cli/src/cmd/eval.rs`) reports perplexity and mean KL. There is no saved base-logits file, no KLD distribution statistics, no top-1 agreement, and no task evaluation.
- `crates/flm-cli/src/cmd/bench/` provides prefill, decode and MoE benchmarks with JSON output, but no `llama-bench`-compatible columns, no depth sweep, and no batched multi-session benchmark.
- **Status: Partial.**

### 8.3 Design

1. **KLD.** `flm eval --kld-base-out FILE` writes a versioned base-logits file: per token, `u16`-quantized log-probabilities with a per-token `(min, scale)` pair, the same layout as `llama.cpp`, so one file serves both tools. `flm eval --kld-base FILE` reports mean, median, p1, p5, p95, p99 and maximum KLD, top-1 agreement, RMS Δp and Δp percentiles, and `ln(PPL(Q)/PPL(base))` with standard errors.
2. **Task evaluations.** `flm eval --task hellaswag|winogrande|multiple-choice --tasks-file FILE [--tasks N]` reads the upstream data formats and scores endings by summed log-probability, normalised as upstream.
3. **`llama-bench`-compatible output.** `flm bench --pp 512 --tg 128 --pg 512,128 --depth 0,4096 --reps 5 --output md|csv|json|jsonl|sql` emits the `llama-bench` columns (`model`, `size`, `params`, `backend`, `threads`, `n_prompt`, `n_gen`, `n_depth`, `avg_ts`, `stddev_ts`), so tables diff directly.
4. **Batched benchmark.** `flm bench batched --npp 128,512 --ntg 128 --npl 1,2,4,8` measures aggregate throughput through the multi-session decode batch (`llama_cpp_parity.md` §10, `L140.B.2`).

### 8.4 Test Plan

| Test (new)                      | Level | What it proves                                                                                          |
| :------------------------------ | :---- | :------------------------------------------------------------------------------------------------------ |
| `test_l146_kld_stats`           | V0    | Statistics on synthetic distributions with analytic KLD; base-file round-trip; version mismatch errors. |
| `test_l146_task_eval_scoring`   | V0    | Three hand-scored items per task format give the expected picks.                                        |
| `test_l146_bench_output_schema` | V5    | Each `--output` format carries the `llama-bench` columns; no performance number is asserted.            |

---

## 9. Verification Levels & Binding Rules

| Level | Name                | Harness                                                                                                                                 | Runs where                                        |
| :---- | :------------------ | :-------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------ |
| V0    | Unit                | `cargo test -p <crate>`                                                                                                                 | Every lane                                        |
| V1    | Property & fuzz     | LibAFL harnesses (`autarkie` structure-aware, Nautilus grammar) in `crates/flm-fuzz/src/`, plus fixed-iteration property tests          | Every lane (bounded); long runs nightly           |
| V2    | Kernel parity       | Op matrix, GPU against the host reference (`llama_cpp_parity.md` §12.4)                                                                 | Lavapipe in CI; physical GPUs on demand           |
| V3    | Model parity        | `flm verify` layer traces and per-architecture random-weight smoke (`llama_cpp_parity.md` §12.5)                                        | Every lane                                        |
| V4    | Differential oracle | `crates/flm-testkit/src/llama_cpp_oracle/mod.rs`: embedded goldens by default, a live `llama.cpp` build when `FLM_LLAMA_CPP_DIR` is set | Every lane (goldens); oracle lane (live)          |
| V5    | Entry-point e2e     | `flm run`, `flm serve` over HTTP, FFI                                                                                                   | Every lane                                        |
| V6    | Protocol replay     | Scenarios ported from `llama.cpp/tools/server/tests/unit/` and `ollama/integration/`, plus `scripts/test_api_conformance_sdk.py`        | Every lane, no network                            |
| V7    | Quality             | KLD, top-1 agreement, perplexity and task evaluations on real checkpoints, recorded in [`benchmarks_results.md`](benchmarks_results.md) | Physical host                                     |
| V8    | Performance         | Rows in `docs/roadmap/TODO_benchmarks.md` §H                                                                                            | Physical GPU only; never a `cargo test` assertion |

1. **Red before green.** Every new test is observed failing on the pre-change tree; the closing note in `TODO.md` records the command and the failing assertion.
2. **Entry-point reachability.** An item closes only with a V5 or V6 test that drives the feature through a product entry point. Library-only code never closes an item (`llama_cpp_parity.md` §10).
3. **Provenance.** V4, V7 and V8 numbers carry commit, device, driver and model digest (the Measurement Provenance Record, [`conformance_and_benchmarks.md`](conformance_and_benchmarks.md) §9.11).
4. **Non-vacuity.** Each acceptance test names a Gate R mutation that makes it fail.
5. **Resource bounds.** Tests stay below 1 GB RSS, builds are serialized per the host rules, and GPU-only assertions live in the benchmarks file.

---

## 10. Sequencing & TODO Mapping

| Track  | Scope                                                                                              | Depends on                                   | Unlocks                                                                                       |
| :----- | :------------------------------------------------------------------------------------------------- | :------------------------------------------- | :-------------------------------------------------------------------------------------------- |
| `L143` | Templates, generated parsers, GBNF, tokenizers (§2–§4)                                             | `L140.D.1` (honest surfaces)                 | Any Hugging Face or GGUF family chats without new Rust; BERT embeddings and rerank end-to-end |
| `L144` | GGUF import, `hf://` and `ollama://` pulls, quantization presets, GGUF export (§1)                 | `L143.A.1`, `L143.D.1`, `L140.A.3`           | `.gguf` checkpoints run; one-command pulls from both ecosystems                               |
| `L145` | Chunk reuse and checkpoints, metrics and `timings`, Ollama semantics, projectors, adapters (§5–§7) | `L140.B.2`, `L144.A.1`                       | `llama-server` and Ollama operational parity                                                  |
| `L146` | Eval and bench tooling, conformance replay, verification levels (§8–§9)                            | None for `L146.E.1`; `L144.A.1` for GGUF KLD | V4–V8 evidence for every other track                                                          |

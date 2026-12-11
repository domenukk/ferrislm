# Multimodal Tokenizer & Media Pipeline — `PromptPlan` Concept

> Status: **design, opened 2026-09-18; optimality closure opened 2026-09-22**. Tracked as **Track L68**, **Track L85.B.5** and **Track L96** in [`TODO.md`](../../TODO.md). It supersedes the
> [`DESIGN.md`](../../DESIGN.md#L63) §1.3 "Vision / multimodal" non-goal and
> extends §8.2 and [`multi_arch.md`](../../docs/design/multi_arch.md#L364) §14.10.

> [!IMPORTANT]
> Every number below is a **target or a derivation**, never a measurement. Measurements land in
> `benchmarks_results.md` with the command that produced them (AGENTS §0 rule 19).

---

## 0. Where the tree is today (verified 2026-09-18)

| Layer                  | State                                                                                                                                                                                                                                                                                                                                                                                                                              |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| BPE merges             | **Already ideal.** $O(N \log N)$ heap-driven merge over a linked symbol list with reusable `MergeScratch` ([`encode_word`](../../crates/flm-tokenizer/src/bpe/encode.rs#L100-L170)); `u64`-packed pair keys with a splitmix finaliser ([`merge_table.rs`](../../crates/flm-tokenizer/src/merge_table.rs)).                                                                                                                         |
| Pre-tokenizer          | One hand-written pattern (GPT-4/Qwen) as a lazy borrowed-slice iterator ([`pre_tokenizer.rs`](../../crates/flm-tokenizer/src/pre_tokenizer.rs)). Scalar `char` classification; the `pre_tokenizer` field of `tokenizer.json` is **not read**, so every checkpoint is assumed cl100k-shaped.                                                                                                                                        |
| Added / special tokens | Bucketed by **first byte only** ([`added_tokens.rs`](../../crates/flm-tokenizer/src/added_tokens.rs#L99-L132)). Every HF multimodal token starts with `<`, so `<` in HTML, generics or XML degenerates to a linear scan over all `<…` literals.                                                                                                                                                                                    |
| Unigram                | Viterbi with up to 64 `HashMap<String,_>` substring lookups per character and fresh `dp_score`/`dp_prev` vectors per call ([`encode_chunk`](../../crates/flm-tokenizer/src/unigram.rs#L405-L472)); added tokens not split out before `▁` normalisation; no `normalizer` support.                                                                                                                                                   |
| Decoder                | `Vec<Vec<u8>>` per id (one heap object per vocabulary entry); [`Utf8StreamDecoder::push_bytes`](../../crates/flm-tokenizer/src/stream.rs#L24) returns a fresh `String` per token.                                                                                                                                                                                                                                                  |
| Loading                | `serde_json::Value` tree of the 12 MB `tokenizer.json`. [`parse_json`](../../crates/flm-tokenizer/src/bpe/loader.rs#L97-L103) **rejects** any vocabulary lacking `<\|role_end\|>`/`<\|im_end\|>`/`<\|endoftext\|>` before `tokenizer_config.json` is consulted, so Llama-3 (`<\|eot_id\|>`) and Mistral (`</s>`) BPE files fail to load. `add_special` is ignored at [`encode`](../../crates/flm-tokenizer/src/bpe/encode.rs#L11). |
| Chat template          | [`ChatMessage.content: String`](../../crates/flm-tokenizer/src/chat_template.rs#L239-L247); no media parts, no placeholder emission.                                                                                                                                                                                                                                                                                               |
| Processor config       | **Absent.** Nothing reads `preprocessor_config.json` / `processor_config.json`.                                                                                                                                                                                                                                                                                                                                                    |
| Vision                 | [`VisionPatchProjector`](../../crates/flm-model/src/modules/vision/mod.rs#L141) is a linear patch projector, called only from `tests/test_vision_bridge.rs`. No ViT, no merger, no M-RoPE.                                                                                                                                                                                                                                         |
| Engine                 | [`prefill(model, tokens: &[u32], …)`](../../crates/flm-engine/src/prefill/mod.rs#L66-L72); embeddings dequantised **one row at a time** by `prepare_gpu_token_embedding`.                                                                                                                                                                                                                                                          |
| Kernels                | **No GEMM**: `flm-ops/shaders` has `qmv` (GEMV) and friends. A vision tower is GEMM-shaped (hundreds to thousands of patch tokens per image).                                                                                                                                                                                                                                                                                      |
| SIMD                   | [`crates/flm-simd`](../../crates/flm-simd/src/lib.rs) exists (runtime `SimdBackend::detect()`, AVX2 + scalar, bit-exact `layout.rs`) but is **not in `[workspace.members]`** — orphaned.                                                                                                                                                                                                                                           |
| Capability detection   | [`ModelModalityCapabilities::from_metadata`](../../crates/flm-get/src/modality.rs#L278-L300) infers vision from substrings like `"vl"` and `"35b"` in the repo id.                                                                                                                                                                                                                                                                 |

### 0.1 Wave `0b6be89f` salvage & as-built status (verified 2026-09-21)

Following the host watchdog resets that halted subagent wave `0b6be89f`, five critical components and architectural decisions were salvaged and re-verified at HEAD:

1. **Aho–Corasick byte-class automaton ([`added_tokens.rs`](../../crates/flm-tokenizer/src/added_tokens.rs))**:
   - Salvaged from `/tmp/ferrislm/added_tokens.rs.bak` into [`added_tokens.rs`](../../crates/flm-tokenizer/src/added_tokens.rs).
   - Replaced linear first-byte scanning with an Aho–Corasick DFA over a compressed byte-class alphabet (`AddedTokenIndex`, `first_bytes: ByteSet`, `find_first_in_set`).
   - Alphabet compression assigns dense IDs to unique bytes appearing across special tokens, mapping ASCII punctuation and control sequences to a compact transition table (`states × classes`).
   - Leftmost-longest match semantics are preserved for Hugging Face tokenizer parity.
   - _Remaining work ([`TODO.md`](../../TODO.md) Track L85.B.5)_: Persist the flat DFA transition table (`Vec<u32>`) and match table directly into `.flmtok` ([`flmtok.rs`](../../crates/flm-tokenizer/src/flmtok.rs)), eliminating runtime DFA reconstruction during cold model loads.

2. **Dual multimodal data model consolidation (`multimodal.rs` vs [`plan/`](../../crates/flm-tokenizer/src/plan/) and [`processor/`](../../crates/flm-tokenizer/src/processor/))**:
   - The tree previously contained two diverging multimodal abstractions: legacy monolithic `multimodal.rs` (1,140 lines, now consolidated under `L96.C.1`) vs modern modular [`plan/`](../../crates/flm-tokenizer/src/plan/) (`PromptPlan`, `PlanSegment`, `PositionPlan`) and [`processor/`](../../crates/flm-tokenizer/src/processor/) (`ProcessorConfig`, `MediaProcessorKind`, `layout`, `media_grid`).
   - `multimodal.rs` emits legacy `MultimodalTokenStream` and `PositionIds3D`, while the engine and runtime roadmap require zero-allocation `PromptPlan`.
   - _Consolidation decision ([`TODO.md`](../../TODO.md) Track L85.B.5 & L85.E.1)_: Deprecate and eliminate `multimodal.rs` (or reduce to minimal backwards-compatibility re-exports `< 200` lines), migrating all callers to `PromptPlan` and `ProcessorConfig`. This also resolves the file-length risk (`1,140` lines approaching the `1,200`-line hard ceiling).

3. **Engine prefill integration (`PromptPlan` vs raw `&[u32]`)**:
   - [`prefill.rs:66-72`](../../crates/flm-engine/src/prefill/mod.rs#L66-L72) takes bare `tokens: &[u32]` and performs row-by-row CPU dequantization in `prepare_gpu_token_embedding`.
   - _Integration path ([`TODO.md`](../../TODO.md) Track L85.B.5)_: Update `Engine::prefill` to accept `PromptPlan`. Use `embed_gather.tmpl.wgsl` to batch dequantization and gather for `Text` and `Repeat` segments, and `scatter_rows.tmpl.wgsl` to splice `Media` encoder embeddings directly on the GPU without host memory round-trips.

4. **Streaming UTF-8 decoder ([`stream.rs`](../../crates/flm-tokenizer/src/stream.rs))**:
   - `Utf8StreamDecoder` is implemented with a stack-allocated 3-byte tail register (`pending: [u8; 4]`) and zero-allocation `push_into(&mut self, bytes, &mut String)`.
   - Appends valid complete UTF-8 sequences to caller-provided scratch buffers and holds split multi-byte UTF-8 codepoints across token boundaries without heap allocations.
   - _Wiring ([`TODO.md`](../../TODO.md) Track L85.D.3)_: Connect `Utf8StreamDecoder` into `flm-serve` SSE streaming chunk generation and `flm-cli` REPL token rendering.

5. **Hugging Face processor configuration parser ([`processor/parse.rs`](../../crates/flm-tokenizer/src/processor/parse.rs))**:
   - `ProcessorConfig` parses `preprocessor_config.json`, `processor_config.json`, and `vision_config`/`audio_config` into strongly-typed `MediaProcessorKind` variants (`Qwen2Vl`, `Qwen25Vl`, `Gemma3`, `Pixtral`, `Idefics3`, `WhisperAudio`).
   - _Subsystem integration_: Wire `ProcessorConfig` into `flm-get`, replacing fragile `"vl"` and `"35b"` substring heuristics in `ModelModalityCapabilities::from_metadata`.

### 0.2 Optimality audit (2026-09-20, re-verified 2026-09-22) → Track L96

The as-built tokenizer was audited against §1 and §3 after Track L68 closed. The _algorithms_ are where the design wanted them; the _storage, allocation, portability and hygiene_ are not. Each gap is a Track L96 item in [`TODO.md`](../../TODO.md).

| Area                   | As built (HEAD)                                                                                                                                                                                         | Verdict                     | Item                   |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------- | ---------------------- |
| BPE merge core         | heap-driven merge over a linked symbol list, `u64`-packed candidates, build-time-verified direct-trie shortcut (`rebuild_direct_trie` proves `encode_word_bpe(s) == [id]` before a token may short-cut) | optimal                     | —                      |
| Added tokens           | Aho–Corasick DFA over compressed byte classes, first-byte `ByteSet` skip via `flm_simd::bytes::find_first_in_set`                                                                                       | optimal                     | —                      |
| Stream decoder         | `push_into`, ≤ 3 pending bytes on the stack, `0` allocations per token                                                                                                                                  | optimal                     | —                      |
| BPE vocabulary storage | held **five** times (`token_strings`, `lazy_vocab` clone, `vocab`, `inv_vocab`, `id_to_bytes`); `decode_into` is a three-tier fallback; `.flmtok` serialises all five                                   | not optimal                 | L96.A.1                |
| `encode_into_sink`     | documented zero-allocation, allocates a temporary `Vec<u32>`                                                                                                                                            | violates §1.2               | L96.A.2                |
| Merge loop             | `u16::try_from(..).unwrap_or(NO_LINK_U16)` sentinels and `.expect(..)`                                                                                                                                  | violates §1.3 (fail loudly) | L96.A.2                |
| Unigram storage        | `HashMap<String, VocabEntry>` + `inv_vocab` + trie; unchecked `f64→f32` scores behind `#[expect]`                                                                                                       | not optimal                 | L96.A.3                |
| Pre-tokenizer          | scalar `char` classification for every kind; `flm_simd` unused here                                                                                                                                     | §3.2 not implemented        | L96.B.2                |
| `flm-simd` back-ends   | hand-written AVX2 / NEON / wasm `simd128` copies of every kernel, 62 `unsafe` sites, runtime `detect()`                                                                                                 | replace with `wide` (§7)    | L96.B.1, L96.B.3       |
| Multimodal model       | `multimodal.rs` (1,139 lines) duplicates `plan/` + `processor/`                                                                                                                                         | DRY violation               | L96.C.1 (with L85.B.5) |
| Hygiene                | 177 `clippy -D warnings` errors, 5 `#[expect]`, 1 `#[ignore]`d "benchmark" test                                                                                                                         | red                         | L96.C.2, L96.C.3       |

---

## 1. Principles

1. **Immutable after load ⇒ lock-free by construction.** Tokenizer, processor config and every automaton are built once into flat arrays and shared as `Arc<TokenizerCore>`. No `Mutex`, `RwLock` or interior mutability on any encode/decode path. Model switch swaps the `Arc` (cold path).
2. **Caller-owned scratch ⇒ zero steady-state allocation.** Every hot function is `*_into(&self, …, &mut Scratch, &mut Out)`. Scratch grows monotonically and lives in the session — the `SamplingWorkspace` pattern from L37.1. `encode(&str) -> Vec<u32>` wrappers remain for tests and cold callers only.
3. **Typed or error.** `pre_tokenizer`, `normalizer`, `decoder`, `model.type` and the processor family are parsed into enums. An unrecognised regex string or processor class is a hard `Error::Config` naming the offending value — never a silent fallback to "GPT-4 style".
4. **A prompt is a plan, not a string.** The tokenizer emits a `PromptPlan` of typed segments. Media placeholders are run-length segments (`Repeat { id, count }`), never materialised as text and re-encoded — that re-encoding is the hidden $O(\text{tokens} \times \text{literals})$ cost inside the HF processor.
5. **Media never round-trips through the host.** Pixels are uploaded once; resize → normalise → patchify, the vision tower, the merger and the splice into the residual buffer are GPU dispatches. The only readbacks are the ticketed ones the decode loop already performs.
6. **Conformance-gated.** Every family ships goldens generated from the HF `AutoProcessor` / `AutoTokenizer` (ids, placeholder layout, position ids, `pixel_values`) and is fuzzed differentially against the scalar reference. Rule 20: observe each gate red before it is green.

---

## 2. The `PromptPlan` contract

```rust
/// One contiguous run of prompt positions. Segments are dense and ordered; the plan *is* the prompt.
pub enum PlanSegment {
    /// Token ids produced by text encoding. Indices into `PromptPlan::ids`.
    Text { ids: Range<u32> },
    /// `count` copies of one id (image/video/audio pad tokens). Never materialised.
    Repeat { id: u32, count: u32 },
    /// Positions whose embeddings come from a media encoder, not the embedding table.
    Media { slot: MediaSlotId, kind: MediaKind, grid: MediaGrid },
}

pub struct PromptPlan {
    /// Every id from `Text` segments, concatenated. Owned by the session, reused across turns.
    ids: Vec<u32>,
    segments: Vec<PlanSegment>,
    /// Media inputs referenced by `Media` segments, content-addressed (SHA-256 of the blob bytes
    /// plus the processor fingerprint), so two identical attachments are one slot.
    media: Vec<MediaSlot>,
    /// `Linear` for text-only; `MRope` when any segment needs 3-axis positions (Qwen-VL family).
    positions: PositionPlan,
}

pub struct MediaGrid { pub t: u16, pub h: u16, pub w: u16 }   // in *merged* token units
pub struct MediaSlot { pub digest: [u8; 32], pub kind: MediaKind, pub grid: MediaGrid, pub source: MediaSource }
```

Invariants (enforced by `PromptPlan::validate`, tested):

- $\sum \text{segment.len()} = \text{plan.len()}$; a `Media` segment's $t \cdot h \cdot w$ equals the family's token budget for that slot (§4.2); a `Media` segment is always bracketed by the family's start/end literals as `Text`/`Repeat` segments — the plan builder emits them, callers cannot forget them.
- The prefix cache hashes the flat id stream **with `Media` segments replaced by their `digest`**, so an identical image resent in turn 5 hits the same KV prefix as in turn 1.
- Text-only prompts are a plan with one `Text` segment; `Engine::prefill(&[u32])` becomes a thin wrapper. Nothing downstream ever sees a bare `&[u32]` prompt again.

The engine consumes a plan with **two dispatches before the first layer**:

1. `embed_gather.tmpl.wgsl` — batched embedding gather + dequant for all `Text`/`Repeat` positions (`{{DTYPE}}`, `{{GROUP_SIZE}}` parameters as in the existing `qmv` template). Replaces the per-row `prepare_gpu_token_embedding` loop for prefill.
2. `scatter_rows.tmpl.wgsl` — copies each `Media` slot's encoder output rows into the residual buffer at the slot's positions. Encoder output never leaves the device (§5.4).

---

## 3. Tokenizer core, ideal form

### 3.1 Typed loader and precompiled cache

- Replace the `serde_json::Value` walk with `#[derive(Deserialize)]` structs and `#[serde(tag = "type")]` enums for `model`, `pre_tokenizer`, `normalizer`, `decoder`, `post_processor`. One pass, borrowed strings, no intermediate tree.
- **Special-token resolution order** (one function, one place): `tokenizer_config.json` → `generation_config.json` → `config.json` → `special_tokens_map.json` → vocabulary heuristics. If nothing yields an EOS, the load fails listing the sources consulted. This deletes the Bailing-shaped guard at `bpe.rs:399`.
- **Precompiled artefact `tokenizer.flmtok`** (built by `flm repack`, keyed by SHA-256 of the source JSONs): flat little-endian arrays — vocabulary byte arena + offsets, merge table, added-token DFA, Unigram trie, pre-tokenizer kind, special ids. One read into an aligned buffer, reinterpreted with `bytemuck`; zero parse, zero per-entry allocation. Falls back to the JSON path when absent; a digest mismatch is a hard error, not a silent rebuild. Same "convert offline at repack time" policy DESIGN §8.2 already applies to the chat template.

### 3.2 Pre-tokenizer registry + SIMD boundary scan

- `PreTokenizerKind` enum keyed by the **exact regex string** in `tokenizer.json`. Initial members: `Cl100k` (GPT-4 / Qwen2 / Qwen3 / Bailing — the existing splitter), `Llama3` (adds `\p{N}{1,3}` digit grouping), `Gpt2`, `DeepSeekV3`, `Metaspace` (Gemma/Llama-2). Each is a hand-written splitter with the property `concat(split(s)) == s`, fuzzed against a reference. An unlisted regex fails to load with the regex printed.
- **SIMD boundary scan.** Per 32-byte block, classify bytes via a nibble-LUT into `{letter, digit, space, newline, quote, symbol, non-ascii}`, compute class-change masks and emit boundaries with `trailing_zeros`. Any block containing a non-ASCII byte falls back to the scalar `char` splitter **for that block only**. Output is identical to the scalar splitter by construction and by differential fuzz (§8). Lives in `flm-simd::bytes`, written **once** on `wide::u8x32` (`swizzle_half_relaxed` is the portable `pshufb` / `tbl` / `i8x16.swizzle`; `move_mask` yields the boundary bitmask) — see §7; the scalar implementation is retained only as the parity reference.

### 3.3 Added-token automaton

- Replace first-byte buckets with an **Aho–Corasick DFA over byte classes**: the alphabet is compressed to the byte classes that actually occur in the literal set (typically < 64), stored as one flat `Vec<u32>` transition table (`states × classes`) plus a match table. A few hundred ~12-byte literals → a few thousand states → sub-MiB, L2-resident, no pointer chasing.
- Leftmost-longest semantics preserved (HF matches added tokens longest-first).
- **Candidate skipping** via `flm-simd::bytes::find_first_in_set` (a `memchr`-style vector compare against the set of first bytes, usually `{ '<' }`): text without special tokens costs one vector compare per 32 bytes and never enters the DFA.
- `normalized` / `lstrip` / `rstrip` / `single_word` flags are honoured as typed fields — Gemma and Llama-3 use them.

### 3.4 BPE

Unchanged algorithmically. `MergeScratch` moves into the session-owned `EncodeScratch`; `encode_word` writes into the caller's `TokenSink` (`Vec<u32>` or a fixed slice) — never through a temporary. Steady-state allocation is zero and asserted by test (§8).

**Storage (one copy of everything).** The vocabulary exists exactly twice in memory and on disk, in two _different_ shapes: id→bytes in one `TokenByteArena` (bytes + `u32` offsets, added tokens included) and bytes→id in one `PopcountTrie` whose per-entry payload carries the _verified single-token_ bit (`encode_word_bpe(s) == [id]`, proven at build or repack time) so the direct-trie shortcut and `token_to_id` are the same lookup. Token class is a dense per-id `TokenKind { Regular, Added, Special }` table, not a `HashSet<u32>`. Symbol positions inside a word are a `SymbolPos(u16)` whose range is proven once at word entry (`MAX_ARENA_WORD_BYTES < u16::MAX`), so the merge loop has no sentinel fallbacks. (Track L96.A.)

### 3.5 Unigram

- Vocabulary pieces go into a **double-array byte trie** (flat `base`/`check` arrays). For each lattice start byte the trie is walked forward once, yielding every prefix piece in $O(\text{max\_piece\_len})$ steps — no substring hashing, no `String` keys.
- `dp_score`/`dp_prev` live in `EncodeScratch`. Added tokens are split out **before** `▁` metaspace normalisation via the §3.3 automaton (today `<start_of_image>` inside a Gemma prompt is corrupted).
- `normalizer` support is exactly what is typed: `Replace`, `Prepend`, `Sequence`, `NFKC` (table compiled into `.flmtok`, no runtime Unicode crate), `Precompiled` charsmap (a trie too). Anything else is a load error.

### 3.6 Decoder

- `id_to_bytes: Vec<Vec<u8>>` → one byte arena + `offsets: Vec<u32>` (one allocation, contiguous, prefetch-friendly). `decode_into(&self, ids, &mut Vec<u8>)` is a single path: `arena.get(id)` plus the `TokenKind` check; an unknown id is `Error::Config`, never a fallback into a second map.
- `Utf8StreamDecoder::push_into(&mut self, bytes, &mut String)` appends the complete prefix and keeps at most 3 pending bytes in a fixed `[u8; 4]` — streaming decode allocates nothing per token.
- Typed `DecoderKind`: `ByteLevel`, `Metaspace`, `ByteFallback`, `Fuse`, `Strip`, `Replace`, `Sequence` — parsed from `tokenizer.json`, applied as a fixed pipeline over arena bytes.

### 3.7 Public surface

```rust
pub trait Tokenizer: Send + Sync {
    fn encode_into(&self, text: &str, opts: EncodeOptions, scratch: &mut EncodeScratch, out: &mut Vec<u32>) -> Result<()>;
    fn decode_into(&self, ids: &[u32], opts: DecodeOptions, out: &mut Vec<u8>) -> Result<()>;
    fn specials(&self) -> &SpecialTokens;          // bos, eos (list), pad, unk, plus media literals
    fn vocab_size(&self) -> usize;
}
```

`encode`/`decode` stay as default methods over the `_into` forms. `add_special` is honoured; the template call sites that relied on the bug pass `EncodeOptions::NO_SPECIAL` explicitly.

---

## 4. Processor layer (`flm-tokenizer::processor`)

### 4.1 `ProcessorConfig`

Parsed once from `preprocessor_config.json` + `processor_config.json` + the `vision_config` / `audio_config` sub-objects of `config.json` into a typed `MediaProcessorKind`:

| Kind                  | Source signature                                  | Geometry                                                                                                 |
| --------------------- | ------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `Qwen2Vl`             | `image_processor_type: Qwen2VLImageProcessor`     | dynamic `smart_resize` to multiples of `patch·merge` (28) within `[min_pixels, max_pixels]`; `merge = 2` |
| `Qwen25Vl`            | as above + `window_size` in `vision_config`       | as `Qwen2Vl`; windowed attention in the tower; `temporal_patch_size = 2` for video                       |
| `Gemma3`              | `image_processor_type: Gemma3ImageProcessor`      | fixed 896², SigLIP patch 14 → 4096 patches → avg-pool to **256** tokens; optional pan-and-scan crops     |
| `Llava` / `LlavaNext` | `LlavaImageProcessor` / `LlavaNextImageProcessor` | fixed 336² (576 tokens) / anyres grid with `image_newline`                                               |
| `Pixtral`             | `PixtralImageProcessor`                           | variable size, patch 16, `[IMG_BREAK]` per row, `[IMG_END]`                                              |
| `Idefics3`            | `Idefics3ImageProcessor`                          | 364² tiles + global image, `<row_r_col_c>` literals, 64 tokens per tile after pixel shuffle              |
| `WhisperAudio`        | `WhisperFeatureExtractor`                         | 16 kHz, 128/80 mel bins, 25 ms window / 10 ms hop, tokens = frames / (2·pool)                            |

Fields are typed (`u16` pixel dims, `NonZeroU8` patch/merge sizes, `[f32; 3]` mean/std, `ResampleFilter` enum). Unknown `image_processor_type` → `Error::Config` with the class name. `ModelModalityCapabilities` in `flm-get` is derived from this parse; the `"vl"` substring heuristics are deleted.

### 4.2 Token budget — pure, alloc-free, golden-tested

`fn media_grid(kind, MediaDims { w, h, frames }) -> Result<MediaGrid>` is the single source of truth for "how many positions does this attachment occupy". It reproduces each family's processor arithmetic exactly (Qwen `smart_resize` uses `round`/`floor`/`ceil` in a specific order; the goldens pin it). Called by the plan builder, by the UI (token cost of an attachment before sending) and by the prefix cache. No pixel decode is needed — dimensions come from the container header (§5.1).

### 4.3 Placeholder expansion as run-length segments

For `Qwen2Vl` an image becomes

```
Text[<|vision_start|>]  Media{slot, grid}  Text[<|vision_end|>]
```

and the `Media` segment _is_ `grid.tokens` copies of `image_token_id` as far as the embedding gather is concerned (overwritten by the scatter in §2). Gemma emits `\n\n<start_of_image>` … `<end_of_image>\n\n` literals; Pixtral interleaves `[IMG_BREAK]` per row — each family's layout is a small pure function `layout(kind, grid, &mut PromptPlan)`, golden-tested against the HF processor's `input_ids`.

### 4.4 Chat template with content parts

```rust
pub enum ContentPart { Text(String), Image(MediaRef), Video(MediaRef), Audio(MediaRef) }
pub struct ChatMessage { pub role: ChatRole, pub content: Vec<ContentPart>, pub reasoning_content: Option<String> }
```

`ChatTemplate::render_into(&self, messages, tools, &mut PromptPlan, &mut EncodeScratch)` encodes text runs straight into the plan and calls `layout` for media parts. The OpenAI `content: [{type: "image_url"}]` array, the Ollama `images: [...]` field and the Flutter composer's attachments all map onto `ContentPart` at the API edge; attachment bytes live in the existing content-addressed [`AttachmentStore`](../../crates/flm-chat/src/storage/store/mod.rs), whose SHA-256 is the `MediaRef`.

### 4.5 Positions

`PositionPlan::MRope` (Qwen-VL): per position a `(t, h, w)` triple; text runs advance all three together, a media segment enumerates its grid, and the run after a segment resumes at `max(previous) + 1`. Computed once per prefill by `mrope_positions.tmpl.wgsl` into a `[len, 3]` `u32` buffer; the existing `rope.tmpl.wgsl` gains a `{{ROPE_MODE}}` parameter (`LINEAR | MROPE`) and reads it. Decode continues linearly from `plan.max_position + 1`, stored in `SessionState`.

---

## 5. Media encoding on the GPU

```mermaid
flowchart LR
    A["Attachment bytes (AttachmentStore, SHA-256)"] --> B["Header probe (dims only, no decode)"]
    B --> C["media_grid() → PromptPlan"]
    A --> D["Decode RGB8 (pure-Rust, IoPool worker)"]
    D --> E["Upload once (staging ring)"]
    E --> F["image_patchify.tmpl.wgsl: resize + normalise + patchify"]
    F --> G["Vision tower: gemm + attention_gqa(window) + rope(2D)"]
    G --> H["Merger: pixel_unshuffle + MLP"]
    H --> I["MediaEmbeddingCache (device slot, keyed by digest)"]
    C --> J["embed_gather"]
    I --> K["scatter_rows → residual h"]
    J --> K
    K --> L["Decoder layers (existing)"]
```

### 5.1 Decode (host, bounded)

- Container header probe (PNG IHDR, JPEG SOF, WebP VP8X) yields dimensions without decoding, so the plan and token budget exist before any pixel work.
- Decoding is inherently host work; it runs on the existing `IoPool` workers (no new thread pool) with pure-Rust decoders (`zune-jpeg`, `zune-png`, `image-webp`) into a `PixelBufferPool` sized by `max_pixels` from the processor config. Frames flow to the uploader over a bounded SPSC ring — back-pressure, no locks.
- Video: frames sampled at the family's `fps`/`max_frames` policy; `temporal_patch_size` frames stacked per patch. Phase 3.

### 5.2 Fused preprocess kernel

`image_patchify.tmpl.wgsl` (`{{RESAMPLE}}`, `{{PATCH}}`, `{{MERGE}}`, `{{TEMPORAL}}`, `{{DTYPE}}`): one dispatch per image reads RGB8, resamples (bicubic with PIL's antialias support window — goldens compare against PIL output with a stated tolerance, because the HF reference is 8-bit PIL), normalises with `mean/std`, and writes patches directly in the tower's input layout `[num_patches, C·T·P·P]` **already ordered for the spatial merge** (Qwen groups 2×2 neighbours contiguously). No intermediate `pixel_values` tensor exists.

### 5.3 Vision tower

- Blocks reuse existing modules where they fit (`norm`, `attention_gqa` with a window/block-mask parameter for Qwen2.5-VL's windowed layers, `rope` in 2-D mode, `swiglu`/`gelu` via `elementwise`).
- **The missing kernel is GEMM.** `gemm.tmpl.wgsl`: `{{TILE_M}}×{{TILE_N}}×{{TILE_K}}` workgroup tiling, `{{DTYPE}}` f16/f32 accumulate, `{{SUBGROUP_MMA}}` gated on the `VK_KHR_cooperative_matrix` capability the registry already detects, scalar tile path otherwise. Quantised weights use the `qmv` dequant per tile (`{{GROUP_SIZE}}`). This is the same `qmv → qgemm` step docs/design/prefix_cache.md §8 costs for batched decode; the tower is its first consumer.
- Merger: `pixel_unshuffle.tmpl.wgsl` (`MERGE²` neighbours → one row) followed by the merger MLP through `gemm`. Gemma's avg-pool merger is the same kernel with `{{REDUCE}} = MEAN`.
- Tower weights are ordinary `flm-safetensors` tensors under the family namer (`visual.*`, `vision_tower.*`) and use the same residency machinery as experts: resident during media prefill, `advise(DontNeed)` afterwards. Budget (params → int4 bytes): Qwen2.5-VL ViT ≈ 0.67 B → ~340 MB; Gemma-3 SigLIP-400M → ~200 MB.

### 5.4 Overlap and the no-readback splice

- Media encoding is recorded as a `graph-device` tier-2 `AsyncQueueGraph` on the second compute queue (the tier DESIGN §22 calls load-bearing), so the tower overlaps the text prefill; completion is a timeline-semaphore value the prefill command list waits on. On WebGPU (one queue) it degrades to same-queue ordering — same code, no engine branch.
- The tower's output rows are consumed by `scatter_rows` on the device; there is no host copy of media embeddings. The only readbacks in a media prefill are the ones the decode loop already has.

### 5.5 Caches and identity

- `MediaEmbeddingCache`: a fixed set of device slots (rows × hidden, f16) keyed by `(digest, processor fingerprint, tower fingerprint)`. Same shape as `SlotPool`: generation counters, no mutex, evict-on-demand. A resent image in a multi-turn chat costs zero tower passes.
- Prefix cache: because the plan hash substitutes digests for media positions, KV pages after an image are reusable across turns exactly like text.

### 5.6 Audio (phase 3)

`stft_mel.tmpl.wgsl`: framing + Hann window + radix-2 FFT in workgroup shared memory + mel filter-bank, output `[frames, mel_bins]`; then the Whisper-style encoder (conv1d ×2 from `conv.tmpl.wgsl`, transformer blocks from §5.3). Token count = `frames / (2 · pool)` from §4.2. Targets Qwen2-Audio / Qwen2.5-Omni via `MediaKind::Audio`.

---

## 6. Concurrency and allocation budget

| Path                               | Allocates?                                          | Synchronisation                   |
| ---------------------------------- | --------------------------------------------------- | --------------------------------- |
| `encode_into` (text)               | No (scratch + caller `Vec`, amortised)              | None — `&self` on immutable data  |
| `decode_into` / stream decoder     | No                                                  | None                              |
| Plan building / template render    | No after warm-up (plan owned by session)            | None                              |
| `media_grid` / `layout`            | No                                                  | None                              |
| Image decode                       | `PixelBufferPool` slot (pooled)                     | Bounded SPSC ring to the uploader |
| Upload / patchify / tower / splice | Device scratch from `ScratchRegionPool` (pre-sized) | Timeline semaphore between queues |
| `MediaEmbeddingCache`              | No (fixed slots)                                    | Atomic generation counters        |
| Model switch                       | Yes (cold)                                          | `Arc` swap                        |

Enforced with the allocation-counting harness that already guards `SamplingWorkspace` (`test_sampling_workspace_bit_identical_and_zero_alloc`): the second and every later call of each hot function must report zero heap allocations.

---

## 7. SIMD plan (`flm-simd`)

1. ~~Add `crates/flm-simd` to `[workspace.members]` (currently orphaned) and depend on it from `flm-tokenizer`.~~ Done (L68.A.7).
2. Module `bytes`: `classify_block` (nibble-LUT byte classes, §3.2), `boundary_mask` / `classify_and_boundaries`, `find_first_in_set` (§3.3), `ascii_only` (block-level fast-path selector). Every kernel must be bit-identical to `scalar` under the differential fuzz in §8.
3. **One portable implementation on `wide`, not one per ISA (revised 2026-09-22).** The workspace already depends on `wide = "0.7"` (`flm-ops`, `flm-quant`). Its `u8x32` / `u8x16` carry exactly the operations the byte kernels need — `swizzle_half_relaxed` (per-128-bit-lane table lookup: `pshufb` on x86, `tbl` on NEON, `i8x16.swizzle` on wasm), `cmp_eq`, `min` / `max` / `saturating_sub` for range classes, `blend`, `move_mask` — and `f32x8::mul_add` covers the `layout.rs` accumulation kernels. The ISA is selected at compile time by `wide`'s `cfg(target_feature)`, which matches how the release profile, the aarch64 targets and the wasm32 `simd128` build already pin their features; a baseline x86*64 build gets SSE2 lanes rather than a runtime AVX2 upgrade, and that trade is accepted because it deletes three hand-maintained `unsafe` back-ends (~900 lines, 62 `unsafe` sites) and the `SimdBackend::detect()` dispatch. `SimdBackend` shrinks to `{ Scalar, Wide }`; `flm-simd` gains `#![forbid(unsafe_code)]`; the scalar module is the canonical-order reference, not a fallback. If a measured workload ever shows the AVX2-vs-SSE2 gap matters on generic builds, the answer is function multi-versioning of the \_same* `wide` code, never a second hand-written kernel. (Track L96.B.)
4. Image decode is left to the decoders' own SIMD; the CPU never touches pixels after decode.

---

## 8. Conformance and benchmarks

- **Goldens** per family, generated by a pinned `transformers` version under `tests/fixtures/`: `input_ids` for a fixed multimodal conversation, `image_grid_thw`, `position_ids` (M-RoPE, exact), and a `pixel_values` sample (tolerance stated per family). Loading a family without its golden set is a test failure, not a skip.
- **Differential fuzz** (`flm-fuzz`, seeded with `fast_rands`): SIMD splitter vs scalar splitter, DFA matcher vs naive longest-match, trie Viterbi vs the current `HashMap` Viterbi, `.flmtok` load vs JSON load — all identical on arbitrary UTF-8.
- **Round-trip corpus** against the HF tokenizer per architecture (multi_arch §14.12), extended with media placeholder layouts.
- **Zero-alloc tests** for every row of §6 marked "No".
- **Criterion**: `tokenizer_micro` gains a real-checkpoint group (`FLM_TOKENIZER_BENCH_DIR`) with `encode_document`, `encode_html_heavy` (the `<`-dense adversary for §3.3), `encode_unigram`, `decode_stream`, `plan_build_with_images`; kernel benches for `gemm`, `image_patchify`, `embed_gather` join the existing roofline examples.
- **Targets** (to be measured, not claimed): `<`-dense HTML within 1.2× of prose; Unigram within 2× of BPE on the same text; `.flmtok` load under 10 ms for a 150 k vocabulary; a 1024×1024 Qwen2.5-VL image (1 296 merged tokens) fully encoded and spliced in one prefill with zero host copies of embeddings.

---

## 9. Phasing (proposed Track L68)

| Phase | Deliverable                                                                                                                                      | Gate                                                                                                                                                 |
| ----- | ------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0     | Tokenizer core: typed loader, special-token resolution, `EncodeScratch`, DFA added tokens, SIMD splitter, trie Unigram, arena decoder, `.flmtok` | Round-trip corpus green for Bailing, Qwen3, Llama-3, Gemma-3 text; zero-alloc tests; differential fuzz                                               |
| 1     | `PromptPlan`, `ProcessorConfig`, `media_grid`, `layout`, `ContentPart`, `embed_gather`, engine consumes plans                                    | Text-only behaviour bit-identical; Qwen2.5-VL / Gemma-3 `input_ids` + `position_ids` goldens green; images yield a typed `Unsupported` until phase 2 |
| 2     | Image path: decode, `image_patchify`, `gemm`, tower, merger, `scatter_rows`, `MediaEmbeddingCache`, async-queue overlap                          | `flm verify` hidden-state parity on a VL checkpoint; `pixel_values` golden within tolerance; no host embedding copy (asserted)                       |
| 3     | Video (temporal patches) and audio (`stft_mel`, Whisper-style encoder)                                                                           | Same gates for Qwen2.5-Omni                                                                                                                          |

---

## 10. Risks and open questions

- **PIL bicubic parity.** HF references resample 8-bit images with PIL's antialiased bicubic; our kernel works in f32. The tolerance must be measured per family and its effect on hidden-state parity reported before phase 2 closes.
- **GEMM on downlevel devices.** Without cooperative matrix the tower runs on the scalar tile path; the target matrix must record which devices can serve media prefill within the interactive budget, and the UI must surface "vision unavailable on this device" rather than time out.
- **wasm32.** The plan builder, DFA, trie and SIMD (`simd128`) compile for wasm today; the media path depends on the L66/L67 async WebGPU driver landing first.
- **Normalizer coverage.** `Precompiled` charsmaps and NFKC tables are the one place a Unicode data dependency could creep in; the `.flmtok` compiler is where that data belongs, not the runtime.

---

## 11. Track L115 SOTA Multimodal & HuggingFace Hub Discovery Optimizations

### 11.1 HuggingFace Hub Sorting (`Trending`, `Stars`, `Novelty`, `BreakoutVelocity`) & Multi-Tag `HubModalityFilter` (`L115.A.1`, `L115.A.2`)

- **`HubSortOrder` Expansion (`crates/flm-get/src/search.rs`)**:
  - `Trending` (`sort=trendingScore&direction=-1`),
  - `Likes` / `Stars` (`sort=likes&direction=-1`, CLI `--sort stars` / `--sort likes`),
  - `CreatedAt` / `Novelty` (`sort=createdAt&direction=-1&expand[]=createdAt`, CLI `--sort novelty` / `--sort newest`, surfacing newly created repositories rather than old models with trivial README commits),
  - `Downloads` (`sort=downloads&direction=-1`),
  - `BreakoutVelocity` (client-side re-ranking by $\text{velocity} = \text{likes} / \max(1.0, \text{age\_days})^{0.8}$).
- **`HubModalityFilter` Multi-Pipeline Fan-Out**:
  - Because HuggingFace partitions multimodal models across four distinct `pipeline_tag` values (`image-text-to-text`, `audio-text-to-text`, `video-text-to-text`, `any-to-any`), `HubModalityFilter::{MultimodalAny, Vision, Audio, Video, Omni, TextOnly}` queries and deduplicates across all matching pipelines and populates `HubModelSummary::modalities` (`ModelModalityCapabilities`) + `device_fit` (`ClassADenseResident`, `ClassSStreamedMoe`, `ExceedsBudget`).

### 11.2 Full GPU Multimodal Prefill Sync & Multi-Layer `VisionEncoder` / `AudioEncoder` / Video Tubelets (`L115.B.1`–`L115.B.4`)

- **GPU `prefill_plan_with_media` Synchronization (`L115.B.1`, `crates/flm-engine/src/prefill/mod.rs`)**:
  - Eliminates the CPU-only `forward_with_embeddings` desync when `!plan.media().is_empty()` by invoking `assemble_prompt_plan_embeddings_gpu` (`embed_gather_4bit_gpu` + `scatter_rows_gpu`) and running GPU batched prefill with 4D `IMROPE` (`[t, h, w, e]`) and `DeepStack` visual residual injection directly into device `MlaKvCache` / `GqaKvCache` / `KdaRecurrentState`.
- **Multi-Layer `VisionEncoder` (`L115.B.2`, `crates/flm-model/src/modules/vision/mod.rs`)**:
  - Replaces the single-matrix `VisionPatchProjector` stub with full `N`-layer Vision Transformer execution (`Conv2d`/`Conv3d` patch stem, 2D rotary / bicubic positional embeddings, windowed + full self-attention ViT blocks, `2×2` `PatchMerger` / `4×4` average pooling, `mm_soft_emb_norm`, and `AnyRes` `smart_resize` preserving native aspect ratio in multiples of `patch_size * merge_size = 28`).
- **Multi-Codec `16 kHz` Resampler, Conformer/Whisper `AudioEncoder`, & Real Video Frame Extractor (`L115.B.3`, `L115.B.4`)**:
  - Parses `WAV` `fmt ` sample rate / channels and `FLAC`/`MP3`/`OGG-Opus`/`AAC` containers with polyphase windowed-sinc resampling to `16 kHz` mono, upgrades `AudioTransformerLayer` to full multi-head `Q,K,V,O` + Conformer depthwise-conv blocks, adds `AudioSpeechDecoder` (`Qwen3-TTS` / `PocketTTS` SEANet), and replaces `locate_mp4_mdat_or_full_slice` with real container frame decoding (`decode_video_frames_rgb8`) and `temporal_patch_size = 2` 3D tubelet packing.

### 11.3 Shared Rust Voice VAD / Barge-In, Live-Frame Deduplication, & Auto-Pull Provisioning Core (`L115.C.4`)

- **Zero Frontend Duplication (`Golden Rule 22`)**:
  - All model provisioning (`ChatApp::ensure_model_ready_and_mount` driving `StreamingBundleIngestor`), inline `@file` attachment staging (`ChatApp::extract_and_stage_inline_media_refs`), Voice Activity Detection + `300 ms` pre-roll + `600 ms` silence endpointing + barge-in interruption (`RustVadEngine` in `crates/flm-model/src/modules/audio/mod.rs` and `VoiceTurnCoordinator` in `crates/flm-chat/src/turn/context_attachment.rs`), live camera perceptual `dHash`/MSE motion gating (`LiveFrameStreamIngestor` in `crates/flm-ops/src/image/mod.rs`), and STT/TTS orchestration (`ChatApp::transcribe_audio` / `ChatApp::synthesize_speech_stream`) execute **100% in Rust (`flm-ops` + `flm-chat`)**.
  - `flm-cli` (`flm run`, `flm --voice`), `flm-serve` (`POST /v1/audio/transcriptions`, `POST /v1/audio/speech`, `/v1/realtime`), `flm-ffi` (Flutter `ChatComposer`), `flm-web` (`flm_worker.js`), and `monty` Python (`llm.transcribe`, `llm.speak`) act strictly as thin byte-pipes calling those shared Rust APIs.

### 11.4 Adversarial Multimodal Verification (`L115.B.1`–`L115.B.4`) & 8-Family Trending Small HuggingFace Matrix (`L115.D.1`–`L115.D.2`)

1. **Host-State Poisoning Proof for GPU Multimodal Prefill (`L115.B.1`)**:
   - After `prefill_plan_with_media` runs on GPU (`state.force_cpu = false`), the test explicitly zeroes/NaN-poisons host `state.model_state` before executing `8` steps of GPU `decode_step`. Any secret host-only execution on `state.model_state` or failure to populate device `MlaKvCache` / `GqaKvCache` / `KdaRecurrentState` via `assemble_prompt_plan_embeddings_gpu` immediately fails (`exit code 101`).
2. **`90°` Rotation & Asymmetric `AnyRes` Grid Discrimination (`L115.B.2`)**:
   - Feeds a `560×280` (`2:1` landscape, `grid = 1×20×10`) gradient image vs its `280×560` (`1:2` portrait, `grid = 1×10×20`) `90°`-rotated counterpart into `VisionEncoder`, asserting transposed token grids and `rel_l2 > 0.20` (which a position-blind 1-layer linear patch projector cannot distinguish after pooling).
3. **5-Container Cross-Sample-Rate Spectral Invariance & Non-44-Byte WAV Header Trap (`L115.B.3`)**:
   - Encodes a dual-formant (`440 Hz + 1760 Hz`) signal as `16 kHz` mono WAV, `44.1 kHz` stereo WAV with a `128`-byte `LIST/INFO` chunk before `data` (catching any hardcoded `raw_bytes[44..]` slicer), `48 kHz` stereo `f32le` WAV, `24 kHz` `FLAC`, and `48 kHz` `OGG-Opus`, asserting polyphase sinc resampling to `16 kHz` yields log-Mel cosine similarity `>= 0.995` and time-reversal non-commutativity (`rel_l2 > 0.25`).
4. **Corrupt Bitstream Rejection, Opposite-Motion 3D Tubelets, & `dHash` Static-Frame Coalescing (`L115.B.4`)**:
   - Asserts corrupt MP4 `mdat` bytes return `Err` (never `vec![0.0; total_floats]`), opposite motion directions (`Left->Right` vs `Right->Left` over 6 frames) yield `rel_l2 > 0.15` via `temporal_patch_size = 2` tubelets + timestamp-scaled `M-RoPE` `pos_t`, and `LiveFrameStreamIngestor` coalesces 28 static frames in a 30-frame stream down to `2` ViT encodes (`15×` reduction).
5. **8-Family Trending Small HuggingFace Conformance Matrix (`L115.D.1` & `L115.D.2`)**:
   - Evaluates `Qwen3.5-0.8B` (`LlamaForCausalLM`), `SmolVLM2-256M-Video-Instruct` (`Idefics3ForConditionalGeneration` `3×3` `pixel_shuffle`), `Qwen3-0.6B/4B` (`q_norm`/`k_norm` + `<think>`), `Qwen2.5-VL-3B` / `Qwen3-VL-2B` (`Conv3d` + windowed ViT + `2×2` `PatchMerger` + 4D `IMROPE` + `DeepStack`), `Gemma-3-1B/4B` (`5:1` local `10k` SWA / global `1M` RoPE + `SigLIP` `896² -> 256` tokens), `Gemma-3n-E2B` / `Gemma-4` (GPU `PLE` + `kv_shared_from` + Conformer audio), `LFM2-VL-1.6B` / `Nemotron-H-4B`, and `Edge0-8B` (`BailingMoeV3`) across GPU vs CPU parity (`< 1e-4`), multimodal counterfactual sensitivity (`> 0.15`), `SameBatch` context shift, and zero-fabrication `ContextLedger`.

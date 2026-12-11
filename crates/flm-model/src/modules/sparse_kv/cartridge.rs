//! Position-free `NoPE` pre-compiled KV cartridges (`FlmKvCartridge` / `FLMIKV1`, `Track L197.B-1`).

use core::ops::Range;
use std::collections::BTreeSet;

use flm_common::{
    AttentionKind, AttentionSpec, Error, GqaRopeMode, ModelSpec, Result,
    policy::{wht_kv4_words_for_elements, wht_sketch_2bit_words_for_elements},
};
use flm_ops::kernels::wht_kv::mla_wht_kv4_token_words;
use flm_quant::wht_kv::{PageCentroid, WhtKeyDcMean, centroid_bf16_words};
use flm_safetensors::ByteSource;
use flm_stream::compute_bundle_integrity_hash;

use super::{
    COLD_PAGE_ALIGNMENT_BYTES, SealedWhtKv4Page, SparseKvLayerKind, SparseKvPageIndex,
    cold_store::{
        U32_WORD_BYTES, align_up_4kib, arg_err, cadd, cmul, decode_words_le, get, hdr_err,
        shape_err, u32_of, u64_of, usize_of, write_bytes,
    },
};

/// 8-byte ASCII magic identifying a `FLMIKV1` pre-compiled KV cartridge (`"FLMIKV01"`).
pub const CARTRIDGE_MAGIC: [u8; 8] = *b"FLMIKV01";
/// Binary container format version for [`FlmKvCartridge`] (`1`).
pub const CARTRIDGE_FORMAT_VERSION: u32 = 1;
/// Fixed 4 KiB-padded header byte length (`4,096` B).
pub const CARTRIDGE_HEADER_BYTES: usize = COLD_PAGE_ALIGNMENT_BYTES;
/// Leading throwaway BOS-sink tokens stripped before saving a cartridge (`8`).
pub const BOS_SINK_STRIP_TOKENS: usize = 8;
/// Byte length of `model_fingerprint`, `tokenizer_fingerprint`, and `content_hash` (`32` B).
pub const FINGERPRINT_BYTES: usize = 32;

const SECTION_HEADER_BYTES: usize = 32;
const SECTION_U32_FIELDS: usize = 6;
const HDR_U32_FIELDS: usize = 6;
const PAGE_FLAG_NO_CENTROIDS: u32 = 0;
const PAGE_FLAG_HAS_CENTROIDS: u32 = 1;
const F32_BYTES: usize = size_of::<f32>();

/// Structural reason why a [`ModelSpec`] cannot host position-free `FLMIKV1` KV cartridges.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CartridgeEligibilityError {
    /// `ModelSpec::layers` is empty.
    #[error("ModelSpec declares zero layers")]
    EmptyModelLayers,
    /// A layer's `attn_cfg` index is outside `ModelSpec::attn_cfgs`.
    #[error("layer {layer_idx} attn_cfg {cfg_idx} out of bounds (len={attn_cfgs_len})")]
    InvalidAttentionConfigIndex {
        /// Zero-based layer index.
        layer_idx: usize,
        /// Invalid config table index.
        cfg_idx: usize,
        /// Length of `ModelSpec::attn_cfgs`.
        attn_cfgs_len: usize,
    },
    /// Model contains an irreversible recurrent layer (`KDA`, `Mamba2`, or `RWKV7`).
    #[error("layer {layer_idx} uses irreversible recurrent attention {kind}")]
    RecurrentLayerPresent {
        /// Zero-based layer index.
        layer_idx: usize,
        /// Recurrent attention family.
        kind: AttentionKind,
    },
    /// A global (non-sliding-window) layer applies rotary positional embeddings (`RoPE`).
    #[error("global attention layer {layer_idx} applies RoPE (requires NoPE)")]
    GlobalLayerUsesRope {
        /// Zero-based layer index.
        layer_idx: usize,
    },
    /// A sliding-window attention layer declares window size `0`.
    #[error("sliding-window layer {layer_idx} declares window size 0")]
    ZeroSlidingWindow {
        /// Zero-based layer index.
        layer_idx: usize,
    },
    /// Model declares zero global `NoPE` attention layers.
    #[error("ModelSpec contains zero global NoPE attention layers")]
    NoGlobalAttentionLayers,
}

/// Verified layer partition of a cartridge-eligible `SWA + global NoPE` [`ModelSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CartridgeArchLayout {
    /// Zero-based indices of global position-free (`NoPE`) attention layers.
    pub global_layer_indices: Vec<usize>,
    /// Zero-based indices of bounded sliding-window attention (`SWA`) layers.
    pub swa_layer_indices: Vec<usize>,
    /// Maximum sliding-window token span across `swa_layer_indices` (`0` if pure global `NoPE`).
    pub max_swa_window: usize,
}

/// Verifies that `spec` has zero recurrent layers and exclusively position-free global `NoPE` layers.
///
/// # Errors
/// Returns [`CartridgeEligibilityError`] for recurrent layers, global `RoPE` layers, zero windows,
/// out-of-bounds `attn_cfg`, or zero global layers.
pub fn check_cartridge_eligibility(
    spec: &ModelSpec,
) -> core::result::Result<CartridgeArchLayout, CartridgeEligibilityError> {
    if spec.layers.is_empty() {
        return Err(CartridgeEligibilityError::EmptyModelLayers);
    }
    let (mut globals, mut swas, mut max_swa) = (Vec::new(), Vec::new(), 0usize);
    for plan in &spec.layers {
        let layer_idx = plan.layer_idx.get();
        if plan.attention.is_recurrent() {
            return Err(CartridgeEligibilityError::RecurrentLayerPresent {
                layer_idx,
                kind: plan.attention,
            });
        }
        let cfg_idx = plan.attn_cfg.get();
        let attn = spec.attn_cfgs.get(cfg_idx).ok_or(
            CartridgeEligibilityError::InvalidAttentionConfigIndex {
                layer_idx,
                cfg_idx,
                attn_cfgs_len: spec.attn_cfgs.len(),
            },
        )?;
        match attn {
            AttentionSpec::Kda(_) => {
                return Err(CartridgeEligibilityError::RecurrentLayerPresent {
                    layer_idx,
                    kind: AttentionKind::Kda,
                });
            }
            AttentionSpec::Mamba2(_) => {
                return Err(CartridgeEligibilityError::RecurrentLayerPresent {
                    layer_idx,
                    kind: AttentionKind::Mamba2,
                });
            }
            AttentionSpec::Rwkv7(_) => {
                return Err(CartridgeEligibilityError::RecurrentLayerPresent {
                    layer_idx,
                    kind: AttentionKind::Rwkv7,
                });
            }
            AttentionSpec::Gqa(gqa) => match gqa.sliding_window {
                Some(win) if win.get() == 0 => {
                    return Err(CartridgeEligibilityError::ZeroSlidingWindow { layer_idx });
                }
                Some(win) => {
                    swas.push(layer_idx);
                    max_swa = max_swa.max(win.get());
                }
                None if gqa.rope_mode == GqaRopeMode::Rotary => {
                    return Err(CartridgeEligibilityError::GlobalLayerUsesRope { layer_idx });
                }
                None => globals.push(layer_idx),
            },
            AttentionSpec::Mla(mla) if mla.qk_rope_head_dim > 0 => {
                return Err(CartridgeEligibilityError::GlobalLayerUsesRope { layer_idx });
            }
            AttentionSpec::Mla(_) => globals.push(layer_idx),
        }
    }
    if globals.is_empty() {
        return Err(CartridgeEligibilityError::NoGlobalAttentionLayers);
    }
    Ok(CartridgeArchLayout {
        global_layer_indices: globals,
        swa_layer_indices: swas,
        max_swa_window: max_swa,
    })
}

/// Validates exact row stride and strips the leading `strip_tokens` throwaway BOS-sink rows.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `row_stride_words == 0`, length is misaligned, or too short.
pub fn strip_bos_sink_rows(
    rows: &[u32],
    row_stride_words: usize,
    strip_tokens: usize,
) -> Result<&[u32]> {
    if row_stride_words == 0 || !rows.len().is_multiple_of(row_stride_words) {
        return Err(shape_err(
            "strip_bos_sink_rows length incompatible with stride",
        ));
    }
    let strip_words = cmul(strip_tokens, row_stride_words, "strip_words")?;
    if rows.len() < strip_words {
        return Err(shape_err(
            "strip_bos_sink_rows input shorter than strip_tokens",
        ));
    }
    get(rows, strip_words..rows.len(), "strip_bos_sink_rows")
}

/// Mounting/prefill execution plan for a `[start_tok..end_tok)` slice of an [`FlmKvCartridge`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CartridgeSlicePlan {
    /// EOF-aligned slice (`end_tok == total_tokens`): reuses saved trailing SWA state with 0 prefill.
    ZeroPrefillEof {
        /// Token range stitched directly from global `WHT-KV4` pages.
        global_token_range: Range<usize>,
    },
    /// Short mid-file slice (`span <= swa_window + page_tokens`): prefill raw tokens directly.
    RawPrefillOnly {
        /// Token range to prefill from raw tokens.
        token_range: Range<usize>,
    },
    /// Long mid-file slice (`span > swa_window + page_tokens`): stitch prefix, prefill trailing `swa_window`.
    HybridStitchAndTailPrefill {
        /// Global `WHT-KV4` token range stitched directly.
        stitch_global_range: Range<usize>,
        /// Final `swa_window` tokens prefilled to reconstruct exact SWA state at `end_tok`.
        tail_prefill_range: Range<usize>,
    },
}

/// Computes the range-slicing strategy for `[start_tok..end_tok)`.
///
/// # Errors
/// Returns [`Error::InvalidArgument`] if `start_tok >= end_tok` or `end_tok > total_tokens`.
pub fn plan_cartridge_slice(
    total_tokens: usize,
    swa_window: usize,
    page_tokens: usize,
    start_tok: usize,
    end_tok: usize,
) -> Result<CartridgeSlicePlan> {
    if start_tok >= end_tok || end_tok > total_tokens {
        return Err(arg_err("invalid cartridge slice range"));
    }
    if end_tok == total_tokens {
        return Ok(CartridgeSlicePlan::ZeroPrefillEof {
            global_token_range: start_tok..end_tok,
        });
    }
    if end_tok - start_tok <= swa_window.saturating_add(page_tokens) {
        return Ok(CartridgeSlicePlan::RawPrefillOnly {
            token_range: start_tok..end_tok,
        });
    }
    let split = end_tok - swa_window;
    Ok(CartridgeSlicePlan::HybridStitchAndTailPrefill {
        stitch_global_range: start_tok..split,
        tail_prefill_range: split..end_tok,
    })
}

/// Native `WHT-KV4` page + `WHT-2bit` sketches + optional centroids stored in a cartridge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CartridgeGlobalPage {
    /// Zero-based sequential page index.
    pub page_idx: u32,
    /// Number of valid tokens in this page.
    pub token_count: u32,
    /// Native packed `WHT-KV4` key words (or split `MLA` words).
    pub k_kv4_words: Vec<u32>,
    /// Native packed `WHT-KV4` value words (empty for `MLA`).
    pub v_kv4_words: Vec<u32>,
    /// Group-major `WHT-2bit` sketches `[num_kv_groups, token_count, sketch_words_per_group]`.
    pub sketches_group_major: Vec<u32>,
    /// Optional per-KV-group `bf16` rotated centroids.
    pub centroids: Option<Vec<PageCentroid>>,
}

/// Per-global-layer section inside a 4 KiB-aligned `FLMIKV1` cartridge.
#[derive(Debug, Clone, PartialEq)]
pub struct CartridgeGlobalLayer {
    /// Zero-based transformer layer index.
    pub layer_idx: u32,
    /// Independent KV group count.
    pub num_kv_groups: u32,
    /// Per-group dimension (`head_dim` or `kv_lora_rank`).
    pub head_dim: u32,
    /// Decoupled `MLA` rotary dimension (`0` for `GQA` and pure-`NoPE` `MLA`).
    pub qk_rope_dim: u32,
    /// Optional frozen per-channel key/latent DC mean.
    pub dc_mean: Option<WhtKeyDcMean>,
    /// Ordered native `WHT-KV4` pages.
    pub pages: Vec<CartridgeGlobalPage>,
}

impl CartridgeGlobalLayer {
    /// Captures all sealed pages (fetching any cold pages via `index`'s store) with zero re-quantization.
    ///
    /// # Errors
    /// Returns [`Error`] if `index` has unsealed open tokens or cold-page fetch fails.
    pub fn from_sparse_index(index: &SparseKvPageIndex) -> Result<Self> {
        if index.telemetry().open_tokens > 0 {
            return Err(arg_err("seal open page before capturing cartridge layer"));
        }
        let mut pages = Vec::with_capacity(index.sealed_pages().len());
        for s in index.sealed_pages() {
            let p = index.materialize_sealed_page(s)?;
            pages.push(CartridgeGlobalPage {
                page_idx: s.page_idx,
                token_count: p.token_count,
                k_kv4_words: p.k_kv4_words.clone(),
                v_kv4_words: p.v_kv4_words.clone(),
                sketches_group_major: s.sketches.clone(),
                centroids: s.centroids.clone(),
            });
        }
        Ok(Self {
            layer_idx: index.layer_idx(),
            num_kv_groups: u32_of(index.num_kv_groups(), "groups")?,
            head_dim: u32_of(index.head_dim(), "head_dim")?,
            qk_rope_dim: u32_of(index.qk_rope_dim(), "rope")?,
            dc_mean: index.dc_mean().cloned(),
            pages,
        })
    }
}

/// Trailing sliding-window `WHT-KV4` state (`min(total_tokens, swa_window)` tokens) for one SWA layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CartridgeSwaLayer {
    /// Zero-based transformer layer index.
    pub layer_idx: u32,
    /// KV head count.
    pub num_kv_groups: u32,
    /// Per-head dimension.
    pub head_dim: u32,
    /// Trailing tokens stored (`<= min(total_tokens, swa_window)`).
    pub token_count: u32,
    /// Packed `WHT-KV4` key words.
    pub k_kv4_words: Vec<u32>,
    /// Packed `WHT-KV4` value words.
    pub v_kv4_words: Vec<u32>,
}

/// Receipt returned by [`FlmKvCartridge::mount_into_sparse_indices`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CartridgeMountReceipt {
    /// Global layers mounted verbatim.
    pub mounted_global_layers: usize,
    /// Total sealed pages injected.
    pub mounted_pages: usize,
    /// Logical tokens mounted (`total_tokens`).
    pub mounted_tokens: usize,
    /// Trailing SWA layer states carried in the cartridge.
    pub swa_layers_available: usize,
}

/// 4 KiB-aligned pre-compiled `FLMIKV1` KV cartridge for position-free global `NoPE` models.
#[derive(Debug, Clone, PartialEq)]
pub struct FlmKvCartridge {
    /// 32-byte model architecture/weight fingerprint.
    pub model_fingerprint: [u8; FINGERPRINT_BYTES],
    /// 32-byte tokenizer fingerprint.
    pub tokenizer_fingerprint: [u8; FINGERPRINT_BYTES],
    /// 32-byte content digest.
    pub content_hash: [u8; FINGERPRINT_BYTES],
    /// Total logical tokens encoded after BOS-sink stripping.
    pub total_tokens: u32,
    /// Nominal sealed page length in tokens.
    pub page_tokens: u32,
    /// Maximum sliding-window span across SWA layers (`0` if none).
    pub swa_window: u32,
    /// Leading throwaway BOS-sink tokens stripped during compilation.
    pub bos_stripped_tokens: u32,
    /// Global `NoPE` `WHT-KV4` layer sections.
    pub global_layers: Vec<CartridgeGlobalLayer>,
    /// Trailing SWA window sections.
    pub swa_layers: Vec<CartridgeSwaLayer>,
}

struct ParsedHeader {
    model_fp: [u8; FINGERPRINT_BYTES],
    tok_fp: [u8; FINGERPRINT_BYTES],
    content_hash: [u8; FINGERPRINT_BYTES],
    total_tokens: u32,
    page_tokens: u32,
    swa_window: u32,
    num_global: usize,
    num_swa: usize,
    bos_stripped: u32,
    payload_csum: u64,
    payload_len: u64,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize, tag: &str) -> Result<&'a [u8]> {
        let end = cadd(self.pos, n, tag)?;
        let s = get(self.buf, self.pos..end, tag)
            .map_err(|err| Error::Header(format!("{tag}: {err}")))?;
        self.pos = end;
        Ok(s)
    }

    fn arr<const N: usize>(&mut self, tag: &str) -> Result<[u8; N]> {
        self.take(N, tag)?
            .try_into()
            .map_err(|e| Error::Header(format!("{tag}: {e}")))
    }

    fn u32(&mut self, tag: &str) -> Result<u32> {
        Ok(u32::from_le_bytes(self.arr(tag)?))
    }

    fn u64(&mut self, tag: &str) -> Result<u64> {
        Ok(u64::from_le_bytes(self.arr(tag)?))
    }

    fn u32s(&mut self, n: usize, tag: &str) -> Result<Vec<u32>> {
        decode_words_le(self.take(cmul(n, U32_WORD_BYTES, tag)?, tag)?, n)
    }

    fn f32s(&mut self, n: usize, tag: &str) -> Result<Vec<f32>> {
        let (chunks, _) = self
            .take(cmul(n, F32_BYTES, tag)?, tag)?
            .as_chunks::<F32_BYTES>();
        Ok(chunks.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }

    fn zero_tail(&self, tag: &str) -> Result<()> {
        if get(self.buf, self.pos..self.buf.len(), tag)?
            .iter()
            .any(|&b| b != 0)
        {
            return Err(hdr_err("corrupt non-zero cartridge padding"));
        }
        Ok(())
    }
}

fn push_u32s(out: &mut Vec<u8>, words: &[u32]) {
    out.reserve(words.len().saturating_mul(U32_WORD_BYTES));
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
}

fn begin_section(out: &mut Vec<u8>, fields: [u32; SECTION_U32_FIELDS]) -> (usize, usize) {
    let start = out.len();
    push_u32s(out, &fields);
    let patch = out.len();
    out.extend_from_slice(&0u64.to_le_bytes());
    (start, patch)
}

fn finish_section(out: &mut Vec<u8>, start: usize, patch: usize) -> Result<()> {
    let end = align_up_4kib(out.len()).ok_or_else(|| shape_err("4 KiB section overflow"))?;
    out.resize(end, 0);
    write_bytes(
        out,
        patch..patch + 8,
        &u64_of(end - start, "sec len")?.to_le_bytes(),
        "sec len",
    )
}

fn open_section<'a>(
    payload: &'a [u8],
    off: &mut usize,
) -> Result<([u32; SECTION_U32_FIELDS], Cursor<'a>)> {
    let mut hc = Cursor::new(get(payload, *off..*off + SECTION_HEADER_BYTES, "sec hdr")?);
    let vec = hc.u32s(SECTION_U32_FIELDS, "sec fields")?;
    let fields: [u32; SECTION_U32_FIELDS] = vec
        .try_into()
        .map_err(|bad: Vec<u32>| Error::Header(format!("sec fields len {}", bad.len())))?;
    let sec_len = usize::try_from(hc.u64("sec len")?)
        .map_err(|err| Error::Header(format!("sec len: {err}")))?;
    if sec_len < SECTION_HEADER_BYTES || !sec_len.is_multiple_of(COLD_PAGE_ALIGNMENT_BYTES) {
        return Err(hdr_err("cartridge section length is not 4 KiB-aligned"));
    }
    let body = get(
        payload,
        *off + SECTION_HEADER_BYTES..*off + sec_len,
        "sec body",
    )?;
    *off += sec_len;
    Ok((fields, Cursor::new(body)))
}

fn parse_header(hdr: &[u8]) -> Result<ParsedHeader> {
    if hdr.len() != CARTRIDGE_HEADER_BYTES {
        return Err(hdr_err("cartridge header length mismatch"));
    }
    let mut c = Cursor::new(hdr);
    if c.arr::<8>("magic")? != CARTRIDGE_MAGIC {
        return Err(hdr_err("invalid cartridge magic"));
    }
    if c.u32("version")? != CARTRIDGE_FORMAT_VERSION {
        return Err(hdr_err("unsupported cartridge version"));
    }
    let (model_fp, tok_fp, content_hash) = (c.arr("model_fp")?, c.arr("tok_fp")?, c.arr("hash")?);
    let f = c.u32s(HDR_U32_FIELDS, "hdr fields")?;
    let [total_tokens, page_tokens, swa_window, ng, ns, bos_stripped] = *f.as_slice() else {
        return Err(hdr_err("header field count mismatch"));
    };
    let (payload_csum, payload_len) = (c.u64("csum")?, c.u64("payload_len")?);
    c.zero_tail("header")?;
    if !payload_len.is_multiple_of(COLD_PAGE_ALIGNMENT_BYTES as u64) {
        return Err(hdr_err("cartridge payload_byte_len is not 4 KiB-aligned"));
    }
    Ok(ParsedHeader {
        model_fp,
        tok_fp,
        content_hash,
        total_tokens,
        page_tokens,
        swa_window,
        num_global: usize_of(ng, "num_global")?,
        num_swa: usize_of(ns, "num_swa")?,
        bos_stripped,
        payload_csum,
        payload_len,
    })
}

fn encode_global(layer: &CartridgeGlobalLayer, out: &mut Vec<u8>) -> Result<()> {
    let groups = usize_of(layer.num_kv_groups, "groups")?;
    let row_dim = cmul(groups, usize_of(layer.head_dim, "head_dim")?, "row_dim")?;
    let dc_len = match &layer.dc_mean {
        Some(m) if m.row_dim == row_dim && m.mean.len() == row_dim => u32_of(row_dim, "dc_len")?,
        Some(_) => return Err(shape_err("global dc_mean mismatch")),
        None => 0,
    };
    let (start, patch) = begin_section(
        out,
        [
            layer.layer_idx,
            layer.num_kv_groups,
            layer.head_dim,
            layer.qk_rope_dim,
            dc_len,
            u32_of(layer.pages.len(), "pages")?,
        ],
    );
    if let Some(m) = &layer.dc_mean {
        for &v in &m.mean {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    for p in &layer.pages {
        let cf = if p.centroids.is_some() {
            PAGE_FLAG_HAS_CENTROIDS
        } else {
            PAGE_FLAG_NO_CENTROIDS
        };
        push_u32s(
            out,
            &[
                p.page_idx,
                p.token_count,
                u32_of(p.k_kv4_words.len(), "k")?,
                u32_of(p.v_kv4_words.len(), "v")?,
                u32_of(p.sketches_group_major.len(), "sk")?,
                cf,
            ],
        );
        push_u32s(out, &p.k_kv4_words);
        push_u32s(out, &p.v_kv4_words);
        push_u32s(out, &p.sketches_group_major);
        if let Some(cs) = &p.centroids {
            if cs.len() != groups {
                return Err(shape_err("centroid count mismatch"));
            }
            for c in cs {
                out.extend_from_slice(&c.page_len.to_le_bytes());
                push_u32s(out, &c.k_mean_rot_bf16);
                push_u32s(out, &c.v_mean_rot_bf16);
            }
        }
    }
    finish_section(out, start, patch)
}

fn decode_global(payload: &[u8], off: &mut usize) -> Result<CartridgeGlobalLayer> {
    let (
        [
            layer_idx,
            num_kv_groups,
            head_dim,
            qk_rope_dim,
            dc_u32,
            np_u32,
        ],
        mut c,
    ) = open_section(payload, off)?;
    let (groups, dim) = (
        usize_of(num_kv_groups, "groups")?,
        usize_of(head_dim, "head_dim")?,
    );
    let row_dim = cmul(groups, dim, "row_dim")?;
    let dc_len = usize_of(dc_u32, "dc_len")?;
    let dc_mean = if dc_len == 0 {
        None
    } else if dc_len == row_dim {
        Some(WhtKeyDcMean {
            row_dim,
            mean: c.f32s(dc_len, "dc_mean")?,
        })
    } else {
        return Err(hdr_err("global dc_mean length mismatch"));
    };
    let bf16_w = centroid_bf16_words(dim);
    let num_pages = usize_of(np_u32, "num_pages")?;
    let mut pages = Vec::with_capacity(num_pages);
    for _ in 0..num_pages {
        let pf = c.u32s(SECTION_U32_FIELDS, "page hdr")?;
        let [page_idx, token_count, kw, vw, skw, cf] = *pf.as_slice() else {
            return Err(hdr_err("page header field mismatch"));
        };
        let k_kv4_words = c.u32s(usize_of(kw, "k")?, "k")?;
        let v_kv4_words = c.u32s(usize_of(vw, "v")?, "v")?;
        let sketches_group_major = c.u32s(usize_of(skw, "sk")?, "sk")?;
        let centroids = match cf {
            PAGE_FLAG_NO_CENTROIDS => None,
            PAGE_FLAG_HAS_CENTROIDS => {
                let mut cs = Vec::with_capacity(groups);
                for _ in 0..groups {
                    cs.push(PageCentroid {
                        page_len: c.u32("c.len")?,
                        k_mean_rot_bf16: c.u32s(bf16_w, "c.k")?,
                        v_mean_rot_bf16: c.u32s(bf16_w, "c.v")?,
                        dim,
                    });
                }
                Some(cs)
            }
            _ => return Err(hdr_err("invalid centroid flag")),
        };
        pages.push(CartridgeGlobalPage {
            page_idx,
            token_count,
            k_kv4_words,
            v_kv4_words,
            sketches_group_major,
            centroids,
        });
    }
    c.zero_tail("global")?;
    Ok(CartridgeGlobalLayer {
        layer_idx,
        num_kv_groups,
        head_dim,
        qk_rope_dim,
        dc_mean,
        pages,
    })
}

fn encode_swa(layer: &CartridgeSwaLayer, max_tok: u32, out: &mut Vec<u8>) -> Result<()> {
    if layer.token_count > max_tok {
        return Err(shape_err(
            "SWA token_count exceeds min(total_tokens, swa_window)",
        ));
    }
    let (start, patch) = begin_section(
        out,
        [
            layer.layer_idx,
            layer.num_kv_groups,
            layer.head_dim,
            layer.token_count,
            u32_of(layer.k_kv4_words.len(), "k")?,
            u32_of(layer.v_kv4_words.len(), "v")?,
        ],
    );
    push_u32s(out, &layer.k_kv4_words);
    push_u32s(out, &layer.v_kv4_words);
    finish_section(out, start, patch)
}

fn decode_swa(payload: &[u8], max_tok: u32, off: &mut usize) -> Result<CartridgeSwaLayer> {
    let ([layer_idx, num_kv_groups, head_dim, token_count, kw, vw], mut c) =
        open_section(payload, off)?;
    if token_count > max_tok {
        return Err(hdr_err("SWA token_count exceeds max window"));
    }
    let k_kv4_words = c.u32s(usize_of(kw, "swa.k")?, "swa.k")?;
    let v_kv4_words = c.u32s(usize_of(vw, "swa.v")?, "swa.v")?;
    c.zero_tail("swa")?;
    Ok(CartridgeSwaLayer {
        layer_idx,
        num_kv_groups,
        head_dim,
        token_count,
        k_kv4_words,
        v_kv4_words,
    })
}

impl FlmKvCartridge {
    /// Serializes this cartridge into a 4 KiB-aligned `FLMIKV01` byte vector.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid layer dimensions or arithmetic overflow.
    pub fn to_aligned_bytes(&self) -> Result<Vec<u8>> {
        let mut payload = Vec::new();
        for g in &self.global_layers {
            encode_global(g, &mut payload)?;
        }
        let max_swa = self.total_tokens.min(self.swa_window);
        for s in &self.swa_layers {
            encode_swa(s, max_swa, &mut payload)?;
        }
        let csum = compute_bundle_integrity_hash(&payload);
        let payload_len = u64_of(payload.len(), "payload_len")?;
        let mut out = Vec::with_capacity(CARTRIDGE_HEADER_BYTES + payload.len());
        out.extend_from_slice(&CARTRIDGE_MAGIC);
        out.extend_from_slice(&CARTRIDGE_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.model_fingerprint);
        out.extend_from_slice(&self.tokenizer_fingerprint);
        out.extend_from_slice(&self.content_hash);
        push_u32s(
            &mut out,
            &[
                self.total_tokens,
                self.page_tokens,
                self.swa_window,
                u32_of(self.global_layers.len(), "ng")?,
                u32_of(self.swa_layers.len(), "ns")?,
                self.bos_stripped_tokens,
            ],
        );
        out.extend_from_slice(&csum.to_le_bytes());
        out.extend_from_slice(&payload_len.to_le_bytes());
        out.resize(CARTRIDGE_HEADER_BYTES, 0);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    fn decode_payload(hdr: &ParsedHeader, payload: &[u8]) -> Result<Self> {
        if u64_of(payload.len(), "payload_len")? != hdr.payload_len {
            return Err(hdr_err("cartridge payload byte length mismatch"));
        }
        let actual = compute_bundle_integrity_hash(payload);
        if actual != hdr.payload_csum {
            return Err(Error::Header(format!(
                "cartridge checksum mismatch: expected 0x{:016x}, got 0x{actual:016x}",
                hdr.payload_csum
            )));
        }
        let mut off = 0usize;
        let mut global_layers = Vec::with_capacity(hdr.num_global);
        for _ in 0..hdr.num_global {
            global_layers.push(decode_global(payload, &mut off)?);
        }
        let max_swa = hdr.total_tokens.min(hdr.swa_window);
        let mut swa_layers = Vec::with_capacity(hdr.num_swa);
        for _ in 0..hdr.num_swa {
            swa_layers.push(decode_swa(payload, max_swa, &mut off)?);
        }
        if off != payload.len() {
            return Err(hdr_err("unexpected trailing bytes in cartridge payload"));
        }
        Ok(Self {
            model_fingerprint: hdr.model_fp,
            tokenizer_fingerprint: hdr.tok_fp,
            content_hash: hdr.content_hash,
            total_tokens: hdr.total_tokens,
            page_tokens: hdr.page_tokens,
            swa_window: hdr.swa_window,
            bos_stripped_tokens: hdr.bos_stripped,
            global_layers,
            swa_layers,
        })
    }

    /// Parses and verifies a 4 KiB-aligned `FLMIKV01` byte slice.
    ///
    /// # Errors
    /// Returns [`Error`] on alignment, magic/version, padding, truncation, or checksum failure.
    pub fn from_aligned_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < CARTRIDGE_HEADER_BYTES
            || !bytes.len().is_multiple_of(COLD_PAGE_ALIGNMENT_BYTES)
        {
            return Err(hdr_err(
                "cartridge byte length is not a valid 4 KiB container",
            ));
        }
        let (hdr, payload) = bytes.split_at(CARTRIDGE_HEADER_BYTES);
        Self::decode_payload(&parse_header(hdr)?, payload)
    }

    /// Reads and verifies a 4 KiB-aligned `FLMIKV1` cartridge from any cross-platform [`ByteSource`].
    ///
    /// # Errors
    /// Returns [`Error`] on I/O, alignment, magic/version, length, or checksum failure.
    pub fn from_byte_source(src: &dyn ByteSource) -> Result<Self> {
        let total = src.len_u64();
        let hdr_u64 = CARTRIDGE_HEADER_BYTES as u64;
        if total < hdr_u64 || !total.is_multiple_of(COLD_PAGE_ALIGNMENT_BYTES as u64) {
            return Err(hdr_err("ByteSource length is not a valid 4 KiB cartridge"));
        }
        let mut hdr_buf = vec![0u8; CARTRIDGE_HEADER_BYTES];
        src.read_exact_at_u64(0, &mut hdr_buf)?;
        let hdr = parse_header(&hdr_buf)?;
        let expected = hdr_u64
            .checked_add(hdr.payload_len)
            .ok_or_else(|| hdr_err("size overflow"))?;
        if total != expected {
            return Err(hdr_err("ByteSource length mismatch"));
        }
        let len = usize::try_from(hdr.payload_len)
            .map_err(|err| Error::Header(format!("payload exceeds usize: {err}")))?;
        let mut payload = vec![0u8; len];
        if !payload.is_empty() {
            src.read_exact_at_u64(hdr_u64, &mut payload)?;
        }
        Self::decode_payload(&hdr, &payload)
    }

    /// Plans slicing `[start_tok..end_tok)` using this cartridge's metadata.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if the range is empty or exceeds `total_tokens`.
    pub fn plan_slice(&self, start_tok: usize, end_tok: usize) -> Result<CartridgeSlicePlan> {
        plan_cartridge_slice(
            usize_of(self.total_tokens, "total_tokens")?,
            usize_of(self.swa_window, "swa_window")?,
            usize_of(self.page_tokens, "page_tokens")?,
            start_tok,
            end_tok,
        )
    }

    /// Atomically verifies fingerprints/dimensions and injects native `WHT-KV4` pages and `WHT-2bit`
    /// sketches verbatim into `targets` with zero double quantization.
    ///
    /// # Errors
    /// Returns [`Error`] on fingerprint, layer-mapping, non-empty target, or geometry mismatch.
    pub fn mount_into_sparse_indices(
        &self,
        expected_model_fingerprint: &[u8; FINGERPRINT_BYTES],
        expected_tokenizer_fingerprint: &[u8; FINGERPRINT_BYTES],
        targets: &mut [SparseKvPageIndex],
    ) -> Result<CartridgeMountReceipt> {
        if self.model_fingerprint != *expected_model_fingerprint {
            return Err(Error::Config(
                "cartridge model_fingerprint mismatch".to_owned(),
            ));
        }
        if self.tokenizer_fingerprint != *expected_tokenizer_fingerprint {
            return Err(Error::Config(
                "cartridge tokenizer_fingerprint mismatch".to_owned(),
            ));
        }
        let (mut positions, mut seen) = (
            Vec::with_capacity(self.global_layers.len()),
            BTreeSet::new(),
        );
        for layer in &self.global_layers {
            if !seen.insert(layer.layer_idx) {
                return Err(hdr_err("duplicate global layer in cartridge"));
            }
            let pos = find_unique_target(targets, layer.layer_idx)?;
            let target = targets.get(pos).ok_or_else(|| shape_err("target OOB"))?;
            validate_layer(layer, target)?;
            positions.push(pos);
        }
        let mut mounted_pages = 0usize;
        for (layer, pos) in self.global_layers.iter().zip(positions) {
            let target = targets
                .get_mut(pos)
                .ok_or_else(|| shape_err("target OOB"))?;
            target.set_dc_mean(layer.dc_mean.clone())?;
            for p in &layer.pages {
                let sealed = SealedWhtKv4Page {
                    page_idx: p.page_idx,
                    layer_idx: layer.layer_idx,
                    token_count: p.token_count,
                    k_kv4_words: p.k_kv4_words.clone(),
                    v_kv4_words: p.v_kv4_words.clone(),
                };
                let assigned = target.mount_sealed_page(
                    sealed,
                    p.sketches_group_major.clone(),
                    p.centroids.clone(),
                )?;
                tracing::trace!(
                    layer = layer.layer_idx,
                    page = assigned,
                    "mounted cartridge page"
                );
                mounted_pages += 1;
            }
        }
        Ok(CartridgeMountReceipt {
            mounted_global_layers: self.global_layers.len(),
            mounted_pages,
            mounted_tokens: usize_of(self.total_tokens, "total_tokens")?,
            swa_layers_available: self.swa_layers.len(),
        })
    }
}

fn find_unique_target(targets: &[SparseKvPageIndex], layer_idx: u32) -> Result<usize> {
    let mut found = None;
    for (i, t) in targets.iter().enumerate() {
        if t.layer_idx() == layer_idx {
            if found.is_some() {
                return Err(arg_err("duplicate SparseKvPageIndex target for layer"));
            }
            found = Some(i);
        }
    }
    found.ok_or_else(|| Error::Config(format!("missing target for global layer {layer_idx}")))
}

fn validate_layer(layer: &CartridgeGlobalLayer, target: &SparseKvPageIndex) -> Result<()> {
    if target.total_tokens() != 0 {
        return Err(arg_err(
            "target SparseKvPageIndex must be empty before mounting",
        ));
    }
    let groups = usize_of(layer.num_kv_groups, "groups")?;
    let dim = usize_of(layer.head_dim, "head_dim")?;
    let rope = usize_of(layer.qk_rope_dim, "rope")?;
    if target.num_kv_groups() != groups || target.head_dim() != dim || target.qk_rope_dim() != rope
    {
        return Err(shape_err("cartridge layer geometry mismatch"));
    }
    let (kt, vt) = match target.kind() {
        SparseKvLayerKind::Gqa => {
            let w = groups * wht_kv4_words_for_elements(dim);
            (w, w)
        }
        SparseKvLayerKind::Mla { qk_rope_dim } => (mla_wht_kv4_token_words(dim, qk_rope_dim), 0),
    };
    let skt = groups * wht_sketch_2bit_words_for_elements(dim);
    for p in &layer.pages {
        let t = usize_of(p.token_count, "token_count")?;
        if t == 0
            || p.k_kv4_words.len() != t * kt
            || p.v_kv4_words.len() != t * vt
            || p.sketches_group_major.len() != t * skt
        {
            return Err(shape_err("cartridge page word count mismatch"));
        }
    }
    Ok(())
}

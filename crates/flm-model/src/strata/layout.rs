//! Shape-validated, zero-hash-lookup trunk tensor map for Strata packs (`L189.A`).
//!
//! Resolves every layer's exact byte ranges relative to its contiguous `[file_start, file_end)` span
//! so `ResidentFast` indexes a mapped slice directly and `LowRamStream` reads an entire layer with a
//! single sequential `pread`.

use std::ops::Range;

use flm_common::{Error, Result};
use flm_quant::strata::{
    STRATA_TYPE_BF16, STRATA_TYPE_F16, STRATA_TYPE_F32, STRATA_TYPE_Q4_0, STRATA_TYPE_Q8_0,
};

use super::{
    config::StrataGeometry,
    gguf_header::{StrataGgufHeader, StrataGgufTensor},
};

/// Coalescing threshold for merging adjacent file spans into a single `pread` extent (`64 KiB`).
const EXTENT_COALESCE_GAP_BYTES: u64 = 65_536;
/// Alignment applied between packed file extents in `LowRamStream` staging buffers (`64 B`).
const PACKED_EXTENT_ALIGN: usize = 64;

/// Contiguous byte range of `model-skeleton.gguf` packed into a `LowRamStream` layer buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerFileExtent {
    /// Absolute byte offset in `model-skeleton.gguf`.
    pub file_offset: u64,
    /// Compact destination byte offset inside the layer's packed staging buffer.
    pub dst_offset: usize,
    /// Exact byte length to read.
    pub len: usize,
}

/// Zero-cost view over either a resident memory-mapped span or a compact packed `LowRamStream` buffer.
#[derive(Debug, Clone, Copy)]
pub struct LayerBytes<'a> {
    bytes: &'a [u8],
    packed: bool,
}

impl<'a> LayerBytes<'a> {
    /// Wrap a contiguous resident memory-mapped span indexed by [`TensorSpan::rel_offset`].
    #[inline]
    #[must_use]
    pub const fn resident(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            packed: false,
        }
    }

    /// Wrap a compact packed `LowRamStream` layer buffer indexed by [`TensorSpan::packed_offset`].
    #[inline]
    #[must_use]
    pub const fn packed(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            packed: true,
        }
    }
}

/// Validated byte slice descriptor of a single tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorSpan {
    /// Absolute byte offset in `model-skeleton.gguf`.
    pub file_offset: u64,
    /// Byte offset relative to the containing layer's `span_start` (`0` for non-layer spans).
    pub rel_offset: usize,
    /// Compact byte offset inside a `LowRamStream` packed layer staging buffer.
    pub packed_offset: usize,
    /// Validated payload byte length.
    pub byte_len: usize,
    /// Raw GGML tensor type ID.
    pub ggml_type: u32,
    /// Contiguous inner dimension (`ne0`).
    pub ne0: usize,
    /// Outer row count (`ne1`, or `1` for 1-D vectors).
    pub ne1: usize,
}

impl TensorSpan {
    /// Zero-length placeholder descriptor for tensors stripped outside a sliced shard.
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            file_offset: 0,
            rel_offset: 0,
            packed_offset: 0,
            byte_len: 0,
            ggml_type: 0,
            ne0: 0,
            ne1: 0,
        }
    }

    /// Slice this tensor out of its containing layer view (`ResidentFast` mmap or `LowRamStream` packed).
    #[inline]
    #[must_use]
    pub fn slice<'a>(&self, layer_buf: LayerBytes<'a>) -> &'a [u8] {
        let off = if layer_buf.packed {
            self.packed_offset
        } else {
            self.rel_offset
        };
        super::num::sub(layer_buf.bytes, off, self.byte_len)
    }
}

impl HcTensorGroup {
    pub(crate) const fn zero(with_inject: bool) -> Self {
        Self {
            norm: TensorSpan::zero(),
            down: TensorSpan::zero(),
            up: TensorSpan::zero(),
            inject: if with_inject {
                Some(TensorSpan::zero())
            } else {
                None
            },
        }
    }
}

impl GdnTensorGroup {
    pub(crate) const fn zero() -> Self {
        Self {
            attn_qkv: TensorSpan::zero(),
            attn_gate: TensorSpan::zero(),
            ssm_out: TensorSpan::zero(),
            ssm_alpha: TensorSpan::zero(),
            ssm_beta: TensorSpan::zero(),
            ssm_conv1d: TensorSpan::zero(),
            ssm_norm: TensorSpan::zero(),
            ssm_dt_bias: TensorSpan::zero(),
            ssm_a: TensorSpan::zero(),
        }
    }
}

impl QsaTensorGroup {
    pub(crate) const fn zero() -> Self {
        Self {
            attn_q: TensorSpan::zero(),
            attn_k: TensorSpan::zero(),
            attn_v: TensorSpan::zero(),
            attn_output: TensorSpan::zero(),
            attn_q_norm: TensorSpan::zero(),
            attn_k_norm: TensorSpan::zero(),
            idx_q_proj: TensorSpan::zero(),
            idx_k_proj: TensorSpan::zero(),
            idx_q_norm: TensorSpan::zero(),
            idx_k_norm: TensorSpan::zero(),
        }
    }
}

impl MoeSharedTensorGroup {
    pub(crate) const fn zero() -> Self {
        Self {
            router: TensorSpan::zero(),
            shared_gate_inp: TensorSpan::zero(),
            shared_gate: TensorSpan::zero(),
            shared_up: TensorSpan::zero(),
            shared_down: TensorSpan::zero(),
        }
    }
}

/// Hyper-connection tensor quartet (`hc_attn_*`, `hc_ffn_*`, or `output_hc_*`).
#[derive(Debug, Clone, Copy)]
pub struct HcTensorGroup {
    /// Per-stream `RMSNorm` gamma (`[hc * H]`, `F32`, `(1 + w)` pre-folded).
    pub norm: TensorSpan,
    /// Bottleneck down-projection (`[hc * H, hc_lr]`, `BF16`).
    pub down: TensorSpan,
    /// Bottleneck gate up-projection (`[hc_lr, hc * H]`, `BF16`).
    pub up: TensorSpan,
    /// Per-stream write-gate projection (`[hc * H, hc]`, `BF16`; `None` for `output_hc_*`).
    pub inject: Option<TensorSpan>,
}

/// Layer-1 Per-Layer Embedding (`PLE`) tensor group (`blk.<l>.ple_*`).
#[derive(Debug, Clone, Copy)]
pub struct PleTensorGroup {
    /// Key projection (`[H, hc * H]`, `BF16` or `Q8_0`/`Q4_0`).
    pub key: TensorSpan,
    /// Value projection (`[H, H]`, `BF16` or `Q8_0`/`Q4_0`).
    pub value: TensorSpan,
    /// Per-stream key `RMSNorm` weight (`[hc * H]`, `F32`).
    pub norm_key: TensorSpan,
    /// Per-stream query `RMSNorm` weight (`[hc * H]`, `F32`).
    pub norm_query: TensorSpan,
    /// Per-stream conv-input `RMSNorm` weight (`[hc * H]`, `F32`).
    pub norm_conv: TensorSpan,
    /// Depthwise dilated causal conv kernel (`[conv_kernel, hc * H]`, `F16` or `F32`, `k + kern * ch`).
    pub conv1d: TensorSpan,
}

/// Gated `DeltaNet` (`GDN`) linear-attention tensor group (`36` layers).
#[derive(Debug, Clone, Copy)]
pub struct GdnTensorGroup {
    /// Combined Q|K|V projection (`[H, C = 10240]`, `Q8_0` or `Q4_0`).
    pub attn_qkv: TensorSpan,
    /// Output sigmoid gate projection `z` (`[H, V = 6144]`, `Q8_0` or `Q4_0`).
    pub attn_gate: TensorSpan,
    /// Closing output projection (`[V, H]`, `Q8_0` or `Q4_0`).
    pub ssm_out: TensorSpan,
    /// Decay gate input projection (`[H, h_v]`, `BF16`).
    pub ssm_alpha: TensorSpan,
    /// Delta-rule write strength projection (`[H, h_v]`, `BF16`).
    pub ssm_beta: TensorSpan,
    /// Causal depthwise conv kernel (`[d_conv, C]`, `F32`, `c * d_conv + i`).
    pub ssm_conv1d: TensorSpan,
    /// Per-head closing `RMSNorm` weight (`[S = 128]`, `F32`).
    pub ssm_norm: TensorSpan,
    /// Per-head softplus bias (`[h_v = 48]`, `F32`).
    pub ssm_dt_bias: TensorSpan,
    /// Per-head negative decay multiplier (`[h_v = 48]`, `F32`).
    pub ssm_a: TensorSpan,
}

/// QSA indexed grouped-query attention + DSA Lightning Indexer tensor group (`12` layers).
#[derive(Debug, Clone, Copy)]
pub struct QsaTensorGroup {
    /// Packed `[q | gate]` query projection (`[H, n_head * 2 * head_dim]`, `Q8_0` or `Q4_0`).
    pub attn_q: TensorSpan,
    /// Key projection (`[H, n_head_kv * head_dim]`, `Q8_0` or `Q4_0`).
    pub attn_k: TensorSpan,
    /// Value projection (`[H, n_head_kv * head_dim]`, `Q8_0` or `Q4_0`).
    pub attn_v: TensorSpan,
    /// Attention output projection (`[n_head * head_dim, H]`, `Q8_0` or `Q4_0`).
    pub attn_output: TensorSpan,
    /// Per-head query `RMSNorm` weight (`[head_dim]`, `F32`).
    pub attn_q_norm: TensorSpan,
    /// Per-head key `RMSNorm` weight (`[head_dim]`, `F32`).
    pub attn_k_norm: TensorSpan,
    /// Lightning Indexer query projection (`[H, idx_q_heads * idx_key_dim]`, `BF16`).
    pub idx_q_proj: TensorSpan,
    /// Lightning Indexer shared key projection (`[H, idx_key_dim]`, `BF16`).
    pub idx_k_proj: TensorSpan,
    /// Lightning Indexer query `RMSNorm` weight (`[idx_key_dim]`, `F32`).
    pub idx_q_norm: TensorSpan,
    /// Lightning Indexer pooled-key `RMSNorm` weight (`[idx_key_dim]`, `F32`).
    pub idx_k_norm: TensorSpan,
}

/// Discriminated sequence-mixer weights for a single layer.
#[derive(Debug, Clone, Copy)]
pub enum LayerMixerLayout {
    /// Gated `DeltaNet` recurrent attention (`l % 4 != 3`).
    Gdn(GdnTensorGroup),
    /// QSA indexed full attention (`l % 4 == 3`).
    Qsa(QsaTensorGroup),
}

/// Router and shared SwiGLU expert tensors on a single layer.
#[derive(Debug, Clone, Copy)]
pub struct MoeSharedTensorGroup {
    /// Expert router projection (`[H, E = 512]`, `BF16`).
    pub router: TensorSpan,
    /// Shared expert scalar sigmoid gate (`[H, 1]`, `BF16`).
    pub shared_gate_inp: TensorSpan,
    /// Shared expert SwiGLU gate projection (`[H, FF_sh]`, `Q8_0` or `Q4_0`).
    pub shared_gate: TensorSpan,
    /// Shared expert SwiGLU up projection (`[H, FF_sh]`, `Q8_0` or `Q4_0`).
    pub shared_up: TensorSpan,
    /// Shared expert SwiGLU down projection (`[FF_sh, H]`, `Q8_0` or `Q4_0`).
    pub shared_down: TensorSpan,
}

/// Complete resolved layout of one transformer layer inside `model-skeleton.gguf`.
#[derive(Debug, Clone)]
pub struct LayerLayout {
    /// Layer index (`0..n_layers`).
    pub index: usize,
    /// Ordinal among GDN layers (`Some(0..36)`) or `None` for QSA layers.
    pub gdn_ordinal: Option<usize>,
    /// Ordinal among QSA layers (`Some(0..12)`) or `None` for GDN layers.
    pub qsa_ordinal: Option<usize>,
    /// Lowest absolute file offset of any tensor belonging to this layer.
    pub span_start: u64,
    /// Total contiguous byte span covering every tensor in this layer (for resident mmap slicing).
    pub span_bytes: usize,
    /// Compact packed byte length for `LowRamStream` staging (excludes inter-extent gaps).
    pub packed_bytes: usize,
    /// Coalesced file extents read into the compact `LowRamStream` buffer (`1` for contiguous layers,
    /// `2+` for split layers such as `blk.8`, `blk.14`, and `blk.46` in 48-layer `qwen4exp`).
    pub extents: Vec<LayerFileExtent>,
    /// Optional PLE tensor group (`Some` on PLE-enabled layers declared by `qwen4exp.ple.layers`).
    pub ple: Option<PleTensorGroup>,
    /// Pre-mixer hyper-connection weights (`hc_attn_*`).
    pub hc_attn: HcTensorGroup,
    /// Sequence mixer (`Gdn` or `Qsa`).
    pub mixer: LayerMixerLayout,
    /// Pre-MoE hyper-connection weights (`hc_ffn_*`).
    pub hc_ffn: HcTensorGroup,
    /// Router and shared expert weights.
    pub moe: MoeSharedTensorGroup,
}

/// Complete validated tensor map of `model-skeleton.gguf`.
#[derive(Debug, Clone)]
pub struct TrunkLayout {
    /// Token embedding table (`[H, vocab]`, `Q8_0`, `Q4_0`, or `BF16`).
    pub token_embd: TensorSpan,
    /// LM head projection (`[H, vocab]`, `Q8_0`, `Q4_0`, or `BF16`).
    pub output_weight: TensorSpan,
    /// Final residual-stream mixer (`output_hc_{norm,down,up}`, contiguous `rel_offset` relative to `output_hc_start`).
    pub output_hc: HcTensorGroup,
    /// File start of the contiguous `output_hc_*` region.
    pub output_hc_start: u64,
    /// Total byte length of the `output_hc_*` region.
    pub output_hc_bytes: usize,
    /// Largest single layer `span_bytes` across `layers` (resident mmap range).
    pub max_layer_span_bytes: usize,
    /// Largest single layer compact `packed_bytes` across `layers` (used for `LowRamStream` double buffer).
    pub max_packed_layer_bytes: usize,
    /// Per-layer resolved descriptors (`len == geom.n_layers`).
    pub layers: Vec<LayerLayout>,
}

const LINEAR_QUANT_OR_BF16: &[u32] = &[STRATA_TYPE_Q8_0, STRATA_TYPE_Q4_0, STRATA_TYPE_BF16];
const BF16_ONLY: &[u32] = &[STRATA_TYPE_BF16];
const F32_ONLY: &[u32] = &[STRATA_TYPE_F32];
const F16_OR_F32: &[u32] = &[STRATA_TYPE_F16, STRATA_TYPE_F32];

fn find_1d(
    hdr: &StrataGgufHeader,
    name: &str,
    want_ne0: usize,
    allowed_types: &[u32],
) -> Result<TensorSpan> {
    let t = hdr
        .tensors
        .get(name)
        .ok_or_else(|| Error::Config(format!("model-skeleton.gguf missing tensor '{name}'")))?;
    let matches = matches!(t.dims.as_slice(), [d0] if *d0 == want_ne0 as u64)
        || matches!(t.dims.as_slice(), [d0, 1] if *d0 == want_ne0 as u64);
    if !matches {
        return Err(Error::InvalidShape(format!(
            "tensor '{name}' dims {:?} != expected [{want_ne0}]",
            t.dims
        )));
    }
    check_allowed_type(t, allowed_types)?;
    to_span(t, want_ne0, 1)
}

fn find_2d(
    hdr: &StrataGgufHeader,
    name: &str,
    want_ne0: usize,
    want_ne1: usize,
    allowed_types: &[u32],
) -> Result<TensorSpan> {
    let t = hdr
        .tensors
        .get(name)
        .ok_or_else(|| Error::Config(format!("model-skeleton.gguf missing tensor '{name}'")))?;
    if !matches!(
        t.dims.as_slice(),
        [d0, d1] if *d0 == want_ne0 as u64 && *d1 == want_ne1 as u64
    ) {
        return Err(Error::InvalidShape(format!(
            "tensor '{name}' dims {:?} != expected [{want_ne0}, {want_ne1}]",
            t.dims
        )));
    }
    check_allowed_type(t, allowed_types)?;
    to_span(t, want_ne0, want_ne1)
}

fn check_allowed_type(t: &StrataGgufTensor, allowed: &[u32]) -> Result<()> {
    if !allowed.contains(&t.ggml_type) {
        return Err(Error::InvalidDType(format!(
            "tensor '{}' has GGUF type {}, expected one of {allowed:?}",
            t.name, t.ggml_type
        )));
    }
    Ok(())
}

fn to_span(t: &StrataGgufTensor, ne0: usize, ne1: usize) -> Result<TensorSpan> {
    let byte_len = usize::try_from(t.byte_len).map_err(|_e| {
        Error::InvalidShape(format!("tensor '{}' byte_len overflows usize", t.name))
    })?;
    Ok(TensorSpan {
        file_offset: t.file_offset,
        rel_offset: 0,
        packed_offset: 0,
        byte_len,
        ggml_type: t.ggml_type,
        ne0,
        ne1,
    })
}

fn rebase_span(span: &mut TensorSpan, base: u64, bounds: &mut (u64, u64)) -> Result<()> {
    bounds.0 = bounds.0.min(span.file_offset);
    bounds.1 = bounds.1.max(span.file_offset + span.byte_len as u64);
    if base > 0 {
        let rel = span
            .file_offset
            .checked_sub(base)
            .ok_or_else(|| Error::Config("layer tensor offset below span_start".to_owned()))?;
        let rel_usize = usize::try_from(rel)
            .map_err(|_e| Error::InvalidShape("layer span exceeds usize".to_owned()))?;
        span.rel_offset = rel_usize;
        span.packed_offset = rel_usize;
    }
    Ok(())
}

fn visit_hc_spans(hc: &mut HcTensorGroup, f: &mut impl FnMut(&mut TensorSpan)) {
    f(&mut hc.norm);
    f(&mut hc.down);
    f(&mut hc.up);
    if let Some(ref mut inj) = hc.inject {
        f(inj);
    }
}

fn visit_layer_spans(
    ple: &mut Option<PleTensorGroup>,
    hc_attn: &mut HcTensorGroup,
    mixer: &mut LayerMixerLayout,
    hc_ffn: &mut HcTensorGroup,
    moe: &mut MoeSharedTensorGroup,
    f: &mut impl FnMut(&mut TensorSpan),
) {
    if let Some(p) = ple {
        f(&mut p.key);
        f(&mut p.value);
        f(&mut p.norm_key);
        f(&mut p.norm_query);
        f(&mut p.norm_conv);
        f(&mut p.conv1d);
    }
    visit_hc_spans(hc_attn, f);
    match mixer {
        LayerMixerLayout::Gdn(g) => {
            f(&mut g.attn_qkv);
            f(&mut g.attn_gate);
            f(&mut g.ssm_out);
            f(&mut g.ssm_alpha);
            f(&mut g.ssm_beta);
            f(&mut g.ssm_conv1d);
            f(&mut g.ssm_norm);
            f(&mut g.ssm_dt_bias);
            f(&mut g.ssm_a);
        }
        LayerMixerLayout::Qsa(q) => {
            f(&mut q.attn_q);
            f(&mut q.attn_k);
            f(&mut q.attn_v);
            f(&mut q.attn_output);
            f(&mut q.attn_q_norm);
            f(&mut q.attn_k_norm);
            f(&mut q.idx_q_proj);
            f(&mut q.idx_k_proj);
            f(&mut q.idx_q_norm);
            f(&mut q.idx_k_norm);
        }
    }
    visit_hc_spans(hc_ffn, f);
    f(&mut moe.router);
    f(&mut moe.shared_gate_inp);
    f(&mut moe.shared_gate);
    f(&mut moe.shared_up);
    f(&mut moe.shared_down);
}

fn build_packed_layer_extents(
    ple: &mut Option<PleTensorGroup>,
    hc_attn: &mut HcTensorGroup,
    mixer: &mut LayerMixerLayout,
    hc_ffn: &mut HcTensorGroup,
    moe: &mut MoeSharedTensorGroup,
) -> Result<(Vec<LayerFileExtent>, usize)> {
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    visit_layer_spans(ple, hc_attn, mixer, hc_ffn, moe, &mut |sp| {
        ranges.push((sp.file_offset, sp.file_offset + sp.byte_len as u64));
    });
    ranges.sort_unstable_by_key(|&(lo, _)| lo);

    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (lo, hi) in ranges {
        if let Some(last) = merged.last_mut()
            && lo <= last.1.saturating_add(EXTENT_COALESCE_GAP_BYTES)
        {
            last.1 = last.1.max(hi);
        } else {
            merged.push((lo, hi));
        }
    }

    let mut extents = Vec::with_capacity(merged.len());
    let mut cursor = 0usize;
    for (lo, hi) in merged {
        let len = usize::try_from(hi.saturating_sub(lo))
            .map_err(|_e| Error::InvalidShape("layer extent length overflows usize".to_owned()))?;
        let dst_offset = cursor.div_ceil(PACKED_EXTENT_ALIGN) * PACKED_EXTENT_ALIGN;
        extents.push(LayerFileExtent {
            file_offset: lo,
            dst_offset,
            len,
        });
        cursor = dst_offset
            .checked_add(len)
            .ok_or_else(|| Error::InvalidShape("packed layer size overflows usize".to_owned()))?;
    }

    let mut map_err: Option<Error> = None;
    visit_layer_spans(ple, hc_attn, mixer, hc_ffn, moe, &mut |sp| {
        if map_err.is_some() {
            return;
        }
        let found = extents.iter().find(|ext| {
            sp.file_offset >= ext.file_offset
                && sp.file_offset + (sp.byte_len as u64) <= ext.file_offset + (ext.len as u64)
        });
        match found {
            Some(ext) => {
                let delta = sp.file_offset - ext.file_offset;
                match usize::try_from(delta) {
                    Ok(d) => sp.packed_offset = ext.dst_offset + d,
                    Err(_e) => {
                        map_err = Some(Error::InvalidShape(
                            "packed tensor offset overflows usize".to_owned(),
                        ));
                    }
                }
            }
            None => {
                map_err = Some(Error::Config(
                    "layer tensor fell outside coalesced file extents".to_owned(),
                ));
            }
        }
    });
    if let Some(err) = map_err {
        return Err(err);
    }
    Ok((extents, cursor))
}

fn apply_hc_rebase(hc: &mut HcTensorGroup, base: u64, bounds: &mut (u64, u64)) -> Result<()> {
    rebase_span(&mut hc.norm, base, bounds)?;
    rebase_span(&mut hc.down, base, bounds)?;
    rebase_span(&mut hc.up, base, bounds)?;
    if let Some(ref mut inj) = hc.inject {
        rebase_span(inj, base, bounds)?;
    }
    Ok(())
}

fn apply_layer_rebase(
    ple: &mut Option<PleTensorGroup>,
    hc_attn: &mut HcTensorGroup,
    mixer: &mut LayerMixerLayout,
    hc_ffn: &mut HcTensorGroup,
    moe: &mut MoeSharedTensorGroup,
    base: u64,
) -> Result<(u64, u64)> {
    let mut bounds = (u64::MAX, 0u64);
    if let Some(p) = ple {
        rebase_span(&mut p.key, base, &mut bounds)?;
        rebase_span(&mut p.value, base, &mut bounds)?;
        rebase_span(&mut p.norm_key, base, &mut bounds)?;
        rebase_span(&mut p.norm_query, base, &mut bounds)?;
        rebase_span(&mut p.norm_conv, base, &mut bounds)?;
        rebase_span(&mut p.conv1d, base, &mut bounds)?;
    }
    apply_hc_rebase(hc_attn, base, &mut bounds)?;
    match mixer {
        LayerMixerLayout::Gdn(g) => {
            rebase_span(&mut g.attn_qkv, base, &mut bounds)?;
            rebase_span(&mut g.attn_gate, base, &mut bounds)?;
            rebase_span(&mut g.ssm_out, base, &mut bounds)?;
            rebase_span(&mut g.ssm_alpha, base, &mut bounds)?;
            rebase_span(&mut g.ssm_beta, base, &mut bounds)?;
            rebase_span(&mut g.ssm_conv1d, base, &mut bounds)?;
            rebase_span(&mut g.ssm_norm, base, &mut bounds)?;
            rebase_span(&mut g.ssm_dt_bias, base, &mut bounds)?;
            rebase_span(&mut g.ssm_a, base, &mut bounds)?;
        }
        LayerMixerLayout::Qsa(q) => {
            rebase_span(&mut q.attn_q, base, &mut bounds)?;
            rebase_span(&mut q.attn_k, base, &mut bounds)?;
            rebase_span(&mut q.attn_v, base, &mut bounds)?;
            rebase_span(&mut q.attn_output, base, &mut bounds)?;
            rebase_span(&mut q.attn_q_norm, base, &mut bounds)?;
            rebase_span(&mut q.attn_k_norm, base, &mut bounds)?;
            rebase_span(&mut q.idx_q_proj, base, &mut bounds)?;
            rebase_span(&mut q.idx_k_proj, base, &mut bounds)?;
            rebase_span(&mut q.idx_q_norm, base, &mut bounds)?;
            rebase_span(&mut q.idx_k_norm, base, &mut bounds)?;
        }
    }
    apply_hc_rebase(hc_ffn, base, &mut bounds)?;
    rebase_span(&mut moe.router, base, &mut bounds)?;
    rebase_span(&mut moe.shared_gate_inp, base, &mut bounds)?;
    rebase_span(&mut moe.shared_gate, base, &mut bounds)?;
    rebase_span(&mut moe.shared_up, base, &mut bounds)?;
    rebase_span(&mut moe.shared_down, base, &mut bounds)?;
    Ok(bounds)
}

fn resolve_hc(
    hdr: &StrataGgufHeader,
    prefix: &str,
    geom: &StrataGeometry,
    with_inject: bool,
) -> Result<HcTensorGroup> {
    let hcd = geom.hc_dim();
    let lr = geom.hc_low_rank;
    let norm = find_1d(hdr, &format!("{prefix}norm.weight"), hcd, F32_ONLY)?;
    let down = find_2d(hdr, &format!("{prefix}down.weight"), hcd, lr, BF16_ONLY)?;
    let up = find_2d(hdr, &format!("{prefix}up.weight"), lr, hcd, BF16_ONLY)?;
    let inject = if with_inject {
        Some(find_2d(
            hdr,
            &format!("{prefix}inject.weight"),
            hcd,
            geom.hc_count,
            BF16_ONLY,
        )?)
    } else {
        None
    };
    Ok(HcTensorGroup {
        norm,
        down,
        up,
        inject,
    })
}

/// Resolve and shape-validate every trunk tensor in `model-skeleton.gguf` (`L189.A`).
///
/// # Errors
/// Returns [`Error::Config`], [`Error::InvalidShape`], or [`Error::InvalidDType`] on any missing
/// or malformed tensor.
fn resolve_qsa_group(
    hdr: &StrataGgufHeader,
    prefix: &str,
    geom: &StrataGeometry,
) -> Result<QsaTensorGroup> {
    let h = geom.n_embd;
    let q_dim = geom.n_head * geom.head_dim;
    let kv_dim = geom.n_head_kv * geom.head_dim;
    Ok(QsaTensorGroup {
        attn_q: find_2d(
            hdr,
            &format!("{prefix}attn_q.weight"),
            h,
            2 * q_dim,
            LINEAR_QUANT_OR_BF16,
        )?,
        attn_k: find_2d(
            hdr,
            &format!("{prefix}attn_k.weight"),
            h,
            kv_dim,
            LINEAR_QUANT_OR_BF16,
        )?,
        attn_v: find_2d(
            hdr,
            &format!("{prefix}attn_v.weight"),
            h,
            kv_dim,
            LINEAR_QUANT_OR_BF16,
        )?,
        attn_output: find_2d(
            hdr,
            &format!("{prefix}attn_output.weight"),
            q_dim,
            h,
            LINEAR_QUANT_OR_BF16,
        )?,
        attn_q_norm: find_1d(
            hdr,
            &format!("{prefix}attn_q_norm.weight"),
            geom.head_dim,
            F32_ONLY,
        )?,
        attn_k_norm: find_1d(
            hdr,
            &format!("{prefix}attn_k_norm.weight"),
            geom.head_dim,
            F32_ONLY,
        )?,
        idx_q_proj: find_2d(
            hdr,
            &format!("{prefix}indexer.q_proj.weight"),
            h,
            geom.idx_q_heads * geom.idx_key_dim,
            BF16_ONLY,
        )?,
        idx_k_proj: find_2d(
            hdr,
            &format!("{prefix}indexer.k_proj.weight"),
            h,
            geom.idx_key_dim,
            BF16_ONLY,
        )?,
        idx_q_norm: find_1d(
            hdr,
            &format!("{prefix}indexer.q_norm.weight"),
            geom.idx_key_dim,
            F32_ONLY,
        )?,
        idx_k_norm: find_1d(
            hdr,
            &format!("{prefix}indexer.k_norm.weight"),
            geom.idx_key_dim,
            F32_ONLY,
        )?,
    })
}

fn resolve_gdn_group(
    hdr: &StrataGgufHeader,
    prefix: &str,
    geom: &StrataGeometry,
) -> Result<GdnTensorGroup> {
    let h = geom.n_embd;
    Ok(GdnTensorGroup {
        attn_qkv: find_2d(
            hdr,
            &format!("{prefix}attn_qkv.weight"),
            h,
            geom.ssm_conv_channels,
            LINEAR_QUANT_OR_BF16,
        )?,
        attn_gate: find_2d(
            hdr,
            &format!("{prefix}attn_gate.weight"),
            h,
            geom.ssm_value_dim,
            LINEAR_QUANT_OR_BF16,
        )?,
        ssm_out: find_2d(
            hdr,
            &format!("{prefix}ssm_out.weight"),
            geom.ssm_value_dim,
            h,
            LINEAR_QUANT_OR_BF16,
        )?,
        ssm_alpha: find_2d(
            hdr,
            &format!("{prefix}ssm_alpha.weight"),
            h,
            geom.ssm_v_heads,
            BF16_ONLY,
        )?,
        ssm_beta: find_2d(
            hdr,
            &format!("{prefix}ssm_beta.weight"),
            h,
            geom.ssm_v_heads,
            BF16_ONLY,
        )?,
        ssm_conv1d: find_2d(
            hdr,
            &format!("{prefix}ssm_conv1d.weight"),
            geom.ssm_d_conv,
            geom.ssm_conv_channels,
            F32_ONLY,
        )?,
        ssm_norm: find_1d(
            hdr,
            &format!("{prefix}ssm_norm.weight"),
            geom.ssm_state_size,
            F32_ONLY,
        )?,
        ssm_dt_bias: find_1d(
            hdr,
            &format!("{prefix}ssm_dt.bias"),
            geom.ssm_v_heads,
            F32_ONLY,
        )?,
        ssm_a: find_1d(hdr, &format!("{prefix}ssm_a"), geom.ssm_v_heads, F32_ONLY)?,
    })
}

/// Resolve and shape-validate every trunk tensor in `model-skeleton.gguf` (`L189.A`).
///
/// # Errors
/// Returns [`Error::Config`], [`Error::InvalidShape`], or [`Error::InvalidDType`] if any required
/// tensor is missing or has an unexpected shape or dtype.
pub fn resolve_trunk_layout(hdr: &StrataGgufHeader, geom: &StrataGeometry) -> Result<TrunkLayout> {
    resolve_trunk_layout_for_shard(hdr, geom, 0..geom.n_layers, true)
}

/// Resolve and shape-validate trunk tensors for a layer-scoped shard `[layer_range.start..layer_range.end)`.
///
/// Preserves `layers.len() == geom.n_layers` with canonical `gdn_ordinal` / `qsa_ordinal` matching
/// the unsliced model. Layers outside `layer_range` receive zero-length placeholder [`LayerLayout`]s
/// (`span_bytes == 0`), and when `include_head_io` is `false`, `token_embd`, `output_weight`, and
/// `output_hc` receive zero-length placeholders (`byte_len == 0`).
///
/// # Errors
/// Returns [`Error::Config`], [`Error::InvalidShape`], or [`Error::InvalidDType`] if `layer_range`
/// is out of bounds or any retained tensor is missing or malformed.
pub fn resolve_trunk_layout_for_shard(
    hdr: &StrataGgufHeader,
    geom: &StrataGeometry,
    layer_range: Range<usize>,
    include_head_io: bool,
) -> Result<TrunkLayout> {
    let n_layers = geom.n_layers;
    if layer_range.start > layer_range.end || layer_range.end > n_layers {
        return Err(Error::Config(format!(
            "invalid Strata shard layer_range {layer_range:?} for n_layers={n_layers}"
        )));
    }
    let h = geom.n_embd;
    let hcd = geom.hc_dim();
    let (token_embd, output_weight, output_hc, output_hc_start, output_hc_bytes) =
        if include_head_io {
            let emb = find_2d(
                hdr,
                "token_embd.weight",
                h,
                geom.n_vocab,
                LINEAR_QUANT_OR_BF16,
            )?;
            let out_w = find_2d(hdr, "output.weight", h, geom.n_vocab, LINEAR_QUANT_OR_BF16)?;
            let mut out_hc = resolve_hc(hdr, "output_hc_", geom, false)?;
            let mut hc_bounds = (u64::MAX, 0u64);
            apply_hc_rebase(&mut out_hc, 0, &mut hc_bounds)?;
            let hc_start = hc_bounds.0;
            let hc_bytes = usize::try_from(hc_bounds.1 - hc_bounds.0)
                .map_err(|_e| Error::InvalidShape("output_hc span overflows usize".to_owned()))?;
            apply_hc_rebase(&mut out_hc, hc_start, &mut hc_bounds)?;
            (emb, out_w, out_hc, hc_start, hc_bytes)
        } else {
            (
                TensorSpan::zero(),
                TensorSpan::zero(),
                HcTensorGroup::zero(false),
                0,
                0,
            )
        };

    let mut layers = Vec::with_capacity(geom.n_layers);
    let mut max_layer_span_bytes = 0usize;
    let mut max_packed_layer_bytes = 0usize;
    let mut gdn_ord = 0usize;
    let mut qsa_ord = 0usize;

    for l in 0..geom.n_layers {
        if !layer_range.contains(&l) {
            let (gdn_ordinal, qsa_ordinal, mixer) = if geom.is_qsa_layer(l) {
                let ord = qsa_ord;
                qsa_ord += 1;
                (
                    None,
                    Some(ord),
                    LayerMixerLayout::Qsa(QsaTensorGroup::zero()),
                )
            } else {
                let ord = gdn_ord;
                gdn_ord += 1;
                (
                    Some(ord),
                    None,
                    LayerMixerLayout::Gdn(GdnTensorGroup::zero()),
                )
            };
            layers.push(LayerLayout {
                index: l,
                gdn_ordinal,
                qsa_ordinal,
                span_start: 0,
                span_bytes: 0,
                packed_bytes: 0,
                extents: Vec::new(),
                ple: None,
                hc_attn: HcTensorGroup::zero(true),
                mixer,
                hc_ffn: HcTensorGroup::zero(true),
                moe: MoeSharedTensorGroup::zero(),
            });
            continue;
        }
        let p = format!("blk.{l}.");
        let mut ple = if geom.is_ple_layer(l) {
            Some(PleTensorGroup {
                key: find_2d(
                    hdr,
                    &format!("{p}ple_key.weight"),
                    h,
                    hcd,
                    LINEAR_QUANT_OR_BF16,
                )?,
                value: find_2d(
                    hdr,
                    &format!("{p}ple_value.weight"),
                    h,
                    h,
                    LINEAR_QUANT_OR_BF16,
                )?,
                norm_key: find_1d(hdr, &format!("{p}ple_norm_key.weight"), hcd, F32_ONLY)?,
                norm_query: find_1d(hdr, &format!("{p}ple_norm_query.weight"), hcd, F32_ONLY)?,
                norm_conv: find_1d(hdr, &format!("{p}ple_norm_conv.weight"), hcd, F32_ONLY)?,
                conv1d: find_2d(
                    hdr,
                    &format!("{p}ple_conv1d.weight"),
                    geom.ple.conv_kernel,
                    hcd,
                    F16_OR_F32,
                )?,
            })
        } else {
            None
        };

        let mut hc_attn = resolve_hc(hdr, &format!("{p}hc_attn_"), geom, true)?;
        let mut hc_ffn = resolve_hc(hdr, &format!("{p}hc_ffn_"), geom, true)?;

        let (gdn_ordinal, qsa_ordinal, mut mixer) = if geom.is_qsa_layer(l) {
            let ord = qsa_ord;
            qsa_ord += 1;
            (
                None,
                Some(ord),
                LayerMixerLayout::Qsa(resolve_qsa_group(hdr, &p, geom)?),
            )
        } else {
            let ord = gdn_ord;
            gdn_ord += 1;
            (
                Some(ord),
                None,
                LayerMixerLayout::Gdn(resolve_gdn_group(hdr, &p, geom)?),
            )
        };

        let mut moe = MoeSharedTensorGroup {
            router: find_2d(
                hdr,
                &format!("{p}ffn_gate_inp.weight"),
                h,
                geom.n_expert,
                BF16_ONLY,
            )?,
            shared_gate_inp: find_1d(hdr, &format!("{p}ffn_gate_inp_shexp.weight"), h, BF16_ONLY)?,
            shared_gate: find_2d(
                hdr,
                &format!("{p}ffn_gate_shexp.weight"),
                h,
                geom.n_ff_shared,
                LINEAR_QUANT_OR_BF16,
            )?,
            shared_up: find_2d(
                hdr,
                &format!("{p}ffn_up_shexp.weight"),
                h,
                geom.n_ff_shared,
                LINEAR_QUANT_OR_BF16,
            )?,
            shared_down: find_2d(
                hdr,
                &format!("{p}ffn_down_shexp.weight"),
                geom.n_ff_shared,
                h,
                LINEAR_QUANT_OR_BF16,
            )?,
        };

        let (lo, hi) =
            apply_layer_rebase(&mut ple, &mut hc_attn, &mut mixer, &mut hc_ffn, &mut moe, 0)?;
        let span_bytes = usize::try_from(hi - lo)
            .map_err(|_e| Error::InvalidShape(format!("layer {l} span overflows usize")))?;
        let _rebased = apply_layer_rebase(
            &mut ple,
            &mut hc_attn,
            &mut mixer,
            &mut hc_ffn,
            &mut moe,
            lo,
        )?;
        let (extents, packed_bytes) =
            build_packed_layer_extents(&mut ple, &mut hc_attn, &mut mixer, &mut hc_ffn, &mut moe)?;
        max_layer_span_bytes = max_layer_span_bytes.max(span_bytes);
        max_packed_layer_bytes = max_packed_layer_bytes.max(packed_bytes);

        layers.push(LayerLayout {
            index: l,
            gdn_ordinal,
            qsa_ordinal,
            span_start: lo,
            span_bytes,
            packed_bytes,
            extents,
            ple,
            hc_attn,
            mixer,
            hc_ffn,
            moe,
        });
    }

    Ok(TrunkLayout {
        token_embd,
        output_weight,
        output_hc,
        output_hc_start,
        output_hc_bytes,
        max_layer_span_bytes,
        max_packed_layer_bytes,
        layers,
    })
}

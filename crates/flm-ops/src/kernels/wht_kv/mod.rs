//! Orthogonal Walsh-Hadamard rotated Gaussian KV cache (`WHT-KV4`) & `WHT-2bit` page-sketch kernels (`Track L197`).
//!
//! Provides uniform-aligned push-constant parameter structs, cached WGSL/SPIR-V kernel compilers,
//! GPU recorders and synchronous dispatchers, and exact CPU reference implementations for:
//! - [`ID_WHT_KV_PACK`]: fused forward FWHT + 1-step LSQ `WHT-KV4` packing + optional `WHT-2bit` sketch emission.
//! - [`ID_GQA_DECODE_WHT_KV4`]: zero-per-token-WHT GQA decode (dense, sparse paged, centroids, sink, indirect).
//! - [`ID_MLA_DECODE_WHT_KV4`]: zero-per-token-WHT split-precision absorbed MLA decode (`F32` and `Q4` `kv_b_proj`).
//! - [`ID_WHT_PAGE_SCORE`]: training-free `WHT-2bit` far-page max-dot scorer.
//! - [`ID_WHT_PAGE_TOPK`]: deterministic ascending Top-K far-page selector.

#![forbid(unsafe_code)]

mod cpu_ref;
mod dispatch;

use bytemuck::{Pod, Zeroable};
pub use cpu_ref::{
    GqaWhtKv4CpuInputs, MlaKvBWeightsRef, MlaWhtKv4CpuInputs, gqa_decode_wht_kv4_cpu,
    mla_decode_wht_kv4_cpu, mla_wht_kv4_token_words, pack_mla_wht_kv4_token_cpu, wht_kv_pack_cpu,
    wht_page_score_cpu, wht_page_topk_cpu,
};
pub use dispatch::{
    GqaWhtKv4Bindings, MlaKvBBindings, MlaWhtKv4Bindings, WhtKvPackBindings,
    get_or_compile_gqa_wht_kv4_kernel, get_or_compile_mla_wht_kv4_kernel,
    get_or_compile_wht_kv_pack_kernel, get_or_compile_wht_page_score_kernel,
    get_or_compile_wht_page_topk_kernel, gqa_decode_wht_kv4_gpu, mla_decode_wht_kv4_gpu,
    record_gqa_decode_wht_kv4, record_mla_decode_wht_kv4, record_wht_kv_pack,
    record_wht_page_score, record_wht_page_topk, select_gpu_wht_block, wht_kv_pack_gpu,
    wht_page_score_gpu, wht_page_topk_gpu,
};
use flm_common::{Error, Result};
use flm_quant::wht_kv::{PageCentroid, centroid_bf16_words};
use gpu_compute::{kernel::KernelId, layout::ShaderType};

/// Kernel identifier for `wht_kv_pack.tmpl.wgsl`.
pub const ID_WHT_KV_PACK: KernelId = KernelId::new("wht_kv_pack");

/// Entry point name for [`ID_WHT_KV_PACK`].
pub const WHT_KV_PACK_ENTRY: &str = "wht_kv_pack_kernel";

/// Kernel identifier for GQA decode over `WHT-KV4` caches (`wht_kv_attn.tmpl.wgsl`).
pub const ID_GQA_DECODE_WHT_KV4: KernelId = KernelId::new("gqa_decode_wht_kv4");

/// Entry point name for [`ID_GQA_DECODE_WHT_KV4`].
pub const GQA_DECODE_WHT_KV4_ENTRY: &str = "gqa_decode_wht_kv4_kernel";

/// Kernel identifier for absorbed MLA decode over split `WHT-KV4` + `Bf16` RoPE caches (`wht_kv_attn.tmpl.wgsl`).
pub const ID_MLA_DECODE_WHT_KV4: KernelId = KernelId::new("mla_decode_wht_kv4");

/// Entry point name for [`ID_MLA_DECODE_WHT_KV4`].
pub const MLA_DECODE_WHT_KV4_ENTRY: &str = "mla_decode_wht_kv4_kernel";

/// Kernel identifier for `WHT-2bit` far-page max-dot scoring (`wht_page_score.tmpl.wgsl`).
pub const ID_WHT_PAGE_SCORE: KernelId = KernelId::new("wht_page_score");

/// Entry point name for [`ID_WHT_PAGE_SCORE`].
pub const WHT_PAGE_SCORE_ENTRY: &str = "wht_page_score_kernel";

/// Kernel identifier for deterministic Top-K far-page selection (`wht_page_score.tmpl.wgsl`).
pub const ID_WHT_PAGE_TOPK: KernelId = KernelId::new("wht_page_topk");

/// Entry point name for [`ID_WHT_PAGE_TOPK`].
pub const WHT_PAGE_TOPK_ENTRY: &str = "wht_page_topk_kernel";

/// `64`-thread workgroup / `64`-element GPU WHT block size.
pub const WHT_GPU_BLOCK_64: u32 = 64;

/// `128`-thread workgroup / `128`-element GPU WHT block size.
pub const WHT_GPU_BLOCK_128: u32 = 128;

/// Workgroup size for [`ID_WHT_PAGE_TOPK`] (`64` threads).
pub const WHT_PAGE_TOPK_WORKGROUP_SIZE: u32 = 64;

/// Maximum `head_dim` supported by [`ID_GQA_DECODE_WHT_KV4`] (`512`, matching `MAX_GQA_HEAD_DIM`).
pub const GQA_WHT_MAX_HEAD_DIM: usize = 512;

/// Maximum `head_dim` / `kv_lora_rank` supported by [`ID_WHT_PAGE_SCORE`] (`512`).
pub const WHT_PAGE_SCORE_MAX_DIM: usize = 512;

/// Flag bit in `GqaWhtKv4Params::flags` / `MlaWhtKv4Params::flags`: apply per-channel key/latent DC mean `mu`.
pub const WHT_ATTN_FLAG_USE_DC_MEAN: u32 = 1;

/// Flag bit in `GqaWhtKv4Params::flags` / `MlaWhtKv4Params::flags`: fold explicit `sink_logit` into softmax.
pub const WHT_ATTN_FLAG_HAS_SINK: u32 = 2;

/// Flag bit in `GqaWhtKv4Params::flags`: fold per-head learned sinks stored in `dc_mean`
/// (starting at `0` when `!use_dc`, or `num_kv_heads * head_dim` when `use_dc`).
pub const WHT_ATTN_FLAG_HAS_HEAD_SINKS: u32 = 4;

/// Flag bit in `MlaWhtKv4Params::flags`: `kv_b_proj` is bound as packed group-64 affine `Q4` (`wq` + `packed_sb`).
pub const WHT_ATTN_FLAG_USE_Q4_KVB: u32 = 4;

/// Flag bit in `WhtPageScoreParams::flags`: `in_q` is already WHT-rotated (`q_rot = R q`).
pub const WHT_PAGE_FLAG_Q_PREROTATED: u32 = 1;

/// Sentinel stored in trailing `selected_pages` slots when `top_k > active_far_pages`.
pub const WHT_INVALID_PAGE_INDEX: u32 = u32::MAX;

/// Mask isolating the low 24-bit sliding window length in `sliding_window`.
pub const WHT_SLIDING_WINDOW_MASK: u32 = 0x00FF_FFFF;

/// Negative-infinity sentinel used for empty far pages in `wht_page_score`.
pub const WHT_PAGE_SCORE_NEG_INF: f32 = -1.0e30;

/// Softcap pre-tanh clamp magnitude matching `gqa_core.tmpl.wgsl` (`10.0`).
pub const WHT_SOFTCAP_CLAMP: f32 = 10.0;

/// Uniform-aligned push constants for [`ID_WHT_KV_PACK`] (`32` bytes = `2 × 16 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable, ShaderType)]
pub struct WhtKvPackParams {
    /// Number of input token rows in `in_f32`.
    pub num_tokens: u32,
    /// Scalar `f32` elements per input token row (must be a multiple of `wht_block`).
    pub row_dim: u32,
    /// Destination `u32` word offset of slot `0` in `out_kv4_words`.
    pub kv4_base_word_offset: u32,
    /// Destination `u32` word stride between consecutive token slots in `out_kv4_words`.
    pub kv4_words_per_token: u32,
    /// Destination `u32` word offset of slot `0` in `out_sketch_words`.
    pub sketch_base_word_offset: u32,
    /// Destination `u32` word stride between consecutive token slots in `out_sketch_words` (`0` when sketch disabled).
    pub sketch_words_per_token: u32,
    /// Optional ring/linear capacity in tokens (`0` = unclamped linear indexing).
    pub cap_tokens: u32,
    /// Length of the `dc_mean` vector in elements (`0` when DC-mean subtraction is disabled).
    pub dc_mean_dim: u32,
}

/// Uniform-aligned push constants for [`ID_GQA_DECODE_WHT_KV4`] (`64` bytes = `4 × 16 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, ShaderType)]
pub struct GqaWhtKv4Params {
    /// Active sequence length in tokens (overridden by `step_words[1]` when `indirect_pos == true`).
    pub seq_len: u32,
    /// Total query attention heads.
    pub num_heads: u32,
    /// Total key/value heads (must divide `num_heads`).
    pub num_kv_heads: u32,
    /// Per-head dimension (`64`, `128`, or `256`).
    pub head_dim: u32,
    /// Softmax attention scale (`1 / sqrt(head_dim)` or YaRN-adjusted scale).
    pub scale: f32,
    /// Optional logit softcap (`<= 0.0` disables softcapping).
    pub softcap: f32,
    /// Optional sliding window length (`0` disables windowing).
    pub sliding_window: u32,
    /// Bitmask of [`WHT_ATTN_FLAG_USE_DC_MEAN`] and [`WHT_ATTN_FLAG_HAS_SINK`].
    pub flags: u32,
    /// Unshifted explicit attention-sink logit (used when `flags & WHT_ATTN_FLAG_HAS_SINK != 0`).
    pub sink_logit: f32,
    /// Optional ring/linear cache capacity in tokens (`0` = unclamped).
    pub cap_tokens: u32,
    /// Pinned prefix anchor token count (`SPARSE_PAGED` mode).
    pub anchor_tokens: u32,
    /// Trailing dense recent window token count (`SPARSE_PAGED` mode).
    pub recent_window: u32,
    /// Tokens per sparse far page (`0` when `SPARSE_PAGED` is disabled).
    pub page_tokens: u32,
    /// Number of selected page entries per KV head in `selected_pages`.
    pub num_selected_pages: u32,
    /// Stride in `u32` elements between consecutive KV heads in `selected_pages`.
    pub selected_pages_stride: u32,
    /// Number of far pages populated in `page_centroids` (`0` when centroids are disabled).
    pub num_far_pages: u32,
}

/// Uniform-aligned push constants for [`ID_MLA_DECODE_WHT_KV4`] (`64` bytes = `4 × 16 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, ShaderType)]
pub struct MlaWhtKv4Params {
    /// Active sequence length in tokens (overridden by `step_words[1]` when `indirect_pos == true`).
    pub seq_len: u32,
    /// Number of query attention heads.
    pub num_heads: u32,
    /// Per-head non-rotary query projection dimension (`qk_nope_head_dim`).
    pub qk_nope_dim: u32,
    /// Per-head output value dimension (`v_head_dim`).
    pub v_head_dim: u32,
    /// Softmax attention scale.
    pub scale: f32,
    /// Optional logit softcap (`<= 0.0` disables softcapping).
    pub softcap: f32,
    /// Optional sliding window length (`0` disables windowing).
    pub sliding_window: u32,
    /// Bitmask of [`WHT_ATTN_FLAG_USE_DC_MEAN`], [`WHT_ATTN_FLAG_HAS_SINK`], and [`WHT_ATTN_FLAG_USE_Q4_KVB`].
    pub flags: u32,
    /// Unshifted explicit attention-sink logit (when [`WHT_ATTN_FLAG_HAS_SINK`] is set).
    pub sink_logit: f32,
    /// Optional ring/linear cache capacity in tokens (`0` = unclamped).
    pub cap_tokens: u32,
    /// Pinned prefix anchor token count (`SPARSE_PAGED` mode).
    pub anchor_tokens: u32,
    /// Trailing dense recent window token count (`SPARSE_PAGED` mode).
    pub recent_window: u32,
    /// Tokens per sparse far page (`0` when `SPARSE_PAGED` is disabled).
    pub page_tokens: u32,
    /// Number of selected page entries in `selected_pages`.
    pub num_selected_pages: u32,
    /// Stride in `u32` elements in `selected_pages`.
    pub selected_pages_stride: u32,
    /// Explicit zero padding maintaining 16-byte uniform struct alignment.
    pub pad0: u32,
}

/// Uniform-aligned push constants for [`ID_WHT_PAGE_SCORE`] (`48` bytes = `3 × 16 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable, ShaderType)]
pub struct WhtPageScoreParams {
    /// Active sequence length in tokens (overridden by `step_words[1]` when `indirect_pos == true`).
    pub seq_len: u32,
    /// Total query heads across all KV groups.
    pub num_heads: u32,
    /// Number of KV groups (`num_kv_heads` for GQA, `1` for shared-latent MLA).
    pub num_kv_groups: u32,
    /// Per-head / per-latent dimension (`64`, `128`, `256`, or `512`).
    pub head_dim: u32,
    /// Pinned prefix anchor token count.
    pub anchor_tokens: u32,
    /// Trailing dense recent window token count.
    pub recent_window: u32,
    /// Tokens per far page (`64` or `128`).
    pub page_tokens: u32,
    /// Per-group stride (in `f32` elements) of `out_page_scores`.
    pub score_stride: u32,
    /// Optional ring/linear cache capacity in tokens (`0` = unclamped).
    pub cap_tokens: u32,
    /// Total sketch `u32` words per token across all KV groups.
    pub sketch_words_per_token: u32,
    /// Sketch `u32` words for a single KV group.
    pub sketch_words_per_group: u32,
    /// Bitmask of [`WHT_PAGE_FLAG_Q_PREROTATED`].
    pub flags: u32,
}

/// Uniform-aligned push constants for [`ID_WHT_PAGE_TOPK`] (`32` bytes = `2 × 16 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable, ShaderType)]
pub struct WhtPageTopkParams {
    /// Sequence length in tokens (or direct page count when `page_tokens == 0`).
    pub seq_len: u32,
    /// Number of independent KV groups scored.
    pub num_kv_groups: u32,
    /// Number of top-scoring far pages to select per group.
    pub top_k: u32,
    /// Stride in `f32` elements between groups in `in_page_scores`.
    pub score_stride: u32,
    /// Stride in `u32` elements between groups in `out_selected_pages`.
    pub out_stride: u32,
    /// Pinned prefix anchor tokens (used when `page_tokens > 0`).
    pub anchor_tokens: u32,
    /// Trailing recent window tokens (used when `page_tokens > 0`).
    pub recent_window: u32,
    /// Tokens per far page (`0` = `seq_len` is already the active far-page count).
    pub page_tokens: u32,
}

const _: () = assert!(size_of::<WhtKvPackParams>() == 32);
const _: () = assert!(size_of::<GqaWhtKv4Params>() == 64);
const _: () = assert!(size_of::<MlaWhtKv4Params>() == 64);
const _: () = assert!(size_of::<WhtPageScoreParams>() == 48);
const _: () = assert!(size_of::<WhtPageTopkParams>() == 32);

/// Specialization key for compiling [`ID_WHT_KV_PACK`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WhtKvPackSpec {
    /// WHT block width (`64` or `128`).
    pub wht_block: u32,
    /// Whether `@binding(2)` carries `dc_mean`.
    pub use_dc_mean: bool,
    /// Whether the kernel emits `WHT-2bit` sketch words alongside `WHT-KV4`.
    pub emit_sketch: bool,
    /// Whether the token destination slot is read from device `step_words[0]`.
    pub indirect_pos: bool,
}

/// Specialization key for compiling [`ID_GQA_DECODE_WHT_KV4`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GqaWhtKv4Spec {
    /// WHT block width (`64` or `128`).
    pub wht_block: u32,
    /// Whether to attend over anchor + `selected_pages` + recent window instead of dense history.
    pub sparse_paged: bool,
    /// Whether unselected far pages fold `+ ln(page_len)`-weighted `bf16` centroids.
    pub use_centroids: bool,
    /// Whether active sequence length is read from device `step_words[1]`.
    pub indirect_pos: bool,
}

/// Specialization key for compiling [`ID_MLA_DECODE_WHT_KV4`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MlaWhtKv4Spec {
    /// Shared latent rank (`512`, `256`, or `64`).
    pub kv_lora_rank: u32,
    /// Decoupled RoPE key dimension (`64` or `16`).
    pub qk_rope_dim: u32,
    /// WHT block width (`64` or `128`, must divide `kv_lora_rank`).
    pub wht_block: u32,
    /// Whether to attend over anchor + `selected_pages` + recent window.
    pub sparse_paged: bool,
    /// Whether `kv_b_proj` is stored as packed group-64 affine `Q4` (`wq` + `packed_sb`).
    pub use_q4_kvb: bool,
    /// Whether active sequence length is read from device `step_words[1]`.
    pub indirect_pos: bool,
}

/// Specialization key for compiling [`ID_WHT_PAGE_SCORE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WhtPageScoreSpec {
    /// WHT block width (`64` or `128`).
    pub wht_block: u32,
    /// Whether active sequence length is read from device `step_words[1]`.
    pub indirect_pos: bool,
}

/// Specialization key for compiling [`ID_WHT_PAGE_TOPK`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WhtPageTopkSpec {
    /// Whether active sequence length is read from device `step_words[1]`.
    pub indirect_pos: bool,
}

/// Returns the `u32` word count of one GPU centroid record `[page_len, k_bf16..., v_bf16...]` for `head_dim`.
#[inline]
#[must_use]
pub const fn centroid_record_words(head_dim: usize) -> usize {
    1 + 2 * centroid_bf16_words(head_dim)
}

/// Encodes a [`PageCentroid`] into the flat GPU `page_centroids` word layout `[page_len, k_bf16..., v_bf16...]`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if `out_words` is smaller than `centroid_record_words(centroid.dim)`.
pub fn pack_page_centroid_record(centroid: &PageCentroid, out_words: &mut [u32]) -> Result<()> {
    let bf16_words = centroid_bf16_words(centroid.dim);
    let needed = centroid_record_words(centroid.dim);
    let actual_len = out_words.len();
    let dst = out_words.get_mut(..needed).ok_or_else(|| {
        Error::InvalidShape(format!(
            "page_centroids record too small: got {actual_len}, need {needed}"
        ))
    })?;
    if centroid.k_mean_rot_bf16.len() != bf16_words || centroid.v_mean_rot_bf16.len() != bf16_words
    {
        return Err(Error::InvalidShape(format!(
            "PageCentroid bf16 word count mismatch for dim {}",
            centroid.dim
        )));
    }
    let Some((len_slot, rest)) = dst.split_first_mut() else {
        return Err(Error::InvalidShape(
            "page_centroids record missing page_len slot".to_owned(),
        ));
    };
    let (k_dst, v_dst) = rest.split_at_mut(bf16_words);
    *len_slot = centroid.page_len;
    k_dst.copy_from_slice(&centroid.k_mean_rot_bf16);
    v_dst.copy_from_slice(&centroid.v_mean_rot_bf16);
    Ok(())
}

/// Round-trips an unpacked `[seq_len, kv_lora_rank + qk_rope_dim]` MLA cache slice through
/// split-precision `WHT-KV4` (latent) + `Bf16` (RoPE) for [`crate::kernels::kv_precision::mla_decode_absorbed_kv_cpu`].
///
/// Logs an explicit error and returns an empty vector if `kv_lora_rank` is not divisible by `16`
/// or `WHT-KV4` packing/unpacking fails.
#[must_use]
pub(crate) fn roundtrip_mla_cache_wht_kv4_f32(
    kv_cache: &[f32],
    kv_lora_rank: usize,
    qk_rope_dim: usize,
) -> Vec<f32> {
    let row_stride = kv_lora_rank.saturating_add(qk_rope_dim);
    if row_stride == 0 || kv_cache.is_empty() {
        return Vec::new();
    }
    let Some(block_size) = flm_quant::wht_kv::select_wht_block_size(kv_lora_rank) else {
        tracing::error!(
            kv_lora_rank,
            "roundtrip_mla_cache_wht_kv4_f32 invalid kv_lora_rank: not divisible by 16"
        );
        return Vec::new();
    };
    let word_count = flm_common::wht_kv4_words_for_elements(kv_lora_rank);
    let mut packed = vec![0u32; word_count];
    let mut out = vec![0.0f32; kv_cache.len()];
    for (src_row, dst_row) in kv_cache.chunks(row_stride).zip(out.chunks_mut(row_stride)) {
        let Some(src_lat) = src_row.get(..kv_lora_rank) else {
            break;
        };
        let Some(dst_lat) = dst_row.get_mut(..kv_lora_rank) else {
            break;
        };
        if let Err(err) =
            flm_quant::wht_kv::pack_wht_kv4_row(src_lat, None, block_size, &mut packed)
        {
            tracing::error!(error = %err, kv_lora_rank, "roundtrip_mla_cache_wht_kv4_f32 pack failed");
            return Vec::new();
        }
        if let Err(err) =
            flm_quant::wht_kv::unpack_wht_kv4_row(&packed, None, kv_lora_rank, block_size, dst_lat)
        {
            tracing::error!(error = %err, kv_lora_rank, "roundtrip_mla_cache_wht_kv4_f32 unpack failed");
            return Vec::new();
        }
        if let (Some(src_rope), Some(dst_rope)) =
            (src_row.get(kv_lora_rank..), dst_row.get_mut(kv_lora_rank..))
        {
            for (&v, slot) in src_rope.iter().zip(dst_rope.iter_mut()) {
                *slot = flm_quant::bf16_bits_to_f32(flm_quant::f32_to_bf16_bits(v));
            }
        }
    }
    out
}

/// Evaluates `GQA` decode on unpacked `[seq_len, num_kv_heads * head_dim]` `k`/`v` slices by
/// round-tripping each KV head row through `WHT-KV4` before delegating to `gqa_decode_cpu`.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if `params.head_dim` is not a valid WHT block multiple.
pub(crate) fn gqa_decode_wht_kv4_unpacked_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    params: &crate::kernels::attention_gqa::GqaParams,
    out: &mut [f32],
) -> Result<()> {
    let head_dim = params.head_dim as usize;
    let block_size = flm_quant::wht_kv::select_wht_block_size(head_dim).ok_or_else(|| {
        Error::InvalidShape(format!(
            "WHT-KV4 GQA head_dim {head_dim} is not divisible by 16"
        ))
    })?;
    let word_count = flm_common::wht_kv4_words_for_elements(head_dim);
    let roundtrip = |src: &[f32]| -> Result<Vec<f32>> {
        let mut packed = vec![0u32; word_count];
        let mut dst = vec![0.0f32; src.len()];
        for (sr, dr) in src
            .chunks_exact(head_dim)
            .zip(dst.chunks_exact_mut(head_dim))
        {
            flm_quant::wht_kv::pack_wht_kv4_row(sr, None, block_size, &mut packed)
                .map_err(|err| Error::Compute(format!("WHT-KV4 pack failed: {err}")))?;
            flm_quant::wht_kv::unpack_wht_kv4_row(&packed, None, head_dim, block_size, dr)
                .map_err(|err| Error::Compute(format!("WHT-KV4 unpack failed: {err}")))?;
        }
        Ok(dst)
    };
    let k_q = roundtrip(k)?;
    let v_q = roundtrip(v)?;
    crate::kernels::attention_gqa::gqa_decode_cpu(q, &k_q, &v_q, params, out)
}

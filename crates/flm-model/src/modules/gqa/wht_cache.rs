//! Host and GPU `WHT-KV4` packing and decode helpers for [`super::GqaKvCache`] and [`super::GqaAttention`] (`Track L197`).

#![forbid(unsafe_code)]

use std::{
    mem::size_of,
    sync::{Arc, Mutex, OnceLock, Weak},
};

use flm_common::{Error, Result, wht_kv4_words_for_elements};
use flm_ops::kernels::wht_kv::{
    GqaWhtKv4Params, GqaWhtKv4Spec, WHT_ATTN_FLAG_HAS_HEAD_SINKS, WhtKvPackParams, WhtKvPackSpec,
    get_or_compile_gqa_wht_kv4_kernel, get_or_compile_wht_kv_pack_kernel, select_gpu_wht_block,
};
use flm_quant::wht_kv::{pack_wht_kv4_row, select_wht_block_size, unpack_wht_kv4_row};
use gpu_compute::{Binding, CommandStream, ComputeDevice, DeviceAlloc, Dispatch, TypedBuffer};

use super::record::GqaCacheBindings;
use crate::modules::ComputeResultExt;

struct CachedZeroBuffer {
    device: Weak<dyn ComputeDevice>,
    len: usize,
    buf: Arc<TypedBuffer<f32>>,
}

/// Fetches or allocates a device-resident zero-initialized `f32` buffer of `len.max(1)` elements.
///
/// Used as the bound `dc_mean` storage slot when `WHT_ATTN_FLAG_USE_DC_MEAN` is disabled
/// (and sized strictly to the exact dimension expected by CPU & GPU WHT decode kernels).
///
/// # Errors
///
/// Returns [`Error`] if the cache lock is poisoned or device allocation/write fails.
pub(crate) fn cached_zero_dc_mean_buffer(
    device: &Arc<dyn ComputeDevice>,
    len: usize,
) -> Result<Arc<TypedBuffer<f32>>> {
    static CACHE: OnceLock<Mutex<Vec<CachedZeroBuffer>>> = OnceLock::new();
    let effective_len = len.max(1);
    let mut entries = CACHE
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .map_err(|err| Error::Compute(format!("WHT zero dc_mean cache lock poisoned: {err}")))?;
    entries.retain(|entry| entry.device.strong_count() > 0);
    let dev_weak = Arc::downgrade(device);
    if let Some(hit) = entries
        .iter()
        .find(|entry| Weak::ptr_eq(&entry.device, &dev_weak) && entry.len == effective_len)
    {
        return Ok(Arc::clone(&hit.buf));
    }
    let buf = device.storage::<f32>(effective_len).compute()?;
    let zeros = vec![0.0_f32; effective_len];
    buf.write(&zeros).compute()?;
    let shared = Arc::new(buf);
    entries.push(CachedZeroBuffer {
        device: dev_weak,
        len: effective_len,
        buf: Arc::clone(&shared),
    });
    drop(entries);
    Ok(shared)
}

/// Packs one GQA key or value slice into `f32`-bitcast `WHT-KV4` words using `head_dim`'s WHT block width.
///
/// Rotating with `select_wht_block_size(head_dim)` prevents cross-head mixing when `kv_heads > 1`
/// and `head_dim == 64` (so `kv_dim >= 128` still rotates in `64`-element blocks matching GPU decode).
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] or [`Error::Compute`] if dimensions are incompatible with `WHT-KV4`.
pub fn pack_gqa_wht_kv4_words(values: &[f32], head_dim: usize) -> Result<Vec<f32>> {
    if values.is_empty() {
        return Ok(Vec::new());
    }
    let block_basis = if head_dim > 0 { head_dim } else { values.len() };
    let block_size = select_wht_block_size(block_basis).ok_or_else(|| {
        Error::InvalidShape(format!(
            "WHT-KV4 GQA pack head_dim {block_basis} is not divisible by 16"
        ))
    })?;
    let words_needed = wht_kv4_words_for_elements(values.len());
    let mut packed_u32 = vec![0_u32; words_needed];
    pack_wht_kv4_row(values, None, block_size, &mut packed_u32)
        .map_err(|err| Error::Compute(format!("WHT-KV4 GQA pack failed: {err}")))?;
    Ok(packed_u32.into_iter().map(f32::from_bits).collect())
}

/// Unpacks `f32`-bitcast `WHT-KV4` words into `num_elements` `f32` values using per-token `kv_heads * head_dim` stride.
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] or [`Error::Compute`] if dimensions or word counts mismatch.
pub fn unpack_gqa_wht_kv4_words(
    words: &[f32],
    kv_heads: usize,
    head_dim: usize,
    num_elements: usize,
) -> Result<Vec<f32>> {
    if num_elements == 0 {
        return Ok(Vec::new());
    }
    let block_basis = if head_dim > 0 { head_dim } else { num_elements };
    let block_size = select_wht_block_size(block_basis).ok_or_else(|| {
        Error::InvalidShape(format!(
            "WHT-KV4 GQA unpack head_dim {block_basis} is not divisible by 16"
        ))
    })?;
    let token_stride = kv_heads.saturating_mul(head_dim);
    let raw_u32: Vec<u32> = words.iter().map(|w| w.to_bits()).collect();
    if token_stride > 0 && num_elements.is_multiple_of(token_stride) {
        let num_tokens = num_elements.div_euclid(token_stride);
        let words_per_tok = wht_kv4_words_for_elements(token_stride);
        let mut out = vec![0.0_f32; num_elements];
        for tok in 0..num_tokens {
            let w_start = tok.saturating_mul(words_per_tok);
            let w_end = w_start.saturating_add(words_per_tok);
            let src_words = raw_u32.get(w_start..w_end).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "WHT-KV4 GQA unpack word slice {w_start}..{w_end} out of bounds (len={})",
                    raw_u32.len()
                ))
            })?;
            let e_start = tok.saturating_mul(token_stride);
            let e_end = e_start.saturating_add(token_stride);
            let dst_elems = out.get_mut(e_start..e_end).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "WHT-KV4 GQA unpack dst slice {e_start}..{e_end} out of bounds"
                ))
            })?;
            unpack_wht_kv4_row(src_words, None, token_stride, block_size, dst_elems)
                .map_err(|err| Error::Compute(format!("WHT-KV4 GQA unpack failed: {err}")))?;
        }
        return Ok(out);
    }
    let mut out = vec![0.0_f32; num_elements];
    unpack_wht_kv4_row(&raw_u32, None, num_elements, block_size, &mut out)
        .map_err(|err| Error::Compute(format!("WHT-KV4 GQA unpack failed: {err}")))?;
    Ok(out)
}

/// Packing geometry passed to [`record_gqa_wht_kv4_pack_rows`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct GqaWhtPackGeometry {
    /// Per-head dimension (`64`, `128`, or `256`).
    pub head_dim: usize,
    /// Total elements per token (`num_kv_heads * head_dim`).
    pub kv_dim: usize,
    /// Word offset of the value half inside the unified `kv_cache` buffer.
    pub value_offset_words: usize,
    /// Starting physical token slot index.
    pub start_slot: usize,
    /// Number of consecutive tokens to pack.
    pub num_tokens: usize,
}

/// Records GPU `ID_WHT_KV_PACK` dispatches for both `K` and `V` rows into a `WHT-KV4` GQA cache.
///
/// # Errors
///
/// Returns [`Error`] if `head_dim` is unsupported on GPU, dimensions overflow `u32`, or dispatch fails.
pub(crate) fn record_gqa_wht_kv4_pack_rows(
    cmd: &mut CommandStream,
    src_k: &dyn Binding,
    src_v: &dyn Binding,
    cache: &GqaCacheBindings<'_>,
    geom: GqaWhtPackGeometry,
) -> Result<()> {
    if geom.num_tokens == 0 {
        return Ok(());
    }
    let wht_block = select_gpu_wht_block(geom.head_dim)?;
    let spec = WhtKvPackSpec {
        wht_block,
        use_dc_mean: false,
        emit_sketch: false,
        indirect_pos: false,
    };
    let kernel = get_or_compile_wht_kv_pack_kernel(cmd.device(), spec)?;
    let words_per_tok = wht_kv4_words_for_elements(geom.kv_dim);
    let k_base_word = geom.start_slot.saturating_mul(words_per_tok);
    let v_base_word_unified = geom.value_offset_words.saturating_add(k_base_word);
    let expected_v_offset_bytes =
        u64::try_from(geom.value_offset_words.saturating_mul(size_of::<u32>()))
            .map_err(|err| Error::Config(format!("WHT-KV4 value_offset byte overflow: {err}")))?;
    let use_split_slices = cache.k_slice.offset_bytes() == 0
        && cache.v_slice.offset_bytes() == expected_v_offset_bytes;
    let (k_dst, v_dst, v_base_word): (&dyn Binding, &dyn Binding, usize) = if use_split_slices {
        (cache.k_slice, cache.v_slice, k_base_word)
    } else {
        (cache.kv_cache, cache.kv_cache, v_base_word_unified)
    };
    let num_tokens_u32 = u32::try_from(geom.num_tokens)
        .map_err(|err| Error::Config(format!("WHT-KV4 num_tokens overflow: {err}")))?;
    let row_dim_u32 = u32::try_from(geom.kv_dim)
        .map_err(|err| Error::Config(format!("WHT-KV4 row_dim overflow: {err}")))?;
    let words_per_tok_u32 = u32::try_from(words_per_tok)
        .map_err(|err| Error::Config(format!("WHT-KV4 words_per_token overflow: {err}")))?;
    let blocks_x = row_dim_u32
        .checked_div(wht_block)
        .ok_or_else(|| Error::InvalidShape("WHT-KV4 wht_block must be non-zero".to_owned()))?;
    let grid = Dispatch::xy(blocks_x, num_tokens_u32);
    for (src, dst, base_word) in [(src_k, k_dst, k_base_word), (src_v, v_dst, v_base_word)] {
        let base_word_u32 = u32::try_from(base_word)
            .map_err(|err| Error::Config(format!("WHT-KV4 base_word overflow: {err}")))?;
        let params = WhtKvPackParams {
            num_tokens: num_tokens_u32,
            row_dim: row_dim_u32,
            kv4_base_word_offset: base_word_u32,
            kv4_words_per_token: words_per_tok_u32,
            sketch_base_word_offset: 0,
            sketch_words_per_token: 0,
            cap_tokens: 0,
            dc_mean_dim: 0,
        };
        cmd.dispatch_with(
            kernel.as_ref(),
            grid,
            &[src, dst],
            bytemuck::bytes_of(&params),
        )
        .compute()?;
    }
    cmd.barrier_compute().compute()
}

/// Parameters for [`record_gqa_wht_kv4_decode`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct GqaWhtDecodeConfig {
    /// Active sequence length in tokens.
    pub seq_len: u32,
    /// Query attention head count.
    pub num_heads: u32,
    /// Key/value head count.
    pub num_kv_heads: u32,
    /// Per-head dimension (`64`, `128`, or `256`).
    pub head_dim: u32,
    /// Attention scale (`1 / sqrt(head_dim)` or `YaRN` adjusted).
    pub scale: f32,
    /// Optional logit softcap (`<= 0.0` disables).
    pub softcap: f32,
    /// Optional sliding window length (`0` disables).
    pub sliding_window: u32,
    /// Physical cache token capacity (`0` = unclamped linear).
    pub cap_tokens: u32,
}

/// Records a dense single-token `ID_GQA_DECODE_WHT_KV4` dispatch onto `cmd`.
///
/// # Errors
///
/// Returns [`Error`] if `head_dim` is unsupported on GPU, kernel compilation fails, or dispatch fails.
pub(crate) fn record_gqa_wht_kv4_decode(
    cmd: &mut CommandStream,
    q_buf: &dyn Binding,
    k_slice: &dyn Binding,
    v_slice: &dyn Binding,
    out_attn: &dyn Binding,
    attn_sinks: Option<&dyn Binding>,
    cfg: GqaWhtDecodeConfig,
) -> Result<()> {
    let head_dim_usize = cfg.head_dim as usize;
    let wht_block = select_gpu_wht_block(head_dim_usize)?;
    let spec = GqaWhtKv4Spec {
        wht_block,
        sparse_paged: false,
        use_centroids: false,
        indirect_pos: false,
    };
    let kernel = get_or_compile_gqa_wht_kv4_kernel(cmd.device(), spec)?;
    let kv_dim = (cfg.num_kv_heads as usize).saturating_mul(head_dim_usize);
    let zero_dc_holder = if attn_sinks.is_some() {
        None
    } else {
        Some(cached_zero_dc_mean_buffer(cmd.device(), kv_dim)?)
    };
    let dc_binding: &dyn Binding = match (attn_sinks, zero_dc_holder.as_ref()) {
        (Some(sinks), _) => sinks,
        (None, Some(z)) => z.as_ref(),
        (None, None) => {
            return Err(Error::Compute(
                "WHT-KV4 GQA decode missing dc_mean/sinks binding".to_owned(),
            ));
        }
    };
    let flags = if attn_sinks.is_some() {
        WHT_ATTN_FLAG_HAS_HEAD_SINKS
    } else {
        0
    };
    let params = GqaWhtKv4Params {
        seq_len: cfg.seq_len,
        num_heads: cfg.num_heads,
        num_kv_heads: cfg.num_kv_heads,
        head_dim: cfg.head_dim,
        scale: cfg.scale,
        softcap: cfg.softcap,
        sliding_window: cfg.sliding_window,
        flags,
        sink_logit: 0.0,
        cap_tokens: cfg.cap_tokens,
        anchor_tokens: 0,
        recent_window: 0,
        page_tokens: 0,
        num_selected_pages: 0,
        selected_pages_stride: 0,
        num_far_pages: 0,
    };
    cmd.dispatch_with(
        kernel.as_ref(),
        Dispatch::linear(cfg.num_heads),
        &[q_buf, k_slice, v_slice, dc_binding, out_attn],
        bytemuck::bytes_of(&params),
    )
    .compute()
}

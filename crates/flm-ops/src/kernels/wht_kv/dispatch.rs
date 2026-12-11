//! Cached per-device kernel compilers and GPU dispatchers for `WHT-KV4` & `WHT-2bit` page scoring (`Track L197`).

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_common::{Error, Result};
use gpu_compute::{
    Binding, ComputeDevice,
    buffer::BufferRef,
    dispatch::Dispatch,
    kernel::{ComputeKernel, KernelId},
    recorder::CommandRecorder,
};

use super::{
    GQA_DECODE_WHT_KV4_ENTRY, GqaWhtKv4Params, GqaWhtKv4Spec, ID_GQA_DECODE_WHT_KV4,
    ID_MLA_DECODE_WHT_KV4, ID_WHT_KV_PACK, ID_WHT_PAGE_SCORE, ID_WHT_PAGE_TOPK,
    MLA_DECODE_WHT_KV4_ENTRY, MlaWhtKv4Params, MlaWhtKv4Spec, WHT_ATTN_FLAG_USE_Q4_KVB,
    WHT_GPU_BLOCK_64, WHT_GPU_BLOCK_128, WHT_KV_PACK_ENTRY, WHT_PAGE_SCORE_ENTRY,
    WHT_PAGE_TOPK_ENTRY, WHT_PAGE_TOPK_WORKGROUP_SIZE, WhtKvPackParams, WhtKvPackSpec,
    WhtPageScoreParams, WhtPageScoreSpec, WhtPageTopkParams, WhtPageTopkSpec,
};
use crate::kernels::{device_error, dispatch_kernel_sync};

/// Selects the optimal GPU WHT block size (`128` when `dim % 128 == 0`, `64` when `dim % 64 == 0`).
///
/// # Errors
///
/// Returns [`Error::InvalidShape`] if `dim == 0` or `dim` is not a multiple of `64`.
pub fn select_gpu_wht_block(dim: usize) -> Result<u32> {
    if dim == 0 {
        return Err(Error::InvalidShape(
            "WHT GPU dimension must be non-zero".to_owned(),
        ));
    }
    if dim.is_multiple_of(WHT_GPU_BLOCK_128 as usize) {
        Ok(WHT_GPU_BLOCK_128)
    } else if dim.is_multiple_of(WHT_GPU_BLOCK_64 as usize) {
        Ok(WHT_GPU_BLOCK_64)
    } else {
        Err(Error::InvalidShape(format!(
            "WHT GPU dimension {dim} must be a multiple of 64 or 128"
        )))
    }
}

fn validate_gpu_wht_block(wht_block: u32) -> Result<()> {
    if wht_block == WHT_GPU_BLOCK_64 || wht_block == WHT_GPU_BLOCK_128 {
        Ok(())
    } else {
        Err(Error::InvalidArgument(format!(
            "unsupported GPU WHT_BLOCK {wht_block}: expected 64 or 128"
        )))
    }
}

/// Minimum hardware subgroup width for subgroup-shuffled FWHT/reductions (`16` = Mali `SG16` / `Wave32` / `Wave64`).
const MIN_WHT_SUBGROUP_SIZE: u32 = 16;

fn device_supports_wht_subgroups(device: &dyn ComputeDevice) -> bool {
    let caps = device.caps();
    caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && caps.effective_subgroup_size() >= MIN_WHT_SUBGROUP_SIZE
}

fn compile_cached<K: Copy + Eq>(
    cache: &'static OnceLock<Mutex<Vec<CachedEntry<K>>>>,
    device: &Arc<dyn ComputeDevice>,
    key: K,
    id: KernelId,
    entry_point: &'static str,
    build_tpl: impl FnOnce(bool) -> wgsl_tmpl::Template,
) -> Result<Arc<dyn ComputeKernel>> {
    let mut entries = cache
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .map_err(|err| Error::Compute(format!("{id} kernel cache lock poisoned: {err}")))?;
    entries.retain(|e| e.device.strong_count() > 0 && e.kernel.strong_count() > 0);
    let dev_weak = Arc::downgrade(device);
    if let Some(hit) = entries
        .iter()
        .find(|e| Weak::ptr_eq(&e.device, &dev_weak) && e.key == key)
        .and_then(|e| e.kernel.upgrade())
    {
        return Ok(hit);
    }
    let subgroup = device_supports_wht_subgroups(device.as_ref());
    let tpl = build_tpl(subgroup);
    let spec = crate::embedded_spirv::resolve_kernel_spec(
        device.as_ref(),
        id,
        entry_point,
        Some(&tpl),
        None,
    );
    let kernel = device
        .compile(&spec)
        .map_err(|err| match device_error(&err) {
            Error::Compute(reason) => Error::Compute(format!("compile {id} failed: {reason}")),
            other => other,
        })?;
    entries.push(CachedEntry {
        device: dev_weak,
        key,
        kernel: Arc::downgrade(&kernel),
    });
    drop(entries);
    Ok(kernel)
}

struct CachedEntry<K> {
    device: Weak<dyn ComputeDevice>,
    key: K,
    kernel: Weak<dyn ComputeKernel>,
}

/// Fetches or compiles [`ID_WHT_KV_PACK`] for `(device, spec)` with automatic `Weak` cleanup.
///
/// # Errors
///
/// Returns [`Error`] if `spec.wht_block` is invalid or compilation fails.
pub fn get_or_compile_wht_kv_pack_kernel(
    device: &Arc<dyn ComputeDevice>,
    spec: WhtKvPackSpec,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedEntry<WhtKvPackSpec>>>> = OnceLock::new();
    validate_gpu_wht_block(spec.wht_block)?;
    compile_cached(
        &CACHE,
        device,
        spec,
        ID_WHT_KV_PACK,
        WHT_KV_PACK_ENTRY,
        |subgroup| {
            crate::shader::wht_kv_pack::Params::builder()
                .workgroup_size(spec.wht_block)
                .wht_block(spec.wht_block)
                .subgroup(subgroup)
                .use_dc_mean(spec.use_dc_mean)
                .emit_sketch(spec.emit_sketch)
                .indirect_pos(spec.indirect_pos)
                .build()
                .template()
        },
    )
}

/// Fetches or compiles [`ID_GQA_DECODE_WHT_KV4`] for `(device, spec)` with automatic `Weak` cleanup.
///
/// # Errors
///
/// Returns [`Error`] if `spec` is invalid (`use_centroids` without `sparse_paged`, bad `wht_block`) or compilation fails.
pub fn get_or_compile_gqa_wht_kv4_kernel(
    device: &Arc<dyn ComputeDevice>,
    spec: GqaWhtKv4Spec,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedEntry<GqaWhtKv4Spec>>>> = OnceLock::new();
    validate_gpu_wht_block(spec.wht_block)?;
    if spec.use_centroids && !spec.sparse_paged {
        return Err(Error::InvalidArgument(
            "GqaWhtKv4Spec::use_centroids requires sparse_paged == true".to_owned(),
        ));
    }
    compile_cached(
        &CACHE,
        device,
        spec,
        ID_GQA_DECODE_WHT_KV4,
        GQA_DECODE_WHT_KV4_ENTRY,
        |subgroup| {
            crate::shader::wht_kv_attn::Params::builder()
                .workgroup_size(spec.wht_block)
                .wht_block(spec.wht_block)
                .subgroup(subgroup)
                .is_mla(false)
                .sparse_paged(spec.sparse_paged)
                .use_centroids(spec.use_centroids)
                .use_q4_kvb(false)
                .indirect_pos(spec.indirect_pos)
                .build()
                .template()
        },
    )
}

/// Fetches or compiles [`ID_MLA_DECODE_WHT_KV4`] for `(device, spec)` with automatic `Weak` cleanup.
///
/// # Errors
///
/// Returns [`Error`] if `spec` dimensions are invalid or compilation fails.
pub fn get_or_compile_mla_wht_kv4_kernel(
    device: &Arc<dyn ComputeDevice>,
    spec: MlaWhtKv4Spec,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedEntry<MlaWhtKv4Spec>>>> = OnceLock::new();
    validate_gpu_wht_block(spec.wht_block)?;
    if spec.kv_lora_rank == 0
        || !spec.kv_lora_rank.is_multiple_of(spec.wht_block)
        || spec.kv_lora_rank > spec.wht_block * 4
        || spec.qk_rope_dim == 0
    {
        return Err(Error::InvalidArgument(format!(
            "unsupported MlaWhtKv4Spec: kv_lora_rank={}, qk_rope_dim={}, wht_block={}",
            spec.kv_lora_rank, spec.qk_rope_dim, spec.wht_block
        )));
    }
    compile_cached(
        &CACHE,
        device,
        spec,
        ID_MLA_DECODE_WHT_KV4,
        MLA_DECODE_WHT_KV4_ENTRY,
        |subgroup| {
            crate::shader::wht_kv_attn::Params::builder()
                .workgroup_size(spec.wht_block)
                .wht_block(spec.wht_block)
                .subgroup(subgroup)
                .is_mla(true)
                .sparse_paged(spec.sparse_paged)
                .use_centroids(false)
                .use_q4_kvb(spec.use_q4_kvb)
                .indirect_pos(spec.indirect_pos)
                .kv_lora_rank(spec.kv_lora_rank)
                .qk_rope_dim(spec.qk_rope_dim)
                .build()
                .template()
        },
    )
}

/// Fetches or compiles [`ID_WHT_PAGE_SCORE`] for `(device, spec)` with automatic `Weak` cleanup.
///
/// # Errors
///
/// Returns [`Error`] if `spec.wht_block` is invalid or compilation fails.
pub fn get_or_compile_wht_page_score_kernel(
    device: &Arc<dyn ComputeDevice>,
    spec: WhtPageScoreSpec,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedEntry<WhtPageScoreSpec>>>> = OnceLock::new();
    validate_gpu_wht_block(spec.wht_block)?;
    compile_cached(
        &CACHE,
        device,
        spec,
        ID_WHT_PAGE_SCORE,
        WHT_PAGE_SCORE_ENTRY,
        |subgroup| {
            crate::shader::wht_page_score::Params::builder()
                .workgroup_size(spec.wht_block)
                .wht_block(spec.wht_block)
                .subgroup(subgroup)
                .is_topk(false)
                .indirect_pos(spec.indirect_pos)
                .build()
                .template()
        },
    )
}

/// Fetches or compiles [`ID_WHT_PAGE_TOPK`] for `(device, spec)` with automatic `Weak` cleanup.
///
/// # Errors
///
/// Returns [`Error`] if compilation fails.
pub fn get_or_compile_wht_page_topk_kernel(
    device: &Arc<dyn ComputeDevice>,
    spec: WhtPageTopkSpec,
) -> Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedEntry<WhtPageTopkSpec>>>> = OnceLock::new();
    compile_cached(
        &CACHE,
        device,
        spec,
        ID_WHT_PAGE_TOPK,
        WHT_PAGE_TOPK_ENTRY,
        |subgroup| {
            crate::shader::wht_page_score::Params::builder()
                .workgroup_size(WHT_PAGE_TOPK_WORKGROUP_SIZE)
                .wht_block(WHT_GPU_BLOCK_128)
                .subgroup(subgroup)
                .is_topk(true)
                .indirect_pos(spec.indirect_pos)
                .build()
                .template()
        },
    )
}

fn binding_to_ref(b: &dyn Binding) -> BufferRef<'_> {
    BufferRef {
        buffer: b.buffer(),
        offset_bytes: b.offset_bytes(),
        len_bytes: b.size_bytes(),
    }
}

/// Buffer bindings for [`record_wht_kv_pack`] and [`wht_kv_pack_gpu`].
pub struct WhtKvPackBindings<'a> {
    /// Source `f32` activations `[num_tokens, row_dim]`.
    pub in_f32: &'a dyn Binding,
    /// Destination packed `WHT-KV4` `u32` words.
    pub out_kv4_words: &'a dyn Binding,
    /// Optional per-channel `dc_mean` `f32` buffer.
    pub dc_mean: Option<&'a dyn Binding>,
    /// Optional destination `WHT-2bit` sketch `u32` words.
    pub out_sketch_words: Option<&'a dyn Binding>,
    /// Optional device replay step buffer (`step_words[0] == write_pos`).
    pub step_words: Option<&'a dyn Binding>,
}

impl core::fmt::Debug for WhtKvPackBindings<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WhtKvPackBindings")
            .field("use_dc_mean", &self.dc_mean.is_some())
            .field("emit_sketch", &self.out_sketch_words.is_some())
            .field("indirect_pos", &self.step_words.is_some())
            .finish_non_exhaustive()
    }
}

/// Records a [`ID_WHT_KV_PACK`] dispatch onto `recorder`.
///
/// # Errors
///
/// Returns [`Error`] if `params.row_dim` is not a multiple of `wht_block` or recording fails.
pub fn record_wht_kv_pack(
    recorder: &mut dyn CommandRecorder,
    kernel: &dyn ComputeKernel,
    wht_block: u32,
    bindings: &WhtKvPackBindings<'_>,
    params: &WhtKvPackParams,
) -> Result<()> {
    if params.num_tokens == 0 {
        return Ok(());
    }
    if wht_block == 0 || params.row_dim == 0 || !params.row_dim.is_multiple_of(wht_block) {
        return Err(Error::InvalidShape(format!(
            "record_wht_kv_pack: row_dim {} not divisible by wht_block {wht_block}",
            params.row_dim
        )));
    }
    let mut refs = Vec::with_capacity(5);
    refs.push(binding_to_ref(bindings.in_f32));
    refs.push(binding_to_ref(bindings.out_kv4_words));
    if let Some(dc) = bindings.dc_mean {
        refs.push(binding_to_ref(dc));
    }
    if let Some(sk) = bindings.out_sketch_words {
        refs.push(binding_to_ref(sk));
    }
    if let Some(sw) = bindings.step_words {
        refs.push(binding_to_ref(sw));
    }
    let blocks_x = params.row_dim.checked_div(wht_block).ok_or_else(|| {
        Error::InvalidShape("record_wht_kv_pack: wht_block must be non-zero".to_owned())
    })?;
    let grid = Dispatch::xy(blocks_x, params.num_tokens);
    crate::registry::dispatch_with(recorder, kernel, grid, &refs, params)
        .map_err(|err| device_error(&err))
}

/// Compiles (cached) and synchronously executes [`ID_WHT_KV_PACK`] on `device`.
///
/// # Errors
///
/// Returns [`Error`] if parameter validation, shader compilation, or execution fails.
pub fn wht_kv_pack_gpu(
    device: &Arc<dyn ComputeDevice>,
    wht_block: u32,
    bindings: &WhtKvPackBindings<'_>,
    params: &WhtKvPackParams,
) -> Result<()> {
    if params.num_tokens == 0 {
        return Ok(());
    }
    if wht_block == 0 || params.row_dim == 0 || !params.row_dim.is_multiple_of(wht_block) {
        return Err(Error::InvalidShape(format!(
            "wht_kv_pack_gpu: row_dim {} not divisible by wht_block {wht_block}",
            params.row_dim
        )));
    }
    let spec = WhtKvPackSpec {
        wht_block,
        use_dc_mean: bindings.dc_mean.is_some(),
        emit_sketch: bindings.out_sketch_words.is_some(),
        indirect_pos: bindings.step_words.is_some(),
    };
    let kernel = get_or_compile_wht_kv_pack_kernel(device, spec)?;
    let mut list: Vec<&dyn Binding> = vec![bindings.in_f32, bindings.out_kv4_words];
    if let Some(dc) = bindings.dc_mean {
        list.push(dc);
    }
    if let Some(sk) = bindings.out_sketch_words {
        list.push(sk);
    }
    if let Some(sw) = bindings.step_words {
        list.push(sw);
    }
    let blocks_x = params.row_dim.checked_div(wht_block).ok_or_else(|| {
        Error::InvalidShape("wht_kv_pack_gpu: wht_block must be non-zero".to_owned())
    })?;
    let grid = Dispatch::xy(blocks_x, params.num_tokens);
    dispatch_kernel_sync(device.as_ref(), kernel.as_ref(), grid, &list, params)
}

/// Buffer bindings for [`record_gqa_decode_wht_kv4`] and [`gqa_decode_wht_kv4_gpu`].
pub struct GqaWhtKv4Bindings<'a> {
    /// Query activations `[num_heads, head_dim]`.
    pub in_q: &'a dyn Binding,
    /// Packed `WHT-KV4` key cache words.
    pub in_k_words: &'a dyn Binding,
    /// Packed `WHT-KV4` value cache words.
    pub in_v_words: &'a dyn Binding,
    /// Per-KV-head DC mean buffer `[num_kv_heads, head_dim]`.
    pub dc_mean: &'a dyn Binding,
    /// Output attention buffer `[num_heads, head_dim]`.
    pub out_attn: &'a dyn Binding,
    /// Optional sorted ascending selected far pages buffer.
    pub selected_pages: Option<&'a dyn Binding>,
    /// Optional packed `bf16` page centroids buffer.
    pub page_centroids: Option<&'a dyn Binding>,
    /// Optional device replay step buffer (`step_words[1] == active_seq_len`).
    pub step_words: Option<&'a dyn Binding>,
}

impl core::fmt::Debug for GqaWhtKv4Bindings<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GqaWhtKv4Bindings")
            .field("sparse_paged", &self.selected_pages.is_some())
            .field("use_centroids", &self.page_centroids.is_some())
            .field("indirect_pos", &self.step_words.is_some())
            .finish_non_exhaustive()
    }
}

/// Records a [`ID_GQA_DECODE_WHT_KV4`] dispatch onto `recorder`.
///
/// # Errors
///
/// Returns [`Error`] if binding configuration or recording fails.
pub fn record_gqa_decode_wht_kv4(
    recorder: &mut dyn CommandRecorder,
    kernel: &dyn ComputeKernel,
    bindings: &GqaWhtKv4Bindings<'_>,
    params: &GqaWhtKv4Params,
) -> Result<()> {
    if params.num_heads == 0 {
        return Ok(());
    }
    if bindings.page_centroids.is_some() && bindings.selected_pages.is_none() {
        return Err(Error::InvalidArgument(
            "record_gqa_decode_wht_kv4: page_centroids requires selected_pages".to_owned(),
        ));
    }
    let mut refs = Vec::with_capacity(8);
    refs.push(binding_to_ref(bindings.in_q));
    refs.push(binding_to_ref(bindings.in_k_words));
    refs.push(binding_to_ref(bindings.in_v_words));
    refs.push(binding_to_ref(bindings.dc_mean));
    refs.push(binding_to_ref(bindings.out_attn));
    if let Some(sp) = bindings.selected_pages {
        refs.push(binding_to_ref(sp));
        if let Some(pc) = bindings.page_centroids {
            refs.push(binding_to_ref(pc));
        }
    }
    if let Some(sw) = bindings.step_words {
        refs.push(binding_to_ref(sw));
    }
    let grid = Dispatch::linear(params.num_heads);
    crate::registry::dispatch_with(recorder, kernel, grid, &refs, params)
        .map_err(|err| device_error(&err))
}

/// Compiles (cached) and synchronously executes [`ID_GQA_DECODE_WHT_KV4`] on `device`.
///
/// # Errors
///
/// Returns [`Error`] if parameter validation, compilation, or execution fails.
pub fn gqa_decode_wht_kv4_gpu(
    device: &Arc<dyn ComputeDevice>,
    wht_block: u32,
    bindings: &GqaWhtKv4Bindings<'_>,
    params: &GqaWhtKv4Params,
) -> Result<()> {
    if params.num_heads == 0 {
        return Ok(());
    }
    if bindings.page_centroids.is_some() && bindings.selected_pages.is_none() {
        return Err(Error::InvalidArgument(
            "gqa_decode_wht_kv4_gpu: page_centroids requires selected_pages".to_owned(),
        ));
    }
    let spec = GqaWhtKv4Spec {
        wht_block,
        sparse_paged: bindings.selected_pages.is_some(),
        use_centroids: bindings.page_centroids.is_some(),
        indirect_pos: bindings.step_words.is_some(),
    };
    let kernel = get_or_compile_gqa_wht_kv4_kernel(device, spec)?;
    let mut list: Vec<&dyn Binding> = vec![
        bindings.in_q,
        bindings.in_k_words,
        bindings.in_v_words,
        bindings.dc_mean,
        bindings.out_attn,
    ];
    if let Some(sp) = bindings.selected_pages {
        list.push(sp);
        if let Some(pc) = bindings.page_centroids {
            list.push(pc);
        }
    }
    if let Some(sw) = bindings.step_words {
        list.push(sw);
    }
    let grid = Dispatch::linear(params.num_heads);
    dispatch_kernel_sync(device.as_ref(), kernel.as_ref(), grid, &list, params)
}

/// Borrowed GPU buffer bindings for MLA `kv_b_proj` (`F32` or packed `Q4`).
#[derive(Clone, Copy)]
pub enum MlaKvBBindings<'a> {
    /// Unquantized `f32` `kv_b_proj` buffer.
    F32(&'a dyn Binding),
    /// Packed group-64 affine `Q4` weight words and packed `bf16` `(scale, bias)` words.
    Q4 {
        /// Packed 4-bit nibbles `kv_b_wq`.
        wq: &'a dyn Binding,
        /// Packed `(scale_bf16, bias_bf16)` `kv_b_packed_sb`.
        packed_sb: &'a dyn Binding,
    },
}

impl core::fmt::Debug for MlaKvBBindings<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match *self {
            Self::F32(_) => f.write_str("MlaKvBBindings::F32(..)"),
            Self::Q4 { .. } => f.write_str("MlaKvBBindings::Q4(..)"),
        }
    }
}

/// Buffer bindings for [`record_mla_decode_wht_kv4`] and [`mla_decode_wht_kv4_gpu`].
pub struct MlaWhtKv4Bindings<'a> {
    /// Query activations `[num_heads, qk_nope_dim + qk_rope_dim]`.
    pub in_q: &'a dyn Binding,
    /// Packed split-precision `WHT-KV4` latent + `Bf16` RoPE buffer.
    pub kv_latent_words: &'a dyn Binding,
    /// Latent DC mean buffer `[kv_lora_rank]`.
    pub dc_mean: &'a dyn Binding,
    /// Up-projection weights (`F32` or packed `Q4`).
    pub kv_b: MlaKvBBindings<'a>,
    /// Output attention buffer `[num_heads, v_head_dim]`.
    pub out_attn: &'a dyn Binding,
    /// Optional sorted ascending selected far pages buffer.
    pub selected_pages: Option<&'a dyn Binding>,
    /// Optional device replay step buffer (`step_words[1] == active_seq_len`).
    pub step_words: Option<&'a dyn Binding>,
}

impl core::fmt::Debug for MlaWhtKv4Bindings<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("MlaWhtKv4Bindings")
            .field("kv_b", &self.kv_b)
            .field("sparse_paged", &self.selected_pages.is_some())
            .field("indirect_pos", &self.step_words.is_some())
            .finish_non_exhaustive()
    }
}

/// Records a [`ID_MLA_DECODE_WHT_KV4`] dispatch onto `recorder`.
///
/// # Errors
///
/// Returns [`Error`] if recording fails.
pub fn record_mla_decode_wht_kv4(
    recorder: &mut dyn CommandRecorder,
    kernel: &dyn ComputeKernel,
    bindings: &MlaWhtKv4Bindings<'_>,
    params: &MlaWhtKv4Params,
) -> Result<()> {
    if params.num_heads == 0 {
        return Ok(());
    }
    let mut effective_params = *params;
    let mut refs = Vec::with_capacity(8);
    refs.push(binding_to_ref(bindings.in_q));
    refs.push(binding_to_ref(bindings.kv_latent_words));
    refs.push(binding_to_ref(bindings.dc_mean));
    match bindings.kv_b {
        MlaKvBBindings::F32(w) => {
            effective_params.flags &= !WHT_ATTN_FLAG_USE_Q4_KVB;
            refs.push(binding_to_ref(w));
        }
        MlaKvBBindings::Q4 { wq, packed_sb } => {
            effective_params.flags |= WHT_ATTN_FLAG_USE_Q4_KVB;
            refs.push(binding_to_ref(wq));
            refs.push(binding_to_ref(packed_sb));
        }
    }
    refs.push(binding_to_ref(bindings.out_attn));
    if let Some(sp) = bindings.selected_pages {
        refs.push(binding_to_ref(sp));
    }
    if let Some(sw) = bindings.step_words {
        refs.push(binding_to_ref(sw));
    }
    let grid = Dispatch::linear(params.num_heads);
    crate::registry::dispatch_with(recorder, kernel, grid, &refs, &effective_params)
        .map_err(|err| device_error(&err))
}

/// Compiles (cached) and synchronously executes [`ID_MLA_DECODE_WHT_KV4`] on `device`.
///
/// # Errors
///
/// Returns [`Error`] if parameter validation, compilation, or execution fails.
pub fn mla_decode_wht_kv4_gpu(
    device: &Arc<dyn ComputeDevice>,
    kv_lora_rank: u32,
    qk_rope_dim: u32,
    wht_block: u32,
    bindings: &MlaWhtKv4Bindings<'_>,
    params: &MlaWhtKv4Params,
) -> Result<()> {
    if params.num_heads == 0 {
        return Ok(());
    }
    let use_q4_kvb = matches!(bindings.kv_b, MlaKvBBindings::Q4 { .. });
    let spec = MlaWhtKv4Spec {
        kv_lora_rank,
        qk_rope_dim,
        wht_block,
        sparse_paged: bindings.selected_pages.is_some(),
        use_q4_kvb,
        indirect_pos: bindings.step_words.is_some(),
    };
    let kernel = get_or_compile_mla_wht_kv4_kernel(device, spec)?;
    let mut effective_params = *params;
    let mut list: Vec<&dyn Binding> =
        vec![bindings.in_q, bindings.kv_latent_words, bindings.dc_mean];
    match bindings.kv_b {
        MlaKvBBindings::F32(w) => {
            effective_params.flags &= !WHT_ATTN_FLAG_USE_Q4_KVB;
            list.push(w);
        }
        MlaKvBBindings::Q4 { wq, packed_sb } => {
            effective_params.flags |= WHT_ATTN_FLAG_USE_Q4_KVB;
            list.push(wq);
            list.push(packed_sb);
        }
    }
    list.push(bindings.out_attn);
    if let Some(sp) = bindings.selected_pages {
        list.push(sp);
    }
    if let Some(sw) = bindings.step_words {
        list.push(sw);
    }
    let grid = Dispatch::linear(params.num_heads);
    dispatch_kernel_sync(
        device.as_ref(),
        kernel.as_ref(),
        grid,
        &list,
        &effective_params,
    )
}

/// Records a [`ID_WHT_PAGE_SCORE`] dispatch onto `recorder`.
///
/// # Errors
///
/// Returns [`Error`] if recording fails.
pub fn record_wht_page_score(
    recorder: &mut dyn CommandRecorder,
    kernel: &dyn ComputeKernel,
    in_q: &dyn Binding,
    sketch_words: &dyn Binding,
    out_page_scores: &dyn Binding,
    step_words: Option<&dyn Binding>,
    params: &WhtPageScoreParams,
) -> Result<()> {
    if params.score_stride == 0 || params.num_kv_groups == 0 {
        return Ok(());
    }
    let mut refs = Vec::with_capacity(4);
    refs.push(binding_to_ref(in_q));
    refs.push(binding_to_ref(sketch_words));
    refs.push(binding_to_ref(out_page_scores));
    if let Some(sw) = step_words {
        refs.push(binding_to_ref(sw));
    }
    let grid = Dispatch::xy(params.score_stride, params.num_kv_groups);
    crate::registry::dispatch_with(recorder, kernel, grid, &refs, params)
        .map_err(|err| device_error(&err))
}

/// Compiles (cached) and synchronously executes [`ID_WHT_PAGE_SCORE`] on `device`.
///
/// # Errors
///
/// Returns [`Error`] if compilation or execution fails.
pub fn wht_page_score_gpu(
    device: &Arc<dyn ComputeDevice>,
    wht_block: u32,
    in_q: &dyn Binding,
    sketch_words: &dyn Binding,
    out_page_scores: &dyn Binding,
    step_words: Option<&dyn Binding>,
    params: &WhtPageScoreParams,
) -> Result<()> {
    if params.score_stride == 0 || params.num_kv_groups == 0 {
        return Ok(());
    }
    let spec = WhtPageScoreSpec {
        wht_block,
        indirect_pos: step_words.is_some(),
    };
    let kernel = get_or_compile_wht_page_score_kernel(device, spec)?;
    let mut list: Vec<&dyn Binding> = vec![in_q, sketch_words, out_page_scores];
    if let Some(sw) = step_words {
        list.push(sw);
    }
    let grid = Dispatch::xy(params.score_stride, params.num_kv_groups);
    dispatch_kernel_sync(device.as_ref(), kernel.as_ref(), grid, &list, params)
}

/// Records a [`ID_WHT_PAGE_TOPK`] dispatch onto `recorder`.
///
/// # Errors
///
/// Returns [`Error`] if recording fails.
pub fn record_wht_page_topk(
    recorder: &mut dyn CommandRecorder,
    kernel: &dyn ComputeKernel,
    in_page_scores: &dyn Binding,
    out_selected_pages: &dyn Binding,
    step_words: Option<&dyn Binding>,
    params: &WhtPageTopkParams,
) -> Result<()> {
    if params.num_kv_groups == 0 || params.top_k == 0 {
        return Ok(());
    }
    let mut refs = Vec::with_capacity(3);
    refs.push(binding_to_ref(in_page_scores));
    refs.push(binding_to_ref(out_selected_pages));
    if let Some(sw) = step_words {
        refs.push(binding_to_ref(sw));
    }
    let grid = Dispatch::linear(params.num_kv_groups);
    crate::registry::dispatch_with(recorder, kernel, grid, &refs, params)
        .map_err(|err| device_error(&err))
}

/// Compiles (cached) and synchronously executes [`ID_WHT_PAGE_TOPK`] on `device`.
///
/// # Errors
///
/// Returns [`Error`] if compilation or execution fails.
pub fn wht_page_topk_gpu(
    device: &Arc<dyn ComputeDevice>,
    in_page_scores: &dyn Binding,
    out_selected_pages: &dyn Binding,
    step_words: Option<&dyn Binding>,
    params: &WhtPageTopkParams,
) -> Result<()> {
    if params.num_kv_groups == 0 || params.top_k == 0 {
        return Ok(());
    }
    let spec = WhtPageTopkSpec {
        indirect_pos: step_words.is_some(),
    };
    let kernel = get_or_compile_wht_page_topk_kernel(device, spec)?;
    let mut list: Vec<&dyn Binding> = vec![in_page_scores, out_selected_pages];
    if let Some(sw) = step_words {
        list.push(sw);
    }
    let grid = Dispatch::linear(params.num_kv_groups);
    dispatch_kernel_sync(device.as_ref(), kernel.as_ref(), grid, &list, params)
}

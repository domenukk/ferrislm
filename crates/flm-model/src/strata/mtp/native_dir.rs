//! Native `mtp/` directory loader (`dense.txt` + `dense.bin` + 2-bit `experts.bin` +
//! `draft_vocab.bin`) for `qwen4exp` / Strata Multi-Token Prediction heads.
//!
//! Backs both `dense.bin` (`~116 MB`) and `experts.bin` (`~708 MB`) via read-only OS `mmap`
//! (`MmapSource`, `0 B` `RssAnon`), evaluates 2-bit routed experts via hardware-dispatched
//! `vec_dot_i8` (`NEON sdot` / `AVX-VNNI`) across all `top_k` active experts in a single
//! thread-pool barrier, and projects only the active `draft_vocab.bin` rows of trunk
//! `output.weight` (`40.5K` Tier-1 rows = `105 MB` instead of `644 MB` full vocab).

#[cfg(not(target_arch = "wasm32"))]
use std::{collections::BTreeMap, path::Path, sync::Arc};

use flm_common::{Error, Result, parallel_scoped::scoped_chunks_mut};
use flm_quant::{
    q8_act::BlockQ8_1,
    strata::{
        STRATA_TYPE_BF16, STRATA_TYPE_Q4_0, STRATA_TYPE_Q8_0, dot_bf16_row_f32,
        strata_type_row_bytes, strata_worker_count, vec_dot_q4_0_raw_q8_1, vec_dot_q8_0_raw_q8_1,
    },
};
#[cfg(not(target_arch = "wasm32"))]
use flm_quant::{q8_act::quantize_row_q8_1, strata::STRATA_TYPE_F32};
#[cfg(not(target_arch = "wasm32"))]
use flm_simd::Q8_BLOCK_ELEMS;

#[cfg(not(target_arch = "wasm32"))]
use super::super::{
    config::StrataGeometry,
    layout::{HcTensorGroup, LayerBytes, LayerMixerLayout, QsaTensorGroup, TensorSpan},
    ops_hc_ple::{grouped_rms_norm_le, rms_norm_weighted_le},
    ops_qsa::StrataRopeFreqs,
    storage::dispatch_linear_gemv,
};
use super::super::{
    forward::StrataModel,
    num::{sub, sub_mut},
    storage::StreamStagingBuffers,
};
#[cfg(not(target_arch = "wasm32"))]
use super::native_experts::{
    BYTES_PER_F16, CRUMBS_PER_BYTE, EXPERT_MATRICES_COUNT, MTP_EXPERT_GROUP_ELEMS,
};
#[cfg(not(target_arch = "wasm32"))]
pub(super) use super::native_experts::{Native2BitExpertScratch, eval_native_2bit_routed_experts};
#[cfg(not(target_arch = "wasm32"))]
use super::{
    MtpEhFusion, MtpFfnGroup, MtpRoutedBackend, MtpWeightsBacking, StrataMtpHead,
    StrataMtpHeadReadout,
};

/// Directory name holding native MTP draft head files inside a Strata pack.
pub const STRATA_MTP_NATIVE_DIR: &str = "mtp";
/// Dense tensor index filename inside [`STRATA_MTP_NATIVE_DIR`].
pub const STRATA_MTP_DENSE_TXT: &str = "dense.txt";
/// Dense weight payload filename inside [`STRATA_MTP_NATIVE_DIR`].
pub const STRATA_MTP_DENSE_BIN: &str = "dense.bin";
/// 2-bit routed expert archive filename inside [`STRATA_MTP_NATIVE_DIR`].
pub const STRATA_MTP_EXPERTS_BIN: &str = "experts.bin";
/// Optional Tier-1 / Tier-2 draft vocabulary token ID table inside [`STRATA_MTP_NATIVE_DIR`].
pub const STRATA_MTP_DRAFT_VOCAB_BIN: &str = "draft_vocab.bin";

const BYTES_PER_U32: usize = 4;
const BITS_PER_U64: usize = 64;
#[cfg(not(target_arch = "wasm32"))]
const DENSE_TXT_FIELD_COUNT: usize = 6;
const MIN_DRAFT_VOCAB_CHUNK_ROWS: usize = 64;
const DRAFT_VOCAB_CHUNKS_PER_WORKER: usize = 4;

/// Hidden/embedding fusion formula applied at entry to a native `mtp/` directory block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NativeMtpFusionMode {
    /// Per-stream grouped `RMSNorm` over `R_trunk[c]` (`4 × H`) followed by
    /// `R_mtp[c] = fc_embedding(enorm(emb)) + fc_hidden(hnorm_c(R_trunk[c]))`.
    #[default]
    PerStreamHcSum,
    /// Single global `RMSNorm` over flattened `R_trunk` (`4 * H`) with `pre_fc_norm_hidden`, then
    /// `R_mtp[c] = fc_embedding(enorm(emb)) + fc_hidden(hnorm[c])`.
    PerStreamGlobalRmsSum,
    /// Per-stream grouped `RMSNorm` averaged across the `4` streams, fused once via
    /// `fc_embedding(enorm(emb)) + fc_hidden(mean_c(hnorm_c))`, and broadcast to all `4` streams.
    MeanStreamsAfterNormBroadcast,
    /// Per-stream grouped `RMSNorm` summed across the `4` streams, fused once via
    /// `fc_embedding(enorm(emb)) + fc_hidden(sum_c(hnorm_c))`, and broadcast to all `4` streams.
    SumStreamsAfterNormBroadcast,
}

/// 2-bit crumb dequantization law for native `mtp/experts.bin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NativeMtpCrumbLaw {
    /// Crumbs `0, 1, 2, 3 -> -1, 0, +1, +2` packed LSB-first (`[gate, up, down]`).
    #[default]
    OffsetMinus1Lsb,
    /// Crumbs `0, 1, 2, 3 -> -1, 0, +1, +2` packed MSB-first (`[gate, up, down]`).
    OffsetMinus1Msb,
    /// Crumbs `0, 1, 2, 3 -> -1, 0, +1, +2` packed as 16-byte bitplanes (`TQ2_0`-style LSB).
    Bitplane16Lsb,
    /// Crumbs `0, 1, 2, 3 -> -1.5, -0.5, +0.5, +1.5` packed LSB-first (`[gate, up, down]`).
    SymmetricHalfLsb,
}

/// Loader options for [`StrataMtpHead::open_native_dir_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NativeMtpLoadOptions {
    /// Embedding + hidden-state fusion formula.
    pub fusion_mode: NativeMtpFusionMode,
    /// 2-bit routed expert crumb dequantization law.
    pub crumb_law: NativeMtpCrumbLaw,
}

/// Validated `draft_vocab.bin` Tier-1 / Tier-2 token ID table with `O(1)` Tier-1 membership bitset.
#[derive(Debug, Clone)]
pub struct DraftVocabTable {
    ids: Vec<u32>,
    tier1_len: usize,
    tier1_bitset: Vec<u64>,
}

impl DraftVocabTable {
    /// Parse and validate little-endian `u32` token IDs from `raw` against `vocab_size`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on non-4-byte-aligned length, empty table, or out-of-range ID.
    pub fn from_le_bytes(raw: &[u8], vocab_size: usize) -> Result<Self> {
        if raw.is_empty() || !raw.len().is_multiple_of(BYTES_PER_U32) {
            return Err(Error::InvalidShape(format!(
                "{STRATA_MTP_DRAFT_VOCAB_BIN} size {} B must be a positive multiple of {BYTES_PER_U32}",
                raw.len()
            )));
        }
        let vocab_u32 = u32::try_from(vocab_size)
            .map_err(|err| Error::InvalidShape(format!("vocab_size overflows u32: {err}")))?;
        let (chunks, _) = raw.as_chunks::<BYTES_PER_U32>();
        let mut ids = Vec::with_capacity(chunks.len());
        let mut tier1_len = chunks.len();
        let mut prev: Option<u32> = None;
        for (idx, quad) in chunks.iter().enumerate() {
            let id = u32::from_le_bytes(*quad);
            if id >= vocab_u32 {
                return Err(Error::InvalidShape(format!(
                    "{STRATA_MTP_DRAFT_VOCAB_BIN}[{idx}] token_id {id} >= vocab_size {vocab_size}"
                )));
            }
            if tier1_len == chunks.len()
                && let Some(p) = prev
                && id <= p
            {
                tier1_len = idx;
            }
            prev = Some(id);
            ids.push(id);
        }
        let bitset_words = vocab_size.div_ceil(BITS_PER_U64);
        let mut tier1_bitset = vec![0u64; bitset_words];
        for &id in ids.iter().take(tier1_len) {
            let idx = id as usize;
            let word_idx = idx.div_euclid(BITS_PER_U64);
            let bit_idx = idx % BITS_PER_U64;
            if let Some(word) = tier1_bitset.get_mut(word_idx) {
                *word |= 1u64 << bit_idx;
            }
        }
        Ok(Self {
            ids,
            tier1_len,
            tier1_bitset,
        })
    }

    /// Total draft vocabulary entries (`Tier 1 + Tier 2`).
    #[must_use]
    pub const fn total_len(&self) -> usize {
        self.ids.len()
    }

    /// Tier-1 hot vocabulary prefix length (`<= total_len()`).
    #[must_use]
    pub const fn tier1_len(&self) -> usize {
        self.tier1_len
    }

    /// Active token ID slice for the requested tier (`sliced = true` -> Tier 1, `false` -> all).
    #[must_use]
    pub fn active_ids(&self, sliced: bool) -> &[u32] {
        if sliced {
            sub(&self.ids, 0, self.tier1_len)
        } else {
            &self.ids
        }
    }

    /// Returns `true` when `token_id` belongs to the Tier-1 hot vocabulary set (`O(1)`).
    #[must_use]
    pub fn contains_tier1(&self, token_id: u32) -> bool {
        let idx = token_id as usize;
        let word_idx = idx.div_euclid(BITS_PER_U64);
        let bit_idx = idx % BITS_PER_U64;
        self.tier1_bitset
            .get(word_idx)
            .is_some_and(|&w| (w & (1u64 << bit_idx)) != 0)
    }

    /// Maps `token_id` to `0` on a Tier-1 hit or `tier1_len` on a Tier-1 miss for EMA tracking.
    #[must_use]
    pub fn proxy_token_for_ema(&self, token_id: u32) -> u32 {
        if self.contains_tier1(token_id) {
            0
        } else {
            match u32::try_from(self.tier1_len) {
                Ok(v) => v,
                Err(err) => {
                    tracing::trace!(error = %err, "MTP draft_vocab tier1_len exceeded u32::MAX");
                    u32::MAX
                }
            }
        }
    }
}

/// Memory-mapped 2-bit routed experts descriptor (`n_expert` fixed-stride records).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub(super) struct MtpNative2BitExperts {
    pub(super) router: TensorSpan,
    pub(super) experts_mmap: Arc<flm_safetensors::MmapSource>,
    pub(super) n_expert: usize,
    pub(super) n_expert_used: usize,
    pub(super) expert_ff: usize,
    pub(super) hidden_dim: usize,
    pub(super) crumbs_per_matrix: usize,
    pub(super) scales_per_matrix: usize,
    pub(super) expert_stride_bytes: usize,
    pub(super) crumb_law: NativeMtpCrumbLaw,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
struct DenseTxtEntry {
    name: String,
    ggml_type: u32,
    rows: usize,
    cols: usize,
    byte_offset: usize,
    byte_len: usize,
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_dtype_tag(tag: &str, name: &str) -> Result<u32> {
    match tag {
        "q8_0" => Ok(STRATA_TYPE_Q8_0),
        "q4_0" => Ok(STRATA_TYPE_Q4_0),
        "bf16" => Ok(STRATA_TYPE_BF16),
        "f32" => Ok(STRATA_TYPE_F32),
        other => Err(Error::InvalidDType(format!(
            "unsupported native MTP dense.txt dtype '{other}' for tensor '{name}'"
        ))),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_dense_txt(text: &str, dense_bin_len: usize) -> Result<BTreeMap<String, DenseTxtEntry>> {
    let mut map = BTreeMap::new();
    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        let [name_raw, dtype_raw, rows_raw, cols_raw, off_raw, len_raw] = parts.as_slice() else {
            return Err(Error::Config(format!(
                "{STRATA_MTP_DENSE_TXT} line {} expected {DENSE_TXT_FIELD_COUNT} fields, got {}",
                line_idx + 1,
                parts.len()
            )));
        };
        let name = (*name_raw).to_owned();
        let ggml_type = parse_dtype_tag(dtype_raw, &name)?;
        let rows = rows_raw.parse::<usize>().map_err(|err| {
            Error::Config(format!(
                "{STRATA_MTP_DENSE_TXT} '{name}' invalid rows: {err}"
            ))
        })?;
        let cols = cols_raw.parse::<usize>().map_err(|err| {
            Error::Config(format!(
                "{STRATA_MTP_DENSE_TXT} '{name}' invalid cols: {err}"
            ))
        })?;
        let byte_offset = off_raw.parse::<usize>().map_err(|err| {
            Error::Config(format!(
                "{STRATA_MTP_DENSE_TXT} '{name}' invalid offset: {err}"
            ))
        })?;
        let byte_len = len_raw.parse::<usize>().map_err(|err| {
            Error::Config(format!(
                "{STRATA_MTP_DENSE_TXT} '{name}' invalid byte_len: {err}"
            ))
        })?;
        let end = byte_offset.checked_add(byte_len).ok_or_else(|| {
            Error::InvalidShape(format!(
                "{STRATA_MTP_DENSE_TXT} '{name}' byte range overflow"
            ))
        })?;
        if end > dense_bin_len {
            return Err(Error::InvalidShape(format!(
                "{STRATA_MTP_DENSE_TXT} '{name}' span [{byte_offset}..{end}) exceeds {STRATA_MTP_DENSE_BIN} len {dense_bin_len}"
            )));
        }
        let expected_row_bytes = strata_type_row_bytes(ggml_type, cols)?;
        let expected_len = rows.checked_mul(expected_row_bytes).ok_or_else(|| {
            Error::InvalidShape(format!("{STRATA_MTP_DENSE_TXT} '{name}' size overflow"))
        })?;
        if byte_len != expected_len {
            return Err(Error::InvalidShape(format!(
                "{STRATA_MTP_DENSE_TXT} '{name}' byte_len {byte_len} != rows({rows}) * row_bytes({expected_row_bytes}) = {expected_len}"
            )));
        }
        map.insert(
            name.clone(),
            DenseTxtEntry {
                name,
                ggml_type,
                rows,
                cols,
                byte_offset,
                byte_len,
            },
        );
    }
    Ok(map)
}

#[cfg(not(target_arch = "wasm32"))]
fn req_entry(
    map: &BTreeMap<String, DenseTxtEntry>,
    name: &str,
    want_rows: usize,
    want_cols: usize,
    allowed_types: &[u32],
) -> Result<TensorSpan> {
    let entry = map.get(name).ok_or_else(|| {
        Error::Config(format!(
            "native MTP {STRATA_MTP_DENSE_TXT} missing tensor '{name}'"
        ))
    })?;
    if entry.rows != want_rows || entry.cols != want_cols {
        return Err(Error::InvalidShape(format!(
            "native MTP tensor '{}' shape [{}, {}] != expected [{want_rows}, {want_cols}]",
            entry.name, entry.rows, entry.cols
        )));
    }
    if !allowed_types.contains(&entry.ggml_type) {
        return Err(Error::InvalidDType(format!(
            "native MTP tensor '{}' dtype {} not in allowed set {:?}",
            entry.name, entry.ggml_type, allowed_types
        )));
    }
    let file_offset = u64::try_from(entry.byte_offset).map_err(|err| {
        Error::InvalidShape(format!(
            "native MTP tensor '{}' byte_offset {} overflows u64: {err}",
            entry.name, entry.byte_offset
        ))
    })?;
    Ok(TensorSpan {
        file_offset,
        rel_offset: entry.byte_offset,
        packed_offset: entry.byte_offset,
        byte_len: entry.byte_len,
        ggml_type: entry.ggml_type,
        ne0: entry.cols,
        ne1: entry.rows,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn load_native_qsa_group(
    entries: &BTreeMap<String, DenseTxtEntry>,
    geom: &StrataGeometry,
    linear_types: &[u32],
) -> Result<QsaTensorGroup> {
    let h = geom.n_embd;
    let q_dim = geom.n_head * geom.head_dim;
    let kv_dim = geom.n_head_kv * geom.head_dim;
    let ikd = geom.idx_key_dim;
    let idx_q_rows = geom.idx_q_heads * ikd;

    let idx_qk = req_entry(
        entries,
        "self_attn.indexer.index_qk_proj.weight",
        idx_q_rows + ikd,
        h,
        linear_types,
    )?;
    let idx_row_bytes = strata_type_row_bytes(idx_qk.ggml_type, h)?;
    let query_bytes = idx_q_rows * idx_row_bytes;
    let key_bytes = ikd * idx_row_bytes;
    let query_proj = TensorSpan {
        file_offset: idx_qk.file_offset,
        rel_offset: idx_qk.rel_offset,
        packed_offset: idx_qk.packed_offset,
        byte_len: query_bytes,
        ggml_type: idx_qk.ggml_type,
        ne0: h,
        ne1: idx_q_rows,
    };
    let query_bytes_u64 = u64::try_from(query_bytes).map_err(|err| {
        Error::InvalidShape(format!(
            "native MTP index_qk_proj query_bytes {query_bytes} overflows u64: {err}"
        ))
    })?;
    let key_proj = TensorSpan {
        file_offset: idx_qk.file_offset.saturating_add(query_bytes_u64),
        rel_offset: idx_qk.rel_offset + query_bytes,
        packed_offset: idx_qk.packed_offset + query_bytes,
        byte_len: key_bytes,
        ggml_type: idx_qk.ggml_type,
        ne0: h,
        ne1: ikd,
    };

    Ok(QsaTensorGroup {
        attn_q: req_entry(
            entries,
            "self_attn.q_proj.weight",
            2 * q_dim,
            h,
            linear_types,
        )?,
        attn_k: req_entry(entries, "self_attn.k_proj.weight", kv_dim, h, linear_types)?,
        attn_v: req_entry(entries, "self_attn.v_proj.weight", kv_dim, h, linear_types)?,
        attn_output: req_entry(entries, "self_attn.o_proj.weight", h, q_dim, linear_types)?,
        attn_q_norm: req_entry(
            entries,
            "self_attn.q_norm.weight",
            1,
            geom.head_dim,
            &[STRATA_TYPE_F32],
        )?,
        attn_k_norm: req_entry(
            entries,
            "self_attn.k_norm.weight",
            1,
            geom.head_dim,
            &[STRATA_TYPE_F32],
        )?,
        idx_q_proj: query_proj,
        idx_k_proj: key_proj,
        idx_q_norm: req_entry(
            entries,
            "self_attn.indexer.q_layernorm.weight",
            1,
            ikd,
            &[STRATA_TYPE_F32],
        )?,
        idx_k_norm: req_entry(
            entries,
            "self_attn.indexer.k_layernorm.weight",
            1,
            ikd,
            &[STRATA_TYPE_F32],
        )?,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn load_native_ffn_group(
    entries: &BTreeMap<String, DenseTxtEntry>,
    experts_bin_path: &Path,
    geom: &StrataGeometry,
    linear_types: &[u32],
    crumb_law: NativeMtpCrumbLaw,
) -> Result<MtpFfnGroup> {
    let h = geom.n_embd;
    let sff = geom.n_ff_shared;
    let shared_gate = req_entry(
        entries,
        "mlp.shared_expert.gate_proj.weight",
        sff,
        h,
        linear_types,
    )?;
    let shared_up = req_entry(
        entries,
        "mlp.shared_expert.up_proj.weight",
        sff,
        h,
        linear_types,
    )?;
    let shared_down = req_entry(
        entries,
        "mlp.shared_expert.down_proj.weight",
        h,
        sff,
        linear_types,
    )?;
    let shared_gate_inp = req_entry(
        entries,
        "mlp.shared_expert_gate.weight",
        1,
        h,
        &[STRATA_TYPE_BF16],
    )?;

    let router_entry = entries.get("mlp.gate.weight").ok_or_else(|| {
        Error::Config(format!(
            "native MTP {STRATA_MTP_DENSE_TXT} missing 'mlp.gate.weight'"
        ))
    })?;
    let n_expert = router_entry.rows;
    let router = req_entry(entries, "mlp.gate.weight", n_expert, h, &[STRATA_TYPE_BF16])?;

    let expert_ff = sff;
    if !h.is_multiple_of(MTP_EXPERT_GROUP_ELEMS)
        || !expert_ff.is_multiple_of(MTP_EXPERT_GROUP_ELEMS)
    {
        return Err(Error::InvalidShape(format!(
            "native MTP 2-bit experts require H ({h}) and FF ({expert_ff}) divisible by {MTP_EXPERT_GROUP_ELEMS}"
        )));
    }
    let weights_per_matrix = expert_ff * h;
    let crumbs_per_matrix = weights_per_matrix.div_euclid(CRUMBS_PER_BYTE);
    let scales_per_matrix = weights_per_matrix.div_euclid(MTP_EXPERT_GROUP_ELEMS) * BYTES_PER_F16;
    let expert_stride_bytes = EXPERT_MATRICES_COUNT * (crumbs_per_matrix + scales_per_matrix);
    let expected_experts_len = n_expert
        .checked_mul(expert_stride_bytes)
        .ok_or_else(|| Error::InvalidShape("native MTP experts.bin size overflow".to_owned()))?;

    let experts_mmap = Arc::new(flm_safetensors::MmapSource::open(experts_bin_path)?);
    let actual_experts_len =
        super::super::storage::require_mapped_bytes(experts_mmap.as_ref(), STRATA_MTP_EXPERTS_BIN)?
            .len();
    if actual_experts_len != expected_experts_len {
        return Err(Error::InvalidShape(format!(
            "native MTP {} size {actual_experts_len} B != expected {expected_experts_len} B ({n_expert} experts * {expert_stride_bytes} B)",
            experts_bin_path.display()
        )));
    }
    Ok(MtpFfnGroup {
        routed: MtpRoutedBackend::Native2Bit(MtpNative2BitExperts {
            router,
            experts_mmap,
            n_expert,
            n_expert_used: geom.n_expert_used.min(n_expert).max(1),
            expert_ff,
            hidden_dim: h,
            crumbs_per_matrix,
            scales_per_matrix,
            expert_stride_bytes,
            crumb_law,
        }),
        shared_gate_inp,
        shared_gate,
        shared_up,
        shared_down,
        shared_ff: sff,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn load_native_hc_group(
    map: &BTreeMap<String, DenseTxtEntry>,
    prefix: &str,
    geom: &StrataGeometry,
    with_inject: bool,
) -> Result<HcTensorGroup> {
    let hcd = geom.hc_dim();
    let lr = geom.hc_low_rank;
    Ok(HcTensorGroup {
        norm: req_entry(
            map,
            &format!("{prefix}.hc_norm.weight"),
            1,
            hcd,
            &[STRATA_TYPE_F32],
        )?,
        down: req_entry(
            map,
            &format!("{prefix}.input_mix_weight_down.weight"),
            lr,
            hcd,
            &[STRATA_TYPE_BF16],
        )?,
        up: req_entry(
            map,
            &format!("{prefix}.input_mix_weight_up.weight"),
            hcd,
            lr,
            &[STRATA_TYPE_BF16],
        )?,
        inject: if with_inject {
            Some(req_entry(
                map,
                &format!("{prefix}.block_inject_weight.weight"),
                geom.hc_count,
                hcd,
                &[STRATA_TYPE_BF16],
            )?)
        } else {
            None
        },
    })
}

#[cfg(not(target_arch = "wasm32"))]
impl StrataMtpHead {
    /// Opens a native `mtp/` directory (`dense.txt`, `dense.bin`, `experts.bin`, optional
    /// `draft_vocab.bin`) with canonical default fusion & 2-bit dequantization settings.
    ///
    /// # Errors
    /// Returns [`Error::Config`], [`Error::InvalidShape`], [`Error::InvalidDType`], or [`Error::Io`]
    /// on missing/malformed files.
    pub fn open_native_dir(mtp_dir: &Path, geom: &StrataGeometry) -> Result<Self> {
        Self::open_native_dir_with_options(mtp_dir, geom, NativeMtpLoadOptions::default())
    }

    /// Opens a native `mtp/` directory with explicit [`NativeMtpLoadOptions`].
    ///
    /// # Errors
    /// Returns [`Error::Config`], [`Error::InvalidShape`], [`Error::InvalidDType`], or [`Error::Io`]
    /// on missing/malformed files.
    pub fn open_native_dir_with_options(
        mtp_dir: &Path,
        geom: &StrataGeometry,
        opts: NativeMtpLoadOptions,
    ) -> Result<Self> {
        let dense_txt_path = mtp_dir.join(STRATA_MTP_DENSE_TXT);
        let dense_bin_path = mtp_dir.join(STRATA_MTP_DENSE_BIN);
        let experts_bin_path = mtp_dir.join(STRATA_MTP_EXPERTS_BIN);
        let draft_vocab_path = mtp_dir.join(STRATA_MTP_DRAFT_VOCAB_BIN);

        let dense_txt = std::fs::read_to_string(&dense_txt_path).map_err(|err| {
            Error::Config(format!(
                "cannot read native MTP {}: {err}",
                dense_txt_path.display()
            ))
        })?;
        let dense_mmap = Arc::new(flm_safetensors::MmapSource::open(&dense_bin_path)?);
        let dense_len =
            super::super::storage::require_mapped_bytes(dense_mmap.as_ref(), STRATA_MTP_DENSE_BIN)?
                .len();
        let entries = parse_dense_txt(&dense_txt, dense_len)?;

        let h = geom.n_embd;
        let hcd = geom.hc_dim();
        let linear_types = [STRATA_TYPE_Q8_0, STRATA_TYPE_Q4_0, STRATA_TYPE_BF16];

        let enorm = req_entry(
            &entries,
            "pre_fc_norm_embedding.weight",
            1,
            h,
            &[STRATA_TYPE_F32],
        )?;
        let hnorm = req_entry(
            &entries,
            "pre_fc_norm_hidden.weight",
            1,
            hcd,
            &[STRATA_TYPE_F32],
        )?;
        let fc_embedding = req_entry(&entries, "fc_embedding.weight", h, h, &linear_types)?;
        let fc_hidden = req_entry(&entries, "fc_hidden.weight", h, h, &linear_types)?;

        let hc_attn = load_native_hc_group(&entries, "attn_hyper_connection", geom, true)?;
        let hc_ffn = load_native_hc_group(&entries, "mlp_hyper_connection", geom, true)?;
        let hc_head = load_native_hc_group(&entries, "hyper_connection_mixer", geom, false)?;
        let qsa = load_native_qsa_group(&entries, geom, &linear_types)?;
        let ffn = load_native_ffn_group(
            &entries,
            &experts_bin_path,
            geom,
            &linear_types,
            opts.crumb_law,
        )?;

        let draft_vocab = if draft_vocab_path.is_file() {
            let raw = std::fs::read(&draft_vocab_path).map_err(Error::Io)?;
            Some(Arc::new(DraftVocabTable::from_le_bytes(
                &raw,
                geom.n_vocab,
            )?))
        } else {
            None
        };

        Ok(Self {
            block_index: geom.n_layers,
            weights: MtpWeightsBacking::Mmap(dense_mmap),
            fusion: MtpEhFusion::SplitFc {
                enorm,
                hnorm,
                fc_embedding,
                fc_hidden,
                mode: opts.fusion_mode,
            },
            hc_attn,
            mixer: LayerMixerLayout::Qsa(qsa),
            hc_ffn,
            ffn,
            head_readout: StrataMtpHeadReadout::HcMix(hc_head),
            rope: StrataRopeFreqs::new(geom.n_rot, geom.rope_freq_base),
            draft_vocab,
        })
    }
}

/// Apply split `pre_fc_norm_embedding` + `pre_fc_norm_hidden` + `fc_embedding` + `fc_hidden` fusion.
#[cfg(not(target_arch = "wasm32"))]
pub(super) struct SplitFcFusionInputs<'a> {
    pub(super) buf: LayerBytes<'a>,
    pub(super) geom: &'a StrataGeometry,
    pub(super) enorm: TensorSpan,
    pub(super) hnorm: TensorSpan,
    pub(super) fc_embedding: TensorSpan,
    pub(super) fc_hidden: TensorSpan,
    pub(super) mode: NativeMtpFusionMode,
    pub(super) emb: &'a [f32],
    pub(super) prev_hc: &'a [f32],
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) struct SplitFcFusionScratch<'a> {
    pub(super) enorm_buf: &'a mut [f32],
    pub(super) hnorm_all: &'a mut [f32],
    pub(super) e_proj: &'a mut [f32],
    pub(super) h_proj: &'a mut [f32],
    pub(super) x_q8_1: &'a mut [BlockQ8_1],
    pub(super) r_mtp: &'a mut [f32],
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn run_split_fc_fusion(
    inp: &SplitFcFusionInputs<'_>,
    sc: &mut SplitFcFusionScratch<'_>,
) -> Result<()> {
    let h = inp.geom.n_embd;
    let streams = inp.geom.hc_count;
    let hcd = inp.geom.hc_dim();
    let h_bpr = h.div_euclid(Q8_BLOCK_ELEMS);

    rms_norm_weighted_le(
        inp.emb,
        inp.enorm.slice(inp.buf),
        inp.geom.rms_eps,
        sc.enorm_buf,
    );
    let q8_slice = sub_mut(sc.x_q8_1, 0, h_bpr);
    if inp.fc_embedding.ggml_type != STRATA_TYPE_BF16 {
        quantize_row_q8_1(sc.enorm_buf, q8_slice);
    }
    dispatch_linear_gemv(
        inp.fc_embedding.ggml_type,
        inp.fc_embedding.slice(inp.buf),
        h,
        h,
        sc.enorm_buf,
        q8_slice,
        sc.e_proj,
    )?;

    let hnorm_dst = sub_mut(sc.hnorm_all, 0, hcd);
    match inp.mode {
        NativeMtpFusionMode::PerStreamGlobalRmsSum => {
            rms_norm_weighted_le(
                inp.prev_hc,
                inp.hnorm.slice(inp.buf),
                inp.geom.rms_eps,
                hnorm_dst,
            );
        }
        NativeMtpFusionMode::PerStreamHcSum
        | NativeMtpFusionMode::MeanStreamsAfterNormBroadcast
        | NativeMtpFusionMode::SumStreamsAfterNormBroadcast => {
            grouped_rms_norm_le(
                inp.prev_hc,
                inp.hnorm.slice(inp.buf),
                streams,
                h,
                inp.geom.rms_eps,
                hnorm_dst,
            );
        }
    }

    let fc_h_w = inp.fc_hidden.slice(inp.buf);
    let need_q8 = inp.fc_hidden.ggml_type != STRATA_TYPE_BF16;
    match inp.mode {
        NativeMtpFusionMode::PerStreamHcSum | NativeMtpFusionMode::PerStreamGlobalRmsSum => {
            for c in 0..streams {
                let hc_slice = sub(hnorm_dst, c * h, h);
                if need_q8 {
                    quantize_row_q8_1(hc_slice, q8_slice);
                }
                let out_c = sub_mut(sc.r_mtp, c * h, h);
                dispatch_linear_gemv(
                    inp.fc_hidden.ggml_type,
                    fc_h_w,
                    h,
                    h,
                    hc_slice,
                    q8_slice,
                    out_c,
                )?;
                for (dst, &ep) in out_c.iter_mut().zip(sc.e_proj.iter()) {
                    *dst += ep;
                }
            }
        }
        NativeMtpFusionMode::MeanStreamsAfterNormBroadcast
        | NativeMtpFusionMode::SumStreamsAfterNormBroadcast => {
            sc.h_proj.fill(0.0);
            for c in 0..streams {
                for (acc, &hv) in sc.h_proj.iter_mut().zip(sub(hnorm_dst, c * h, h).iter()) {
                    *acc += hv;
                }
            }
            if inp.mode == NativeMtpFusionMode::MeanStreamsAfterNormBroadcast {
                let inv = 1.0 / super::super::num::usize_to_f32(streams);
                for acc in sc.h_proj.iter_mut() {
                    *acc *= inv;
                }
            }
            if need_q8 {
                quantize_row_q8_1(sc.h_proj, q8_slice);
            }
            let first_stream = sub_mut(sc.r_mtp, 0, h);
            dispatch_linear_gemv(
                inp.fc_hidden.ggml_type,
                fc_h_w,
                h,
                h,
                sc.h_proj,
                q8_slice,
                first_stream,
            )?;
            for (dst, &ep) in first_stream.iter_mut().zip(sc.e_proj.iter()) {
                *dst += ep;
            }
            for c in 1..streams {
                let (head, tail) = sc.r_mtp.split_at_mut(c * h);
                sub_mut(tail, 0, h).copy_from_slice(sub(head, 0, h));
            }
        }
    }
    Ok(())
}

/// Project ONLY the selected `vocab_ids` rows of trunk `output.weight` in parallel into `logits_out`.
pub(super) fn project_trunk_lm_head_selected_rows(
    model: &StrataModel,
    vocab_ids: &[u32],
    x_f32: &[f32],
    x_q8_1: &[BlockQ8_1],
    staging: &mut StreamStagingBuffers,
    logits_out: &mut [f32],
) -> Result<()> {
    let n = vocab_ids.len();
    if n == 0 {
        return Ok(());
    }
    let out_sp = model.layout.output_weight;
    let h = out_sp.ne0;
    let row_bytes = strata_type_row_bytes(out_sp.ggml_type, h)?;
    let ggml_type = out_sp.ggml_type;
    if !matches!(
        ggml_type,
        STRATA_TYPE_Q8_0 | STRATA_TYPE_Q4_0 | STRATA_TYPE_BF16
    ) {
        return Err(Error::InvalidDType(format!(
            "unsupported Strata output.weight ggml_type {ggml_type}"
        )));
    }

    if let Some(mapped) = model.backend.resident_lm_head_bytes(&model.layout)? {
        let workers = strata_worker_count();
        let chunk = n
            .div_ceil((workers * DRAFT_VOCAB_CHUNKS_PER_WORKER).max(1))
            .max(MIN_DRAFT_VOCAB_CHUNK_ROWS);
        scoped_chunks_mut(sub_mut(logits_out, 0, n), chunk, |ci, out_sub| {
            let base = ci * chunk;
            for (li, dst) in out_sub.iter_mut().enumerate() {
                let Some(&row_id) = vocab_ids.get(base + li) else {
                    continue;
                };
                let row_w = sub(mapped, (row_id as usize) * row_bytes, row_bytes);
                *dst = match ggml_type {
                    STRATA_TYPE_Q8_0 => vec_dot_q8_0_raw_q8_1(row_w, x_q8_1),
                    STRATA_TYPE_Q4_0 => vec_dot_q4_0_raw_q8_1(row_w, x_q8_1),
                    _ => dot_bf16_row_f32(row_w, x_f32),
                };
            }
        });
        return Ok(());
    }

    // Streamed unmapped fallback: evaluate full output.weight once and gather selected IDs.
    let mut full = vec![0.0_f32; out_sp.ne1];
    model
        .backend
        .lm_head_cpu(&model.layout, x_f32, x_q8_1, staging, &mut full)?;
    for (dst, &row_id) in logits_out.iter_mut().zip(vocab_ids.iter()) {
        *dst = full
            .get(row_id as usize)
            .copied()
            .unwrap_or(f32::NEG_INFINITY);
    }
    Ok(())
}

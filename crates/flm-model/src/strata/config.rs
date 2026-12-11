//! Geometry, manifests, labels, and column-scale loaders for Strata packs (`L189.A`, `L191.C`).

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
use std::{collections::BTreeMap, ops::Range};

use flm_common::{Error, Result, memory_budget::StrataPackSizing};
use flm_quant::strata::{
    NVFP4_EXPERT_TAIL_BYTES, STRATA_TYPE_IQ4_NL, STRATA_TYPE_NVFP4, STRATA_TYPE_Q3_K,
    strata_type_row_bytes,
};
use serde::{Deserialize, Serialize};

use super::gguf_header::StrataGgufHeader;

/// Expected `general.architecture` metadata string in `model-skeleton.gguf`.
pub const STRATA_ARCH_QWEN4EXP: &str = "qwen4exp";
/// Expected `native_experts.txt` header prefix.
pub const NATIVE_EXPERTS_MAGIC_PREFIX: &str = "# strata native experts v";
/// Maximum supported `native_experts.txt` version (`6`).
pub const MAX_NATIVE_EXPERTS_VERSION: u32 = 6;
/// Expected `index.txt` header prefix.
pub const PACK_INDEX_MAGIC_PREFIX: &str = "# strata pack index v";
/// Maximum supported `index.txt` version (`3`).
pub const MAX_PACK_INDEX_VERSION: u32 = 3;
/// Number of whitespace-separated columns per row of `index.txt` (`19`).
const PACK_INDEX_COLUMNS: usize = 19;
/// Expected length of `qwen4exp.rope.dimension_sections` (`4`).
const MROPE_SECTION_COUNT: usize = 4;
/// Bytes per `f32` / `i32` element (`4`).
const FOUR_BYTES: usize = 4;

/// Strongly-typed `model.json` descriptor inside a `strata` pack directory.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StrataModelJson {
    /// Machine model identifier declared in `model.json`.
    #[serde(default)]
    pub model_name: String,
    /// Human-readable display label declared in `model.json`.
    #[serde(default)]
    pub display_name: String,
    /// Model family name declared in `model.json`.
    #[serde(default)]
    pub family: String,
    /// Base architecture origin (e.g. `"Qwen3.8-Flash-Next"`).
    #[serde(default)]
    pub base_model: String,
    /// Quantization build name (e.g. `"Q3_K"`, `"NVFP4"`).
    #[serde(default)]
    pub build: String,
    /// Declared latent expert dimension (`1792` for 145B, `1280` for 120B).
    #[serde(default)]
    pub latent_dim: Option<usize>,
    /// Pack format string (e.g. `"strata pack index v3"`).
    #[serde(default)]
    pub pack_format: String,
    /// Present only on native ferrisLM asset manifests; must be `None` for Strata packs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format_version: Option<u32>,
}

/// Per-Layer Embedding (`PLE`) n-gram hash and dilated convolution configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrataPleConfig {
    /// Layer indices running a PLE residual update before `hc_attn` (e.g. `[1]`).
    pub layers: Vec<usize>,
    /// N-gram window width (`3` = bigram + trigram).
    pub ngram_size: usize,
    /// Hash heads per n-gram order (`8`, yielding `(3 - 1) * 8 = 16` heads total).
    pub heads_per_ngram: usize,
    /// Total gathered heads per token (`(ngram_size - 1) * heads_per_ngram = 16`).
    pub total_heads: usize,
    /// Width of each gathered PLE table row (`160`, with `16 * 160 = n_embd = 2560`).
    pub head_dim: usize,
    /// Depthwise dilated causal convolution kernel width (`4`).
    pub conv_kernel: usize,
    /// Normalized PLE history rows retained per sequence (`(conv_kernel - 1) * ngram_size = 9`).
    pub hist_rows: usize,
    /// EOS cut token ID propagated forward into older n-gram slots (`248044`).
    pub eos_token_id: i32,
    /// Image placeholder token ID (`248056`).
    pub image_token_id: i32,
    /// Per-position 64-bit hash multipliers (`len == ngram_size`).
    pub layer_multipliers: Vec<u64>,
    /// Per-head prime/odd modulo bucket counts (`len == total_heads`).
    pub head_vocab_sizes: Vec<u64>,
    /// Per-head base row offsets into `per_layer_token_embd.weight` (`len == total_heads`).
    pub head_offsets: Vec<u64>,
}

/// Complete validated geometry of a `qwen4exp` trunk parsed from `model-skeleton.gguf`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrataGeometry {
    /// Hidden embedding dimension `H` (`2560`).
    pub n_embd: usize,
    /// Number of transformer layers `L` (`48`).
    pub n_layers: usize,
    /// Maximum trained context length (`262144`).
    pub trained_context_len: usize,
    /// Vocabulary size (`248320`).
    pub n_vocab: usize,
    /// `RMSNorm` / L2-norm epsilon (`1e-6`).
    pub rms_eps: f32,
    /// `RoPE` base frequency (`1e7`).
    pub rope_freq_base: f64,
    /// Rotated sub-dimension per head (`64`, `NeoX` half-split).
    pub n_rot: usize,
    /// Interleaved M-RoPE section sizes (`[11, 11, 10, 0]`, sum = `n_rot / 2 = 32`).
    pub mrope_sections: [usize; MROPE_SECTION_COUNT],
    /// Per-layer mask: `true` for Gated `DeltaNet` recurrent layer, `false` for QSA indexed attention.
    pub recurrent_layers: Vec<bool>,
    /// Full-attention interval (`4`: layers `3, 7, ..., 47`).
    pub qsa_interval: usize,
    /// GDN key/value head state dimension `S` (`128`).
    pub ssm_state_size: usize,
    /// GDN key/query head count `h_k` (`16`).
    pub ssm_k_heads: usize,
    /// GDN value head count `h_v` (`48`, multiple of `ssm_k_heads`).
    pub ssm_v_heads: usize,
    /// GDN causal depthwise conv kernel width (`4`).
    pub ssm_d_conv: usize,
    /// GDN value projection width `V = ssm_state_size * ssm_v_heads` (`6144`).
    pub ssm_value_dim: usize,
    /// GDN QKV conv channel width `C = 2 * S * h_k + S * h_v` (`10240`).
    pub ssm_conv_channels: usize,
    /// QSA query head count (`24`).
    pub n_head: usize,
    /// QSA KV head count (`2`, divides `n_head`).
    pub n_head_kv: usize,
    /// QSA head dimension (`256`, key == value).
    pub head_dim: usize,
    /// Lightning Indexer query head count (`4`).
    pub idx_q_heads: usize,
    /// Lightning Indexer key dimension (`128`).
    pub idx_key_dim: usize,
    /// Lightning Indexer key pooling compression block size `r` (`4`).
    pub idx_block: usize,
    /// Lightning Indexer selected cell budget (`2048`).
    pub idx_top_k: usize,
    /// Hyper-connection residual stream count `hc` (`4`).
    pub hc_count: usize,
    /// Hyper-connection bottleneck rank `hc_lr` (`320`).
    pub hc_low_rank: usize,
    /// Routed expert count per layer `E` (`512`).
    pub n_expert: usize,
    /// Active routed experts per token `K` (`10`).
    pub n_expert_used: usize,
    /// Routed expert SwiGLU intermediate width `FF` (`640`).
    pub n_ff: usize,
    /// Shared expert SwiGLU intermediate width (`640`).
    pub n_ff_shared: usize,
    /// Per-Layer Embedding (`PLE`) configuration.
    pub ple: StrataPleConfig,
    /// Default sampling temperature declared in GGUF metadata (`1.0`).
    pub default_temp: f32,
    /// Default sampling `top_p` declared in GGUF metadata (`0.95`).
    pub default_top_p: f32,
    /// Default sampling `top_k` declared in GGUF metadata (`20`).
    pub default_top_k: usize,
    /// Primary EOS token ID (`248046`, `<|im_end|>`).
    pub eos_token_id: u32,
    /// Padding / `<|endoftext|>` token ID (`248044`).
    pub pad_token_id: u32,
    /// Whether BOS should be prepended automatically (`false`).
    pub add_bos_token: bool,
}

impl StrataGeometry {
    /// Flattened hyper-connection residual width (`hc_count * n_embd = 10240`).
    #[inline]
    #[must_use]
    pub const fn hc_dim(&self) -> usize {
        self.hc_count * self.n_embd
    }

    /// Returns `true` when `layer` is a QSA indexed full-attention layer.
    #[inline]
    #[must_use]
    pub fn is_qsa_layer(&self, layer: usize) -> bool {
        self.recurrent_layers.get(layer).is_some_and(|&rec| !rec)
    }

    /// Returns `true` when `layer` carries a PLE block applied before `hc_attn`.
    #[inline]
    #[must_use]
    pub fn is_ple_layer(&self, layer: usize) -> bool {
        self.ple.layers.contains(&layer)
    }

    /// Number of GDN recurrent layers.
    #[must_use]
    pub fn num_gdn_layers(&self) -> usize {
        self.recurrent_layers.iter().filter(|&&b| b).count()
    }

    /// Number of QSA indexed full-attention layers.
    #[must_use]
    pub fn num_qsa_layers(&self) -> usize {
        self.recurrent_layers.iter().filter(|&&b| !b).count()
    }
}

/// Quantization format of routed latent experts (`experts.bin`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StrataExpertFormat {
    /// `Q3_K` (`11`) gate/up + `IQ4_NL` (`20`) down + shared per-layer `scales/l*.f32` column scales.
    Q3kIq4Nl,
    /// `NVFP4` (`40`) gate/up/down + per-expert 16-byte `[s_gate, s_up, s_down, 0]` tail (no `scales/`).
    Nvfp4,
}

/// Validated byte layout of one layer's routed latent expert blobs from `native_experts.txt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StrataLayerExpertSpec {
    /// Layer index (`0..n_layers`).
    pub layer: usize,
    /// Expert weight format (`Q3kIq4Nl` or `Nvfp4`).
    pub format: StrataExpertFormat,
    /// Latent input/output width `ELL` (`1792` or `1280`).
    pub latent_dim: usize,
    /// Intermediate SwiGLU width `FF` (`640`).
    pub expert_ff: usize,
    /// Byte offset of expert `0` of this layer in `experts.bin`.
    pub layer_offset: u64,
    /// Total bytes per expert blob (including 16-byte tail for `Nvfp4`).
    pub blob_bytes: usize,
    /// Bytes per `gate` / `up` row (`[ELL]`).
    pub gu_row_bytes: usize,
    /// Bytes per `down` row (`[FF]`).
    pub down_row_bytes: usize,
    /// Offset of `up` matrix inside an expert blob (`expert_ff * gu_row_bytes`).
    pub up_offset: usize,
    /// Offset of `down` matrix inside an expert blob (`2 * up_offset`).
    pub down_offset: usize,
    /// Offset of the 16-byte `NVFP4` scale tail (`Some(down_offset + latent_dim * down_row_bytes)` or `None`).
    pub tail_offset: Option<usize>,
}

/// Parsed `native_experts.txt` v6 manifest across all layers.
#[derive(Debug, Clone)]
pub struct StrataExpertsManifest {
    /// Manifest format version (`1..=6`).
    pub version: u32,
    /// Uniform expert format (`Q3kIq4Nl` or `Nvfp4`).
    pub format: StrataExpertFormat,
    /// Latent dimension `ELL` (`1792` or `1280`).
    pub latent_dim: usize,
    /// Expert SwiGLU width `FF` (`640`).
    pub expert_ff: usize,
    /// Expert count per layer `E` (`512`).
    pub n_expert: usize,
    /// Exact required byte size of `experts.bin`.
    pub total_bytes: u64,
    /// Maximum `blob_bytes` across layers.
    pub max_blob_bytes: usize,
    /// Per-layer expert specifications indexed by `layer`.
    pub layers: Vec<StrataLayerExpertSpec>,
}

/// Validated summary of `index.txt` (`# strata pack index v3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StrataIndexSummary {
    /// Declared version (`1..=3`).
    pub version: u32,
    /// Required arena alignment in bytes (`64`).
    pub align: u64,
    /// Expected byte size of `dense.bin`.
    pub pool_bytes: u64,
    /// Validated tensor row count.
    pub tensor_count: usize,
}

fn req_usize(hdr: &StrataGgufHeader, key: &str) -> Result<usize> {
    let val = hdr
        .metadata
        .get(key)
        .ok_or_else(|| Error::Config(format!("model-skeleton.gguf missing required KV '{key}'")))?
        .as_u64()
        .ok_or_else(|| {
            Error::Config(format!(
                "model-skeleton.gguf KV '{key}' is not an unsigned int"
            ))
        })?;
    usize::try_from(val).map_err(|_e| {
        Error::Config(format!(
            "model-skeleton.gguf KV '{key}'={val} overflows usize"
        ))
    })
}

fn req_f64(hdr: &StrataGgufHeader, key: &str) -> Result<f64> {
    let v = hdr
        .metadata
        .get(key)
        .ok_or_else(|| Error::Config(format!("model-skeleton.gguf missing required KV '{key}'")))?
        .as_f64()
        .ok_or_else(|| Error::Config(format!("model-skeleton.gguf KV '{key}' is not numeric")))?;
    if !v.is_finite() {
        return Err(Error::Config(format!(
            "model-skeleton.gguf KV '{key}' is non-finite ({v})"
        )));
    }
    Ok(v)
}

fn req_u64_vec(hdr: &StrataGgufHeader, key: &str) -> Result<Vec<u64>> {
    hdr.metadata
        .get(key)
        .ok_or_else(|| Error::Config(format!("model-skeleton.gguf missing required KV '{key}'")))?
        .to_u64_vec()
        .ok_or_else(|| {
            Error::Config(format!(
                "model-skeleton.gguf KV '{key}' is not an int array"
            ))
        })
}

/// Parse and strictly validate [`StrataGeometry`] from a `model-skeleton.gguf` header (`L189.A`).
///
/// # Errors
/// Returns [`Error::Config`] or [`Error::InvalidShape`] if any required KV is absent or inconsistent.
pub fn parse_skeleton_geometry(hdr: &StrataGgufHeader) -> Result<StrataGeometry> {
    parse_skeleton_geometry_for_shard(hdr, true, None)
}

/// Parse and strictly validate [`StrataGeometry`] for a full or layer-sliced `model-skeleton.gguf`.
///
/// When `include_head_io` is `true`, `token_embd.weight` is required. On worker shards
/// (`include_head_io == false`) where `token_embd.weight` was stripped, `n_vocab` is derived from
/// `tokenizer.ggml.tokens`, `qwen4exp.vocab_size`, or `fallback_vocab` (e.g. `tokenizer.json`).
///
/// # Errors
/// Returns [`Error::Config`] or [`Error::InvalidShape`] if any required KV is absent or inconsistent.
pub fn parse_skeleton_geometry_for_shard(
    hdr: &StrataGgufHeader,
    include_head_io: bool,
    fallback_vocab: Option<usize>,
) -> Result<StrataGeometry> {
    let arch = hdr
        .metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            Error::Config("model-skeleton.gguf missing general.architecture".to_owned())
        })?;
    if arch != STRATA_ARCH_QWEN4EXP {
        return Err(Error::Config(format!(
            "unsupported strata skeleton architecture '{arch}' (expected '{STRATA_ARCH_QWEN4EXP}')"
        )));
    }

    let n_layers = req_usize(hdr, "qwen4exp.block_count")?;
    let trained_context_len = req_usize(hdr, "qwen4exp.context_length")?;
    let n_embd = req_usize(hdr, "qwen4exp.embedding_length")?;
    let n_head = req_usize(hdr, "qwen4exp.attention.head_count")?;
    let n_head_kv = req_usize(hdr, "qwen4exp.attention.head_count_kv")?;
    let key_len = req_usize(hdr, "qwen4exp.attention.key_length")?;
    let val_len = req_usize(hdr, "qwen4exp.attention.value_length")?;
    if key_len != val_len || key_len == 0 {
        return Err(Error::InvalidShape(format!(
            "qwen4exp key_length ({key_len}) must equal non-zero value_length ({val_len})"
        )));
    }
    if n_head_kv == 0 || !n_head.is_multiple_of(n_head_kv) {
        return Err(Error::InvalidShape(format!(
            "qwen4exp head_count ({n_head}) must be a positive multiple of head_count_kv ({n_head_kv})"
        )));
    }

    let n_rot = req_usize(hdr, "qwen4exp.rope.dimension_count")?;
    let rope_freq_base = req_f64(hdr, "qwen4exp.rope.freq_base")?;
    let rms_eps =
        super::num::f64_to_f32(req_f64(hdr, "qwen4exp.attention.layer_norm_rms_epsilon")?);
    if rms_eps <= 0.0 || rope_freq_base <= 0.0 || n_rot == 0 || !n_rot.is_multiple_of(2) {
        return Err(Error::Config(format!(
            "invalid qwen4exp norm/RoPE params: eps={rms_eps}, freq_base={rope_freq_base}, n_rot={n_rot}"
        )));
    }

    let raw_sections = req_u64_vec(hdr, "qwen4exp.rope.dimension_sections")?;
    if raw_sections.len() != MROPE_SECTION_COUNT {
        return Err(Error::Config(format!(
            "qwen4exp.rope.dimension_sections has {} entries, expected {MROPE_SECTION_COUNT}",
            raw_sections.len()
        )));
    }
    let mut mrope_sections = [0usize; MROPE_SECTION_COUNT];
    let mut section_sum = 0usize;
    for (dst, &v) in mrope_sections.iter_mut().zip(raw_sections.iter()) {
        *dst = usize::try_from(v)
            .map_err(|_e| Error::Config("mrope section overflows usize".to_owned()))?;
        section_sum = section_sum.saturating_add(*dst);
    }
    let half_rot = n_rot.div_euclid(2);
    if section_sum != half_rot {
        return Err(Error::Config(format!(
            "qwen4exp.rope.dimension_sections sum {section_sum} != n_rot/2 ({half_rot})"
        )));
    }

    let ssm_d_conv = req_usize(hdr, "qwen4exp.ssm.conv_kernel")?;
    let ssm_state_size = req_usize(hdr, "qwen4exp.ssm.state_size")?;
    let group_heads = req_usize(hdr, "qwen4exp.ssm.group_count")?;
    let step_heads = req_usize(hdr, "qwen4exp.ssm.time_step_rank")?;
    let ssm_value_dim = req_usize(hdr, "qwen4exp.ssm.inner_size")?;
    if ssm_d_conv < 2
        || ssm_state_size == 0
        || group_heads == 0
        || !step_heads.is_multiple_of(group_heads)
        || ssm_value_dim != ssm_state_size * step_heads
    {
        return Err(Error::InvalidShape(format!(
            "invalid qwen4exp SSM shape: d_conv={ssm_d_conv}, S={ssm_state_size}, hk={group_heads}, hv={step_heads}, V={ssm_value_dim}"
        )));
    }
    let ssm_conv_channels = 2 * ssm_state_size * group_heads + ssm_value_dim;

    let qsa_interval = req_usize(hdr, "qwen4exp.full_attention_interval")?;
    let recurrent_layers = hdr
        .metadata
        .get("qwen4exp.attention.recurrent_layers")
        .and_then(|v| v.as_bool_slice())
        .ok_or_else(|| {
            Error::Config("missing qwen4exp.attention.recurrent_layers bool array".to_owned())
        })?
        .to_vec();
    if recurrent_layers.len() != n_layers || n_layers == 0 {
        return Err(Error::InvalidShape(format!(
            "recurrent_layers len {} != block_count {n_layers}",
            recurrent_layers.len()
        )));
    }

    let (idx_q_heads, idx_key_dim, idx_top_k, idx_block) =
        parse_indexer_section(hdr, &recurrent_layers, key_len, n_rot)?;

    let hc_count = req_usize(hdr, "qwen4exp.hyper_connection.count")?;
    let hc_low_rank = req_usize(hdr, "qwen4exp.hyper_connection.low_rank")?;
    let n_expert = req_usize(hdr, "qwen4exp.expert_count")?;
    let n_expert_used = req_usize(hdr, "qwen4exp.expert_used_count")?;
    let n_ff = req_usize(hdr, "qwen4exp.expert_feed_forward_length")?;
    let n_ff_shared = req_usize(hdr, "qwen4exp.expert_shared_feed_forward_length")?;
    if hc_count == 0
        || hc_low_rank == 0
        || n_expert == 0
        || n_expert_used == 0
        || n_expert_used > n_expert
        || n_ff == 0
        || n_ff_shared == 0
    {
        return Err(Error::InvalidShape(
            "qwen4exp HC / MoE dimensions must be positive with top_k <= n_expert".to_owned(),
        ));
    }

    let ple = parse_ple_section(hdr, n_layers, n_embd)?;

    let n_vocab = super::shard_slice::resolve_shard_vocab_from_header(
        hdr,
        n_embd,
        include_head_io,
        fallback_vocab,
    )?;

    let opt_f32 = |key: &str, fallback: f32| -> f32 {
        hdr.metadata
            .get(key)
            .and_then(super::gguf_header::StrataGgufValue::as_f64)
            .map_or(fallback, super::num::f64_to_f32)
    };
    let default_temp = opt_f32("general.sampling.temp", 1.0);
    let default_top_p = opt_f32("general.sampling.top_p", 0.95);
    let default_top_k = hdr
        .metadata
        .get("general.sampling.top_k")
        .and_then(super::gguf_header::StrataGgufValue::as_u64)
        .map_or(20, |v| usize::try_from(v).unwrap_or(20));
    let eos_token_id = u32::try_from(req_usize(hdr, "tokenizer.ggml.eos_token_id")?)
        .map_err(|_e| Error::Config("eos_token_id overflows u32".to_owned()))?;
    let pad_token_id = hdr
        .metadata
        .get("tokenizer.ggml.padding_token_id")
        .and_then(super::gguf_header::StrataGgufValue::as_u64)
        .map_or(eos_token_id, |v| u32::try_from(v).unwrap_or(eos_token_id));
    let add_bos_token = hdr
        .metadata
        .get("tokenizer.ggml.add_bos_token")
        .and_then(super::gguf_header::StrataGgufValue::as_bool)
        .is_some_and(std::convert::identity);

    Ok(StrataGeometry {
        n_embd,
        n_layers,
        trained_context_len,
        n_vocab,
        rms_eps,
        rope_freq_base,
        n_rot,
        mrope_sections,
        recurrent_layers,
        qsa_interval,
        ssm_state_size,
        ssm_k_heads: group_heads,
        ssm_v_heads: step_heads,
        ssm_d_conv,
        ssm_value_dim,
        ssm_conv_channels,
        n_head,
        n_head_kv,
        head_dim: key_len,
        idx_q_heads,
        idx_key_dim,
        idx_block,
        idx_top_k,
        hc_count,
        hc_low_rank,
        n_expert,
        n_expert_used,
        n_ff,
        n_ff_shared,
        ple,
        default_temp,
        default_top_p,
        default_top_k,
        eos_token_id,
        pad_token_id,
        add_bos_token,
    })
}

fn parse_indexer_section(
    hdr: &StrataGgufHeader,
    recurrent_layers: &[bool],
    key_len: usize,
    n_rot: usize,
) -> Result<(usize, usize, usize, usize)> {
    let n_layers = recurrent_layers.len();
    let idx_q_heads = req_usize(hdr, "qwen4exp.attention.indexer.head_count")?;
    let idx_key_dim = req_usize(hdr, "qwen4exp.attention.indexer.key_length")?;
    let idx_top_k = req_usize(hdr, "qwen4exp.attention.indexer.top_k")?;
    let compress = req_u64_vec(hdr, "qwen4exp.attention.compress_ratios")?;
    if compress.len() != n_layers {
        return Err(Error::InvalidShape(format!(
            "compress_ratios len {} != block_count {n_layers}",
            compress.len()
        )));
    }
    let mut idx_block = 0usize;
    for (l, (&is_rec, &cr)) in recurrent_layers.iter().zip(compress.iter()).enumerate() {
        if is_rec {
            if cr != 0 {
                return Err(Error::Config(format!(
                    "recurrent layer {l} has non-zero compress_ratio {cr}"
                )));
            }
        } else {
            let ratio = usize::try_from(cr)
                .map_err(|_e| Error::Config("compress_ratio overflow".to_owned()))?;
            if ratio < 2 || (idx_block != 0 && idx_block != ratio) {
                return Err(Error::Config(format!(
                    "QSA layer {l} has inconsistent compress_ratio {ratio} (prev {idx_block})"
                )));
            }
            idx_block = ratio;
        }
    }
    if idx_block == 0 {
        idx_block = 4;
    }
    if n_rot > key_len || n_rot > idx_key_dim {
        return Err(Error::InvalidShape(format!(
            "n_rot ({n_rot}) exceeds head_dim ({key_len}) or idx_key_dim ({idx_key_dim})"
        )));
    }
    Ok((idx_q_heads, idx_key_dim, idx_top_k, idx_block))
}

fn parse_ple_section(
    hdr: &StrataGgufHeader,
    n_layers: usize,
    n_embd: usize,
) -> Result<StrataPleConfig> {
    let layers: Vec<usize> = req_u64_vec(hdr, "qwen4exp.ple.layers")?
        .into_iter()
        .map(|v| {
            let idx = usize::try_from(v)
                .map_err(|_e| Error::Config("ple layer index overflow".to_owned()))?;
            if idx >= n_layers {
                return Err(Error::Config(format!(
                    "ple layer {idx} >= block_count {n_layers}"
                )));
            }
            Ok(idx)
        })
        .collect::<Result<_>>()?;
    let ngram_size = req_usize(hdr, "qwen4exp.ple.ngram_size")?;
    let heads_per_ngram = req_usize(hdr, "qwen4exp.ple.heads_per_ngram")?;
    let conv_kernel = req_usize(hdr, "qwen4exp.ple.conv_kernel")?;
    let eos_token_id = i32::try_from(req_usize(hdr, "qwen4exp.ple.eos_token_id")?)
        .map_err(|_e| Error::Config("ple.eos_token_id overflows i32".to_owned()))?;
    let image_token_id = i32::try_from(req_usize(hdr, "qwen4exp.ple.image_token_id")?)
        .map_err(|_e| Error::Config("ple.image_token_id overflows i32".to_owned()))?;
    let head_dim = req_usize(hdr, "qwen4exp.embedding_length_per_layer_input")?;
    if ngram_size < 2 || heads_per_ngram == 0 || conv_kernel < 2 {
        return Err(Error::Config(
            "invalid qwen4exp.ple ngram_size / heads_per_ngram / conv_kernel".to_owned(),
        ));
    }
    let total_heads = (ngram_size - 1) * heads_per_ngram;
    if total_heads * head_dim != n_embd {
        return Err(Error::InvalidShape(format!(
            "PLE heads ({total_heads}) * head_dim ({head_dim}) != n_embd ({n_embd})"
        )));
    }
    let layer_multipliers = req_u64_vec(hdr, "qwen4exp.ple.layer_multipliers")?;
    let head_offsets = req_u64_vec(hdr, "qwen4exp.ple.head_offsets")?;
    let head_vocab_sizes = req_u64_vec(hdr, "qwen4exp.ple.head_vocab_sizes")?;
    if layer_multipliers.len() != ngram_size
        || head_offsets.len() != total_heads
        || head_vocab_sizes.len() != total_heads
        || head_vocab_sizes.contains(&0)
    {
        return Err(Error::Config(
            "qwen4exp.ple multiplier / head_offsets / head_vocab_sizes mismatch".to_owned(),
        ));
    }
    Ok(StrataPleConfig {
        layers,
        ngram_size,
        heads_per_ngram,
        total_heads,
        head_dim,
        conv_kernel,
        hist_rows: (conv_kernel - 1) * ngram_size,
        eos_token_id,
        image_token_id,
        layer_multipliers,
        head_vocab_sizes,
        head_offsets,
    })
}

fn parse_header_tag_usize(line: &str, marker: &str) -> Result<Option<usize>> {
    let Some(pos) = line.find(marker) else {
        return Ok(None);
    };
    let rest = &line[pos + marker.len()..];
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    if digits.is_empty() {
        return Err(Error::Config(format!(
            "malformed '{marker}' tag in native_experts.txt header: {line}"
        )));
    }
    let val = digits.parse::<usize>().map_err(|e| {
        Error::Config(format!(
            "invalid integer after '{marker}' in native_experts.txt: {e}"
        ))
    })?;
    Ok(Some(val))
}

/// Parse and validate `native_experts.txt` (`# strata native experts v6`) against `geom` (`L189.A`).
///
/// # Errors
/// Returns [`Error::Config`] or [`Error::InvalidShape`] on bad magic, unsupported version,
/// unknown expert types, inconsistent blob sizes, or non-contiguous layer offsets.
pub fn parse_native_experts_txt(
    text: &str,
    geom: &StrataGeometry,
) -> Result<StrataExpertsManifest> {
    parse_native_experts_txt_for_range(text, geom, None)
}

/// Parse and validate a full or layer-sliced `native_experts.txt` against `geom`.
///
/// When `layer_range` is `Some(start..end)`, every layer in `start..end` must appear with
/// contiguous offsets starting at `0`, layers outside `start..end` must be absent (filled with
/// zero-offset, zero-blob placeholders so `layers.len() == geom.n_layers`), and empty ranges
/// (`0..0` coordinator shards) produce `total_bytes = 0`.
///
/// # Errors
/// Returns [`Error::Config`] or [`Error::InvalidShape`] on bad magic, unsupported version,
/// out-of-range layers, unknown expert types, inconsistent blob sizes, or non-contiguous offsets.
pub fn parse_native_experts_txt_for_range(
    text: &str,
    geom: &StrataGeometry,
    layer_range: Option<Range<usize>>,
) -> Result<StrataExpertsManifest> {
    let n_layers = geom.n_layers;
    let active_range = match layer_range {
        Some(range) => {
            if range.start > range.end || range.end > n_layers {
                return Err(Error::Config(format!(
                    "native_experts.txt invalid shard layer_range {range:?} for block_count {n_layers}"
                )));
            }
            range
        }
        None => 0..n_layers,
    };
    let mut version: Option<u32> = None;
    let mut header_mentions_nvfp4 = false;
    let mut n_expert = geom.n_expert;
    let mut latent_dim = geom.n_embd;
    let mut expert_ff = geom.n_ff;
    let mut layer_specs: Vec<Option<StrataLayerExpertSpec>> = vec![None; geom.n_layers];

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('#') {
            if let Some(after) = line.strip_prefix(NATIVE_EXPERTS_MAGIC_PREFIX) {
                let ver_digits: String = after.chars().take_while(char::is_ascii_digit).collect();
                let ver = ver_digits.parse::<u32>().map_err(|e| {
                    Error::Config(format!(
                        "invalid native_experts.txt version in '{line}': {e}"
                    ))
                })?;
                if ver == 0 || ver > MAX_NATIVE_EXPERTS_VERSION {
                    return Err(Error::Config(format!(
                        "unsupported native_experts.txt version v{ver} (supported 1..={MAX_NATIVE_EXPERTS_VERSION})"
                    )));
                }
                version = Some(ver);
                if line.to_ascii_uppercase().contains("NVFP4") {
                    header_mentions_nvfp4 = true;
                }
                if let Some(ne) = parse_header_tag_usize(line, "n_expert ")? {
                    n_expert = ne;
                }
                if let Some(eb) = parse_header_tag_usize(line, "expert_embd ")? {
                    latent_dim = eb;
                }
                if let Some(ef) = parse_header_tag_usize(line, "expert_ff ")? {
                    expert_ff = ef;
                }
            }
            continue;
        }

        let parts: Vec<&str> = line.split_whitespace().collect();
        let [p_layer, p_gu, p_d, p_off, p_blob, ..] = parts.as_slice() else {
            return Err(Error::Config(format!(
                "native_experts.txt malformed row (expected >=5 columns): '{line}'"
            )));
        };
        let layer = p_layer
            .parse::<usize>()
            .map_err(|e| Error::Config(format!("native_experts.txt bad layer '{line}': {e}")))?;
        let gu_type = p_gu
            .parse::<u32>()
            .map_err(|e| Error::Config(format!("native_experts.txt bad gu_type '{line}': {e}")))?;
        let d_type = p_d
            .parse::<u32>()
            .map_err(|e| Error::Config(format!("native_experts.txt bad d_type '{line}': {e}")))?;
        let layer_offset = p_off
            .parse::<u64>()
            .map_err(|e| Error::Config(format!("native_experts.txt bad offset '{line}': {e}")))?;
        let declared_blob = p_blob
            .parse::<usize>()
            .map_err(|e| Error::Config(format!("native_experts.txt bad blob '{line}': {e}")))?;

        if layer >= geom.n_layers {
            return Err(Error::Config(format!(
                "native_experts.txt layer {layer} >= block_count {}",
                geom.n_layers
            )));
        }
        if !active_range.contains(&layer) {
            return Err(Error::Config(format!(
                "native_experts.txt layer {layer} falls outside shard range {active_range:?}"
            )));
        }
        let format = match (gu_type, d_type) {
            (STRATA_TYPE_Q3_K, STRATA_TYPE_IQ4_NL) => StrataExpertFormat::Q3kIq4Nl,
            (STRATA_TYPE_NVFP4, STRATA_TYPE_NVFP4) => StrataExpertFormat::Nvfp4,
            _ => {
                return Err(Error::Config(format!(
                    "native_experts.txt layer {layer}: unsupported latent expert types (gu={gu_type}, dn={d_type}); expected (11,20) Q3_K/IQ4_NL or (40,40) NVFP4"
                )));
            }
        };
        let gu_row_bytes = strata_type_row_bytes(gu_type, latent_dim)?;
        let down_row_bytes = strata_type_row_bytes(d_type, expert_ff)?;
        let up_offset = expert_ff.checked_mul(gu_row_bytes).ok_or_else(|| {
            Error::InvalidShape("native_experts.txt up_offset overflow".to_owned())
        })?;
        let down_offset = up_offset.checked_mul(2).ok_or_else(|| {
            Error::InvalidShape("native_experts.txt down_offset overflow".to_owned())
        })?;
        let dn_bytes = latent_dim.checked_mul(down_row_bytes).ok_or_else(|| {
            Error::InvalidShape("native_experts.txt dn_bytes overflow".to_owned())
        })?;
        let base_bytes = down_offset.checked_add(dn_bytes).ok_or_else(|| {
            Error::InvalidShape("native_experts.txt blob size overflow".to_owned())
        })?;
        let (tail_offset, expected_blob) = match format {
            StrataExpertFormat::Q3kIq4Nl => (None, base_bytes),
            StrataExpertFormat::Nvfp4 => (Some(base_bytes), base_bytes + NVFP4_EXPERT_TAIL_BYTES),
        };
        if declared_blob != expected_blob {
            return Err(Error::InvalidShape(format!(
                "native_experts.txt layer {layer}: declared blob {declared_blob} B != derived {expected_blob} B (ELL={latent_dim}, FF={expert_ff})"
            )));
        }
        let spec_slot = layer_specs.get_mut(layer).ok_or_else(|| {
            Error::Config(format!("native_experts.txt layer {layer} out of range"))
        })?;
        if spec_slot.is_some() {
            return Err(Error::Config(format!(
                "native_experts.txt duplicate entry for layer {layer}"
            )));
        }
        *spec_slot = Some(StrataLayerExpertSpec {
            layer,
            format,
            latent_dim,
            expert_ff,
            layer_offset,
            blob_bytes: expected_blob,
            gu_row_bytes,
            down_row_bytes,
            up_offset,
            down_offset,
            tail_offset,
        });
    }

    let ver = version.ok_or_else(|| {
        Error::Config("native_experts.txt missing '# strata native experts v<N>' header".to_owned())
    })?;
    if n_expert != geom.n_expert || expert_ff != geom.n_ff || latent_dim == 0 {
        return Err(Error::InvalidShape(format!(
            "native_experts.txt geometry (E={n_expert}, FF={expert_ff}, ELL={latent_dim}) disagrees with skeleton (E={}, FF={})",
            geom.n_expert, geom.n_ff
        )));
    }

    super::shard_slice::finalize_native_experts_layers(
        layer_specs,
        &active_range,
        (ver, n_expert, latent_dim, expert_ff, header_mentions_nvfp4),
    )
}

/// Parse and strictly validate `index.txt` (`# strata pack index v3`, `L189.A`).
///
/// # Errors
/// Returns [`Error::Config`] on bad magic, unsupported version, malformed rows, or count mismatch.
pub fn parse_pack_index_txt(text: &str) -> Result<StrataIndexSummary> {
    let mut version: Option<u32> = None;
    let mut align: Option<u64> = None;
    let mut pool_bytes: Option<u64> = None;
    let mut declared_tensors: Option<usize> = None;
    let mut rows = 0usize;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('#') {
            if let Some(after) = line.strip_prefix(PACK_INDEX_MAGIC_PREFIX) {
                let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
                let ver = digits.parse::<u32>().map_err(|e| {
                    Error::Config(format!("index.txt invalid version header '{line}': {e}"))
                })?;
                if ver == 0 || ver > MAX_PACK_INDEX_VERSION {
                    return Err(Error::Config(format!(
                        "index.txt unsupported version v{ver} (supported 1..={MAX_PACK_INDEX_VERSION})"
                    )));
                }
                version = Some(ver);
            } else if line.starts_with("# align ") {
                let tok: Vec<&str> = line.split_whitespace().collect();
                if let [_, "align", t_al, "pool", t_pl, "tensors", t_tn] = tok.as_slice() {
                    align = Some(
                        t_al.parse::<u64>()
                            .map_err(|e| Error::Config(format!("index.txt invalid align: {e}")))?,
                    );
                    pool_bytes = Some(t_pl.parse::<u64>().map_err(|e| {
                        Error::Config(format!("index.txt invalid pool bytes: {e}"))
                    })?);
                    declared_tensors = Some(t_tn.parse::<usize>().map_err(|e| {
                        Error::Config(format!("index.txt invalid tensor count: {e}"))
                    })?);
                }
            }
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() != PACK_INDEX_COLUMNS {
            return Err(Error::Config(format!(
                "index.txt row has {} columns (expected {PACK_INDEX_COLUMNS}): '{line}'",
                cols.len()
            )));
        }
        rows += 1;
    }

    let ver = version.ok_or_else(|| {
        Error::Config("index.txt missing '# strata pack index v<N>' header".to_owned())
    })?;
    let (Some(a), Some(p), Some(expected_rows)) = (align, pool_bytes, declared_tensors) else {
        return Err(Error::Config(
            "index.txt missing '# align <A> pool <P> tensors <T>' header".to_owned(),
        ));
    };
    if a == 0 || p == 0 || rows != expected_rows {
        return Err(Error::Config(format!(
            "index.txt mismatch: align={a}, pool={p}, parsed_rows={rows} vs declared={expected_rows}"
        )));
    }
    Ok(StrataIndexSummary {
        version: ver,
        align: a,
        pool_bytes: p,
        tensor_count: rows,
    })
}

/// Parse and validate `labels.bin` (`n_layers * n_expert` little-endian `i32` group indices),
/// returning `(labels_u8, num_groups)` (`L189.A`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if byte length disagrees or any group label is negative or `>= expected_groups`.
pub fn parse_expert_labels(
    raw: &[u8],
    n_layers: usize,
    n_expert: usize,
    expected_groups: usize,
) -> Result<Vec<u8>> {
    let want_count = n_layers
        .checked_mul(n_expert)
        .ok_or_else(|| Error::InvalidShape("labels.bin element count overflow".to_owned()))?;
    let want_bytes = want_count
        .checked_mul(FOUR_BYTES)
        .ok_or_else(|| Error::InvalidShape("labels.bin byte count overflow".to_owned()))?;
    if raw.len() != want_bytes {
        return Err(Error::InvalidShape(format!(
            "labels.bin length {} B != expected {want_bytes} B ({n_layers} x {n_expert} i32)",
            raw.len()
        )));
    }
    if expected_groups == 0 || expected_groups > usize::from(u8::MAX) {
        return Err(Error::InvalidShape(format!(
            "invalid latent group count {expected_groups}"
        )));
    }
    let (quads, _) = raw.as_chunks::<FOUR_BYTES>();
    let mut out = Vec::with_capacity(want_count);
    for (idx, q) in quads.iter().enumerate() {
        let g = i32::from_le_bytes(*q);
        let Ok(g_u8) = u8::try_from(g) else {
            return Err(Error::InvalidShape(format!(
                "labels.bin entry {idx} has out-of-range group {g} (expected 0..{expected_groups})"
            )));
        };
        if usize::from(g_u8) >= expected_groups {
            return Err(Error::InvalidShape(format!(
                "labels.bin entry {idx} has out-of-range group {g} (expected 0..{expected_groups})"
            )));
        }
        out.push(g_u8);
    }
    Ok(out)
}

/// Parse and invert per-layer `Q3_K` shared column scales `l{0..L-1}.f32` (`inv[c] = 1 / s[c]`)
/// from an in-memory map (`L191.C`), enforcing upstream's strict all-or-none contract.
///
/// # Errors
/// Returns [`Error::Config`] or [`Error::InvalidShape`] if `Q3_K` scales are missing/truncated/non-positive
/// or if an `NVFP4` pack unexpectedly ships scale entries.
pub fn parse_colscale_inverses_from_map(
    scales: &BTreeMap<usize, Vec<u8>>,
    experts: &StrataExpertsManifest,
) -> Result<Option<Vec<f32>>> {
    let has_any = !scales.is_empty();
    match (experts.format, has_any) {
        (StrataExpertFormat::Nvfp4, true) => {
            return Err(Error::Config(
                "NVFP4 strata pack unexpectedly contains column scale files".to_owned(),
            ));
        }
        (StrataExpertFormat::Nvfp4, false) => return Ok(None),
        (StrataExpertFormat::Q3kIq4Nl, false) => {
            return Err(Error::Config(
                "Q3_K strata pack is missing required column scales (scales/l0.f32)".to_owned(),
            ));
        }
        (StrataExpertFormat::Q3kIq4Nl, true) => {}
    }

    let n_layers = experts.layers.len();
    let ell = experts.latent_dim;
    let want_bytes = ell * FOUR_BYTES;
    let mut all_inv = Vec::with_capacity(n_layers * ell);
    for l in 0..n_layers {
        let raw = scales.get(&l).ok_or_else(|| {
            Error::Config(format!(
                "missing Q3_K column scale entry for layer {l} (expected scales/l{l}.f32)"
            ))
        })?;
        if raw.len() != want_bytes {
            return Err(Error::InvalidShape(format!(
                "scales/l{l}.f32: size {} B != expected {want_bytes} B ({ell} f32)",
                raw.len()
            )));
        }
        let (quads, _) = raw.as_chunks::<FOUR_BYTES>();
        for (c, q) in quads.iter().enumerate() {
            let s = f32::from_le_bytes(*q);
            if !s.is_finite() || s <= 0.0 {
                return Err(Error::InvalidShape(format!(
                    "scales/l{l}.f32: invalid column scale s[{c}]={s} (must be finite and > 0)"
                )));
            }
            all_inv.push(1.0 / s);
        }
    }
    Ok(Some(all_inv))
}

/// Load and invert per-layer `Q3_K` shared column scales `scales/l{0..L-1}.f32` (`inv[c] = 1 / s[c]`),
/// enforcing upstream's strict all-or-none contract (`L189.A`).
///
/// # Errors
/// Returns [`Error::Config`] or [`Error::InvalidShape`] if `Q3_K` scales are missing/truncated/non-positive
/// or if an `NVFP4` pack unexpectedly ships `scales/l0.f32`.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_colscale_inverses(
    pack_dir: &Path,
    experts: &StrataExpertsManifest,
) -> Result<Option<Vec<f32>>> {
    let scales_dir = pack_dir.join("scales");
    let has_l0 = scales_dir.join("l0.f32").is_file();
    let mut map = BTreeMap::new();
    if has_l0 {
        for l in 0..experts.layers.len() {
            let path = scales_dir.join(format!("l{l}.f32"));
            let raw = std::fs::read(&path).map_err(|e| {
                Error::Config(format!(
                    "missing or unreadable Q3_K column scale file {}: {e}",
                    path.display()
                ))
            })?;
            map.insert(l, raw);
        }
    }
    parse_colscale_inverses_from_map(&map, experts)
}

/// On-disk byte totals used to build a [`StrataPackSizing`] descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StrataPackByteTotals {
    /// Total byte size of the skeleton GGUF file (or active shard subset).
    pub skeleton_bytes: u64,
    /// Largest single packed layer payload inside the skeleton.
    pub max_layer_skeleton_bytes: u64,
    /// Byte size of the output `lm_head` tensor.
    pub lm_head_bytes: u64,
    /// Byte size of `latent_dense_q8.bin` (`0` if absent).
    pub latent_dense_q8_bytes: u64,
    /// Byte size of `latent_dense_q4.bin` (`0` if absent).
    pub latent_dense_q4_bytes: u64,
    /// Byte size of the PLE sidecar table (`0` if absent).
    pub ple_table_bytes: u64,
}

/// Construct a [`StrataPackSizing`] descriptor for [`flm_common::memory_budget::StrataFitPlan::solve`].
#[must_use]
pub fn build_pack_sizing(
    geom: &StrataGeometry,
    experts: &StrataExpertsManifest,
    num_groups: usize,
    bytes: StrataPackByteTotals,
) -> StrataPackSizing {
    StrataPackSizing {
        skeleton_bytes: bytes.skeleton_bytes,
        max_layer_skeleton_bytes: bytes.max_layer_skeleton_bytes,
        lm_head_bytes: bytes.lm_head_bytes,
        latent_dense_q8_bytes: bytes.latent_dense_q8_bytes,
        latent_dense_q4_bytes: bytes.latent_dense_q4_bytes,
        experts_bytes: experts.total_bytes,
        max_expert_blob_bytes: experts.max_blob_bytes as u64,
        ple_table_bytes: bytes.ple_table_bytes,
        num_layers: geom.n_layers,
        num_gdn_layers: geom.num_gdn_layers(),
        num_qsa_layers: geom.num_qsa_layers(),
        hidden_dim: geom.n_embd,
        latent_dim: experts.latent_dim,
        num_groups,
        top_k: geom.n_expert_used,
        hc_count: geom.hc_count,
        ssm_state_size: geom.ssm_state_size,
        ssm_v_heads: geom.ssm_v_heads,
        ssm_conv_channels: geom.ssm_conv_channels,
        ssm_d_conv: geom.ssm_d_conv,
        qsa_kv_heads: geom.n_head_kv,
        qsa_head_dim: geom.head_dim,
        idx_key_dim: geom.idx_key_dim,
        idx_block: geom.idx_block,
        ple_hist_rows: geom.ple.hist_rows,
    }
}

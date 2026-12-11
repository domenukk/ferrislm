//! Grouped-Query Attention (GQA/MHA/MQA) module.

pub mod batch;
pub mod cache;
pub mod cache_pages;
mod cache_ring;
pub(crate) mod head_gate;
pub(crate) mod mrope_cpu;
mod qkv_prep;
mod qkv_prep_batch;
pub mod record;
pub(crate) mod rope_cache;
pub mod splitk_decode;
pub mod wht_cache;
pub use batch::{GqaBatchBindings, GqaBatchGate};
pub use cache::{GqaKvCache, KvLayout, KvPolicy, PrefixWindowMeta};
use flm_common::spec::{GqaRopeMode, RopeStyle};
use flm_ops::kernels::{
    attention_gqa::GqaParams,
    attention_gqa_decode::{KvRows, gqa_decode_rows_cpu_with_sinks},
    rope::{
        RopeLayout, RopeTable, UNIT_ROPE_ATTENTION_SCALING, compute_inv_freq_standard,
        compute_rope_inv_freq, rope_attention_scaling, rope_cpu_table,
    },
};
pub use record::{
    GqaCacheBindings, GqaNormBindings, GqaProjBindings, GqaRecordBindings, GqaRecordKernels,
    GqaRecordParams, GqaScratchBindings,
};

use crate::modules::{
    gqa::record::{DeviceInvFreqs, DeviceQkvBiases},
    linear::QuantLinear,
    lora::LoraDelta,
    norm::RmsNorm,
};

const ERR_INPUT_DIM_MISMATCH: &str = "GQA input dimension mismatch";
const ERR_OUTPUT_DIM_MISMATCH: &str = "GQA output dimension mismatch";
const ERR_GQA_DECODE_FAILED: &str = "gqa_decode_cpu failed in GqaAttention::forward";

/// Configuration parameters for a GQA attention block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GqaConfig {
    /// Number of query attention heads.
    pub num_heads: usize,
    /// Number of key/value attention heads.
    pub num_kv_heads: usize,
    /// Dimension per head.
    pub head_dim: usize,
    /// Attention logit softcapping value (0.0 if disabled).
    pub softcap: f32,
    /// Sliding window size (0 if disabled).
    pub sliding_window: usize,
    /// Base frequency theta for rotary embeddings.
    pub rope_theta: f64,
    /// Coordinate pairing style for `RoPE`.
    pub rope_style: RopeStyle,
    /// Whether query projection includes output gating (`q_dim * 2`).
    pub attn_output_gate: bool,
    /// Partial rotary factor applied to head dimensions ($(0.0, 1.0]$).
    pub partial_rotary_factor: f64,
}

/// Projection and normalization components for a GQA block.
#[derive(Debug, Clone)]
pub struct GqaProjections {
    /// Query projection.
    pub q_proj: QuantLinear,
    /// Key projection.
    pub k_proj: QuantLinear,
    /// Value projection.
    pub v_proj: QuantLinear,
    /// Output projection.
    pub o_proj: QuantLinear,
    /// Optional Q-head `RMSNorm`.
    pub q_norm: Option<RmsNorm>,
    /// Optional K-head `RMSNorm`.
    pub k_norm: Option<RmsNorm>,
}

/// Grouped-Query Attention module supporting MHA, GQA, and MQA.
#[derive(Debug, Clone)]
pub struct GqaAttention {
    /// Hidden dimension.
    pub hidden_size: usize,
    /// Number of query attention heads.
    pub num_heads: usize,
    /// Number of key/value attention heads.
    pub num_kv_heads: usize,
    /// Dimension per head.
    pub head_dim: usize,
    /// Attention scale factor (typically `1.0 / sqrt(head_dim)` or `1.0` for Gemma 4).
    pub scale: f32,
    /// Attention logit softcapping value (0.0 if disabled).
    pub softcap: f32,
    /// Sliding window size (0 if disabled).
    pub sliding_window: usize,
    /// Base frequency theta for rotary embeddings.
    pub rope_theta: f64,
    /// Coordinate pairing style for `RoPE`.
    pub rope_style: RopeStyle,
    /// Positional encoding mode (`Rotary` vs `NoPositionalEncoding` for `SmolLM3` / `Llama-4` `NoPE` layers).
    pub rope_mode: GqaRopeMode,
    /// Whether query projection includes output gating (`q_dim * 2`).
    pub attn_output_gate: bool,
    /// Optional scale-free V-head `RMSNorm` epsilon (Gemma 4 `RMSNormNoScale`).
    pub v_norm_eps: Option<f32>,
    /// Query projection.
    pub q_proj: QuantLinear,
    /// Key projection.
    pub k_proj: QuantLinear,
    /// Value projection.
    pub v_proj: QuantLinear,
    /// Output projection.
    pub o_proj: QuantLinear,
    /// Optional Q-head `RMSNorm`.
    pub q_norm: Option<RmsNorm>,
    /// Optional K-head `RMSNorm`.
    pub k_norm: Option<RmsNorm>,
    /// Optional `LoRA` delta on `q_proj`.
    pub q_lora: Option<LoraDelta>,
    /// Optional `LoRA` delta on `k_proj`.
    pub k_lora: Option<LoraDelta>,
    /// Optional `LoRA` delta on `v_proj`.
    pub v_lora: Option<LoraDelta>,
    /// Optional `LoRA` delta on `o_proj`.
    pub o_lora: Option<LoraDelta>,
    /// Optional additive bias on `q_proj`.
    pub q_bias: Option<Vec<f32>>,
    /// Optional additive bias on `k_proj`.
    pub k_bias: Option<Vec<f32>>,
    /// Optional additive bias on `v_proj`.
    pub v_bias: Option<Vec<f32>>,
    /// Optional additive bias on `o_proj` (`gpt-oss` `attn_output.bias`).
    pub o_bias: Option<Vec<f32>>,
    /// Optional per-head learned attention sink logits (`[num_heads]`, `gpt-oss` `attn_sinks.weight`).
    pub attn_sinks: Option<Vec<f32>>,
    /// Optional separate per-head sigmoid output gate projection (`[num_heads, hidden_size]`, `LFM3` `attn_gate.weight` / `gate_proj`).
    pub head_attn_gate_proj: Option<QuantLinear>,
    /// Rotary inverse frequencies of the forward pass (see [`GqaAttention::inv_freqs`]).
    inv_freqs: Vec<f32>,
    /// `cos` / `sin` magnitude factor of the forward pass (see
    /// [`GqaAttention::rope_attention_scaling`]).
    rope_attention_scaling: f32,
    /// `inv_freqs` uploaded per device for the table-driven GPU `RoPE` kernel.
    device_inv_freqs: DeviceInvFreqs,
    /// Optional Q/K/V biases uploaded per device for GPU attention recording.
    pub(crate) device_qkv_biases: DeviceQkvBiases,
    /// Per-device stable partial scratch for 2-stage sequence Split-K GQA decode (`L188.E`).
    pub(super) device_splitk_scratch: splitk_decode::DeviceSplitKScratch,
}

/// Maximum `q_dim * 2` handled on the stack during single-token GQA decode (16 KiB).
const MAX_GQA_Q_RAW_STACK: usize = 4096;
/// Maximum `kv_dim` or `q_dim` handled on the stack during single-token GQA decode (16 KiB).
const MAX_GQA_HEAD_TOTAL_STACK: usize = 4096;

use head_gate::{HeadGeometry, apply_lora_batch, invalid_rotary_span};

impl GqaConfig {
    /// Check that the head geometry admits `RoPE` ([`GqaAttention::new`] panics otherwise).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] unless `partial_rotary_factor` is in `(0, 1]` and
    /// `int(head_dim * partial_rotary_factor)` is even and at least 2.
    pub fn validate(&self) -> flm_common::Result<()> {
        invalid_rotary_span(self.head_dim, self.partial_rotary_factor)
            .map_or(Ok(()), |reason| Err(flm_common::Error::Config(reason)))
    }
}

impl GqaAttention {
    /// Create a new GQA attention module with unscaled `RoPE` over
    /// `int(head_dim * partial_rotary_factor)` dimensions.
    ///
    /// # Panics
    /// Panics unless `cfg.partial_rotary_factor` is in `(0, 1]` and selects an even rotary
    /// dimension of at least 2 (validated earlier by config parsing and the loader).
    #[must_use]
    pub fn new(cfg: GqaConfig, p: GqaProjections) -> Self {
        let geometry = HeadGeometry::new(cfg.head_dim, cfg.partial_rotary_factor);

        Self {
            hidden_size: p.q_proj.in_features,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            scale: geometry.scale,
            softcap: cfg.softcap,
            sliding_window: cfg.sliding_window,
            rope_theta: cfg.rope_theta,
            rope_style: cfg.rope_style,
            rope_mode: GqaRopeMode::Rotary,
            attn_output_gate: cfg.attn_output_gate,
            v_norm_eps: None,
            q_proj: p.q_proj,
            k_proj: p.k_proj,
            v_proj: p.v_proj,
            o_proj: p.o_proj,
            q_norm: p.q_norm,
            k_norm: p.k_norm,
            q_lora: None,
            k_lora: None,
            v_lora: None,
            o_lora: None,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            o_bias: None,
            attn_sinks: None,
            head_attn_gate_proj: None,
            inv_freqs: compute_inv_freq_standard(geometry.rotary_dim, cfg.rope_theta),
            rope_attention_scaling: UNIT_ROPE_ATTENTION_SCALING,
            device_inv_freqs: DeviceInvFreqs::default(),
            device_qkv_biases: DeviceQkvBiases::default(),
            device_splitk_scratch: splitk_decode::DeviceSplitKScratch::default(),
        }
    }

    /// Attach optional additive Q, K, and V projection biases (`GqaSpec::qkv_bias`).
    #[must_use]
    pub fn with_qkv_biases(
        mut self,
        q_bias: Option<Vec<f32>>,
        k_bias: Option<Vec<f32>>,
        v_bias: Option<Vec<f32>>,
    ) -> Self {
        self.q_bias = q_bias;
        self.k_bias = k_bias;
        self.v_bias = v_bias;
        self.device_qkv_biases = DeviceQkvBiases::default();
        self
    }

    /// Attach optional additive output projection bias (`o_proj.bias` / `attn_output.bias`).
    #[must_use]
    pub fn with_o_bias(mut self, o_bias: Option<Vec<f32>>) -> Self {
        self.o_bias = o_bias;
        self.device_qkv_biases = DeviceQkvBiases::default();
        self
    }

    /// Attach optional per-head learned attention sink logits (`[num_heads]`, `gpt-oss` `attn_sinks`).
    #[must_use]
    pub fn with_attn_sinks(mut self, attn_sinks: Option<Vec<f32>>) -> Self {
        self.attn_sinks = attn_sinks;
        self.device_qkv_biases = DeviceQkvBiases::default();
        self
    }

    /// Attach optional per-head sigmoid output gate projection (`[num_heads, hidden_size]`, `LFM3` `attn_gate`).
    #[must_use]
    pub fn with_head_attn_gate_proj(mut self, gate_proj: Option<QuantLinear>) -> Self {
        self.head_attn_gate_proj = gate_proj;
        self
    }

    /// Configure positional encoding mode (`Rotary` vs `NoPositionalEncoding` for `NoPE` layers, `L179.C`).
    #[must_use]
    pub const fn with_rope_mode(mut self, rope_mode: GqaRopeMode) -> Self {
        self.rope_mode = rope_mode;
        self
    }

    /// Override the attention $QK^\top$ softmax scale factor (e.g. `Granite` `attention_multiplier`, `L179.C`).
    #[must_use]
    pub const fn with_attention_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }

    /// Configure `RoPE` from a [`flm_common::RopeSpec`]: HF `int(head_dim * partial_rotary_factor)`
    /// rotated dimensions, `rope.scaling` frequencies over `self.rope_theta`, and the scaling's
    /// `cos` / `sin` magnitude factor. Preserves the underlying table across [`GqaRopeMode`] switches.
    ///
    /// # Panics
    /// Panics unless `rope.partial_rotary_factor` is in `(0, 1]` and selects an even rotary
    /// dimension of at least 2.
    #[must_use]
    pub fn with_rope_spec(self, rope: &flm_common::RopeSpec) -> Self {
        let rotary_dim = HeadGeometry::new(self.head_dim, rope.partial_rotary_factor).rotary_dim;
        let inv_freqs = compute_rope_inv_freq(rotary_dim, self.rope_theta, &rope.scaling);
        self.with_rope_table(inv_freqs, rope_attention_scaling(&rope.scaling))
    }

    /// Configure Gemma 4 attention mode (`scale = 1.0`, `RMSNormNoScale` on V, and optional
    /// HF `ProportionalRoPE`).
    ///
    /// Proportional `RoPE` (HF `_compute_proportional_rope_parameters`) keeps the full
    /// `head_dim / 2` table with exponent denominator `head_dim`, and zeroes every pair from
    /// `int(factor * head_dim) / 2` on, so those pairs rotate by angle zero.
    ///
    /// # Panics
    /// Panics unless `proportional_rotary_factor` is in `(0, 1]` and selects an even rotary
    /// dimension of at least 2.
    #[must_use]
    pub fn with_gemma4_options(
        mut self,
        v_norm_eps: f32,
        proportional_rotary_factor: Option<f64>,
    ) -> Self {
        self.scale = 1.0;
        self.v_norm_eps = Some(v_norm_eps);
        let Some(factor) = proportional_rotary_factor else {
            return self;
        };
        let rotated_pairs = HeadGeometry::new(self.head_dim, factor)
            .rotary_dim
            .div_euclid(2);
        let mut inv_freqs = compute_inv_freq_standard(self.head_dim, self.rope_theta);
        for freq in inv_freqs.iter_mut().skip(rotated_pairs) {
            *freq = 0.0;
        }
        self.with_rope_table(inv_freqs, UNIT_ROPE_ATTENTION_SCALING)
    }

    /// Install a forward-pass `RoPE` table, invalidating tables already uploaded to devices.
    #[must_use]
    pub fn with_rope_table(mut self, inv_freqs: Vec<f32>, attention_scaling: f32) -> Self {
        self.inv_freqs = inv_freqs;
        self.rope_attention_scaling = attention_scaling;
        self.device_inv_freqs = DeviceInvFreqs::default();
        self
    }

    /// Returns `true` if any projection has an active `LoRA` delta adapter.
    #[must_use]
    pub const fn has_active_lora(&self) -> bool {
        self.q_lora.is_some()
            || self.k_lora.is_some()
            || self.v_lora.is_some()
            || self.o_lora.is_some()
    }

    /// Rotary inverse frequencies the forward pass applies, one per rotated pair.
    ///
    /// With `half = inv_freqs().len()`, [`RopeStyle::Neox`] rotates pairs `(i, i + half)` of
    /// dims `[0, 2 * half)` and [`RopeStyle::Interleaved`] rotates pairs `(2i, 2i + 1)` of the
    /// trailing `2 * half` dims (see [`rope_cpu_table`]). Standard partial rotary is unpadded
    /// (`half = int(head_dim * partial_rotary_factor) / 2`); Gemma 4 proportional `RoPE` is
    /// `head_dim / 2` long with trailing zeros. A context shift by `delta` positions rotates
    /// pair `i` by `delta * inv_freqs()[i]` and must not re-apply
    /// [`GqaAttention::rope_attention_scaling`].
    #[must_use]
    pub fn inv_freqs(&self) -> &[f32] {
        match self.rope_mode {
            GqaRopeMode::NoPositionalEncoding => &[],
            GqaRopeMode::Rotary => &self.inv_freqs,
        }
    }

    /// Returns the rotary embedding dimension (`0` for `NoPositionalEncoding`, else `inv_freqs.len() * 2`).
    #[must_use]
    pub const fn rotary_dim(&self) -> usize {
        match self.rope_mode {
            GqaRopeMode::NoPositionalEncoding => 0,
            GqaRopeMode::Rotary => self.inv_freqs.len().saturating_mul(2),
        }
    }

    /// Factor the forward pass multiplies into `cos` / `sin` (HF `attention_scaling`; `1.0`
    /// unless `YaRN`). Keys in the KV cache already carry it.
    #[must_use]
    pub const fn rope_attention_scaling(&self) -> f32 {
        self.rope_attention_scaling
    }

    /// Pairing layout of [`GqaAttention::rope_style`].
    #[must_use]
    pub const fn rope_layout(&self) -> RopeLayout {
        match self.rope_style {
            RopeStyle::Interleaved => RopeLayout::Interleaved,
            RopeStyle::Neox => RopeLayout::NeoX,
        }
    }

    const fn rope_table(&self) -> RopeTable<'_> {
        RopeTable {
            inv_freq: self.inv_freqs.as_slice(),
            attention_scaling: self.rope_attention_scaling,
        }
    }

    fn apply_rotary(&self, q: &mut [f32], k: &mut [f32], pos: usize) {
        if self.rope_mode == GqaRopeMode::NoPositionalEncoding || self.inv_freqs.is_empty() {
            return;
        }
        self.apply_rotary_q_only(q, pos);
        rope_cpu_table(
            k,
            (1, self.num_kv_heads, self.head_dim),
            pos,
            self.rope_layout(),
            self.rope_table(),
        );
    }

    fn apply_rotary_q_only(&self, q: &mut [f32], pos: usize) {
        if self.rope_mode == GqaRopeMode::NoPositionalEncoding || self.inv_freqs.is_empty() {
            return;
        }
        rope_cpu_table(
            q,
            (1, self.num_heads, self.head_dim),
            pos,
            self.rope_layout(),
            self.rope_table(),
        );
    }

    /// Append a single token's K/V state into `cache` at `pos` without running query attention or
    /// modifying residual activations (`Track L208.C` early-exit KV/RoPE synchronization).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] on input or bias dimension mismatch.
    pub fn append_kv_only(
        &self,
        x: &[f32],
        pos: usize,
        cache: &mut GqaKvCache,
    ) -> flm_common::Result<()> {
        head_gate::append_kv_only_single(self, x, pos, cache)
    }

    /// Fallible single-token decode forward pass against the KV cache (`L75.H.2`).
    ///
    /// # Errors
    /// Returns [`flm_ops::Error`] if dimensions mismatch or `gqa_decode_cpu` fails.
    pub fn try_forward(
        &self,
        x: &[f32],
        pos: usize,
        cache: &mut GqaKvCache,
        out: &mut [f32],
    ) -> Result<(), flm_common::Error> {
        if x.len() != self.hidden_size {
            return Err(flm_common::Error::InvalidShape(format!(
                "expected {}, got {}",
                self.hidden_size,
                x.len(),
            )));
        }
        if out.len() != self.hidden_size {
            return Err(flm_common::Error::InvalidShape(format!(
                "expected {}, got {}",
                self.hidden_size,
                out.len(),
            )));
        }

        cache.ensure_geometry(self.num_kv_heads, self.head_dim);
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let q_proj_dim = if self.attn_output_gate {
            q_dim * 2
        } else {
            q_dim
        };

        let mut q_raw_stack = [0.0f32; MAX_GQA_Q_RAW_STACK];
        let mut k_stack = [0.0f32; MAX_GQA_HEAD_TOTAL_STACK];
        let mut v_stack = [0.0f32; MAX_GQA_HEAD_TOTAL_STACK];
        let mut attn_out_stack = [0.0f32; MAX_GQA_HEAD_TOTAL_STACK];

        let mut q_raw_heap: Vec<f32>;
        let mut k_heap: Vec<f32>;
        let mut v_heap: Vec<f32>;
        let mut attn_out_heap: Vec<f32>;

        let q_raw_buf: &mut [f32] = if let Some(s) = q_raw_stack.get_mut(..q_proj_dim) {
            s
        } else {
            q_raw_heap = vec![0.0f32; q_proj_dim];
            &mut q_raw_heap
        };
        let k: &mut [f32] = if let Some(s) = k_stack.get_mut(..kv_dim) {
            s
        } else {
            k_heap = vec![0.0f32; kv_dim];
            &mut k_heap
        };
        let v: &mut [f32] = if let Some(s) = v_stack.get_mut(..kv_dim) {
            s
        } else {
            v_heap = vec![0.0f32; kv_dim];
            &mut v_heap
        };
        let attn_out: &mut [f32] = if let Some(s) = attn_out_stack.get_mut(..q_dim) {
            s
        } else {
            attn_out_heap = vec![0.0f32; q_dim];
            &mut attn_out_heap
        };

        QuantLinear::forward_group(
            [&self.q_proj, &self.k_proj, &self.v_proj],
            x,
            1,
            [&mut *q_raw_buf, &mut *k, &mut *v],
        );
        for (lora, bias, out) in [
            (&self.q_lora, &self.q_bias, &mut *q_raw_buf),
            (&self.k_lora, &self.k_bias, &mut *k),
            (&self.v_lora, &self.v_bias, &mut *v),
        ] {
            if let Some(lora) = lora {
                lora.apply(x, out);
            }
            if let Some(b) = bias {
                if b.len() != out.len() {
                    return Err(flm_common::Error::InvalidShape(format!(
                        "GQA projection bias len {} != projection output len {}",
                        b.len(),
                        out.len()
                    )));
                }
                for (val, &bias) in out.iter_mut().zip(b.iter()) {
                    *val += bias;
                }
            }
        }
        let (q, gate) = q_raw_buf.split_at_mut(q_dim);

        if let Some(ref q_norm) = self.q_norm {
            for head in q.chunks_exact_mut(self.head_dim) {
                q_norm.forward_inplace(head);
            }
        }
        if let Some(ref k_norm) = self.k_norm {
            for head in k.chunks_exact_mut(self.head_dim) {
                k_norm.forward_inplace(head);
            }
        }
        if let Some(eps) = self.v_norm_eps {
            for head in v.chunks_exact_mut(self.head_dim) {
                flm_ops::kernels::norm::rmsnorm_no_scale_inplace_cpu(head, eps);
            }
        }

        self.apply_rotary(q, k, pos);

        cache.push(k, v);

        let k_unpacked;
        let v_unpacked;
        let contiguous = !cache.is_paged_only() && cache.stored_tokens() == cache.len();
        let (k_rows, v_rows, attended_tokens) = match cache.gqa_precision() {
            cache::GqaKvPrecision::F32 if contiguous => {
                (KvRows::F32(&cache.k), KvRows::F32(&cache.v), cache.len())
            }
            cache::GqaKvPrecision::Bf16 if contiguous && self.head_dim.is_multiple_of(2) => (
                KvRows::Bf16Pairs(&cache.k),
                KvRows::Bf16Pairs(&cache.v),
                cache.len(),
            ),
            _ => {
                k_unpacked = cache.unpack_k_f32();
                v_unpacked = cache.unpack_v_f32();
                (
                    KvRows::F32(&k_unpacked),
                    KvRows::F32(&v_unpacked),
                    cache.stored_tokens(),
                )
            }
        };

        let params = GqaParams {
            seq_len: match u32::try_from(attended_tokens).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u32::MAX,
            },
            num_heads: match u32::try_from(self.num_heads).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u32::MAX,
            },
            num_kv_heads: match u32::try_from(self.num_kv_heads).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u32::MAX,
            },
            head_dim: match u32::try_from(self.head_dim).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u32::MAX,
            },
            scale: self.scale,
            softcap: self.softcap,
            sliding_window: match u32::try_from(self.sliding_window).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u32::MAX,
            },
        };
        gqa_decode_rows_cpu_with_sinks(
            q,
            k_rows,
            v_rows,
            &params,
            self.attn_sinks.as_deref(),
            attn_out,
        )?;

        if self.attn_output_gate {
            for (out_val, &gate_val) in attn_out.iter_mut().zip(&*gate) {
                let sigmoid = 1.0 / (1.0 + (-gate_val).exp());
                *out_val *= sigmoid;
            }
        }
        head_gate::apply_head_attn_gate_single(
            self.head_attn_gate_proj.as_ref(),
            x,
            self.num_heads,
            self.head_dim,
            attn_out,
        )?;

        self.o_proj.forward(attn_out, out);
        if let Some(ref lora) = self.o_lora {
            lora.apply(attn_out, out);
        }
        if let Some(ref bias) = self.o_bias {
            for (val, &b) in out.iter_mut().zip(bias.iter()) {
                *val += b;
            }
        }
        Ok(())
    }

    /// Batched multi-token prefill forward pass executing `q_proj`, `k_proj`, `v_proj`, and `o_proj`
    /// as `[num_tokens, dim]` batched matrix multiplications (`qmm`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `gqa_decode_cpu` returns an error.
    ///
    /// # Panics
    /// Panics if `x_batch.len != num_tokens * self.hidden_size` or `out_batch.len != num_tokens * self.hidden_size`.
    pub fn forward_batch(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        cache: &mut GqaKvCache,
        out_batch: &mut [f32],
    ) -> flm_common::Result<()> {
        assert_eq!(
            x_batch.len(),
            num_tokens.saturating_mul(self.hidden_size),
            "{ERR_INPUT_DIM_MISMATCH}"
        );
        assert_eq!(
            out_batch.len(),
            num_tokens.saturating_mul(self.hidden_size),
            "{ERR_OUTPUT_DIM_MISMATCH}"
        );
        if num_tokens == 0 {
            return Ok(());
        }
        if num_tokens == 1 {
            let pos = cache.len();
            return self.try_forward(x_batch, pos, cache, out_batch);
        }

        cache.ensure_geometry(self.num_kv_heads, self.head_dim);
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let q_proj_dim = if self.attn_output_gate {
            q_dim * 2
        } else {
            q_dim
        };
        let to_u32 = |v: usize| {
            u32::try_from(v).map_err(|e| flm_common::Error::InvalidShape(format!("{e}")))
        };
        let base_pos = cache.len();
        let is_contiguous = !matches!(
            cache.effective_layout(cache.max_seq_len),
            KvLayout::Ring { window, .. }
                if window > 0 && base_pos.saturating_add(num_tokens) > cache.physical_capacity(cache.max_seq_len)
        );
        let fast_bf16 = base_pos == 0
            && is_contiguous
            && cache.gqa_precision() == cache::GqaKvPrecision::Bf16
            && kv_dim.is_multiple_of(2);
        let batch = flm_ops::kernels::GqaCausalBatch {
            params: GqaParams {
                seq_len: 0,
                num_heads: to_u32(self.num_heads)?,
                num_kv_heads: to_u32(self.num_kv_heads)?,
                head_dim: to_u32(self.head_dim)?,
                scale: self.scale,
                softcap: self.softcap,
                sliding_window: to_u32(self.sliding_window)?,
            },
            first_pos: base_pos,
            q_stride: q_proj_dim,
        };

        flm_ops::kernels::attention_gqa_decode::with_prefill_gqa_workspace(
            |ws| -> flm_common::Result<()> {
                ws.resize_qkv(num_tokens, q_proj_dim, kv_dim, q_dim);
                QuantLinear::forward_group(
                    [&self.q_proj, &self.k_proj, &self.v_proj],
                    x_batch,
                    num_tokens,
                    [&mut ws.q_raw_batch, &mut ws.k_batch, &mut ws.v_batch],
                );
                for (p, l, d) in [
                    (&self.q_proj, self.q_lora.as_ref(), &mut ws.q_raw_batch),
                    (&self.k_proj, self.k_lora.as_ref(), &mut ws.k_batch),
                    (&self.v_proj, self.v_lora.as_ref(), &mut ws.v_batch),
                ] {
                    apply_lora_batch(p, l, x_batch, d);
                }
                ws.prepare_qkv_rows(
                    &flm_ops::kernels::attention_gqa_decode::PrefillQkvPrep {
                        num_tokens,
                        q_proj_dim,
                        num_heads: self.num_heads,
                        num_kv_heads: self.num_kv_heads,
                        head_dim: self.head_dim,
                        base_pos,
                        layout: self.rope_layout(),
                        inv_freqs: self.inv_freqs(),
                        attention_scaling: self.rope_attention_scaling,
                        q_bias: self.q_bias.as_deref(),
                        k_bias: self.k_bias.as_deref(),
                        v_bias: self.v_bias.as_deref(),
                        q_norm: self.q_norm.as_ref().map(|n| (n.weight.as_slice(), n.eps)),
                        k_norm: self.k_norm.as_ref().map(|n| (n.weight.as_slice(), n.eps)),
                        v_norm_eps: self.v_norm_eps,
                        round_kv_bf16: fast_bf16,
                    },
                    fast_bf16.then_some((&mut cache.k, &mut cache.v)),
                );

                if fast_bf16 {
                    cache.len = num_tokens;
                    cache.sync_sealed_pages_from_flat();
                    let v_batch_taken = std::mem::take(&mut ws.v_batch);
                    let res = ws.eval_causal_gqa_batch_with_sinks(
                        num_tokens,
                        &v_batch_taken,
                        &batch,
                        self.attn_output_gate,
                        self.attn_sinks.as_deref(),
                    );
                    ws.v_batch = v_batch_taken;
                    res?;
                } else {
                    cache.append_tokens_f32(&ws.k_batch, &ws.v_batch);
                    if cache.stored_tokens() == cache.len() {
                        let k_unpacked;
                        let v_unpacked;
                        let (k_f32_all, v_f32_all): (&[f32], &[f32]) = if !cache.is_paged_only()
                            && cache.gqa_precision() == cache::GqaKvPrecision::F32
                        {
                            (&cache.k, &cache.v)
                        } else {
                            (k_unpacked, v_unpacked) = cache.unpack_kv_f32_parallel();
                            (&k_unpacked, &v_unpacked)
                        };
                        let positions = ws.transpose_keys_parallel(
                            k_f32_all,
                            self.num_kv_heads,
                            self.head_dim,
                        )?;
                        ws.eval_causal_gqa_batch_with_sinks(
                            positions,
                            v_f32_all,
                            &batch,
                            self.attn_output_gate,
                            self.attn_sinks.as_deref(),
                        )?;
                    } else {
                        self.decode_batch_from_cache(
                            &ws.q_raw_batch,
                            num_tokens,
                            base_pos,
                            cache,
                            &mut ws.attn_out_batch,
                        )?;
                    }
                }

                head_gate::apply_head_attn_gate_batch(
                    self.head_attn_gate_proj.as_ref(),
                    x_batch,
                    num_tokens,
                    self.num_heads,
                    self.head_dim,
                    &mut ws.attn_out_batch,
                )?;
                self.o_proj
                    .forward_batch(&ws.attn_out_batch, num_tokens, out_batch);
                apply_lora_batch(
                    &self.o_proj,
                    self.o_lora.as_ref(),
                    &ws.attn_out_batch,
                    out_batch,
                );
                if let Some(ref bias) = self.o_bias {
                    for row in out_batch.chunks_exact_mut(self.hidden_size) {
                        for (val, &b) in row.iter_mut().zip(bias.iter()) {
                            *val += b;
                        }
                    }
                }
                Ok(())
            },
        )
    }

    /// Batched forward pass for KV-shared layers (Gemma 4 E4B layers `24..41`) that read
    /// from an earlier layer's already-updated `shared_cache` without computing or pushing K/V.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `gqa_decode_rows_cpu` returns an error.
    ///
    /// # Panics
    /// Panics if `x_batch` or `out_batch` lengths do not match `num_tokens * self.hidden_size`.
    pub fn forward_batch_shared_kv(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        shared_cache: &GqaKvCache,
        out_batch: &mut [f32],
    ) -> flm_common::Result<()> {
        assert_eq!(
            x_batch.len(),
            num_tokens.saturating_mul(self.hidden_size),
            "{ERR_INPUT_DIM_MISMATCH}"
        );
        assert_eq!(
            out_batch.len(),
            num_tokens.saturating_mul(self.hidden_size),
            "{ERR_OUTPUT_DIM_MISMATCH}"
        );
        if num_tokens == 0 {
            return Ok(());
        }

        let q_dim = self.num_heads * self.head_dim;
        let q_proj_dim = if self.attn_output_gate {
            q_dim * 2
        } else {
            q_dim
        };
        let base_pos = shared_cache.len().saturating_sub(num_tokens);

        if num_tokens == 1 {
            let mut q_raw_stack = [0.0f32; MAX_GQA_Q_RAW_STACK];
            let mut attn_out_stack = [0.0f32; MAX_GQA_HEAD_TOTAL_STACK];
            let mut q_raw_heap: Vec<f32>;
            let mut attn_out_heap: Vec<f32>;
            let q_raw_batch: &mut [f32] = if let Some(s) = q_raw_stack.get_mut(..q_proj_dim) {
                s
            } else {
                q_raw_heap = vec![0.0f32; q_proj_dim];
                &mut q_raw_heap
            };
            let attn_out_batch: &mut [f32] = if let Some(s) = attn_out_stack.get_mut(..q_dim) {
                s
            } else {
                attn_out_heap = vec![0.0f32; q_dim];
                &mut attn_out_heap
            };
            self.q_proj.forward(x_batch, q_raw_batch);
            if let Some(ref lora) = self.q_lora {
                lora.apply(x_batch, q_raw_batch);
            }
            if let Some(ref b) = self.q_bias {
                for (val, &bias) in q_raw_batch.iter_mut().zip(b.iter()) {
                    *val += bias;
                }
            }
            let (q_tok, _) = q_raw_batch.split_at_mut(q_dim);
            if let Some(ref q_norm) = self.q_norm {
                for head in q_tok.chunks_exact_mut(self.head_dim) {
                    q_norm.forward_inplace(head);
                }
            }
            self.apply_rotary_q_only(q_tok, base_pos);
            self.decode_batch_from_cache(q_raw_batch, 1, base_pos, shared_cache, attn_out_batch)?;
            self.o_proj.forward(attn_out_batch, out_batch);
            if let Some(ref lora) = self.o_lora {
                lora.apply(attn_out_batch, out_batch);
            }
            if let Some(ref bias) = self.o_bias {
                for (val, &b) in out_batch.iter_mut().zip(bias.iter()) {
                    *val += b;
                }
            }
            return Ok(());
        }

        let to_u32 = |v: usize| {
            u32::try_from(v).map_err(|e| flm_common::Error::InvalidShape(format!("{e}")))
        };
        let batch = flm_ops::kernels::GqaCausalBatch {
            params: GqaParams {
                seq_len: 0,
                num_heads: to_u32(self.num_heads)?,
                num_kv_heads: to_u32(self.num_kv_heads)?,
                head_dim: to_u32(self.head_dim)?,
                scale: self.scale,
                softcap: self.softcap,
                sliding_window: to_u32(self.sliding_window)?,
            },
            first_pos: base_pos,
            q_stride: q_proj_dim,
        };

        flm_ops::kernels::attention_gqa_decode::with_prefill_gqa_workspace(
            |ws| -> flm_common::Result<()> {
                ws.resize_qkv(num_tokens, q_proj_dim, 0, q_dim);
                self.q_proj
                    .forward_batch(x_batch, num_tokens, &mut ws.q_raw_batch);
                apply_lora_batch(
                    &self.q_proj,
                    self.q_lora.as_ref(),
                    x_batch,
                    &mut ws.q_raw_batch,
                );
                ws.prepare_q_rows_only(&flm_ops::kernels::attention_gqa_decode::PrefillQkvPrep {
                    num_tokens,
                    q_proj_dim,
                    num_heads: self.num_heads,
                    num_kv_heads: self.num_kv_heads,
                    head_dim: self.head_dim,
                    base_pos,
                    layout: self.rope_layout(),
                    inv_freqs: self.inv_freqs(),
                    attention_scaling: self.rope_attention_scaling,
                    q_bias: self.q_bias.as_deref(),
                    k_bias: None,
                    v_bias: None,
                    q_norm: self.q_norm.as_ref().map(|n| (n.weight.as_slice(), n.eps)),
                    k_norm: None,
                    v_norm_eps: None,
                    round_kv_bf16: false,
                });

                if shared_cache.stored_tokens() == shared_cache.len() {
                    let k_unpacked;
                    let v_unpacked;
                    let (k_f32_all, v_f32_all): (&[f32], &[f32]) = if !shared_cache.is_paged_only()
                        && shared_cache.gqa_precision() == cache::GqaKvPrecision::F32
                    {
                        (&shared_cache.k, &shared_cache.v)
                    } else {
                        (k_unpacked, v_unpacked) = shared_cache.unpack_kv_f32_parallel();
                        (&k_unpacked, &v_unpacked)
                    };
                    let positions =
                        ws.transpose_keys_parallel(k_f32_all, self.num_kv_heads, self.head_dim)?;
                    ws.eval_causal_gqa_batch_with_sinks(
                        positions,
                        v_f32_all,
                        &batch,
                        self.attn_output_gate,
                        self.attn_sinks.as_deref(),
                    )?;
                } else {
                    self.decode_batch_from_cache(
                        &ws.q_raw_batch,
                        num_tokens,
                        base_pos,
                        shared_cache,
                        &mut ws.attn_out_batch,
                    )?;
                }

                head_gate::apply_head_attn_gate_batch(
                    self.head_attn_gate_proj.as_ref(),
                    x_batch,
                    num_tokens,
                    self.num_heads,
                    self.head_dim,
                    &mut ws.attn_out_batch,
                )?;
                self.o_proj
                    .forward_batch(&ws.attn_out_batch, num_tokens, out_batch);
                apply_lora_batch(
                    &self.o_proj,
                    self.o_lora.as_ref(),
                    &ws.attn_out_batch,
                    out_batch,
                );
                if let Some(ref bias) = self.o_bias {
                    for row in out_batch.chunks_exact_mut(self.hidden_size) {
                        for (val, &b) in row.iter_mut().zip(bias.iter()) {
                            *val += b;
                        }
                    }
                }
                Ok(())
            },
        )
    }

    fn decode_batch_from_cache(
        &self,
        q_raw_batch: &[f32],
        num_tokens: usize,
        base_pos: usize,
        cache: &GqaKvCache,
        attn_out_batch: &mut [f32],
    ) -> flm_common::Result<()> {
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let q_proj_dim = if self.attn_output_gate {
            q_dim * 2
        } else {
            q_dim
        };
        let contiguous = cache.stored_tokens() == cache.len();
        let flat_contiguous = contiguous && !cache.is_paged_only();
        let use_bf16_pairs = flat_contiguous
            && cache.gqa_precision() == cache::GqaKvPrecision::Bf16
            && self.head_dim.is_multiple_of(2);
        let k_unpacked;
        let v_unpacked;
        let (k_all, v_all): (&[f32], &[f32]) = if use_bf16_pairs
            || (flat_contiguous && cache.gqa_precision() == cache::GqaKvPrecision::F32)
        {
            (&cache.k, &cache.v)
        } else {
            (k_unpacked, v_unpacked) = cache.unpack_kv_f32_parallel();
            (&k_unpacked, &v_unpacked)
        };
        let stored_tokens = cache.stored_tokens();
        let decode_one = |tok_idx: usize, attn_out_tok: &mut [f32]| -> flm_common::Result<()> {
            let cur_seq_len = if contiguous {
                base_pos + tok_idx + 1
            } else {
                stored_tokens
                    .saturating_sub(num_tokens.saturating_sub(tok_idx + 1))
                    .max(1)
            };
            let active_kv_elems = cur_seq_len * kv_dim;
            let Some(q_raw_tok) = q_raw_batch.get(tok_idx * q_proj_dim..(tok_idx + 1) * q_proj_dim)
            else {
                return Ok(());
            };
            let (k_rows, v_rows) = if use_bf16_pairs {
                let words = active_kv_elems.div_euclid(2);
                let (Some(ks), Some(vs)) = (k_all.get(..words), v_all.get(..words)) else {
                    return Err(flm_common::Error::InvalidShape(format!(
                        "GQA Bf16 KV slice out of bounds: words={words}, len={}",
                        k_all.len()
                    )));
                };
                (KvRows::Bf16Pairs(ks), KvRows::Bf16Pairs(vs))
            } else {
                let (Some(ks), Some(vs)) =
                    (k_all.get(..active_kv_elems), v_all.get(..active_kv_elems))
                else {
                    return Err(flm_common::Error::InvalidShape(format!(
                        "GQA F32 KV slice out of bounds: elems={active_kv_elems}, len={}",
                        k_all.len()
                    )));
                };
                (KvRows::F32(ks), KvRows::F32(vs))
            };
            let (q_tok, gate_tok) = q_raw_tok.split_at(q_dim);
            let params = GqaParams {
                seq_len: match u32::try_from(cur_seq_len).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => u32::MAX,
                },
                num_heads: match u32::try_from(self.num_heads).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => u32::MAX,
                },
                num_kv_heads: match u32::try_from(self.num_kv_heads).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => u32::MAX,
                },
                head_dim: match u32::try_from(self.head_dim).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => u32::MAX,
                },
                scale: self.scale,
                softcap: self.softcap,
                sliding_window: match u32::try_from(self.sliding_window).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => u32::MAX,
                },
            };
            gqa_decode_rows_cpu_with_sinks(
                q_tok,
                k_rows,
                v_rows,
                &params,
                self.attn_sinks.as_deref(),
                attn_out_tok,
            )?;
            if self.attn_output_gate {
                for (out_val, &gate_val) in attn_out_tok.iter_mut().zip(gate_tok) {
                    let sigmoid = 1.0 / (1.0 + (-gate_val).exp());
                    *out_val *= sigmoid;
                }
            }
            Ok(())
        };

        if num_tokens == 1 {
            return decode_one(0, attn_out_batch);
        }
        let first_err: std::sync::Mutex<Option<flm_common::Error>> = std::sync::Mutex::new(None);
        flm_common::parallel_scoped::scoped_chunks_mut_ordered(
            attn_out_batch,
            q_dim,
            flm_common::parallel_scoped::ClaimOrder::Descending,
            |tok_idx, attn_out_tok| {
                if let Err(e) = decode_one(tok_idx, attn_out_tok) {
                    tracing::error!("{ERR_GQA_DECODE_FAILED}: {e}");
                    let mut lock = match first_err.lock() {
                        Ok(guard) => guard,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    if lock.is_none() {
                        *lock = Some(e);
                    }
                }
            },
        );
        let lock = match first_err.into_inner() {
            Ok(inner) => inner,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(err) = lock {
            return Err(flm_common::Error::InvalidShape(format!(
                "{ERR_GQA_DECODE_FAILED}: {err}"
            )));
        }
        Ok(())
    }

    /// Single-token decode forward pass against the KV cache.
    ///
    /// # Panics
    /// Panics if `x.len != self.hidden_size` or `out.len != self.hidden_size`,
    /// or if `k` and `v` projection lengths do not match the KV cache stride.
    pub fn forward(&self, x: &[f32], pos: usize, cache: &mut GqaKvCache, out: &mut [f32]) {
        assert_eq!(x.len(), self.hidden_size, "{ERR_INPUT_DIM_MISMATCH}");
        assert_eq!(out.len(), self.hidden_size, "{ERR_OUTPUT_DIM_MISMATCH}");
        if let Err(e) = self.try_forward(x, pos, cache, out) {
            tracing::error!("{ERR_GQA_DECODE_FAILED}: {e}");
            out.fill(0.0);
        }
    }
}

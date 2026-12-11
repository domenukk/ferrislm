//! Device-resident weights and per-session decode PLE scratch for Gemma-4 (`gemma4_ext`, `L172.B.1`).

use std::sync::{Arc, Mutex, Weak};

use flm_common::LayerIdx;
use gpu_compute::{ComputeDevice, DeviceBuffer, TypedBuffer};

use super::{
    DeviceQuantWeights,
    quant::upload_norm,
    types::{TensorRole as TRole, WeightRef},
};
use crate::model::{
    AttentionModule, DecoderLayer, Gemma4LayerExt, Gemma4ModelExt, Gemma4PerLayerInput, Model,
};

const MAX_CACHED_DECODE_PLE_SESSIONS: usize = 16;
const BYTES_PER_AFFINE4_WORD: u64 = 4;
const NIBBLES_PER_WORD_U64: u64 = 8;

/// Per-session device scratch buffers for single-token Gemma-4 PLE decode (`L172.B.1`).
#[derive(Debug)]
pub struct Gemma4DecodePleSessionScratch {
    /// Weak handle to the compute device owning this session scratch.
    pub device: Weak<dyn ComputeDevice>,
    /// Weak handle to the owning session's `ForwardParams::arena` backing [`DeviceBuffer`].
    pub arena: Weak<dyn DeviceBuffer>,
    /// Single-element `[token_id]` device buffer consumed by `embed_gather_4bit`.
    pub token_id_buf: TypedBuffer<u32>,
    /// Standalone `[hidden_size]` embedding buffer used when `record_layer` begins at `layer_idx > 0`.
    pub embed_h_buf: TypedBuffer<f32>,
    /// Gathered and scaled per-layer token embeddings (`[num_layers * ple_dim]`).
    pub ple_tok_buf: TypedBuffer<f32>,
    /// Projected, normalized, and token-combined PLE activations (`[num_layers * ple_dim]`).
    pub ple_proj_buf: TypedBuffer<f32>,
    /// Per-layer `GeGLU` gate scratch (`[ple_dim]`).
    pub ple_gate_buf: TypedBuffer<f32>,
    /// `(token_id, step_tag)` recorded into `ple_proj_buf` by layer `0` of the current pass.
    pub prepared_step: Mutex<Option<(u32, usize)>>,
}

/// Device-resident model-level Gemma-4 Per-Layer Embedding (`PLE`) weights (`L172.B.1`).
#[derive(Debug)]
pub struct Gemma4PleWeights {
    /// Per-layer embedding width (`256` on Gemma-4 E4B).
    pub ple_dim: usize,
    /// Number of decoder layers (`42` on Gemma-4 E4B).
    pub num_layers: usize,
    /// Device-resident `embed_tokens_per_layer` (`Some` whenever it fits `max_storage_buffer_range`).
    pub embed_tokens_per_layer: Option<DeviceQuantWeights>,
    /// Device-resident `per_layer_model_projection` (`[num_layers * ple_dim, hidden_size]`).
    pub per_layer_model_projection: DeviceQuantWeights,
    /// Device-resident `per_layer_projection_norm` scale (`[ple_dim]`).
    pub per_layer_projection_norm: TypedBuffer<f32>,
    decode_scratches: Mutex<Vec<Arc<Gemma4DecodePleSessionScratch>>>,
}

impl Gemma4PleWeights {
    /// Total device memory held by the uploaded PLE weight tensors.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        let embed_bytes = match &self.embed_tokens_per_layer {
            Some(w) => w.device_bytes(),
            None => 0,
        };
        embed_bytes
            .saturating_add(self.per_layer_model_projection.device_bytes())
            .saturating_add(self.per_layer_projection_norm.size_bytes())
    }

    /// Device bytes read densely per token during forward execution (excludes the sparse
    /// token-ID-indexed `embed_tokens_per_layer` lookup table).
    #[must_use]
    pub fn streamed_device_bytes(&self) -> u64 {
        self.per_layer_model_projection
            .device_bytes()
            .saturating_add(self.per_layer_projection_norm.size_bytes())
    }

    /// Return (or allocate on first use) the ABA-safe session-isolated decode PLE scratch bound to `(ctx, arena)`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if scratch mutex acquisition or device allocation fails.
    pub fn decode_scratch_for_arena(
        &self,
        ctx: &Arc<dyn ComputeDevice>,
        arena: &Arc<dyn DeviceBuffer>,
        hidden_size: usize,
    ) -> flm_common::Result<Arc<Gemma4DecodePleSessionScratch>> {
        let mut guard = self
            .decode_scratches
            .lock()
            .map_err(|err| flm_common::Error::Compute(format!("Gemma4 PLE scratch lock: {err}")))?;
        guard.retain(|s| s.device.strong_count() > 0 && s.arena.strong_count() > 0);
        let dev_weak = Arc::downgrade(ctx);
        let arena_weak = Arc::downgrade(arena);
        if let Some(pos) = guard
            .iter()
            .position(|s| Weak::ptr_eq(&s.device, &dev_weak) && Weak::ptr_eq(&s.arena, &arena_weak))
        {
            let hit = guard.remove(pos);
            let cloned = Arc::clone(&hit);
            guard.push(hit);
            return Ok(cloned);
        }
        let total_ple_dim = self.num_layers.saturating_mul(self.ple_dim).max(1);
        let ple_dim = self.ple_dim.max(1);
        let hidden = hidden_size.max(1);
        let dev = ctx.as_ref();
        let map_alloc = |label: &str, err: gpu_compute::DeviceError| {
            flm_common::Error::Compute(format!("Gemma4 PLE {label} allocation failed: {err}"))
        };
        let token_id_buf =
            TypedBuffer::<u32>::storage(dev, 1).map_err(|e| map_alloc("token_id_buf", e))?;
        let embed_h_buf =
            TypedBuffer::<f32>::storage(dev, hidden).map_err(|e| map_alloc("embed_h_buf", e))?;
        let ple_tok_buf = TypedBuffer::<f32>::storage(dev, total_ple_dim)
            .map_err(|e| map_alloc("ple_tok_buf", e))?;
        let ple_proj_buf = TypedBuffer::<f32>::storage(dev, total_ple_dim)
            .map_err(|e| map_alloc("ple_proj_buf", e))?;
        let ple_gate_buf =
            TypedBuffer::<f32>::storage(dev, ple_dim).map_err(|e| map_alloc("ple_gate_buf", e))?;
        let entry = Arc::new(Gemma4DecodePleSessionScratch {
            device: dev_weak,
            arena: arena_weak,
            token_id_buf,
            embed_h_buf,
            ple_tok_buf,
            ple_proj_buf,
            ple_gate_buf,
            prepared_step: Mutex::new(None),
        });
        if guard.len() >= MAX_CACHED_DECODE_PLE_SESSIONS {
            guard.remove(0);
        }
        guard.push(Arc::clone(&entry));
        drop(guard);
        Ok(entry)
    }
}

/// Device-resident per-layer Gemma-4 extension weights (`L172.B.1`).
#[derive(Debug)]
pub struct Gemma4LayerWeights {
    /// Pre-feedforward `RMSNorm` scale (`[hidden_size]`).
    pub pre_feedforward_norm: TypedBuffer<f32>,
    /// Post-feedforward `RMSNorm` scale (`[hidden_size]`).
    pub post_feedforward_norm: TypedBuffer<f32>,
    /// Source donor layer index `< layer_idx` when sharing KV cache (`layers 24..41` on E4B).
    pub kv_shared_from: Option<usize>,
    /// Optional per-layer input gate projection (`[ple_dim, hidden_size]`).
    pub per_layer_input_gate: Option<DeviceQuantWeights>,
    /// Optional per-layer input projection (`[hidden_size, ple_dim]`).
    pub per_layer_projection: Option<DeviceQuantWeights>,
    /// Optional post-PLE `RMSNorm` scale (`[hidden_size]`).
    pub post_per_layer_input_norm: Option<TypedBuffer<f32>>,
    /// Optional scalar multiplier applied to residual `h` at layer end.
    pub layer_scalar: Option<f32>,
    /// Uploaded rotary inverse-frequency table (`gqa.inv_freqs()`) for this layer.
    pub rope_inv_freqs: TypedBuffer<f32>,
    /// Optional uploaded `q_proj` additive bias.
    pub q_bias: Option<TypedBuffer<f32>>,
    /// Optional uploaded `k_proj` additive bias.
    pub k_bias: Option<TypedBuffer<f32>>,
    /// Optional uploaded `v_proj` additive bias.
    pub v_bias: Option<TypedBuffer<f32>>,
}

impl Gemma4LayerWeights {
    /// Total device memory held by this layer's Gemma-4 extension weights.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        let gate_b = match &self.per_layer_input_gate {
            Some(w) => w.device_bytes(),
            None => 0,
        };
        let proj_b = match &self.per_layer_projection {
            Some(w) => w.device_bytes(),
            None => 0,
        };
        let norm_b = match &self.post_per_layer_input_norm {
            Some(n) => n.size_bytes(),
            None => 0,
        };
        let q_bias_b = match &self.q_bias {
            Some(b) => b.size_bytes(),
            None => 0,
        };
        let k_bias_b = match &self.k_bias {
            Some(b) => b.size_bytes(),
            None => 0,
        };
        let v_bias_b = match &self.v_bias {
            Some(b) => b.size_bytes(),
            None => 0,
        };
        self.pre_feedforward_norm
            .size_bytes()
            .saturating_add(self.post_feedforward_norm.size_bytes())
            .saturating_add(gate_b)
            .saturating_add(proj_b)
            .saturating_add(norm_b)
            .saturating_add(self.rope_inv_freqs.size_bytes())
            .saturating_add(q_bias_b)
            .saturating_add(k_bias_b)
            .saturating_add(v_bias_b)
    }
}

/// Complete device-resident Gemma-4 model and per-layer extension weights (`L172.B.1`).
#[derive(Debug)]
pub struct Gemma4Weights {
    /// Input embedding multiplier (`sqrt(hidden_size)`).
    pub embed_scale: f32,
    /// Optional final logit `tanh` softcapping bound (`30.0` on Gemma-4 E4B).
    pub final_logit_softcap: Option<f32>,
    /// Optional model-level PLE weights and per-session decode scratch pool.
    pub ple: Option<Gemma4PleWeights>,
    /// Per-layer Gemma-4 extension weights (`None` for inactive layers).
    pub layers: Vec<Option<Gemma4LayerWeights>>,
    /// Unity `[max_head_dim]` buffer of `1.0f32` used for `RMSNormNoScale` on V heads (`v_norm_eps`).
    pub ones_head_norm: TypedBuffer<f32>,
}

impl Gemma4Weights {
    /// Convert a positive finite `rope_theta` (`f64`) to IEEE-754 `f32` round-ties-to-even without silent fallbacks.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if `theta` is non-finite, `<= 0.0`, or exceeds `f32::MAX`.
    pub fn rope_theta_f32(theta: f64) -> flm_common::Result<f32> {
        const EXP_SHIFT_64: u32 = 52;
        const EXP_MASK_64: u64 = 0x7FF;
        const MANT_MASK_64: u64 = 0x000F_FFFF_FFFF_FFFF;
        const IMPLICIT_ONE_64: u64 = 1_u64 << 52;
        const EXP_BIAS_DIFF: i32 = 1023 - 127;
        const EXP_SUBNORMAL_FLOOR_32: i32 = -24;
        const SUBNORMAL_SHIFT_BASE: i32 = 30;
        const NORMAL_MANT_SHIFT: u32 = 52 - 23;
        const NORMAL_REM_MASK: u64 = (1_u64 << NORMAL_MANT_SHIFT) - 1;
        const NORMAL_HALF_WAY: u64 = 1_u64 << (NORMAL_MANT_SHIFT - 1);
        const F32_MANTISSA_BITS: u32 = 23;

        if !theta.is_finite() || theta <= 0.0 || theta > f64::from(f32::MAX) {
            return Err(flm_common::Error::Config(format!(
                "Gemma-4 rope_theta ({theta}) must be finite, positive, and <= f32::MAX"
            )));
        }
        let bits = theta.to_bits();
        let exp_u16 = u16::try_from((bits >> EXP_SHIFT_64) & EXP_MASK_64).map_err(|e| {
            flm_common::Error::Config(format!("Gemma-4 rope_theta exponent overflow: {e}"))
        })?;
        let exp64 = i32::from(exp_u16);
        let mant64 = bits & MANT_MASK_64;
        if exp64 == 0 {
            return Ok(0.0_f32);
        }
        let exp32 = exp64 - EXP_BIAS_DIFF;
        if exp32 < EXP_SUBNORMAL_FLOOR_32 {
            return Ok(0.0_f32);
        }
        if exp32 <= 0 {
            let full_mant = IMPLICIT_ONE_64 | mant64;
            let shift = u32::try_from(SUBNORMAL_SHIFT_BASE - exp32).map_err(|e| {
                flm_common::Error::Config(format!("Gemma-4 rope_theta subnormal shift: {e}"))
            })?;
            let rem_mask = (1_u64 << shift) - 1;
            let half_way = 1_u64 << (shift - 1);
            let mut mant32 = u32::try_from(full_mant >> shift).map_err(|e| {
                flm_common::Error::Config(format!("Gemma-4 rope_theta subnormal mantissa: {e}"))
            })?;
            let rem = full_mant & rem_mask;
            if rem > half_way || (rem == half_way && (mant32 & 1) != 0) {
                mant32 += 1;
            }
            return Ok(f32::from_bits(mant32));
        }
        let mut mant32 = u32::try_from(mant64 >> NORMAL_MANT_SHIFT).map_err(|e| {
            flm_common::Error::Config(format!("Gemma-4 rope_theta normal mantissa: {e}"))
        })?;
        let rem = mant64 & NORMAL_REM_MASK;
        if rem > NORMAL_HALF_WAY || (rem == NORMAL_HALF_WAY && (mant32 & 1) != 0) {
            mant32 += 1;
        }
        let mut exp_u32 = u32::try_from(exp32)
            .map_err(|e| flm_common::Error::Config(format!("Gemma-4 rope_theta exp32: {e}")))?;
        if mant32 >= (1_u32 << F32_MANTISSA_BITS) {
            mant32 = 0;
            exp_u32 += 1;
        }
        Ok(f32::from_bits((exp_u32 << F32_MANTISSA_BITS) | mant32))
    }

    /// Upload all Gemma-4 model-level and active per-layer extension weights onto `ctx`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if any tensor shape is invalid or device buffer upload fails.
    pub fn upload(
        ctx: &dyn ComputeDevice,
        model: &Model,
        ext: &Gemma4ModelExt,
    ) -> flm_common::Result<Self> {
        if ext.layers.len() != model.layers.len() {
            return Err(flm_common::Error::Config(format!(
                "gemma4_ext.layers length ({}) disagrees with model.layers length ({})",
                ext.layers.len(),
                model.layers.len()
            )));
        }
        let ple = match &ext.per_layer_embed {
            Some(ple_in) => Some(upload_gemma4_ple(ctx, ple_in)?),
            None => None,
        };
        let mut max_head_dim = 1usize;
        let mut layers = Vec::with_capacity(model.layers.len());
        for (idx, (decoder_layer, layer_ext)) in
            model.layers.iter().zip(ext.layers.iter()).enumerate()
        {
            if let AttentionModule::Gqa(gqa) = &decoder_layer.attention {
                max_head_dim = max_head_dim.max(gqa.head_dim);
            }
            if !decoder_layer.is_active() {
                layers.push(None);
                continue;
            }
            layers.push(Some(upload_gemma4_layer(
                ctx,
                LayerIdx::new(idx),
                decoder_layer,
                layer_ext,
            )?));
        }
        let ones = vec![1.0f32; max_head_dim];
        let ones_head_norm = TypedBuffer::<f32>::storage_from(ctx, &ones).map_err(|err| {
            flm_common::Error::Compute(format!("Gemma4 ones_head_norm upload failed: {err}"))
        })?;
        Ok(Self {
            embed_scale: ext.embed_scale,
            final_logit_softcap: ext.final_logit_softcap,
            ple,
            layers,
            ones_head_norm,
        })
    }

    /// Return the uploaded Gemma-4 extension weights for `layer`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Config`] if `layer` is out of bounds or inactive.
    pub fn layer(&self, layer: LayerIdx) -> flm_common::Result<&Gemma4LayerWeights> {
        let slot = self.layers.get(layer.get()).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "Gemma4 layer {} out of bounds for {} layers",
                layer.get(),
                self.layers.len()
            ))
        })?;
        slot.as_ref().ok_or_else(|| {
            flm_common::Error::Config(format!(
                "Gemma4 layer {} is inactive on this shard",
                layer.get()
            ))
        })
    }

    /// Total device bytes held by uploaded Gemma-4 extension weights.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        let ple_b = match &self.ple {
            Some(p) => p.device_bytes(),
            None => 0,
        };
        let layers_b = self
            .layers
            .iter()
            .flatten()
            .map(Gemma4LayerWeights::device_bytes)
            .fold(0u64, u64::saturating_add);
        ple_b
            .saturating_add(layers_b)
            .saturating_add(self.ones_head_norm.size_bytes())
    }

    /// Device bytes read densely per token during forward execution (excludes sparse PLE lookup table).
    #[must_use]
    pub fn streamed_device_bytes(&self) -> u64 {
        let ple_b = match &self.ple {
            Some(p) => p.streamed_device_bytes(),
            None => 0,
        };
        let layers_b = self
            .layers
            .iter()
            .flatten()
            .map(Gemma4LayerWeights::device_bytes)
            .fold(0u64, u64::saturating_add);
        ple_b
            .saturating_add(layers_b)
            .saturating_add(self.ones_head_norm.size_bytes())
    }
}

fn upload_gemma4_ple(
    ctx: &dyn ComputeDevice,
    ple: &Gemma4PerLayerInput,
) -> flm_common::Result<Gemma4PleWeights> {
    let max_binding = ctx.caps().max_storage_buffer_range;
    let est_embed_w_bytes = (ple.embed_tokens_per_layer.out_features as u64)
        .saturating_mul(
            (ple.embed_tokens_per_layer.in_features as u64).div_euclid(NIBBLES_PER_WORD_U64),
        )
        .saturating_mul(BYTES_PER_AFFINE4_WORD);
    let can_upload_ple_embed = ple.embed_tokens_per_layer.in_features > 0
        && ple.embed_tokens_per_layer.out_features > 0
        && !ple.embed_tokens_per_layer.is_non_affine4()
        && est_embed_w_bytes <= max_binding;
    let embed_tokens_per_layer = if can_upload_ple_embed {
        let uploaded = DeviceQuantWeights::upload(
            ctx,
            &ple.embed_tokens_per_layer,
            WeightRef::model(TRole::WordEmbeddings),
        )?;
        if uploaded.w_q.size_bytes() <= max_binding
            && uploaded.scale_bias.max_binding_bytes() <= max_binding
            && !uploaded.is_non_affine4()
        {
            Some(uploaded)
        } else {
            None
        }
    } else {
        None
    };
    let per_layer_model_projection = DeviceQuantWeights::upload(
        ctx,
        &ple.per_layer_model_projection,
        WeightRef::model(TRole::LmHead),
    )?;
    let per_layer_projection_norm = upload_norm(
        ctx,
        &ple.per_layer_projection_norm,
        WeightRef::model(TRole::FinalNorm),
    )?;
    Ok(Gemma4PleWeights {
        ple_dim: ple.ple_dim,
        num_layers: ple.num_layers,
        embed_tokens_per_layer,
        per_layer_model_projection,
        per_layer_projection_norm,
        decode_scratches: Mutex::new(Vec::new()),
    })
}

fn upload_optional_f32_slice(
    ctx: &dyn ComputeDevice,
    slice: Option<&[f32]>,
    label: &str,
) -> flm_common::Result<Option<TypedBuffer<f32>>> {
    let Some(vals) = slice else {
        return Ok(None);
    };
    if vals.is_empty() {
        return Ok(None);
    }
    let buf = TypedBuffer::<f32>::storage_from(ctx, vals).map_err(|err| {
        flm_common::Error::Compute(format!("Gemma4 {label} buffer upload failed: {err}"))
    })?;
    Ok(Some(buf))
}

fn upload_gemma4_layer(
    ctx: &dyn ComputeDevice,
    idx: LayerIdx,
    decoder_layer: &DecoderLayer,
    le: &Gemma4LayerExt,
) -> flm_common::Result<Gemma4LayerWeights> {
    if let Some(src_idx) = le.kv_shared_from
        && src_idx >= idx.get()
    {
        return Err(flm_common::Error::Config(format!(
            "Gemma4 layer {} has invalid kv_shared_from={src_idx} (must be < {})",
            idx.get(),
            idx.get()
        )));
    }
    let pre_feedforward_norm = upload_norm(
        ctx,
        &le.pre_feedforward_layernorm,
        WeightRef::layer(idx, TRole::PostAttentionLayernorm),
    )?;
    let post_feedforward_norm = upload_norm(
        ctx,
        &le.post_feedforward_layernorm,
        WeightRef::layer(idx, TRole::PostAttentionLayernorm),
    )?;
    let per_layer_input_gate = match &le.per_layer_input_gate {
        Some(gate) => Some(DeviceQuantWeights::upload(
            ctx,
            gate,
            WeightRef::layer(idx, TRole::DenseGateProj),
        )?),
        None => None,
    };
    let per_layer_projection = match &le.per_layer_projection {
        Some(proj) => Some(DeviceQuantWeights::upload(
            ctx,
            proj,
            WeightRef::layer(idx, TRole::DenseDownProj),
        )?),
        None => None,
    };
    let post_per_layer_input_norm = match &le.post_per_layer_input_norm {
        Some(norm) => Some(upload_norm(
            ctx,
            norm,
            WeightRef::layer(idx, TRole::PostAttentionLayernorm),
        )?),
        None => None,
    };
    let (inv_freqs_slice, q_b, k_b, v_b) = match &decoder_layer.attention {
        AttentionModule::Gqa(gqa) => (
            gqa.inv_freqs(),
            gqa.q_bias.as_deref(),
            gqa.k_bias.as_deref(),
            gqa.v_bias.as_deref(),
        ),
        AttentionModule::Mla(_)
        | AttentionModule::Kda(_)
        | AttentionModule::Mamba2(_)
        | AttentionModule::Rwkv7(_) => (&[1.0f32][..], None, None, None),
    };
    let non_empty_freqs = if inv_freqs_slice.is_empty() {
        &[1.0f32][..]
    } else {
        inv_freqs_slice
    };
    let rope_inv_freqs = TypedBuffer::<f32>::storage_from(ctx, non_empty_freqs).map_err(|err| {
        flm_common::Error::Compute(format!(
            "Gemma4 layer {} rope_inv_freqs upload failed: {err}",
            idx.get()
        ))
    })?;
    let q_bias = upload_optional_f32_slice(ctx, q_b, "q_bias")?;
    let k_bias = upload_optional_f32_slice(ctx, k_b, "k_bias")?;
    let v_bias = upload_optional_f32_slice(ctx, v_b, "v_bias")?;
    Ok(Gemma4LayerWeights {
        pre_feedforward_norm,
        post_feedforward_norm,
        kv_shared_from: le.kv_shared_from,
        per_layer_input_gate,
        per_layer_projection,
        post_per_layer_input_norm,
        layer_scalar: le.layer_scalar,
        rope_inv_freqs,
        q_bias,
        k_bias,
        v_bias,
    })
}

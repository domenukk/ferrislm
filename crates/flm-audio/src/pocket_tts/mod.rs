//! Pure-Rust offline `PocketTTS` (`kyutai/pocket-tts`) neural text-to-speech engine (`FlowLM` + `FlowNet` + `Mimi` `SEANet`).
//!
//! Runs 100% offline from local `.safetensors` weights (`models/pocket-tts/tts_b6369a24.safetensors`,
//! `tokenizer.json`, and `embeddings/<voice>.safetensors`), synthesizing `24,000 Hz` mono `f32`
//! human speech waveforms with zero external or cloud dependencies.

#[cfg(feature = "gpu")]
mod gpu_ext;
mod seanet;
#[cfg(test)]
mod tests;
mod wav;

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, OnceLock, RwLock},
};

use flm_common::{Error, Result};
use flm_safetensors::SafeTensors;
use flm_tokenizer::{EncodeOptions, Tokenizer, UnigramTokenizer};

use self::seanet::{
    apply_rope_normal_in_place, gelu_exact, layer_norm, linear_forward, usize_to_f32_lossless,
};
pub use self::{
    seanet::{MimiDecoderTfmLayer, MimiWaveDecoder, SeanetStage},
    wav::{encode_wav_pcm16_mono, quantize_pcm16_sample, quantize_pcm16_scaled},
};
use crate::tensors::{load_tensor_as_f32, vec_dot_f32_cpu};

const FLOW_LM_D_MODEL: usize = 1024;
const FLOW_LM_NUM_HEADS: usize = 16;
const FLOW_LM_HEAD_DIM: usize = 64;
const FLOW_LM_FFN_DIM: usize = 4096;
const FLOW_LM_NUM_LAYERS: usize = 6;
const FLOW_LM_LN_EPS: f32 = 1e-5;
const FLOW_LM_ROPE_THETA: f32 = 10_000.0;

const FLOW_LATENT_DIM: usize = 32;
const FLOW_NET_CH: usize = 512;
const FLOW_NET_NUM_BLOCKS: usize = 6;
const FLOW_NET_LN_EPS: f32 = 1e-6;
const FLOW_EOS_THRESHOLD: f32 = -2.0;
const FLOW_DEFAULT_TEMP: f32 = 0.7;
const FLOW_DEFAULT_STEPS: usize = 2;
const POCKET_TTS_SAMPLE_RATE_HZ: u32 = 24_000;

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Timestep sinusoidal + MLP + unbiased-variance `RMSNorm` embedder (`flow_lm.flow_net.time_embed.{0,1}`).
#[derive(Debug, Clone)]
pub struct FlowTimeEmbedder {
    pub(super) freqs: Vec<f32>,
    pub(super) mlp0_w: Vec<f32>,
    pub(super) mlp0_b: Vec<f32>,
    pub(super) mlp2_w: Vec<f32>,
    pub(super) mlp2_b: Vec<f32>,
    pub(super) alpha: Vec<f32>,
}

impl FlowTimeEmbedder {
    /// Loads timestep embedder `idx` (`0` or `1`) from `st`.
    ///
    /// # Errors
    /// Returns [`Error`] if any required embedder weight tensor is missing or malformed in `st`.
    pub fn load(st: &SafeTensors, idx: usize) -> Result<Self> {
        let p = format!("flow_lm.flow_net.time_embed.{idx}");
        Ok(Self {
            freqs: load_tensor_as_f32(st, &format!("{p}.freqs"))?,
            mlp0_w: load_tensor_as_f32(st, &format!("{p}.mlp.0.weight"))?,
            mlp0_b: load_tensor_as_f32(st, &format!("{p}.mlp.0.bias"))?,
            mlp2_w: load_tensor_as_f32(st, &format!("{p}.mlp.2.weight"))?,
            mlp2_b: load_tensor_as_f32(st, &format!("{p}.mlp.2.bias"))?,
            alpha: load_tensor_as_f32(st, &format!("{p}.mlp.3.alpha"))?,
        })
    }

    /// Evaluates the timestep embedding at scalar time `time_scalar`.
    pub fn forward(&self, time_scalar: f32, out: &mut [f32; FLOW_NET_CH]) {
        let half = self.freqs.len();
        let mut emb = vec![0.0_f32; half * 2];
        let (cos_half, sin_half) = emb.split_at_mut(half);
        for ((&freq, cos_slot), sin_slot) in self
            .freqs
            .iter()
            .zip(cos_half.iter_mut())
            .zip(sin_half.iter_mut())
        {
            let arg = freq * time_scalar;
            let (sin_val, cos_val) = arg.sin_cos();
            *cos_slot = cos_val;
            *sin_slot = sin_val;
        }
        let mut mid = [0.0_f32; FLOW_NET_CH];
        linear_forward(
            &self.mlp0_w,
            Some(&self.mlp0_b),
            &emb,
            FLOW_NET_CH,
            half * 2,
            &mut mid,
        );
        for val in &mut mid {
            *val = silu(*val);
        }
        linear_forward(
            &self.mlp2_w,
            Some(&self.mlp2_b),
            &mid,
            FLOW_NET_CH,
            FLOW_NET_CH,
            out,
        );

        let chan_count = usize_to_f32_lossless(FLOW_NET_CH);
        let mean = out.iter().copied().sum::<f32>() / chan_count;
        let var = out
            .iter()
            .map(|&val| {
                let diff = val - mean;
                diff * diff
            })
            .sum::<f32>()
            / (chan_count - 1.0)
            + 1e-5;
        let inv_std = 1.0 / var.sqrt();
        for (slot, &alpha_val) in out.iter_mut().zip(self.alpha.iter()) {
            *slot = *slot * inv_std * alpha_val;
        }
    }
}

/// One `AdaLN` residual MLP block (`flow_lm.flow_net.res_blocks.{0..5}`).
#[derive(Debug, Clone)]
pub struct FlowResBlock {
    pub(super) in_ln_w: Vec<f32>,
    pub(super) in_ln_b: Vec<f32>,
    pub(super) mlp0_w: Vec<f32>,
    pub(super) mlp0_b: Vec<f32>,
    pub(super) mlp2_w: Vec<f32>,
    pub(super) mlp2_b: Vec<f32>,
    pub(super) ada_w: Vec<f32>,
    pub(super) ada_b: Vec<f32>,
}

impl FlowResBlock {
    /// Loads residual block `idx` from `st`.
    ///
    /// # Errors
    /// Returns [`Error`] if any required residual block tensor is missing or malformed in `st`.
    pub fn load(st: &SafeTensors, idx: usize) -> Result<Self> {
        let p = format!("flow_lm.flow_net.res_blocks.{idx}");
        Ok(Self {
            in_ln_w: load_tensor_as_f32(st, &format!("{p}.in_ln.weight"))?,
            in_ln_b: load_tensor_as_f32(st, &format!("{p}.in_ln.bias"))?,
            mlp0_w: load_tensor_as_f32(st, &format!("{p}.mlp.0.weight"))?,
            mlp0_b: load_tensor_as_f32(st, &format!("{p}.mlp.0.bias"))?,
            mlp2_w: load_tensor_as_f32(st, &format!("{p}.mlp.2.weight"))?,
            mlp2_b: load_tensor_as_f32(st, &format!("{p}.mlp.2.bias"))?,
            ada_w: load_tensor_as_f32(st, &format!("{p}.adaLN_modulation.1.weight"))?,
            ada_b: load_tensor_as_f32(st, &format!("{p}.adaLN_modulation.1.bias"))?,
        })
    }
}

/// Flow-matching velocity network (`flow_lm.flow_net`).
#[derive(Debug, Clone)]
pub struct FlowNet {
    pub(super) input_proj_w: Vec<f32>,
    pub(super) input_proj_b: Vec<f32>,
    pub(super) cond_embed_w: Vec<f32>,
    pub(super) cond_embed_b: Vec<f32>,
    pub(super) time0: FlowTimeEmbedder,
    pub(super) time1: FlowTimeEmbedder,
    pub(super) blocks: Vec<FlowResBlock>,
    pub(super) final_ada_w: Vec<f32>,
    pub(super) final_ada_b: Vec<f32>,
    pub(super) final_linear_w: Vec<f32>,
    pub(super) final_linear_b: Vec<f32>,
}

impl FlowNet {
    /// Loads the `FlowNet` weights from `st`.
    ///
    /// # Errors
    /// Returns [`Error`] if any required `FlowNet` weight tensor is missing or malformed in `st`.
    pub fn load(st: &SafeTensors) -> Result<Self> {
        let mut blocks = Vec::with_capacity(FLOW_NET_NUM_BLOCKS);
        for i in 0..FLOW_NET_NUM_BLOCKS {
            blocks.push(FlowResBlock::load(st, i)?);
        }
        Ok(Self {
            input_proj_w: load_tensor_as_f32(st, "flow_lm.flow_net.input_proj.weight")?,
            input_proj_b: load_tensor_as_f32(st, "flow_lm.flow_net.input_proj.bias")?,
            cond_embed_w: load_tensor_as_f32(st, "flow_lm.flow_net.cond_embed.weight")?,
            cond_embed_b: load_tensor_as_f32(st, "flow_lm.flow_net.cond_embed.bias")?,
            time0: FlowTimeEmbedder::load(st, 0)?,
            time1: FlowTimeEmbedder::load(st, 1)?,
            blocks,
            final_ada_w: load_tensor_as_f32(
                st,
                "flow_lm.flow_net.final_layer.adaLN_modulation.1.weight",
            )?,
            final_ada_b: load_tensor_as_f32(
                st,
                "flow_lm.flow_net.final_layer.adaLN_modulation.1.bias",
            )?,
            final_linear_w: load_tensor_as_f32(st, "flow_lm.flow_net.final_layer.linear.weight")?,
            final_linear_b: load_tensor_as_f32(st, "flow_lm.flow_net.final_layer.linear.bias")?,
        })
    }

    /// Evaluates the flow velocity field $v(\text{cond}, s, t, x)$.
    #[must_use]
    pub fn forward_velocity(
        &self,
        cond_vec: &[f32],
        latent_x: &[f32; FLOW_LATENT_DIM],
        time_s: f32,
        time_t: f32,
    ) -> [f32; FLOW_LATENT_DIM] {
        let mut cur = [0.0_f32; FLOW_NET_CH];
        linear_forward(
            &self.input_proj_w,
            Some(&self.input_proj_b),
            latent_x,
            FLOW_NET_CH,
            FLOW_LATENT_DIM,
            &mut cur,
        );

        let mut emb_t0 = [0.0_f32; FLOW_NET_CH];
        let mut emb_t1 = [0.0_f32; FLOW_NET_CH];
        self.time0.forward(time_s, &mut emb_t0);
        self.time1.forward(time_t, &mut emb_t1);

        let mut cond_proj = [0.0_f32; FLOW_NET_CH];
        linear_forward(
            &self.cond_embed_w,
            Some(&self.cond_embed_b),
            cond_vec,
            FLOW_NET_CH,
            FLOW_LM_D_MODEL,
            &mut cond_proj,
        );

        let mut silu_y = [0.0_f32; FLOW_NET_CH];
        for (((slot, &v0), &v1), &vc) in silu_y
            .iter_mut()
            .zip(emb_t0.iter())
            .zip(emb_t1.iter())
            .zip(cond_proj.iter())
        {
            *slot = silu(f32::midpoint(v0, v1) + vc);
        }

        let mut mod_buf = [0.0_f32; 3 * FLOW_NET_CH];
        let mut hidden = [0.0_f32; FLOW_NET_CH];
        let mut mid = [0.0_f32; FLOW_NET_CH];

        for blk in &self.blocks {
            linear_forward(
                &blk.ada_w,
                Some(&blk.ada_b),
                &silu_y,
                3 * FLOW_NET_CH,
                FLOW_NET_CH,
                &mut mod_buf,
            );
            layer_norm(
                &cur,
                Some(&blk.in_ln_w),
                Some(&blk.in_ln_b),
                FLOW_NET_LN_EPS,
                &mut hidden,
            );
            let (shift_slice, rest_mod) = mod_buf.split_at(FLOW_NET_CH);
            let (scale_slice, gate_slice) = rest_mod.split_at(FLOW_NET_CH);
            for ((h_val, &shift), &scale) in hidden
                .iter_mut()
                .zip(shift_slice.iter())
                .zip(scale_slice.iter())
            {
                *h_val = h_val.mul_add(1.0 + scale, shift);
            }
            linear_forward(
                &blk.mlp0_w,
                Some(&blk.mlp0_b),
                &hidden,
                FLOW_NET_CH,
                FLOW_NET_CH,
                &mut mid,
            );
            for val in &mut mid {
                *val = silu(*val);
            }
            linear_forward(
                &blk.mlp2_w,
                Some(&blk.mlp2_b),
                &mid,
                FLOW_NET_CH,
                FLOW_NET_CH,
                &mut hidden,
            );
            for ((cur_val, &h_val), &gate) in
                cur.iter_mut().zip(hidden.iter()).zip(gate_slice.iter())
            {
                *cur_val = gate.mul_add(h_val, *cur_val);
            }
        }

        let mut final_mod = [0.0_f32; 2 * FLOW_NET_CH];
        linear_forward(
            &self.final_ada_w,
            Some(&self.final_ada_b),
            &silu_y,
            2 * FLOW_NET_CH,
            FLOW_NET_CH,
            &mut final_mod,
        );
        layer_norm(&cur, None, None, FLOW_NET_LN_EPS, &mut hidden);
        let (final_shift, final_scale) = final_mod.split_at(FLOW_NET_CH);
        for ((h_val, &shift), &scale) in hidden
            .iter_mut()
            .zip(final_shift.iter())
            .zip(final_scale.iter())
        {
            *h_val = h_val.mul_add(1.0 + scale, shift);
        }

        let mut out = [0.0_f32; FLOW_LATENT_DIM];
        linear_forward(
            &self.final_linear_w,
            Some(&self.final_linear_b),
            &hidden,
            FLOW_LATENT_DIM,
            FLOW_NET_CH,
            &mut out,
        );
        out
    }

    /// Integrates the Euler ODE from `noise` over `n_steps` to produce a `32`-dim audio latent.
    #[must_use]
    pub fn sample_latent(
        &self,
        cond_vec: &[f32],
        noise: &[f32; FLOW_LATENT_DIM],
        n_steps: usize,
    ) -> [f32; FLOW_LATENT_DIM] {
        let steps = n_steps.max(1);
        let inv_steps = 1.0 / usize_to_f32_lossless(steps);
        let mut cur = *noise;
        for step_idx in 0..steps {
            let time_s = usize_to_f32_lossless(step_idx) * inv_steps;
            let time_t = usize_to_f32_lossless(step_idx + 1) * inv_steps;
            let vel = self.forward_velocity(cond_vec, &cur, time_s, time_t);
            for (cur_val, &vel_val) in cur.iter_mut().zip(vel.iter()) {
                *cur_val = vel_val.mul_add(inv_steps, *cur_val);
            }
        }
        cur
    }
}

/// One causal transformer layer of `flow_lm.transformer.layers.{0..5}`.
#[derive(Debug, Clone)]
pub struct FlowLmLayer {
    pub(super) norm1_w: Vec<f32>,
    pub(super) norm1_b: Vec<f32>,
    pub(super) in_proj_w: Vec<f32>,
    pub(super) out_proj_w: Vec<f32>,
    pub(super) norm2_w: Vec<f32>,
    pub(super) norm2_b: Vec<f32>,
    pub(super) linear1_w: Vec<f32>,
    pub(super) linear2_w: Vec<f32>,
}

impl FlowLmLayer {
    /// Loads `FlowLmLayer` `idx` from `st`.
    ///
    /// # Errors
    /// Returns [`Error`] if any required transformer layer tensor is missing or malformed in `st`.
    pub fn load(st: &SafeTensors, idx: usize) -> Result<Self> {
        let p = format!("flow_lm.transformer.layers.{idx}");
        Ok(Self {
            norm1_w: load_tensor_as_f32(st, &format!("{p}.norm1.weight"))?,
            norm1_b: load_tensor_as_f32(st, &format!("{p}.norm1.bias"))?,
            in_proj_w: load_tensor_as_f32(st, &format!("{p}.self_attn.in_proj.weight"))?,
            out_proj_w: load_tensor_as_f32(st, &format!("{p}.self_attn.out_proj.weight"))?,
            norm2_w: load_tensor_as_f32(st, &format!("{p}.norm2.weight"))?,
            norm2_b: load_tensor_as_f32(st, &format!("{p}.norm2.bias"))?,
            linear1_w: load_tensor_as_f32(st, &format!("{p}.linear1.weight"))?,
            linear2_w: load_tensor_as_f32(st, &format!("{p}.linear2.weight"))?,
        })
    }

    /// Runs one causal decode step at sequence position `pos`, updating `k_cache` and `v_cache`.
    pub fn forward_step(
        &self,
        x_state: &mut [f32; FLOW_LM_D_MODEL],
        pos: usize,
        k_cache: &mut Vec<f32>,
        v_cache: &mut Vec<f32>,
    ) {
        let dim = FLOW_LM_D_MODEL;
        let mut norm_buf = [0.0_f32; FLOW_LM_D_MODEL];
        layer_norm(
            x_state,
            Some(&self.norm1_w),
            Some(&self.norm1_b),
            FLOW_LM_LN_EPS,
            &mut norm_buf,
        );

        let mut qkv = vec![0.0_f32; 3 * dim];
        linear_forward(&self.in_proj_w, None, &norm_buf, 3 * dim, dim, &mut qkv);
        let (q_part, rest_kv) = qkv.split_at_mut(dim);
        let (k_part, v_part) = rest_kv.split_at_mut(dim);

        apply_rope_normal_in_place(
            q_part,
            FLOW_LM_NUM_HEADS,
            FLOW_LM_HEAD_DIM,
            pos,
            FLOW_LM_ROPE_THETA,
        );
        apply_rope_normal_in_place(
            k_part,
            FLOW_LM_NUM_HEADS,
            FLOW_LM_HEAD_DIM,
            pos,
            FLOW_LM_ROPE_THETA,
        );

        if k_cache.len() <= pos * dim {
            k_cache.resize((pos + 1) * dim, 0.0);
            v_cache.resize((pos + 1) * dim, 0.0);
        }
        if let Some(k_dst) = k_cache.get_mut(pos * dim..(pos + 1) * dim) {
            k_dst.copy_from_slice(k_part);
        }
        if let Some(v_dst) = v_cache.get_mut(pos * dim..(pos + 1) * dim) {
            v_dst.copy_from_slice(v_part);
        }

        let seq_len = pos + 1;
        let scale = 1.0 / usize_to_f32_lossless(FLOW_LM_HEAD_DIM).sqrt();
        let mut ctx = [0.0_f32; FLOW_LM_D_MODEL];
        let mut scores = vec![0.0_f32; seq_len];

        for head_idx in 0..FLOW_LM_NUM_HEADS {
            let h_off = head_idx * FLOW_LM_HEAD_DIM;
            let Some(q_h) = q_part.get(h_off..h_off + FLOW_LM_HEAD_DIM) else {
                continue;
            };
            let mut max_s = f32::NEG_INFINITY;
            for (tau, score_slot) in scores.iter_mut().enumerate() {
                if let Some(k_h) =
                    k_cache.get(tau * dim + h_off..tau * dim + h_off + FLOW_LM_HEAD_DIM)
                {
                    let score = vec_dot_f32_cpu(q_h, k_h) * scale;
                    if score > max_s {
                        max_s = score;
                    }
                    *score_slot = score;
                }
            }
            let mut sum_exp = 0.0_f32;
            for score_slot in &mut scores {
                *score_slot = (*score_slot - max_s).exp();
                sum_exp += *score_slot;
            }
            let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            let Some(ctx_h) = ctx.get_mut(h_off..h_off + FLOW_LM_HEAD_DIM) else {
                continue;
            };
            for (tau, &prob) in scores.iter().enumerate() {
                let weight = prob * inv_sum;
                if let Some(v_h) =
                    v_cache.get(tau * dim + h_off..tau * dim + h_off + FLOW_LM_HEAD_DIM)
                {
                    for (c_val, &v_val) in ctx_h.iter_mut().zip(v_h.iter()) {
                        *c_val = weight.mul_add(v_val, *c_val);
                    }
                }
            }
        }

        let mut attn_out = [0.0_f32; FLOW_LM_D_MODEL];
        linear_forward(&self.out_proj_w, None, &ctx, dim, dim, &mut attn_out);
        for (x_val, &a_val) in x_state.iter_mut().zip(attn_out.iter()) {
            *x_val += a_val;
        }

        layer_norm(
            x_state,
            Some(&self.norm2_w),
            Some(&self.norm2_b),
            FLOW_LM_LN_EPS,
            &mut norm_buf,
        );
        let mut ffn_mid = vec![0.0_f32; FLOW_LM_FFN_DIM];
        linear_forward(
            &self.linear1_w,
            None,
            &norm_buf,
            FLOW_LM_FFN_DIM,
            dim,
            &mut ffn_mid,
        );
        for val in &mut ffn_mid {
            *val = gelu_exact(*val);
        }
        let mut ffn_out = [0.0_f32; FLOW_LM_D_MODEL];
        linear_forward(
            &self.linear2_w,
            None,
            &ffn_mid,
            dim,
            FLOW_LM_FFN_DIM,
            &mut ffn_out,
        );
        for (x_val, &f_val) in x_state.iter_mut().zip(ffn_out.iter()) {
            *x_val += f_val;
        }
    }
}

/// Cached prefilled `(k_caches, v_caches, n_voice)` for a single voice prompt.
pub(super) type PrefilledVoiceKv = (Vec<Vec<f32>>, Vec<Vec<f32>>, usize);

/// Complete offline `PocketTTS` (`kyutai/pocket-tts`) neural text-to-speech model.
#[derive(Debug)]
pub struct PocketTtsModel {
    pub(super) tokenizer: UnigramTokenizer,
    pub(super) conditioner_embed: Vec<f32>,
    pub(super) vocab_rows: usize,
    pub(super) audio_bos: [f32; FLOW_LM_D_MODEL],
    pub(super) input_linear_w: Vec<f32>,
    pub(super) layers: Vec<FlowLmLayer>,
    pub(super) out_norm_w: Vec<f32>,
    pub(super) out_norm_b: Vec<f32>,
    pub(super) out_eos_w: Vec<f32>,
    pub(super) out_eos_b: f32,
    pub(super) flow_net: FlowNet,
    pub(super) mimi_decoder: MimiWaveDecoder,
    pub(super) voices: HashMap<String, Vec<f32>>,
    pub(super) prefilled_voice_kv: RwLock<HashMap<String, PrefilledVoiceKv>>,
    #[cfg(feature = "gpu")]
    pub(super) gpu_seanet: RwLock<Option<Arc<crate::gpu::GpuSeanetDecoder>>>,
}

static GLOBAL_POCKET_TTS: OnceLock<RwLock<Option<Arc<PocketTtsModel>>>> = OnceLock::new();

fn global_pocket_tts_slot() -> &'static RwLock<Option<Arc<PocketTtsModel>>> {
    GLOBAL_POCKET_TTS.get_or_init(|| RwLock::new(None))
}

impl PocketTtsModel {
    /// Registers an already-loaded [`PocketTtsModel`] (for example loaded from OPFS / bundled
    /// bytes via [`Self::load_from_bytes`] on mobile or WebAssembly) as the process-wide default.
    pub fn register_global(model: Arc<Self>) {
        match global_pocket_tts_slot().write() {
            Ok(mut guard) => *guard = Some(model),
            Err(err) => tracing::warn!(error = %err, "GLOBAL_POCKET_TTS write lock poisoned"),
        }
    }

    /// Returns the currently registered global [`PocketTtsModel`] without performing filesystem I/O.
    #[must_use]
    pub fn global_registered() -> Option<Arc<Self>> {
        match global_pocket_tts_slot().read() {
            Ok(guard) => guard.clone(),
            Err(err) => {
                tracing::warn!(error = %err, "GLOBAL_POCKET_TTS read lock poisoned");
                None
            }
        }
    }

    /// Returns any explicitly registered global [`PocketTtsModel`], or on native targets discovers
    /// and caches the default checkpoint from `FLM_POCKET_TTS_DIR` / `models/pocket-tts`.
    #[must_use]
    pub fn global_or_load_default() -> Option<Arc<Self>> {
        if let Some(existing) = Self::global_registered() {
            return Some(existing);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            for dir in Self::candidate_model_dirs() {
                if dir.join("tts_b6369a24.safetensors").exists()
                    || dir.join("model.safetensors").exists()
                {
                    match Self::load_from_dir(&dir) {
                        Ok(m) => {
                            let arc = Arc::new(m);
                            Self::register_global(Arc::clone(&arc));
                            return Some(arc);
                        }
                        Err(err) => {
                            tracing::warn!(
                                dir = %dir.display(),
                                error = %err,
                                "failed loading PocketTTS checkpoint"
                            );
                        }
                    }
                }
            }
        }
        None
    }

    /// Returns candidate directories where the offline `pocket-tts` checkpoint may reside.
    #[must_use]
    pub fn candidate_model_dirs() -> Vec<PathBuf> {
        const ENV_POCKET_TTS_DIR: &str = "FLM_POCKET_TTS_DIR";
        const HOME_ENV_KEYS: [&str; 2] = ["HOME", "USERPROFILE"];
        const ENV_LOCALAPPDATA: &str = "LOCALAPPDATA";
        const ENV_XDG_CACHE_HOME: &str = "XDG_CACHE_HOME";
        const REL_MODEL_DIR: &str = "models/pocket-tts";
        const PARENT_REL_MODEL_DIR: &str = "../../models/pocket-tts";
        const HOME_SUBDIR: &str = ".flm/models/pocket-tts";
        const FERRISLM_SUBDIR: &str = "ferrislm";
        const MODELS_SUBDIR: &str = "models";
        const POCKET_TTS_DIR_NAME: &str = "pocket-tts";

        let mut dirs = Vec::new();
        match std::env::var(ENV_POCKET_TTS_DIR) {
            Ok(env_dir) if !env_dir.trim().is_empty() => {
                dirs.push(PathBuf::from(env_dir.trim()));
            }
            Ok(_) => {}
            Err(err) => {
                tracing::trace!(error = %err, "FLM_POCKET_TTS_DIR not set");
            }
        }
        dirs.push(PathBuf::from(REL_MODEL_DIR));
        dirs.push(PathBuf::from(PARENT_REL_MODEL_DIR));
        for env_key in [ENV_XDG_CACHE_HOME, ENV_LOCALAPPDATA] {
            match std::env::var_os(env_key) {
                Some(base) if !base.is_empty() => {
                    let cand = PathBuf::from(base)
                        .join(FERRISLM_SUBDIR)
                        .join(MODELS_SUBDIR)
                        .join(POCKET_TTS_DIR_NAME);
                    if !dirs.contains(&cand) {
                        dirs.push(cand);
                    }
                }
                Some(_) | None => {}
            }
        }
        for home_key in HOME_ENV_KEYS {
            match std::env::var_os(home_key) {
                Some(home) if !home.is_empty() => {
                    let cand = PathBuf::from(home).join(HOME_SUBDIR);
                    if !dirs.contains(&cand) {
                        dirs.push(cand);
                    }
                }
                Some(_) | None => {}
            }
        }
        dirs
    }

    /// Loads [`PocketTtsModel`] from already-parsed safetensors weights, a [`UnigramTokenizer`],
    /// and a map of lowercase speaker names to `[n_voice_frames * 1024]` conditioning tensors.
    ///
    /// Works identically across desktop, mobile (iOS/Android), and WebAssembly (`wasm32`).
    ///
    /// # Errors
    /// Returns [`Error`] if any required weight tensor is missing/malformed or `voices` is empty.
    pub fn load_from_archives(
        st: &SafeTensors,
        tokenizer: UnigramTokenizer,
        voices: HashMap<String, Vec<f32>>,
    ) -> Result<Self> {
        if voices.is_empty() {
            return Err(Error::Config(
                "At least one PocketTTS voice embedding is required".to_owned(),
            ));
        }
        let conditioner_embed = load_tensor_as_f32(st, "flow_lm.conditioner.embed.weight")?;
        let vocab_rows = conditioner_embed.as_chunks::<FLOW_LM_D_MODEL>().0.len();
        let bos_emb = load_tensor_as_f32(st, "flow_lm.bos_emb")?;
        let input_linear_w = load_tensor_as_f32(st, "flow_lm.input_linear.weight")?;
        let mut audio_bos = [0.0_f32; FLOW_LM_D_MODEL];
        linear_forward(
            &input_linear_w,
            None,
            &bos_emb,
            FLOW_LM_D_MODEL,
            FLOW_LATENT_DIM,
            &mut audio_bos,
        );

        let mut layers = Vec::with_capacity(FLOW_LM_NUM_LAYERS);
        for i in 0..FLOW_LM_NUM_LAYERS {
            layers.push(FlowLmLayer::load(st, i)?);
        }
        let out_norm_w = load_tensor_as_f32(st, "flow_lm.out_norm.weight")?;
        let out_norm_b = load_tensor_as_f32(st, "flow_lm.out_norm.bias")?;
        let out_eos_w = load_tensor_as_f32(st, "flow_lm.out_eos.weight")?;
        let out_eos_b_vec = load_tensor_as_f32(st, "flow_lm.out_eos.bias")?;
        let out_eos_b = out_eos_b_vec.first().copied().unwrap_or(0.0);

        let flow_net = FlowNet::load(st)?;
        let mimi_decoder = MimiWaveDecoder::load(st)?;

        Ok(Self {
            tokenizer,
            conditioner_embed,
            vocab_rows,
            audio_bos,
            input_linear_w,
            layers,
            out_norm_w,
            out_norm_b,
            out_eos_w,
            out_eos_b,
            flow_net,
            mimi_decoder,
            voices,
            prefilled_voice_kv: RwLock::new(HashMap::new()),
            #[cfg(feature = "gpu")]
            gpu_seanet: RwLock::new(None),
        })
    }

    /// Loads [`PocketTtsModel`] purely from in-memory bytes (desktop, mobile, and WebAssembly/OPFS).
    ///
    /// Each entry in `voice_embeddings` is `(speaker_name, embedding_safetensors_bytes)` containing
    /// an `audio_prompt` tensor.
    ///
    /// # Errors
    /// Returns [`Error`] if weights, tokenizer JSON, or voice embeddings are malformed or empty.
    pub fn load_from_bytes(
        weights_safetensors: &[u8],
        tokenizer_json: &[u8],
        voice_embeddings: &[(&str, &[u8])],
    ) -> Result<Self> {
        let st = SafeTensors::from_bytes(weights_safetensors)?;
        let tokenizer = UnigramTokenizer::from_json_bytes(tokenizer_json)?;
        let mut voices = HashMap::with_capacity(voice_embeddings.len());
        for &(name, emb_bytes) in voice_embeddings {
            let trimmed = name.trim();
            if trimmed.is_empty() {
                continue;
            }
            let vst = SafeTensors::from_bytes(emb_bytes)?;
            let prompt = load_tensor_as_f32(&vst, "audio_prompt")?;
            voices.insert(trimmed.to_ascii_lowercase(), prompt);
        }
        Self::load_from_archives(&st, tokenizer, voices)
    }

    /// Loads `PocketTtsModel` from a directory containing `tts_b6369a24.safetensors` (or `model.safetensors`),
    /// `tokenizer.json`, and `embeddings/*.safetensors`.
    ///
    /// # Errors
    /// Returns [`Error`] if any required weight tensor or tokenizer file is missing or malformed.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_from_dir(dir: impl AsRef<std::path::Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let st_path = if dir.join("tts_b6369a24.safetensors").exists() {
            dir.join("tts_b6369a24.safetensors")
        } else {
            dir.join("model.safetensors")
        };
        let st = SafeTensors::open(&st_path)?;
        let tokenizer = UnigramTokenizer::from_file(dir.join("tokenizer.json"))?;
        let mut voices = HashMap::new();
        let emb_dir = dir.join("embeddings");
        match std::fs::read_dir(&emb_dir) {
            Ok(entries) => {
                for entry_res in entries {
                    let entry = match entry_res {
                        Ok(e) => e,
                        Err(err) => {
                            tracing::debug!(
                                error = %err,
                                "failed reading pocket_tts embedding dir entry"
                            );
                            continue;
                        }
                    };
                    let p = entry.path();
                    if p.extension().is_some_and(|e| e == "safetensors")
                        && let Some(stem) = p.file_stem().and_then(|s| s.to_str())
                    {
                        match SafeTensors::open(&p) {
                            Ok(vst) => match load_tensor_as_f32(&vst, "audio_prompt") {
                                Ok(prompt) => {
                                    voices.insert(stem.to_ascii_lowercase(), prompt);
                                }
                                Err(err) => {
                                    tracing::debug!(
                                        path = %p.display(),
                                        error = %err,
                                        "failed loading audio_prompt tensor"
                                    );
                                }
                            },
                            Err(err) => {
                                tracing::debug!(
                                    path = %p.display(),
                                    error = %err,
                                    "failed opening voice embedding safetensors"
                                );
                            }
                        }
                    }
                }
            }
            Err(err) => {
                tracing::debug!(
                    path = %emb_dir.display(),
                    error = %err,
                    "failed reading pocket_tts embeddings dir"
                );
            }
        }
        if voices.is_empty() {
            return Err(Error::Config(format!(
                "No voice embeddings found in {}",
                emb_dir.display()
            )));
        }
        Self::load_from_archives(&st, tokenizer, voices)
    }

    /// Resolves a voice preset or speaker alias (`nova`, `shimmer`, `alloy`, `alba`, `cosette`, ...)
    /// to its canonical loaded voice key and `[n_voice_frames * 1024]` conditioning tensor.
    #[must_use]
    pub fn resolve_voice_key_and_prompt(&self, voice: &str) -> (&str, &[f32]) {
        let lower = voice
            .trim()
            .trim_start_matches('#')
            .trim_start_matches(':')
            .to_ascii_lowercase();
        let mapped = match lower.as_str() {
            "nova" | "soprano" | "female" | "lead" | "kore" => "azelma",
            "shimmer" | "airy" | "aoede" => "cosette",
            "fable" | "alto" | "warm" | "leda" => "fantine",
            "choir" | "ensemble" | "angel" | "zephyr" => "eponine",
            "echo" | "tenor" | "puck" | "alloy" => "alba",
            "onyx" | "baritone" | "bass" | "male" | "charon" => "javert",
            "robot" | "cyber" | "fenrir" => "jean",
            other => other,
        };
        if let Some((k, v)) = self.voices.get_key_value(mapped) {
            return (k.as_str(), v.as_slice());
        }
        if let Some((k, v)) = self.voices.get_key_value("alba") {
            return (k.as_str(), v.as_slice());
        }
        self.voices
            .iter()
            .next()
            .map_or(("", &[]), |(k, v)| (k.as_str(), v.as_slice()))
    }

    /// Resolves a voice preset or speaker alias (`nova`, `shimmer`, `alloy`, `alba`, `cosette`, ...)
    /// to a loaded `[n_voice_frames * 1024]` conditioning tensor.
    #[must_use]
    pub fn resolve_voice_prompt(&self, voice: &str) -> &[f32] {
        self.resolve_voice_key_and_prompt(voice).1
    }

    /// Normalizes input text matching `prepare_text_prompt()` from the `PocketTTS` reference.
    #[must_use]
    pub fn prepare_text_prompt(input: &str, pad_short: bool) -> String {
        let mut s = String::with_capacity(input.len() + 12);
        for c in input.chars() {
            if c == '\n' || c == '\r' {
                s.push(' ');
            } else if c == ';' {
                s.push(',');
            } else {
                s.push(c);
            }
        }
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return String::new();
        }
        let mut norm = String::with_capacity(trimmed.len() + 10);
        let mut chars = trimmed.chars();
        if let Some(first) = chars.next() {
            norm.push(first.to_ascii_uppercase());
            for ch in chars {
                norm.push(ch);
            }
        }
        if norm.chars().next_back().is_some_and(char::is_alphanumeric) {
            norm.push('.');
        }
        let word_count = norm.split_whitespace().count();
        if pad_short && word_count < 5 {
            format!("        {norm}")
        } else {
            norm
        }
    }

    /// Synthesizes `24,000 Hz` mono `f32` speech from `text` using the specified `voice`.
    #[must_use]
    pub fn synthesize(&self, text: &str, voice: &str) -> Vec<f32> {
        let prepared = Self::prepare_text_prompt(text, false);
        if prepared.is_empty() {
            return Vec::new();
        }
        let spiece_input = format!("\u{2581}{}", prepared.replace(' ', "\u{2581}"));
        let token_ids = match self.tokenizer.encode_with_options(
            &spiece_input,
            EncodeOptions {
                add_special: false,
                parse_special: false,
            },
        ) {
            Ok(ids) => ids,
            Err(err) => {
                tracing::debug!(error = %err, "pocket_tts encode_with_options failed");
                return Vec::new();
            }
        };
        if token_ids.is_empty() {
            return Vec::new();
        }

        let (voice_key, voice_prompt) = self.resolve_voice_key_and_prompt(voice);
        let n_voice = voice_prompt.as_chunks::<FLOW_LM_D_MODEL>().0.len();
        let n_tok = token_ids.len();
        let max_gen_steps = (25 * n_tok + 195).checked_div(6).unwrap_or(32);
        let frames_after_eos = 8usize;
        let total_cap = n_voice + n_tok + 1 + max_gen_steps + frames_after_eos;

        let cached_kv = match self.prefilled_voice_kv.read() {
            Ok(guard) => guard.get(voice_key).cloned(),
            Err(err) => {
                tracing::debug!(error = %err, "prefilled_voice_kv read lock poisoned");
                None
            }
        };
        let (mut k_caches, mut v_caches, mut pos) = if let Some((kc, vc, nv)) = cached_kv {
            (kc, vc, nv)
        } else {
            let mut kc: Vec<Vec<f32>> =
                std::iter::repeat_with(|| Vec::with_capacity(total_cap * FLOW_LM_D_MODEL))
                    .take(FLOW_LM_NUM_LAYERS)
                    .collect();
            let mut vc: Vec<Vec<f32>> =
                std::iter::repeat_with(|| Vec::with_capacity(total_cap * FLOW_LM_D_MODEL))
                    .take(FLOW_LM_NUM_LAYERS)
                    .collect();
            let mut step_pos = 0usize;
            let mut cx = [0.0_f32; FLOW_LM_D_MODEL];
            for v_frame in voice_prompt
                .as_chunks::<FLOW_LM_D_MODEL>()
                .0
                .iter()
                .take(n_voice)
            {
                cx.copy_from_slice(v_frame);
                for ((layer, k_layer), v_layer) in
                    self.layers.iter().zip(kc.iter_mut()).zip(vc.iter_mut())
                {
                    layer.forward_step(&mut cx, step_pos, k_layer, v_layer);
                }
                step_pos += 1;
            }
            if !voice_key.is_empty() {
                match self.prefilled_voice_kv.write() {
                    Ok(mut guard) => {
                        guard.insert(voice_key.to_owned(), (kc.clone(), vc.clone(), step_pos));
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, "prefilled_voice_kv write lock poisoned");
                    }
                }
            }
            (kc, vc, step_pos)
        };
        let mut cur_x = [0.0_f32; FLOW_LM_D_MODEL];

        for &tok in &token_ids {
            let tok_idx = match usize::try_from(tok) {
                Ok(v) => v,
                Err(err) => {
                    tracing::debug!(error = %err, tok, "token id overflowed usize");
                    continue;
                }
            };
            let row = tok_idx.min(self.vocab_rows.saturating_sub(1));
            if let Some(emb_row) = self
                .conditioner_embed
                .get(row * FLOW_LM_D_MODEL..(row + 1) * FLOW_LM_D_MODEL)
            {
                cur_x.copy_from_slice(emb_row);
            }
            for ((layer, k_layer), v_layer) in self
                .layers
                .iter()
                .zip(k_caches.iter_mut())
                .zip(v_caches.iter_mut())
            {
                layer.forward_step(&mut cur_x, pos, k_layer, v_layer);
            }
            pos += 1;
        }

        cur_x = self.audio_bos;
        for ((layer, k_layer), v_layer) in self
            .layers
            .iter()
            .zip(k_caches.iter_mut())
            .zip(v_caches.iter_mut())
        {
            layer.forward_step(&mut cur_x, pos, k_layer, v_layer);
        }
        pos += 1;

        let mut h_state = [0.0_f32; FLOW_LM_D_MODEL];
        layer_norm(
            &cur_x,
            Some(&self.out_norm_w),
            Some(&self.out_norm_b),
            FLOW_LM_LN_EPS,
            &mut h_state,
        );

        let mut latents = Vec::with_capacity(max_gen_steps * FLOW_LATENT_DIM);
        let mut eos_step: Option<usize> = None;
        let mut rng_state: u64 =
            text.bytes()
                .chain(voice.bytes())
                .fold(0x853c_49e6_748f_ea9b_u64, |acc, b| {
                    acc.wrapping_mul(0x5851_f42d_4c95_7f2d)
                        .wrapping_add(u64::from(b))
                });

        for step_idx in 0..max_gen_steps {
            let eos_score = vec_dot_f32_cpu(&self.out_eos_w, &h_state) + self.out_eos_b;
            if eos_score > FLOW_EOS_THRESHOLD && eos_step.is_none() {
                eos_step = Some(step_idx);
            }
            if let Some(es) = eos_step
                && step_idx >= es + frames_after_eos
            {
                break;
            }

            let mut noise = [0.0_f32; FLOW_LATENT_DIM];
            for slot in &mut noise {
                *slot = sample_gaussian(&mut rng_state) * FLOW_DEFAULT_TEMP;
            }
            let latent = self
                .flow_net
                .sample_latent(&h_state, &noise, FLOW_DEFAULT_STEPS);
            latents.extend_from_slice(&latent);

            linear_forward(
                &self.input_linear_w,
                None,
                &latent,
                FLOW_LM_D_MODEL,
                FLOW_LATENT_DIM,
                &mut cur_x,
            );
            for ((layer, k_layer), v_layer) in self
                .layers
                .iter()
                .zip(k_caches.iter_mut())
                .zip(v_caches.iter_mut())
            {
                layer.forward_step(&mut cur_x, pos, k_layer, v_layer);
            }
            pos += 1;
            layer_norm(
                &cur_x,
                Some(&self.out_norm_w),
                Some(&self.out_norm_b),
                FLOW_LM_LN_EPS,
                &mut h_state,
            );
        }

        let n_frames = latents.as_chunks::<FLOW_LATENT_DIM>().0.len();
        #[cfg(feature = "gpu")]
        {
            self.decode_latents_with_optional_gpu(&latents, n_frames)
        }
        #[cfg(not(feature = "gpu"))]
        {
            self.mimi_decoder.decode_latents(&latents, n_frames)
        }
    }

    /// Returns the output waveform sample rate in Hz (`24,000 Hz`).
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        POCKET_TTS_SAMPLE_RATE_HZ
    }
}

#[inline]
const fn low_u32(val: u64) -> u32 {
    let [b0, b1, b2, b3, ..] = val.to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

#[inline]
const fn next_u32(state: &mut u64) -> u32 {
    let old = *state;
    *state = old
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let xorshifted = low_u32(((old >> 18) ^ old) >> 27);
    let rot = low_u32(old >> 59);
    xorshifted.rotate_right(rot)
}

#[inline]
fn u32_to_f32_ratio(bits: u32, add_num: f32, add_den: f32) -> f32 {
    let [b0, b1, b2, b3] = bits.to_le_bytes();
    let lo = u16::from_le_bytes([b0, b1]);
    let hi = u16::from_le_bytes([b2, b3]);
    let num = f32::from(hi).mul_add(65_536.0, f32::from(lo)) + add_num;
    num / (4_294_967_300.0 + add_den)
}

#[inline]
fn sample_gaussian(state: &mut u64) -> f32 {
    let u1 = u32_to_f32_ratio(next_u32(state), 1.0, 2.0).max(f32::MIN_POSITIVE);
    let u2 = u32_to_f32_ratio(next_u32(state), 0.0, 1.0);
    (-2.0 * u1.ln()).sqrt() * (core::f32::consts::TAU * u2).cos()
}

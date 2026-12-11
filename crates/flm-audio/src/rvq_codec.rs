//! Safetensors RVQ speech vocoder loading, waveform synthesis, and discrete audio token span
//! formatting for [`crate::audio_resampler::AudioSpeechDecoder`].

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use crate::audio_resampler::{
    AudioSpeechDecoder, SPEECH_FUNDAMENTAL_HZ, TWO_PI_F32, usize_to_f32_lossy,
};

impl AudioSpeechDecoder {
    /// Load an [`AudioSpeechDecoder`] from a parsed [`flm_safetensors::SafeTensors`] archive (`L166.B.3`, `L167.A.2`).
    ///
    /// Reads `speech_vocoder.rvq.{q}.weight`, `speech_vocoder.upsample_conv.weight`, and optional `speech_vocoder.upsample_conv.bias`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if required tensors are missing or have invalid shapes.
    pub fn from_safetensors_archive(
        st: &flm_safetensors::SafeTensors,
        sample_rate_hz: u32,
        vocab_size: usize,
        latent_dim: usize,
        upsample_stride: usize,
    ) -> flm_common::Result<Self> {
        let mut rvq_codebooks = Vec::new();
        for q_idx in 0..32usize {
            let name = format!("speech_vocoder.rvq.{q_idx}.weight");
            if st.desc(&name).is_none() {
                break;
            }
            rvq_codebooks.push(crate::tensors::load_tensor_as_f32(st, &name)?);
        }
        if rvq_codebooks.is_empty() {
            return Err(flm_common::Error::MissingTensor(
                "speech_vocoder.rvq.0.weight".to_owned(),
            ));
        }
        let conv_weight_key = "speech_vocoder.upsample_conv.weight";
        if st.desc(conv_weight_key).is_none() {
            return Err(flm_common::Error::MissingTensor(conv_weight_key.to_owned()));
        }
        let upsample_conv_weight = crate::tensors::load_tensor_as_f32(st, conv_weight_key)?;
        let conv_bias_key = "speech_vocoder.upsample_conv.bias";
        let upsample_conv_bias = if st.desc(conv_bias_key).is_some() {
            crate::tensors::load_tensor_as_f32(st, conv_bias_key)?
        } else {
            vec![0.0_f32; upsample_stride]
        };
        Self::from_rvq_checkpoint_weights(
            sample_rate_hz,
            vocab_size,
            latent_dim,
            upsample_stride,
            rvq_codebooks,
            upsample_conv_weight,
            upsample_conv_bias,
        )
    }

    /// Load an [`AudioSpeechDecoder`] from a `.safetensors` checkpoint (`L166.B.3`).
    ///
    /// Reads `speech_vocoder.rvq.{q}.weight`, `speech_vocoder.upsample_conv.weight`, and optional `speech_vocoder.upsample_conv.bias`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if required tensors are missing or have invalid shapes.
    pub fn from_safetensors(
        bytes: &[u8],
        sample_rate_hz: u32,
        vocab_size: usize,
        latent_dim: usize,
        upsample_stride: usize,
    ) -> flm_common::Result<Self> {
        let st = flm_safetensors::SafeTensors::from_bytes(bytes)?;
        Self::from_safetensors_archive(&st, sample_rate_hz, vocab_size, latent_dim, upsample_stride)
    }

    fn project_latent_frame(&self, latent: &[f32], out_pcm: &mut Vec<f32>) {
        let d = self.latent_dim.max(1);
        let stride = self.upsample_stride.max(1);
        if self.upsample_conv_weight.len() != stride.saturating_mul(d) {
            return;
        }
        for s in 0..stride {
            let w_row = self
                .upsample_conv_weight
                .get(s * d..(s + 1) * d)
                .unwrap_or(&[]);
            let mut acc = self.upsample_conv_bias.get(s).copied().unwrap_or(0.0);
            for (&w, &x) in w_row.iter().zip(latent.iter()) {
                acc = w.mul_add(x, acc);
            }
            out_pcm.push(acc.clamp(-1.0_f32, 1.0_f32));
        }
    }

    /// Synthesizes a continuous `24 kHz` mono `f32` waveform from discrete level-0 codec token IDs.
    #[must_use]
    pub fn synthesize_tokens(&self, tokens: &[u32]) -> Vec<f32> {
        let vocab = match self.codebook.len().checked_div(self.latent_dim) {
            Some(v) => v.max(1),
            None => 1,
        };
        let mut pcm = Vec::with_capacity(tokens.len() * self.upsample_stride);
        for &tok in tokens {
            let Ok(tok_usize) = usize::try_from(tok) else {
                continue;
            };
            let row_idx = tok_usize.rem_euclid(vocab);
            let Some(latent) = self
                .codebook
                .get(row_idx * self.latent_dim..(row_idx + 1) * self.latent_dim)
            else {
                continue;
            };
            self.project_latent_frame(latent, &mut pcm);
        }
        pcm
    }

    /// Synthesizes a continuous `24 kHz` mono `f32` waveform from multi-codebook RVQ frames (`[num_frames][num_quantizers]`) (`L166.B.3`).
    #[must_use]
    pub fn synthesize_rvq_tokens(&self, rvq_frames: &[Vec<u32>]) -> Vec<f32> {
        let d = self.latent_dim.max(1);
        let vocab = self.codebook.len().checked_div(d).map_or(1, |v| v.max(1));
        let mut pcm = Vec::with_capacity(rvq_frames.len() * self.upsample_stride);
        let mut summed_latent = vec![0.0_f32; d];
        for frame_codes in rvq_frames {
            summed_latent.fill(0.0);
            for (q_idx, &tok) in frame_codes.iter().enumerate() {
                let cb = self.rvq_codebooks.get(q_idx).unwrap_or(&self.codebook);
                let row_idx = usize::try_from(tok).map_or(0, |u| u.rem_euclid(vocab));
                if let Some(row) = cb.get(row_idx * d..(row_idx + 1) * d) {
                    for (acc, &v) in summed_latent.iter_mut().zip(row.iter()) {
                        *acc += v;
                    }
                }
            }
            self.project_latent_frame(&summed_latent, &mut pcm);
        }
        pcm
    }

    /// Quantizes `16,000 Hz` mono `f32` PCM samples into multi-level RVQ token frames (`[num_frames][num_quantizers]`) (`L166.B.3`).
    #[must_use]
    pub fn encode_pcm_to_rvq_tokens(&self, pcm_16khz: &[f32], max_tokens: usize) -> Vec<Vec<u32>> {
        const FRAME_SAMPLES_16KHZ: usize = 320;
        const SR_16KHZ_F32: f32 = 16_000.0;
        if pcm_16khz.is_empty() || max_tokens == 0 {
            return Vec::new();
        }
        let d = self.latent_dim.max(1);
        let vocab = self.codebook.len().checked_div(d).map_or(1, |v| v.max(1));
        let num_q = self.rvq_codebooks.len().max(1);
        let mut frames_out = Vec::with_capacity(
            pcm_16khz
                .len()
                .div_ceil(FRAME_SAMPLES_16KHZ)
                .min(max_tokens),
        );
        let mut residual = vec![0.0_f32; d];
        for (frame_idx, chunk) in pcm_16khz
            .chunks(FRAME_SAMPLES_16KHZ)
            .take(max_tokens)
            .enumerate()
        {
            let chunk_len_f = usize_to_f32_lossy(chunk.len().max(1));
            for (h, feat) in residual.iter_mut().enumerate() {
                let harmonic = usize_to_f32_lossy(h + 1);
                let mut corr = 0.0_f32;
                for (s, &sample) in chunk.iter().enumerate() {
                    let sample_pos = frame_idx * FRAME_SAMPLES_16KHZ + s;
                    let phase = usize_to_f32_lossy(sample_pos) / SR_16KHZ_F32;
                    corr += sample * (TWO_PI_F32 * SPEECH_FUNDAMENTAL_HZ * harmonic * phase).sin();
                }
                *feat = (2.0_f32 * corr) / chunk_len_f;
            }
            let mut frame_codes = Vec::with_capacity(num_q);
            for q_idx in 0..num_q {
                let cb = self.rvq_codebooks.get(q_idx).unwrap_or(&self.codebook);
                let mut best_id = 0_u32;
                let mut best_row = 0usize;
                let mut best_dist = f32::INFINITY;
                for row_idx in 0..vocab {
                    let Some(code_row) = cb.get(row_idx * d..(row_idx + 1) * d) else {
                        break;
                    };
                    let dist: f32 = residual
                        .iter()
                        .zip(code_row.iter())
                        .map(|(&a, &b)| {
                            let diff = a - b;
                            diff * diff
                        })
                        .sum();
                    if dist < best_dist {
                        best_dist = dist;
                        best_row = row_idx;
                        best_id = u32::try_from(row_idx).unwrap_or_else(|err| {
                            tracing::debug!(error = %err, "codebook row_idx overflow");
                            0
                        });
                    }
                }
                if let Some(chosen_row) = cb.get(best_row * d..(best_row + 1) * d) {
                    for (res_val, &c_val) in residual.iter_mut().zip(chosen_row.iter()) {
                        *res_val -= c_val;
                    }
                }
                frame_codes.push(best_id);
            }
            frames_out.push(frame_codes);
        }
        frames_out
    }

    /// Quantizes `16,000 Hz` mono `f32` PCM samples into discrete speech codec token IDs (`0..vocab_size`)
    /// by projecting each 20 ms (`320`-sample) acoustic frame against the harmonic [`Self::codebook`] (`L115.B.3`).
    #[must_use]
    pub fn encode_pcm_to_tokens(&self, pcm_16khz: &[f32], max_tokens: usize) -> Vec<u32> {
        self.encode_pcm_to_rvq_tokens(pcm_16khz, max_tokens)
            .into_iter()
            .map(|codes| codes.first().map_or(0_u32, |&c| c))
            .collect()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl AudioSpeechDecoder {
    /// Loads an [`AudioSpeechDecoder`] directly from a `.safetensors` file path on native targets.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if opening the file fails or required tensors are invalid.
    pub fn from_safetensors_file(
        path: impl AsRef<Path>,
        sample_rate_hz: u32,
        vocab_size: usize,
        latent_dim: usize,
        upsample_stride: usize,
    ) -> flm_common::Result<Self> {
        let st = flm_safetensors::SafeTensors::open(path.as_ref())?;
        Self::from_safetensors_archive(&st, sample_rate_hz, vocab_size, latent_dim, upsample_stride)
    }
}

/// Canonical opening tag for discrete tokenized audio spans (`GLM-4-Voice` / `Qwen-Audio` / `OuteTTS`).
pub const DISCRETE_AUDIO_BOS_TAG: &str = "<|audio_bos|>";
/// Canonical closing tag for discrete tokenized audio spans.
pub const DISCRETE_AUDIO_EOS_TAG: &str = "<|audio_eos|>";

/// Formats discrete audio codec token IDs into a canonical `<|audio_bos|><|audio_N|>...<|audio_eos|>` span.
#[must_use]
pub fn format_discrete_audio_tokens(tokens: &[u32]) -> String {
    if tokens.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(32 + tokens.len() * 14);
    out.push_str(DISCRETE_AUDIO_BOS_TAG);
    for &tok in tokens {
        out.push_str("<|audio_");
        out.push_str(&tok.to_string());
        out.push_str("|>");
    }
    out.push_str(DISCRETE_AUDIO_EOS_TAG);
    out
}

/// Parses discrete audio codec token tags (`<|audio_12|>`, `<|audio_token_42|>`, `<|speech_7|>`) from `text`.
#[must_use]
pub fn parse_discrete_audio_tokens(text: &str) -> Vec<u32> {
    const PREFIXES: [&str; 3] = ["<|audio_token_", "<|audio_", "<|speech_"];
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(open_idx) = rest.find("<|") {
        let after_open = &rest[open_idx..];
        let mut matched_token = false;
        for prefix in PREFIXES {
            if let Some(num_start) = after_open.strip_prefix(prefix)
                && let Some(end_idx) = num_start.find("|>")
            {
                let digits = &num_start[..end_idx];
                if !digits.is_empty()
                    && let Some(tok_id) = digits.bytes().try_fold(0u32, |acc, b| {
                        b.is_ascii_digit()
                            .then_some(b - b'0')
                            .and_then(|d| acc.checked_mul(10)?.checked_add(u32::from(d)))
                    })
                {
                    out.push(tok_id);
                    rest = &num_start[end_idx + 2..];
                    matched_token = true;
                    break;
                }
            }
        }
        if !matched_token {
            rest = &after_open[2..];
        }
    }
    out
}

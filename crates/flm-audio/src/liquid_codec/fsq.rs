//! Finite Scalar Quantization (`FSQ`) code decomposition, dequantization, and multi-codebook
//! residual projection for `LiquidAI/LFM3-Omni-2B` (`LiquidCodecDecoder`, `Track L207.D`).

#![forbid(unsafe_code)]

use flm_common::{Error, Result};

use crate::tensors::vec_dot_f32_cpu;

/// Canonical `LFM3-Omni-2B` FSQ levels per latent axis (`[8, 7, 6, 6]`, product = `2016`).
pub const LIQUID_CODEC_FSQ_LEVELS: [usize; 4] = [8, 7, 6, 6];
/// Total active FSQ codebook entries (`8 * 7 * 6 * 6 = 2016`).
pub const LIQUID_CODEC_CODEBOOK_SIZE: usize = 2016;
/// Reserved end-of-speech discrete token ID (`2016`).
pub const LIQUID_CODEC_EOS_CODE: u32 = 2016;
/// Number of FSQ codebooks per audio frame (`n_q = 12`).
pub const LIQUID_CODEC_NUM_QUANTIZERS: usize = 12;
/// Output latent dimension per dequantized FSQ frame (`quantizer_dim = 256`).
pub const LIQUID_CODEC_QUANTIZER_DIM: usize = 256;

const HALF_SCALE: f32 = 0.5;
const U16_MAX_F32: f32 = 65_535.0;

#[inline]
fn usize_to_f32_clamped(val: usize) -> f32 {
    u16::try_from(val).map_or(U16_MAX_F32, f32::from)
}

/// Compute the total FSQ codebook cardinality (product of all `levels`).
///
/// # Errors
/// Returns [`Error::Config`] if `levels` is empty or contains a level `< 2`.
pub fn fsq_codebook_size(levels: &[usize]) -> Result<usize> {
    if levels.is_empty() {
        return Err(Error::Config(
            "FSQ levels must contain at least one dimension".to_owned(),
        ));
    }
    let mut prod = 1usize;
    for &lvl in levels {
        if lvl < 2 {
            return Err(Error::Config(format!("FSQ level must be >= 2, got {lvl}")));
        }
        prod = prod
            .checked_mul(lvl)
            .ok_or_else(|| Error::Config("FSQ codebook size overflow".to_owned()))?;
    }
    Ok(prod)
}

/// Dequantize a single discrete FSQ code index (`0..prod(levels)`) into normalized coordinates
/// in `[-1.0, 1.0]^D` using mixed-radix decomposition over `levels`.
///
/// # Errors
/// Returns [`Error::InvalidArgument`] if `code >= prod(levels)` or [`Error::Config`] if `levels` is invalid.
pub fn dequantize_fsq_code(code: u32, levels: &[usize]) -> Result<Vec<f32>> {
    let total = fsq_codebook_size(levels)?;
    let code_usize = usize::try_from(code)
        .map_err(|err| Error::InvalidArgument(format!("FSQ code overflow: {err}")))?;
    if code_usize >= total {
        return Err(Error::InvalidArgument(format!(
            "FSQ code {code} out of range 0..{total}"
        )));
    }
    let mut rem = code_usize;
    let mut coords = Vec::with_capacity(levels.len());
    for &lvl in levels {
        let digit = rem.rem_euclid(lvl);
        rem = rem.div_euclid(lvl);
        let half_width = usize_to_f32_clamped(lvl.saturating_sub(1)) * HALF_SCALE;
        let centered = (usize_to_f32_clamped(digit) - half_width) / half_width;
        coords.push(centered);
    }
    Ok(coords)
}

/// Quantize a normalized `[-1.0, 1.0]^D` FSQ vector back into its discrete mixed-radix code index.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `vec.len() != levels.len()` or [`Error::Config`] if `levels` is invalid.
pub fn quantize_fsq_vector(vec: &[f32], levels: &[usize]) -> Result<u32> {
    let _total = fsq_codebook_size(levels)?;
    if vec.len() != levels.len() {
        return Err(Error::InvalidShape(format!(
            "FSQ vector len {} != levels len {}",
            vec.len(),
            levels.len()
        )));
    }
    let mut code = 0usize;
    let mut basis = 1usize;
    for (&val, &lvl) in vec.iter().zip(levels.iter()) {
        let max_digit = lvl.saturating_sub(1);
        let half_width = usize_to_f32_clamped(max_digit) * HALF_SCALE;
        let scaled = val.clamp(-1.0, 1.0).mul_add(half_width, half_width).round();
        let mut digit = 0usize;
        while digit < max_digit && usize_to_f32_clamped(digit.saturating_add(1)) <= scaled + 1e-4 {
            digit = digit.saturating_add(1);
        }
        code = code.saturating_add(digit.saturating_mul(basis));
        basis = basis.saturating_mul(lvl);
    }
    u32::try_from(code)
        .map_err(|err| Error::InvalidShape(format!("Quantized FSQ code overflow: {err}")))
}

/// Multi-codebook (`n_q`) FSQ dequantizer projecting each codebook's `fsq_dim` coordinates into
/// `quantizer_dim` and summing across quantizers per frame.
#[derive(Debug, Clone)]
pub struct MultiCodebookFsqDequantizer {
    levels: Vec<usize>,
    codebook_size: usize,
    eos_code: u32,
    n_q: usize,
    quantizer_dim: usize,
    /// Per-quantizer projection matrices `[n_q][quantizer_dim * fsq_dim]`.
    out_projections: Vec<Vec<f32>>,
    /// Per-quantizer optional biases `[n_q][quantizer_dim]`.
    out_biases: Vec<Vec<f32>>,
}

impl MultiCodebookFsqDequantizer {
    /// Construct a validated [`MultiCodebookFsqDequantizer`].
    ///
    /// # Errors
    /// Returns [`Error::Config`] or [`Error::InvalidShape`] if dimensions mismatch.
    pub fn new(
        levels: Vec<usize>,
        eos_code: u32,
        n_q: usize,
        quantizer_dim: usize,
        out_projections: Vec<Vec<f32>>,
        out_biases: Vec<Vec<f32>>,
    ) -> Result<Self> {
        let codebook_size = fsq_codebook_size(&levels)?;
        if n_q == 0 || quantizer_dim == 0 {
            return Err(Error::Config(format!(
                "MultiCodebookFsqDequantizer requires positive n_q ({n_q}) and quantizer_dim ({quantizer_dim})"
            )));
        }
        let expected_proj = quantizer_dim.saturating_mul(levels.len());
        if out_projections.len() != n_q || out_biases.len() != n_q {
            return Err(Error::InvalidShape(format!(
                "Expected {n_q} FSQ projections/biases, got {} / {}",
                out_projections.len(),
                out_biases.len()
            )));
        }
        for (q_idx, (w, b)) in out_projections.iter().zip(out_biases.iter()).enumerate() {
            if w.len() != expected_proj || b.len() != quantizer_dim {
                return Err(Error::InvalidShape(format!(
                    "FSQ quantizer {q_idx} shape mismatch: weight={}, bias={}",
                    w.len(),
                    b.len()
                )));
            }
        }
        Ok(Self {
            levels,
            codebook_size,
            eos_code,
            n_q,
            quantizer_dim,
            out_projections,
            out_biases,
        })
    }

    /// Build deterministic harmonic projection matrices for offline validation and testing.
    ///
    /// # Errors
    /// Returns [`Error`] if configuration parameters are invalid.
    pub fn from_deterministic_weights(
        levels: Vec<usize>,
        eos_code: u32,
        n_q: usize,
        quantizer_dim: usize,
    ) -> Result<Self> {
        let fsq_dim = levels.len();
        let inv_q = 1.0_f32 / usize_to_f32_clamped(n_q).sqrt();
        let mut out_projections = Vec::with_capacity(n_q);
        let mut out_biases = Vec::with_capacity(n_q);
        for q in 0..n_q {
            let mut w = Vec::with_capacity(quantizer_dim.saturating_mul(fsq_dim));
            let mut b = Vec::with_capacity(quantizer_dim);
            for d in 0..quantizer_dim {
                let d_f = usize_to_f32_clamped(d.saturating_add(1));
                let q_f = usize_to_f32_clamped(q.saturating_add(1));
                for k in 0..fsq_dim {
                    let k_f = usize_to_f32_clamped(k.saturating_add(1));
                    let angle = (d_f * 0.37) + (q_f * 0.71) + (k_f * 1.13);
                    w.push(angle.sin() * 0.35 * inv_q);
                }
                b.push(((d_f * 0.19) + (q_f * 0.29)).cos() * 0.02 * inv_q);
            }
            out_projections.push(w);
            out_biases.push(b);
        }
        Self::new(
            levels,
            eos_code,
            n_q,
            quantizer_dim,
            out_projections,
            out_biases,
        )
    }

    /// Active FSQ codebook size (`2016` for `[8, 7, 6, 6]`).
    #[must_use]
    pub const fn codebook_size(&self) -> usize {
        self.codebook_size
    }

    /// Reserved EOS code ID (`2016` for `LFM3-Omni-2B`).
    #[must_use]
    pub const fn eos_code(&self) -> u32 {
        self.eos_code
    }

    /// Number of quantizer codebooks per frame.
    #[must_use]
    pub const fn num_quantizers(&self) -> usize {
        self.n_q
    }

    /// Output latent width (`quantizer_dim`).
    #[must_use]
    pub const fn quantizer_dim(&self) -> usize {
        self.quantizer_dim
    }

    pub(super) fn out_projections(&self) -> &[Vec<f32>] {
        &self.out_projections
    }

    pub(super) fn out_biases(&self) -> &[Vec<f32>] {
        &self.out_biases
    }

    /// Dequantize `[num_frames][<= n_q]` FSQ token frames into `[decoded_frames, quantizer_dim]`.
    /// Stops cleanly when any frame begins with [`Self::eos_code`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if a non-EOS token exceeds `codebook_size`.
    pub fn decode_frames(&self, frames: &[Vec<u32>]) -> Result<(Vec<f32>, usize)> {
        let fsq_dim = self.levels.len();
        let mut latents = Vec::with_capacity(frames.len().saturating_mul(self.quantizer_dim));
        let mut decoded_frames = 0usize;

        for frame in frames {
            if frame.first().copied() == Some(self.eos_code) {
                break;
            }
            let frame_start = latents.len();
            latents.resize(frame_start.saturating_add(self.quantizer_dim), 0.0_f32);
            let Some(frame_dst) = latents.get_mut(frame_start..) else {
                return Err(Error::InvalidShape(
                    "FSQ latent output slice out of bounds".to_owned(),
                ));
            };
            for (q_idx, &code) in frame.iter().take(self.n_q).enumerate() {
                if code == self.eos_code {
                    continue;
                }
                let coords = dequantize_fsq_code(code, &self.levels)?;
                let (Some(proj), Some(bias)) =
                    (self.out_projections.get(q_idx), self.out_biases.get(q_idx))
                else {
                    return Err(Error::InvalidShape(format!(
                        "FSQ quantizer {q_idx} projection missing"
                    )));
                };
                for ((dst, row), &b_val) in frame_dst
                    .iter_mut()
                    .zip(proj.chunks_exact(fsq_dim))
                    .zip(bias.iter())
                {
                    *dst += vec_dot_f32_cpu(row, &coords) + b_val;
                }
            }
            decoded_frames = decoded_frames.saturating_add(1);
        }
        Ok((latents, decoded_frames))
    }
}

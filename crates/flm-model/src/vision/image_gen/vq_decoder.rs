//! Autoregressive discrete visual-token decoder (`<|image_gen_start|>...<|image_gen_end|>`)
//! converting discrete VQ codebook token IDs into RGB PNG images via the `image` crate (`Track L207.D`).

#![forbid(unsafe_code)]

use fast_rands::RomuDuoJrRand;
use flm_common::{Error, Result};
use flm_ops::kernels::elementwise::silu_cpu;

use super::{
    GeneratedImage, encode_rgb_f32_to_png,
    flow_match::{make_seeded_linear, next_uniform_01},
    mot_pixel_head::{RGB_CHANNELS, unpatchify_rgb},
};
use crate::modules::Linear;

/// Canonical opening tag for autoregressive discrete generated image spans.
pub const IMAGE_GEN_START_TAG: &str = "<|image_gen_start|>";
/// Canonical closing tag for autoregressive discrete generated image spans.
pub const IMAGE_GEN_END_TAG: &str = "<|image_gen_end|>";
const IMAGE_TOKEN_PREFIXES: [&str; 3] = ["<|image_token_", "<|img_", "<|visual_"];
const IMAGE_TOKEN_SUFFIX: &str = "|>";
const CODEBOOK_INIT_SCALE: f32 = 0.5;
const HALF_UNIT: f32 = 0.5;

/// Format discrete visual token IDs into `<|image_gen_start|><|image_token_N|>...<|image_gen_end|>`.
#[must_use]
pub fn format_discrete_image_tokens(tokens: &[u32]) -> String {
    if tokens.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(
        IMAGE_GEN_START_TAG
            .len()
            .saturating_add(IMAGE_GEN_END_TAG.len())
            .saturating_add(tokens.len().saturating_mul(18)),
    );
    out.push_str(IMAGE_GEN_START_TAG);
    for &tok in tokens {
        out.push_str("<|image_token_");
        out.push_str(&tok.to_string());
        out.push_str(IMAGE_TOKEN_SUFFIX);
    }
    out.push_str(IMAGE_GEN_END_TAG);
    out
}

/// Parse discrete image token IDs inside `<|image_gen_start|>...<|image_gen_end|>` (or bare
/// `<|image_token_N|>` / `<|img_N|>` / `<|visual_N|>` tags). Returns `None` if no tokens are present.
#[must_use]
pub fn parse_discrete_image_tokens(text: &str) -> Option<Vec<u32>> {
    let scan_slice = match text.find(IMAGE_GEN_START_TAG) {
        Some(start_idx) => {
            let after_start = start_idx.saturating_add(IMAGE_GEN_START_TAG.len());
            let tail = text.get(after_start..).unwrap_or("");
            match tail.find(IMAGE_GEN_END_TAG) {
                Some(end_rel) => tail.get(..end_rel).unwrap_or(tail),
                None => tail,
            }
        }
        None => text,
    };

    let mut out = Vec::new();
    let mut rest = scan_slice;
    while let Some(open_idx) = rest.find("<|") {
        let after_open = rest.get(open_idx..).unwrap_or("");
        let mut matched = false;
        for prefix in IMAGE_TOKEN_PREFIXES {
            if let Some(num_start) = after_open.strip_prefix(prefix)
                && let Some(end_idx) = num_start.find(IMAGE_TOKEN_SUFFIX)
            {
                let digits = num_start.get(..end_idx).unwrap_or("");
                if !digits.is_empty()
                    && let Some(tok_id) = digits.bytes().try_fold(0u32, |acc, b| {
                        b.is_ascii_digit()
                            .then_some(b - b'0')
                            .and_then(|d| acc.checked_mul(10)?.checked_add(u32::from(d)))
                    })
                {
                    out.push(tok_id);
                    rest = num_start
                        .get(end_idx.saturating_add(IMAGE_TOKEN_SUFFIX.len())..)
                        .unwrap_or("");
                    matched = true;
                    break;
                }
            }
        }
        if !matched {
            rest = after_open.get(2..).unwrap_or("");
        }
    }
    (!out.is_empty()).then_some(out)
}

/// Remove `<|image_gen_start|>...<|image_gen_end|>` token spans from assistant prose cleanly.
#[must_use]
pub fn strip_discrete_image_token_spans(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start_idx) = rest.find(IMAGE_GEN_START_TAG) {
        if let Some(prefix) = rest.get(..start_idx) {
            out.push_str(prefix);
        }
        let after_start = start_idx.saturating_add(IMAGE_GEN_START_TAG.len());
        let tail = rest.get(after_start..).unwrap_or("");
        if let Some(end_rel) = tail.find(IMAGE_GEN_END_TAG) {
            rest = tail
                .get(end_rel.saturating_add(IMAGE_GEN_END_TAG.len())..)
                .unwrap_or("");
        } else {
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out.trim().to_owned()
}

/// Hyperparameters for [`VqImageTokenDecoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VqImageDecoderConfig {
    /// Number of discrete visual codebook entries.
    pub vocab_size: usize,
    /// Codebook embedding dimensionality.
    pub embed_dim: usize,
    /// Intermediate patch hidden dimension before upsample projection.
    pub hidden_dim: usize,
    /// Spatial patch side length emitted per visual token (`patch_size × patch_size` RGB pixels).
    pub patch_size: usize,
}

impl VqImageDecoderConfig {
    /// Compact valid test fixture (`vocab_size=256`, `embed_dim=32`, `patch_size=8`).
    #[must_use]
    pub const fn test_fixture() -> Self {
        Self {
            vocab_size: 256,
            embed_dim: 32,
            hidden_dim: 64,
            patch_size: 8,
        }
    }

    /// Output pixel feature count per decoded patch (`3 * patch_size * patch_size`).
    #[must_use]
    pub const fn patch_pixel_dim(&self) -> usize {
        RGB_CHANNELS
            .saturating_mul(self.patch_size)
            .saturating_mul(self.patch_size)
    }

    /// Validate configuration parameters.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if any dimension is zero.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.embed_dim == 0
            || self.hidden_dim == 0
            || self.patch_size == 0
        {
            return Err(Error::Config(format!(
                "VqImageDecoderConfig dimensions must be positive: {self:?}"
            )));
        }
        Ok(())
    }
}

/// Discrete VQ visual-token-to-RGB-PNG decoder (`codebook lookup -> hidden MLP -> patch upsample -> PNG`).
#[derive(Debug, Clone)]
pub struct VqImageTokenDecoder {
    config: VqImageDecoderConfig,
    codebook: Vec<f32>,
    patch_proj: Linear,
    upsample_proj: Linear,
}

fn infer_token_grid(
    num_tokens: usize,
    grid_w: Option<usize>,
    grid_h: Option<usize>,
) -> Result<(usize, usize)> {
    if num_tokens == 0 {
        return Err(Error::InvalidArgument(
            "VqImageTokenDecoder requires at least one visual token".to_owned(),
        ));
    }
    match (grid_w, grid_h) {
        (Some(w), Some(h)) => {
            if w == 0 || h == 0 || w.saturating_mul(h) != num_tokens {
                return Err(Error::InvalidShape(format!(
                    "Explicit token grid ({w}x{h}) does not match token count {num_tokens}"
                )));
            }
            Ok((w, h))
        }
        (Some(w), None) => {
            if w == 0 || !num_tokens.is_multiple_of(w) {
                return Err(Error::InvalidShape(format!(
                    "Token count {num_tokens} is not divisible by grid_w {w}"
                )));
            }
            Ok((w, num_tokens.div_euclid(w)))
        }
        (None, Some(h)) => {
            if h == 0 || !num_tokens.is_multiple_of(h) {
                return Err(Error::InvalidShape(format!(
                    "Token count {num_tokens} is not divisible by grid_h {h}"
                )));
            }
            Ok((num_tokens.div_euclid(h), h))
        }
        (None, None) => {
            let mut side = 1usize;
            while side
                .saturating_add(1)
                .saturating_mul(side.saturating_add(1))
                <= num_tokens
            {
                side = side.saturating_add(1);
            }
            if side.saturating_mul(side) == num_tokens {
                return Ok((side, side));
            }
            let mut best_h = side;
            while best_h > 1 && !num_tokens.is_multiple_of(best_h) {
                best_h = best_h.saturating_sub(1);
            }
            Ok((num_tokens.div_euclid(best_h), best_h))
        }
    }
}

impl VqImageTokenDecoder {
    /// Construct a validated [`VqImageTokenDecoder`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if codebook or projection shapes mismatch `config`.
    pub fn new(
        config: VqImageDecoderConfig,
        codebook: Vec<f32>,
        patch_proj: Linear,
        upsample_proj: Linear,
    ) -> Result<Self> {
        config.validate()?;
        let expected_cb = config.vocab_size.saturating_mul(config.embed_dim);
        let patch_out = config.patch_pixel_dim();
        if codebook.len() != expected_cb {
            return Err(Error::InvalidShape(format!(
                "VQ codebook len {} != expected {expected_cb}",
                codebook.len()
            )));
        }
        if patch_proj.in_features != config.embed_dim
            || patch_proj.out_features != config.hidden_dim
            || upsample_proj.in_features != config.hidden_dim
            || upsample_proj.out_features != patch_out
        {
            return Err(Error::InvalidShape(format!(
                "VQ decoder projection mismatch: patch=({}, {}), upsample=({}, {}), expected ({}->{})->{}",
                patch_proj.in_features,
                patch_proj.out_features,
                upsample_proj.in_features,
                upsample_proj.out_features,
                config.embed_dim,
                config.hidden_dim,
                patch_out
            )));
        }
        Ok(Self {
            config,
            codebook,
            patch_proj,
            upsample_proj,
        })
    }

    /// Build a deterministic seeded [`VqImageTokenDecoder`] using `fast_rands`.
    ///
    /// # Errors
    /// Returns [`Error`] if configuration validation fails.
    pub fn from_deterministic_seed(config: VqImageDecoderConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let mut rng = RomuDuoJrRand::with_seed(seed.max(1));
        let codebook: Vec<f32> = std::iter::repeat_with(|| {
            (next_uniform_01(&mut rng) - HALF_UNIT) * 2.0 * CODEBOOK_INIT_SCALE
        })
        .take(config.vocab_size.saturating_mul(config.embed_dim))
        .collect();
        let patch_proj = make_seeded_linear(config.embed_dim, config.hidden_dim, &mut rng);
        let upsample_proj =
            make_seeded_linear(config.hidden_dim, config.patch_pixel_dim(), &mut rng);
        Self::new(config, codebook, patch_proj, upsample_proj)
    }

    /// Borrow the active [`VqImageDecoderConfig`].
    #[must_use]
    pub const fn config(&self) -> &VqImageDecoderConfig {
        &self.config
    }

    pub(super) fn codebook(&self) -> &[f32] {
        &self.codebook
    }

    pub(super) const fn patch_proj(&self) -> &Linear {
        &self.patch_proj
    }

    pub(super) const fn upsample_proj(&self) -> &Linear {
        &self.upsample_proj
    }

    /// Decode discrete visual token IDs into an RGB PNG [`GeneratedImage`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] or [`Error::InvalidShape`] if tokens are empty,
    /// grid dimensions mismatch, or PNG encoding fails.
    pub fn decode_tokens_to_png(
        &self,
        tokens: &[u32],
        grid_w: Option<usize>,
        grid_h: Option<usize>,
    ) -> Result<GeneratedImage> {
        let (gw, gh) = infer_token_grid(tokens.len(), grid_w, grid_h)?;
        let patch_pixel_dim = self.config.patch_pixel_dim();
        let mut patches = vec![0.0_f32; tokens.len().saturating_mul(patch_pixel_dim)];
        let mut hidden = vec![0.0_f32; self.config.hidden_dim];
        let emb_dim = self.config.embed_dim;

        for (idx, &tok_id) in tokens.iter().enumerate() {
            let tok_usize = usize::try_from(tok_id)
                .map_err(|err| Error::InvalidArgument(format!("Token ID overflow: {err}")))?;
            let row = tok_usize.rem_euclid(self.config.vocab_size);
            let cb_off = row.saturating_mul(emb_dim);
            let patch_off = idx.saturating_mul(patch_pixel_dim);
            let (Some(cb_vec), Some(dst_patch)) = (
                self.codebook.get(cb_off..cb_off.saturating_add(emb_dim)),
                patches.get_mut(patch_off..patch_off.saturating_add(patch_pixel_dim)),
            ) else {
                return Err(Error::InvalidShape(
                    "VQ codebook lookup or patch slice out of bounds".to_owned(),
                ));
            };
            self.patch_proj.forward(cb_vec, &mut hidden);
            for v in &mut hidden {
                *v = silu_cpu(*v);
            }
            self.upsample_proj.forward(&hidden, dst_patch);
        }

        let width = gw.saturating_mul(self.config.patch_size);
        let height = gh.saturating_mul(self.config.patch_size);
        let rgb_f32 = unpatchify_rgb(
            &patches,
            width,
            height,
            self.config.patch_size,
            RGB_CHANNELS,
        )?;
        let w_u32 = u32::try_from(width)
            .map_err(|err| Error::InvalidShape(format!("VQ image width overflow: {err}")))?;
        let h_u32 = u32::try_from(height)
            .map_err(|err| Error::InvalidShape(format!("VQ image height overflow: {err}")))?;
        let png_bytes = encode_rgb_f32_to_png(&rgb_f32, w_u32, h_u32)?;
        Ok(GeneratedImage {
            png_bytes,
            width: w_u32,
            height: h_u32,
            revised_prompt: None,
        })
    }
}

//! Pure-Rust multimodal image generation primitives (`MotFlowMatchingImageGenerator`,
//! `VqImageTokenDecoder`, and [`ImageGeneratorBackend`]) (`Track L207.D`).
//!
//! Uses the workspace `image` crate (`PngEncoder`) for lossless RGB PNG serialization with zero
//! hand-rolled image codecs.

#![forbid(unsafe_code)]

pub mod flow_match;
pub mod mot_pixel_head;
pub mod safetensors;
pub mod vq_decoder;

#[cfg(test)]
#[cfg(feature = "media")]
mod tests;

#[cfg(feature = "media")]
use std::io::Cursor;

use flm_common::{Error, Result};
use flm_ops::image::DecodedImageRgb8;
#[cfg(feature = "media")]
use image::{
    ExtendedColorType, ImageEncoder, ImageReader, Limits, RgbImage, codecs::png::PngEncoder,
    imageops::FilterType,
};

/// Maximum decoded image width permitted before rejecting potential decompression bombs (`4096`).
pub const MAX_DECODE_IMAGE_WIDTH: u32 = 4_096;
/// Maximum decoded image height permitted before rejecting potential decompression bombs (`4096`).
pub const MAX_DECODE_IMAGE_HEIGHT: u32 = 4_096;
/// Maximum heap allocation budget permitted during image container decoding (`64 MiB`).
pub const MAX_DECODE_ALLOC_BYTES: u64 = 64 * 1024 * 1024;

pub use flow_match::{
    DEFAULT_BASE_IMAGE_SEQ_LEN, DEFAULT_MAX_IMAGE_SEQ_LEN, DEFAULT_SINUSOIDAL_FREQ_DIM,
    DEFAULT_SINUSOIDAL_MAX_PERIOD, DEFAULT_TIME_SHIFT_BASE, DEFAULT_TIME_SHIFT_MAX, OdeSolverKind,
    ScalarEmbedderMlp, TimeShiftConfig, rectified_flow_integrate, sample_gaussian_noise,
    sinusoidal_scalar_embedding,
};
pub use mot_pixel_head::{
    DEFAULT_MOT_GUIDANCE_SCALE, DEFAULT_MOT_PATCH_SIZE, DEFAULT_MOT_STEPS, MotFlowMatchingConfig,
    MotFlowMatchingImageGenerator, MotPixelVelocityHead, RGB_CHANNELS, SENSENOVA_U16_MOT_MODEL_ID,
    patchify_rgb, unpatchify_rgb,
};
pub use vq_decoder::{
    IMAGE_GEN_END_TAG, IMAGE_GEN_START_TAG, VqImageDecoderConfig, VqImageTokenDecoder,
    format_discrete_image_tokens, parse_discrete_image_tokens, strip_discrete_image_token_spans,
};

#[cfg(feature = "media")]
const PIXEL_HALF: f32 = 0.5;
#[cfg(feature = "media")]
const U8_SCALE_F32: f32 = 255.0;
#[cfg(feature = "media")]
const ROUND_MAGIC_F32: f32 = 12_582_912.0;
#[cfg(not(feature = "media"))]
const ERR_VISION_MEDIA_FEATURE_REQUIRED: &str =
    "image decoding, resizing, and PNG encoding require flm-model `media` feature";

/// Strongly-typed image resampling filter for bounded RGB8 vision preprocessing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeFilter {
    /// Bilinear / triangle resampling filter.
    Triangle,
    /// Cubic Catmull-Rom resampling filter.
    CatmullRom,
}

/// Strongly-typed request passed to [`ImageGeneratorBackend::generate_image`].
#[derive(Debug, Clone, PartialEq)]
pub struct ImageGenRequest {
    /// Text prompt conditioning image synthesis.
    pub prompt: String,
    /// Target image width in pixels.
    pub width: u32,
    /// Target image height in pixels.
    pub height: u32,
    /// Optional ODE sampling step count override.
    pub steps: Option<usize>,
    /// Optional classifier-free guidance scale override.
    pub guidance_scale: Option<f32>,
    /// Optional deterministic RNG seed.
    pub seed: Option<u64>,
}

/// Strongly-typed request passed to [`ImageGeneratorBackend::edit_image`].
#[derive(Debug, Clone, PartialEq)]
pub struct ImageEditRequest {
    /// Text edit instruction conditioning the output image.
    pub prompt: String,
    /// Raw encoded source image bytes (`PNG`/`JPEG`/`WebP`/`BMP`).
    pub image_bytes: Vec<u8>,
    /// Optional target output width in pixels.
    pub width: u32,
    /// Optional target output height in pixels.
    pub height: u32,
    /// Optional denoising strength in `(0.0, 1.0]` (higher applies more edit noise).
    pub strength: Option<f32>,
    /// Optional ODE sampling step count override.
    pub steps: Option<usize>,
    /// Optional classifier-free guidance scale override.
    pub guidance_scale: Option<f32>,
    /// Optional deterministic RNG seed.
    pub seed: Option<u64>,
}

/// Generated RGB PNG image artifact returned by [`ImageGeneratorBackend`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedImage {
    /// Valid lossless RGB PNG container bytes encoded via `image::codecs::png::PngEncoder`.
    pub png_bytes: Vec<u8>,
    /// Pixel width of `png_bytes`.
    pub width: u32,
    /// Pixel height of `png_bytes`.
    pub height: u32,
    /// Optional revised prompt echoed in `OpenAI` `/v1/images/*` responses.
    pub revised_prompt: Option<String>,
}

/// Mountable image generation backend seam used by `flm-serve` (`/v1/images/generations`,
/// `/v1/images/edits`, and `/v1/chat/completions` with `modalities: ["text", "image"]`).
pub trait ImageGeneratorBackend: Send + Sync + std::fmt::Debug {
    /// Canonical model identifier served by this image generator.
    fn model_id(&self) -> &str;

    /// Generate an RGB PNG image from text conditioning.
    ///
    /// # Errors
    /// Returns [`Error`] if generation or PNG serialization fails.
    fn generate_image(&self, request: &ImageGenRequest) -> Result<GeneratedImage>;

    /// Edit an existing image conditioned on text instructions.
    ///
    /// # Errors
    /// Returns [`Error`] if decoding the source image, ODE integration, or PNG serialization fails.
    fn edit_image(&self, request: &ImageEditRequest) -> Result<GeneratedImage>;
}

#[cfg(feature = "media")]
#[inline]
fn f32_signed_unit_to_u8(val: f32) -> u8 {
    if !val.is_finite() {
        return 0;
    }
    // Smoothly map unbounded velocity-integrated pixel activations into [0, 255].
    let unit = val.tanh().mul_add(PIXEL_HALF, PIXEL_HALF).clamp(0.0, 1.0);
    let rounded = (unit * U8_SCALE_F32).round();
    let [b0, ..] = (rounded + ROUND_MAGIC_F32).to_bits().to_le_bytes();
    b0
}

/// Convert interleaved signed `[-1, 1]` (or unbounded `tanh`-mapped) RGB `f32` pixels into valid
/// RGB PNG bytes using `image::codecs::png::PngEncoder`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `rgb_f32.len() != width * height * 3`, or [`Error::Config`]
/// if PNG encoding fails or the `media` feature is disabled.
#[cfg(feature = "media")]
pub fn encode_rgb_f32_to_png(rgb_f32: &[f32], width: u32, height: u32) -> Result<Vec<u8>> {
    let w = usize::try_from(width)
        .map_err(|err| Error::InvalidShape(format!("PNG width overflow: {err}")))?;
    let h = usize::try_from(height)
        .map_err(|err| Error::InvalidShape(format!("PNG height overflow: {err}")))?;
    let expected = w.saturating_mul(h).saturating_mul(RGB_CHANNELS);
    if width == 0 || height == 0 || rgb_f32.len() != expected {
        return Err(Error::InvalidShape(format!(
            "encode_rgb_f32_to_png buffer mismatch: len={}, expected {expected} ({width}x{height}x3)",
            rgb_f32.len()
        )));
    }
    let rgb_u8: Vec<u8> = rgb_f32.iter().copied().map(f32_signed_unit_to_u8).collect();
    let mut png_bytes = Vec::new();
    let encoder = PngEncoder::new(&mut png_bytes);
    encoder
        .write_image(&rgb_u8, width, height, ExtendedColorType::Rgb8)
        .map_err(|err| Error::Config(format!("PNG encoding failed: {err}")))?;
    Ok(png_bytes)
}

/// Fail-loud stub when `flm-model` is compiled without `feature = "media"`.
///
/// # Errors
/// Always returns [`Error::Config`].
#[cfg(not(feature = "media"))]
pub fn encode_rgb_f32_to_png(_rgb_f32: &[f32], _width: u32, _height: u32) -> Result<Vec<u8>> {
    Err(Error::Config(ERR_VISION_MEDIA_FEATURE_REQUIRED.to_owned()))
}

/// Decode image container bytes (`PNG`/`JPEG`/`WebP`/`GIF`/`BMP`) into a [`DecodedImageRgb8`] with
/// strict decompression-bomb bounds (`<= 4096x4096`, `<= 64 MiB`).
///
/// # Errors
/// Returns [`Error::Config`] if the buffer is empty, unrecognized, corrupt, exceeds decode limits,
/// or the `media` feature is disabled.
#[cfg(feature = "media")]
pub fn decode_rgb8_bounded(image_bytes: &[u8]) -> Result<DecodedImageRgb8> {
    if image_bytes.is_empty() {
        return Err(Error::Config("Image payload must not be empty".to_owned()));
    }
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DECODE_IMAGE_WIDTH);
    limits.max_image_height = Some(MAX_DECODE_IMAGE_HEIGHT);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);

    let mut reader = ImageReader::new(Cursor::new(image_bytes))
        .with_guessed_format()
        .map_err(|err| Error::Config(format!("Failed guessing image container format: {err}")))?;
    reader.limits(limits);
    let dyn_img = reader
        .decode()
        .map_err(|err| Error::Config(format!("Bounded image decode rejected payload: {err}")))?;
    let rgb = dyn_img.to_rgb8();
    let (width, height) = rgb.dimensions();
    Ok(DecodedImageRgb8 {
        width,
        height,
        data: rgb.into_raw(),
    })
}

/// Fail-loud stub when `flm-model` is compiled without `feature = "media"`.
///
/// # Errors
/// Always returns [`Error::Config`].
#[cfg(not(feature = "media"))]
pub fn decode_rgb8_bounded(_image_bytes: &[u8]) -> Result<DecodedImageRgb8> {
    Err(Error::Config(ERR_VISION_MEDIA_FEATURE_REQUIRED.to_owned()))
}

/// Resize a packed RGB8 byte slice (`src_w x src_h x 3`) to `(dst_w, dst_h)` using `filter`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if dimensions or buffer length mismatch, or [`Error::Config`]
/// if `feature = "media"` is disabled.
#[cfg(feature = "media")]
pub fn resize_rgb8_slice(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    filter: ResizeFilter,
) -> Result<Vec<u8>> {
    let img = RgbImage::from_raw(src_w, src_h, rgb.to_vec()).ok_or_else(|| {
        Error::InvalidShape("Failed to construct RgbImage for vision resize".to_owned())
    })?;
    let filter_type = match filter {
        ResizeFilter::Triangle => FilterType::Triangle,
        ResizeFilter::CatmullRom => FilterType::CatmullRom,
    };
    Ok(image::imageops::resize(&img, dst_w, dst_h, filter_type).into_raw())
}

/// Fail-loud stub when `flm-model` is compiled without `feature = "media"`.
///
/// # Errors
/// Always returns [`Error::Config`].
#[cfg(not(feature = "media"))]
pub fn resize_rgb8_slice(
    _rgb: &[u8],
    _src_w: u32,
    _src_h: u32,
    _dst_w: u32,
    _dst_h: u32,
    _filter: ResizeFilter,
) -> Result<Vec<u8>> {
    Err(Error::Config(ERR_VISION_MEDIA_FEATURE_REQUIRED.to_owned()))
}

/// Resize a [`DecodedImageRgb8`] to `(dst_w, dst_h)` using `filter`, returning it unchanged when
/// dimensions already match.
///
/// # Errors
/// Returns [`Error`] if resizing fails or `feature = "media"` is disabled.
pub fn resize_rgb8_bounded(
    src: DecodedImageRgb8,
    dst_w: u32,
    dst_h: u32,
    filter: ResizeFilter,
) -> Result<DecodedImageRgb8> {
    if src.width == dst_w && src.height == dst_h {
        return Ok(src);
    }
    let data = resize_rgb8_slice(&src.data, src.width, src.height, dst_w, dst_h, filter)?;
    Ok(DecodedImageRgb8 {
        width: dst_w,
        height: dst_h,
        data,
    })
}

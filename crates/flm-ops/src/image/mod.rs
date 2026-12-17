//! Pure-Rust image and video frame decoding and PNG encoding (`RGB8`).

#[cfg(not(feature = "media"))]
const ERR_MEDIA_FEATURE_REQUIRED: &str = "image/video codec requires flm-ops `media` feature";

/// Decoded RGB8 image descriptor and dimensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImageRgb8 {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Linear RGB8 bytes (`width * height * 3` bytes).
    pub data: Vec<u8>,
}

/// A decoded video frame in RGB8 format with its presentation timestamp (`L115.B.4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedVideoFrameRgb8 {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Presentation timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Packed RGB8 pixel bytes (`width * height * 3`).
    pub data: Vec<u8>,
}

/// Decoded GIF frame tuple `(width, height, timestamp_ms, rgb_bytes)`.
pub type RawGifFrameRgb8 = (u32, u32, u64, Vec<u8>);

#[inline]
#[must_use]
fn f32_to_u8_clamped(val: f32) -> u8 {
    let v = val.round().clamp(0.0, 255.0);
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp < 127 || (bits >> 31) != 0 {
        return 0;
    }
    let mant = (bits & 0x7F_FFFF) | 0x80_0000;
    let shift = 150u32.saturating_sub(exp);
    u8::try_from((mant >> shift).min(255)).unwrap_or(255)
}

/// Converts a BT.601 full-range `(Y, Cb, Cr)` pixel into clamped `[R, G, B]`.
#[inline]
#[must_use]
pub fn ycbcr_to_rgb8(y: f32, cb: f32, cr: f32) -> [u8; 3] {
    let blue_chroma = cb - 128.0;
    let red_chroma = cr - 128.0;
    let r = f32_to_u8_clamped(y + 1.402 * red_chroma);
    let g = f32_to_u8_clamped(y - 0.344_136 * blue_chroma - 0.714_136 * red_chroma);
    let b = f32_to_u8_clamped(y + 1.772 * blue_chroma);
    [r, g, b]
}

#[cfg(feature = "media")]
pub mod decode;

#[cfg(not(feature = "media"))]
pub mod decode {
    //! Fail-loud stubs when `flm-ops` is built without the `media` feature.

    use flm_common::{Error, Result};

    use super::ERR_MEDIA_FEATURE_REQUIRED;
    pub use super::{DecodedImageRgb8, DecodedVideoFrameRgb8, RawGifFrameRgb8, ycbcr_to_rgb8};

    fn media_disabled_err<T>() -> Result<T> {
        Err(Error::Config(ERR_MEDIA_FEATURE_REQUIRED.to_owned()))
    }

    /// Fail-loud stub when `flm-ops` is compiled without `feature = "media"`.
    ///
    /// # Errors
    /// Always returns [`Error::Config`].
    pub fn decode_jpeg_into(_bytes: &[u8], _out_rgb8: &mut Vec<u8>) -> Result<(u32, u32)> {
        media_disabled_err()
    }

    /// Fail-loud stub when `flm-ops` is compiled without `feature = "media"`.
    ///
    /// # Errors
    /// Always returns [`Error::Config`].
    pub fn decode_png_into(_bytes: &[u8], _out_rgb8: &mut Vec<u8>) -> Result<(u32, u32)> {
        media_disabled_err()
    }

    /// Fail-loud stub when `flm-ops` is compiled without `feature = "media"`.
    ///
    /// # Errors
    /// Always returns [`Error::Config`].
    pub fn decode_bmp_into(_bytes: &[u8], _out_rgb8: &mut Vec<u8>) -> Result<(u32, u32)> {
        media_disabled_err()
    }

    /// Fail-loud stub when `flm-ops` is compiled without `feature = "media"`.
    ///
    /// # Errors
    /// Always returns [`Error::Config`].
    pub fn decode_ppm_into(_bytes: &[u8], _out_rgb8: &mut Vec<u8>) -> Result<(u32, u32)> {
        media_disabled_err()
    }

    /// Fail-loud stub when `flm-ops` is compiled without `feature = "media"`.
    ///
    /// # Errors
    /// Always returns [`Error::Config`].
    pub fn decode_webp_into(_bytes: &[u8], _out_rgb8: &mut Vec<u8>) -> Result<(u32, u32)> {
        media_disabled_err()
    }

    /// Fail-loud stub when `flm-ops` is compiled without `feature = "media"`.
    ///
    /// # Errors
    /// Always returns [`Error::Config`].
    pub fn decode_gif_frames_rgb8(_bytes: &[u8]) -> Result<Vec<RawGifFrameRgb8>> {
        media_disabled_err()
    }

    /// Fail-loud stub when `flm-ops` is compiled without `feature = "media"`.
    ///
    /// # Errors
    /// Always returns [`Error::Config`].
    pub fn decode_gif_into(_bytes: &[u8], _out_rgb8: &mut Vec<u8>) -> Result<(u32, u32)> {
        media_disabled_err()
    }

    /// Fail-loud stub when `flm-ops` is compiled without `feature = "media"`.
    ///
    /// # Errors
    /// Always returns [`Error::Config`].
    pub fn decode_image_rgb8_into(_bytes: &[u8], _out_rgb8: &mut Vec<u8>) -> Result<(u32, u32)> {
        media_disabled_err()
    }

    /// Fail-loud stub when `flm-ops` is compiled without `feature = "media"`.
    ///
    /// # Errors
    /// Always returns [`Error::Config`].
    pub fn decode_image_rgb8(_bytes: &[u8]) -> Result<DecodedImageRgb8> {
        media_disabled_err()
    }

    /// Fail-loud stub when `flm-ops` is compiled without `feature = "media"`.
    ///
    /// # Errors
    /// Always returns [`Error::Config`].
    pub fn decode_video_frames(_bytes: &[u8]) -> Result<Vec<DecodedVideoFrameRgb8>> {
        media_disabled_err()
    }

    /// Fail-loud stub when `flm-ops` is compiled without `feature = "media"`.
    ///
    /// # Errors
    /// Always returns [`Error::Config`].
    pub fn decode_video_frames_rgb8(_bytes: &[u8]) -> Result<Vec<DecodedVideoFrameRgb8>> {
        media_disabled_err()
    }
}

pub use decode::{
    decode_image_rgb8, decode_image_rgb8_into, decode_video_frames, decode_video_frames_rgb8,
};

/// Encodes a packed RGB8 pixel buffer (`width * height * 3` bytes) into a standard PNG container.
///
/// # Errors
/// Returns [`flm_common::Error::InvalidShape`] if dimensions are zero or `rgb8.len()` mismatches
/// `width * height * 3`, [`flm_common::Error::Header`] if PNG encoding fails, or
/// [`flm_common::Error::Config`] if `media` is disabled.
#[cfg(feature = "media")]
pub fn encode_png_rgb8(width: u32, height: u32, rgb8: &[u8]) -> flm_common::Result<Vec<u8>> {
    if width == 0 || height == 0 {
        return Err(flm_common::Error::InvalidShape(
            "encode_png_rgb8 requires non-zero width and height".to_owned(),
        ));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| flm_common::Error::InvalidShape("RGB8 buffer size overflow".to_owned()))?;
    if rgb8.len() != expected {
        return Err(flm_common::Error::InvalidShape(format!(
            "encode_png_rgb8 expected {expected} RGB8 bytes for {width}x{height}, got {}",
            rgb8.len()
        )));
    }
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|e| flm_common::Error::Header(format!("PNG header encode failed: {e}")))?;
        writer
            .write_image_data(rgb8)
            .map_err(|e| flm_common::Error::Header(format!("PNG payload encode failed: {e}")))?;
    }
    Ok(out)
}

/// Fail-loud stub when `flm-ops` is compiled without `feature = "media"`.
///
/// # Errors
/// Always returns [`flm_common::Error::Config`].
#[cfg(not(feature = "media"))]
pub fn encode_png_rgb8(_width: u32, _height: u32, _rgb8: &[u8]) -> flm_common::Result<Vec<u8>> {
    Err(flm_common::Error::Config(
        ERR_MEDIA_FEATURE_REQUIRED.to_owned(),
    ))
}

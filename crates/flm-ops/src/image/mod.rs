//! Pure-Rust image and video frame decoding and PNG encoding (`RGB8`).

pub mod decode;

pub use decode::{
    DecodedImageRgb8, DecodedVideoFrameRgb8, decode_image_rgb8, decode_image_rgb8_into,
    decode_video_frames_rgb8,
};

/// Encodes a packed RGB8 pixel buffer (`width * height * 3` bytes) into a standard PNG container.
///
/// # Errors
/// Returns [`flm_common::Error::InvalidShape`] if dimensions are zero or `rgb8.len()` mismatches
/// `width * height * 3`, or [`flm_common::Error::Header`] if PNG encoding fails.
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

//! Pure-Rust image and video container decoding into packed RGB8 pixel buffers.
//!
//! Powered by battle-tested `no_std`/WASM-compatible crates:
//! - [`image`] (`png`, `zune-jpeg`, `image-webp`, `gif`, `bmp`, `pnm`)
//! - [`zune_jpeg`] (SIMD/WASM Baseline & Progressive JPEG)
//! - [`gif`] (multi-frame animated GIF87a/89a LZW decoder)
//! - [`y4m`] (YUV4MPEG2 video stream decoder)
//! - [`mp4`] (ISO-BMFF MP4/MOV container demuxer)
//! - [`matroska_demuxer`] (EBML Matroska/WebM demuxer)

use std::io::Cursor;

use flm_common::{Error, Result};
use image::ImageFormat;
use zune_jpeg::{
    JpegDecoder,
    zune_core::{colorspace::ColorSpace, options::DecoderOptions},
};

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
const JPEG_SOI_MAGIC: [u8; 2] = [0xFF, 0xD8];
const JPEG_EOI_MAGIC: [u8; 2] = [0xFF, 0xD9];
const BMP_MAGIC: [u8; 2] = *b"BM";
const GIF87_MAGIC: [u8; 6] = *b"GIF87a";
const GIF89_MAGIC: [u8; 6] = *b"GIF89a";
const RIFF_MAGIC: [u8; 4] = *b"RIFF";
const WEBP_MAGIC: [u8; 4] = *b"WEBP";
const PPM_P6_MAGIC: [u8; 2] = *b"P6";
const Y4M_MAGIC: [u8; 9] = *b"YUV4MPEG2";
const EBML_WEBM_MAGIC: [u8; 4] = [0x1A, 0x45, 0xDF, 0xA3];
const VP8_KEYFRAME_START_CODE: [u8; 3] = [0x9D, 0x01, 0x2A];
const VP8L_SIGNATURE_BYTE: u8 = 0x2F;
const DEFAULT_FRAME_INTERVAL_MS: u64 = 500;
const MAX_VIDEO_FRAMES: usize = 64;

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

fn decode_with_image_format(
    bytes: &[u8],
    format: ImageFormat,
    out_rgb8: &mut Vec<u8>,
) -> Result<(u32, u32)> {
    let dynamic = image::load_from_memory_with_format(bytes, format)
        .map_err(|e| Error::Header(format!("{format:?} decode failed: {e}")))?;
    let rgb = dynamic.into_rgb8();
    let (width, height) = rgb.dimensions();
    if width == 0 || height == 0 {
        return Err(Error::Header(
            "decoded image has zero dimensions".to_owned(),
        ));
    }
    out_rgb8.clear();
    out_rgb8.extend_from_slice(rgb.as_raw());
    Ok((width, height))
}

/// Decodes a Baseline or Progressive JPEG stream into packed RGB8 via [`zune_jpeg`].
///
/// # Errors
/// Returns [`Error::Header`] if the JPEG bitstream is invalid or truncated.
pub fn decode_jpeg_into(bytes: &[u8], out_rgb8: &mut Vec<u8>) -> Result<(u32, u32)> {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(Cursor::new(bytes), options);
    match decoder.decode() {
        Ok(pixels) => {
            let Some((w, h)) = decoder.dimensions() else {
                return Err(Error::Header("missing JPEG dimensions".to_owned()));
            };
            let width = u32::try_from(w).map_err(|e| Error::Header(e.to_string()))?;
            let height = u32::try_from(h).map_err(|e| Error::Header(e.to_string()))?;
            if width == 0 || height == 0 {
                return Err(Error::Header("JPEG has zero dimensions".to_owned()));
            }
            out_rgb8.clear();
            out_rgb8.extend_from_slice(&pixels);
            Ok((width, height))
        }
        Err(err) => {
            tracing::debug!(error = %err, "zune-jpeg decode fell back to image::ImageFormat::Jpeg");
            decode_with_image_format(bytes, ImageFormat::Jpeg, out_rgb8)
        }
    }
}

/// Decodes a PNG image container into packed RGB8 via [`image`] (`png`).
///
/// # Errors
/// Returns [`Error::Header`] if the PNG container is invalid or truncated.
pub fn decode_png_into(bytes: &[u8], out_rgb8: &mut Vec<u8>) -> Result<(u32, u32)> {
    decode_with_image_format(bytes, ImageFormat::Png, out_rgb8)
}

/// Decodes a BMP image container into packed RGB8 via [`image`] (`bmp`).
///
/// # Errors
/// Returns [`Error::Header`] if the BMP container is invalid or truncated.
pub fn decode_bmp_into(bytes: &[u8], out_rgb8: &mut Vec<u8>) -> Result<(u32, u32)> {
    decode_with_image_format(bytes, ImageFormat::Bmp, out_rgb8)
}

/// Decodes a Netpbm PNM (`PPM` P6/P3, `PGM` P5/P2, `PBM` P4/P1) image into packed RGB8.
///
/// # Errors
/// Returns [`Error::Header`] if the PNM stream is invalid or truncated.
pub fn decode_ppm_into(bytes: &[u8], out_rgb8: &mut Vec<u8>) -> Result<(u32, u32)> {
    decode_with_image_format(bytes, ImageFormat::Pnm, out_rgb8)
}

/// Decodes a RIFF `WebP` container (`VP8 `, `VP8L`, or `VP8X`) into packed RGB8 via [`image`] (`image-webp`).
///
/// # Errors
/// Returns [`Error::Header`] if the WebP container or bitstream is invalid.
pub fn decode_webp_into(bytes: &[u8], out_rgb8: &mut Vec<u8>) -> Result<(u32, u32)> {
    decode_with_image_format(bytes, ImageFormat::WebP, out_rgb8)
}

/// Wraps a raw `VP8 ` or `VP8L` chunk in a 20-byte RIFF `WEBP` header and decodes it via [`image`].
fn decode_raw_webp_chunk_into(
    fourcc: [u8; 4],
    chunk_payload: &[u8],
    out_rgb8: &mut Vec<u8>,
) -> Result<(u32, u32)> {
    let chunk_len = u32::try_from(chunk_payload.len()).map_err(|e| Error::Header(e.to_string()))?;
    let padded_len = chunk_payload.len() + (chunk_payload.len() & 1);
    let riff_size = u32::try_from(4 + 8 + padded_len).map_err(|e| Error::Header(e.to_string()))?;
    let mut webp = Vec::with_capacity(20 + padded_len);
    webp.extend_from_slice(&RIFF_MAGIC);
    webp.extend_from_slice(&riff_size.to_le_bytes());
    webp.extend_from_slice(&WEBP_MAGIC);
    webp.extend_from_slice(&fourcc);
    webp.extend_from_slice(&chunk_len.to_le_bytes());
    webp.extend_from_slice(chunk_payload);
    if (chunk_payload.len() & 1) != 0 {
        webp.push(0);
    }
    decode_webp_into(&webp, out_rgb8)
}

/// Decoded GIF frame tuple `(width, height, timestamp_ms, rgb_bytes)`.
pub type RawGifFrameRgb8 = (u32, u32, u64, Vec<u8>);

/// Decodes all frames of a `GIF87a`/`GIF89a` stream into `(width, height, timestamp_ms, rgb_bytes)` via [`gif`].
///
/// # Errors
/// Returns [`Error::Header`] if the GIF stream is invalid or contains zero frames.
pub fn decode_gif_frames_rgb8(bytes: &[u8]) -> Result<Vec<RawGifFrameRgb8>> {
    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::RGBA);
    let mut decoder = options
        .read_info(Cursor::new(bytes))
        .map_err(|e| Error::Header(format!("GIF header decode failed: {e}")))?;

    let width = u32::from(decoder.width());
    let height = u32::from(decoder.height());
    if width == 0 || height == 0 {
        return Err(Error::Header("GIF reports zero dimensions".to_owned()));
    }
    let w_usize = usize::from(decoder.width());
    let h_usize = usize::from(decoder.height());
    let mut canvas_rgb = vec![0u8; w_usize * h_usize * 3];
    let mut frames = Vec::new();
    let mut cumulative_ms = 0u64;

    while let Some(frame) = decoder
        .read_next_frame()
        .map_err(|e| Error::Header(format!("GIF LZW frame decode failed: {e}")))?
    {
        let fw = usize::from(frame.width);
        let fh = usize::from(frame.height);
        let fl = usize::from(frame.left);
        let ft = usize::from(frame.top);

        for fy in 0..fh {
            let cy = ft + fy;
            if cy >= h_usize {
                break;
            }
            for fx in 0..fw {
                let cx = fl + fx;
                if cx >= w_usize {
                    break;
                }
                let src = (fy * fw + fx) * 4;
                if let Some(&[r, g, b, a]) = frame.buffer.get(src..src + 4)
                    && a > 0
                {
                    let dst = (cy * w_usize + cx) * 3;
                    if let Some(slot) = canvas_rgb.get_mut(dst..dst + 3) {
                        slot.copy_from_slice(&[r, g, b]);
                    }
                }
            }
        }

        frames.push((width, height, cumulative_ms, canvas_rgb.clone()));
        let delay_ms = (u64::from(frame.delay) * 10).max(100);
        cumulative_ms = cumulative_ms.saturating_add(delay_ms);
        if frames.len() >= MAX_VIDEO_FRAMES {
            break;
        }
    }

    if frames.is_empty() {
        return Err(Error::Header(
            "GIF contains zero decodable frames".to_owned(),
        ));
    }
    Ok(frames)
}

/// Decodes the first frame of a `GIF87a`/`GIF89a` image into `out_rgb8`.
///
/// # Errors
/// Returns [`Error::Header`] if the GIF stream is invalid.
pub fn decode_gif_into(bytes: &[u8], out_rgb8: &mut Vec<u8>) -> Result<(u32, u32)> {
    let mut frames = decode_gif_frames_rgb8(bytes)?;
    let (w, h, _, data) = frames.swap_remove(0);
    *out_rgb8 = data;
    Ok((w, h))
}

/// Decodes an image container (`PNG`, `PPM`, `JPEG`, `BMP`, `GIF`, or `WebP`) into RGB8 pixel bytes.
///
/// Unknown, random, or corrupted byte sequences return [`Error::Header`] (never wrapping raw bytes into a 32x32 fallback).
///
/// # Errors
/// Returns [`Error::Header`] or [`Error::Config`] if the container is unrecognized, truncated, or corrupted.
pub fn decode_image_rgb8_into(bytes: &[u8], out_rgb8: &mut Vec<u8>) -> Result<(u32, u32)> {
    if bytes.starts_with(&PNG_SIGNATURE) {
        decode_png_into(bytes, out_rgb8)
    } else if bytes.starts_with(&PPM_P6_MAGIC) {
        decode_ppm_into(bytes, out_rgb8)
    } else if bytes.starts_with(&JPEG_SOI_MAGIC) {
        decode_jpeg_into(bytes, out_rgb8)
    } else if bytes.starts_with(&BMP_MAGIC) {
        decode_bmp_into(bytes, out_rgb8)
    } else if bytes.starts_with(&GIF87_MAGIC) || bytes.starts_with(&GIF89_MAGIC) {
        decode_gif_into(bytes, out_rgb8)
    } else if bytes.len() >= 12
        && bytes.starts_with(&RIFF_MAGIC)
        && bytes.get(8..12) == Some(&WEBP_MAGIC)
    {
        decode_webp_into(bytes, out_rgb8)
    } else {
        Err(Error::Header(
            "unsupported or corrupt image container format for pure-Rust decode".to_owned(),
        ))
    }
}

/// Decodes an image container into a new [`DecodedImageRgb8`] struct.
///
/// # Errors
/// Returns [`Error::Header`] or [`Error::Config`] if decoding or decompression fails.
pub fn decode_image_rgb8(bytes: &[u8]) -> Result<DecodedImageRgb8> {
    let mut data = Vec::new();
    let (width, height) = decode_image_rgb8_into(bytes, &mut data)?;
    Ok(DecodedImageRgb8 {
        width,
        height,
        data,
    })
}

fn decode_y4m_frames_rgb8(bytes: &[u8]) -> Result<Vec<DecodedVideoFrameRgb8>> {
    let mut decoder = y4m::Decoder::new(Cursor::new(bytes))
        .map_err(|e| Error::Header(format!("Y4M header decode failed: {e}")))?;
    let w_usize = decoder.get_width();
    let h_usize = decoder.get_height();
    let width = u32::try_from(w_usize).map_err(|e| Error::Header(e.to_string()))?;
    let height = u32::try_from(h_usize).map_err(|e| Error::Header(e.to_string()))?;
    if width == 0 || height == 0 {
        return Err(Error::Header("Y4M has zero dimensions".to_owned()));
    }
    let framerate = decoder.get_framerate();
    let fps_num = (framerate.num as u64).max(1);
    let fps_den = (framerate.den as u64).max(1);
    let colorspace = decoder.get_colorspace();

    let mut frames = Vec::new();
    let mut frame_idx = 0u64;
    while frames.len() < MAX_VIDEO_FRAMES {
        match decoder.read_frame() {
            Ok(frame) => {
                let y_plane = frame.get_y_plane();
                let u_plane = frame.get_u_plane();
                let v_plane = frame.get_v_plane();
                let mut rgb = Vec::with_capacity(w_usize * h_usize * 3);
                let (uv_w, shift_x, shift_y) = match colorspace {
                    y4m::Colorspace::C444 => (w_usize, 0usize, 0usize),
                    y4m::Colorspace::C422 => (w_usize.div_ceil(2), 1usize, 0usize),
                    _ => (w_usize.div_ceil(2), 1usize, 1usize),
                };
                for py in 0..h_usize {
                    for px in 0..w_usize {
                        let y_byte = match y_plane.get(py * w_usize + px) {
                            Some(&b) => b,
                            None => 0u8,
                        };
                        let y_val = f32::from(y_byte);
                        if matches!(colorspace, y4m::Colorspace::Cmono) {
                            let luma = y_byte;
                            rgb.extend_from_slice(&[luma, luma, luma]);
                        } else {
                            let uv_idx = (py >> shift_y) * uv_w + (px >> shift_x);
                            let u_byte = match u_plane.get(uv_idx) {
                                Some(&b) => b,
                                None => 128u8,
                            };
                            let v_byte = match v_plane.get(uv_idx) {
                                Some(&b) => b,
                                None => 128u8,
                            };
                            let u_val = f32::from(u_byte);
                            let v_val = f32::from(v_byte);
                            rgb.extend_from_slice(&ycbcr_to_rgb8(y_val, u_val, v_val));
                        }
                    }
                }
                let timestamp_ms = (frame_idx * 1000 * fps_den).div_euclid(fps_num);
                frames.push(DecodedVideoFrameRgb8 {
                    width,
                    height,
                    timestamp_ms,
                    data: rgb,
                });
                frame_idx += 1;
            }
            Err(y4m::Error::EOF) => break,
            Err(e) => return Err(Error::Header(format!("Y4M frame decode failed: {e}"))),
        }
    }
    if frames.is_empty() {
        return Err(Error::Header("Y4M stream contains zero frames".to_owned()));
    }
    Ok(frames)
}

fn decode_video_sample_payload(payload: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    let mut rgb = Vec::new();
    match decode_image_rgb8_into(payload, &mut rgb) {
        Ok((w, h)) => return Ok((w, h, rgb)),
        Err(err) => {
            tracing::trace!(error = %err, "video sample payload is not a standalone image container");
        }
    }
    if payload.len() >= 10 && payload.get(3..6) == Some(&VP8_KEYFRAME_START_CODE) {
        let (w, h) = decode_raw_webp_chunk_into(*b"VP8 ", payload, &mut rgb)?;
        return Ok((w, h, rgb));
    }
    if payload.first() == Some(&VP8L_SIGNATURE_BYTE) {
        let (w, h) = decode_raw_webp_chunk_into(*b"VP8L", payload, &mut rgb)?;
        return Ok((w, h, rgb));
    }
    if payload.len() > 4 {
        let annexb_stripped = if let Some(s) = payload.strip_prefix(&[0, 0, 0, 1]) {
            s
        } else if let Some(s) = payload.strip_prefix(&[0, 0, 1]) {
            s
        } else {
            payload.get(4..).unwrap_or(&[])
        };
        match decode_image_rgb8_into(annexb_stripped, &mut rgb) {
            Ok((w, h)) => return Ok((w, h, rgb)),
            Err(err) => {
                tracing::trace!(error = %err, "annexb-stripped video sample is not an image container");
            }
        }
    }
    Err(Error::Header(
        "unsupported video frame sample payload".to_owned(),
    ))
}

#[derive(Default)]
struct IsoBmffSampleTable {
    timescale: u64,
    sample_delta: u64,
    sample_sizes: Vec<usize>,
    chunk_offsets: Vec<usize>,
}

fn collect_isobmff_sample_table(data: &[u8], stbl: &mut IsoBmffSampleTable) {
    let mut pos = 0usize;
    while let Some(&[s0, s1, s2, s3, f0, f1, f2, f3]) = data.get(pos..pos + 8) {
        let sz_u32 = u32::from_be_bytes([s0, s1, s2, s3]) as usize;
        let fourcc = [f0, f1, f2, f3];
        let (hdr_len, box_end) = if sz_u32 == 1
            && let Some(&[l0, l1, l2, l3, l4, l5, l6, l7]) = data.get(pos + 8..pos + 16)
        {
            let sz64 = match usize::try_from(u64::from_be_bytes([l0, l1, l2, l3, l4, l5, l6, l7]))
                .as_ref()
            {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (16usize, pos.saturating_add(sz64))
        } else if sz_u32 == 0 {
            (8usize, data.len())
        } else {
            (8usize, pos.saturating_add(sz_u32))
        };
        if box_end <= pos + hdr_len || box_end > data.len() {
            break;
        }
        let Some(body) = data.get(pos + hdr_len..box_end) else {
            break;
        };
        match &fourcc {
            b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" | b"edts" | b"dinf" => {
                collect_isobmff_sample_table(body, stbl);
            }
            b"mdhd" if body.len() >= 20 => {
                let version = match body.first() {
                    Some(&v) => v,
                    None => 0,
                };
                let ts_off = if version == 1 { 20 } else { 12 };
                if let Some(&[t0, t1, t2, t3]) = body.get(ts_off..ts_off + 4) {
                    let ts = u64::from(u32::from_be_bytes([t0, t1, t2, t3]));
                    if ts > 0 {
                        stbl.timescale = ts;
                    }
                }
            }
            b"stts" if body.len() >= 16 => {
                if let Some(&[d0, d1, d2, d3]) = body.get(12..16) {
                    let delta = u64::from(u32::from_be_bytes([d0, d1, d2, d3]));
                    if delta > 0 {
                        stbl.sample_delta = delta;
                    }
                }
            }
            b"stsz" if body.len() >= 12 => {
                if let Some(&[u0, u1, u2, u3, c0, c1, c2, c3]) = body.get(4..12) {
                    let uniform = u32::from_be_bytes([u0, u1, u2, u3]) as usize;
                    let count = u32::from_be_bytes([c0, c1, c2, c3]) as usize;
                    if uniform > 0 {
                        stbl.sample_sizes
                            .extend(std::iter::repeat_n(uniform, count.min(MAX_VIDEO_FRAMES)));
                    } else {
                        for i in 0..count.min(MAX_VIDEO_FRAMES) {
                            let off = 12 + i * 4;
                            if let Some(&[b0, b1, b2, b3]) = body.get(off..off + 4) {
                                stbl.sample_sizes
                                    .push(u32::from_be_bytes([b0, b1, b2, b3]) as usize);
                            }
                        }
                    }
                }
            }
            b"stco" if body.len() >= 8 => {
                if let Some(&[c0, c1, c2, c3]) = body.get(4..8) {
                    let count = u32::from_be_bytes([c0, c1, c2, c3]) as usize;
                    for i in 0..count.min(MAX_VIDEO_FRAMES) {
                        let off = 8 + i * 4;
                        if let Some(&[b0, b1, b2, b3]) = body.get(off..off + 4) {
                            stbl.chunk_offsets
                                .push(u32::from_be_bytes([b0, b1, b2, b3]) as usize);
                        }
                    }
                }
            }
            b"co64" if body.len() >= 8 => {
                if let Some(&[c0, c1, c2, c3]) = body.get(4..8) {
                    let count = u32::from_be_bytes([c0, c1, c2, c3]) as usize;
                    for i in 0..count.min(MAX_VIDEO_FRAMES) {
                        let off = 8 + i * 8;
                        if let Some(&[b0, b1, b2, b3, b4, b5, b6, b7]) = body.get(off..off + 8)
                            && let Ok(v) = usize::try_from(u64::from_be_bytes([
                                b0, b1, b2, b3, b4, b5, b6, b7,
                            ]))
                        {
                            stbl.chunk_offsets.push(v);
                        }
                    }
                }
            }
            _ => {}
        }
        pos = box_end;
    }
}

fn decode_isobmff_mp4_mov_frames(bytes: &[u8]) -> Result<Vec<DecodedVideoFrameRgb8>> {
    let size = u64::try_from(bytes.len()).map_err(|e| Error::Header(e.to_string()))?;
    match mp4::Mp4Reader::read_header(Cursor::new(bytes), size) {
        Ok(mut mp4_reader) => {
            let track_ids: Vec<u32> = mp4_reader.tracks().keys().copied().collect();
            let mut frames = Vec::new();
            for track_id in track_ids {
                let timescale = mp4_reader
                    .tracks()
                    .get(&track_id)
                    .map_or(1000, |t| u64::from(t.timescale()).max(1));
                let sample_count = mp4_reader.sample_count(track_id).unwrap_or_else(|err| {
                    tracing::debug!(error = ?err, track_id, "mp4 sample_count lookup failed");
                    0
                });
                for sample_id in 1..=sample_count.min(u32::try_from(MAX_VIDEO_FRAMES).unwrap_or(64))
                {
                    let sample = match mp4_reader.read_sample(track_id, sample_id) {
                        Ok(Some(s)) => s,
                        Ok(None) => continue,
                        Err(err) => {
                            tracing::trace!(error = ?err, track_id, sample_id, "mp4 read_sample failed");
                            continue;
                        }
                    };
                    match decode_video_sample_payload(&sample.bytes) {
                        Ok((width, height, data)) => {
                            let timestamp_ms =
                                (sample.start_time.saturating_mul(1000)).div_euclid(timescale);
                            frames.push(DecodedVideoFrameRgb8 {
                                width,
                                height,
                                timestamp_ms,
                                data,
                            });
                        }
                        Err(err) => {
                            tracing::trace!(error = %err, track_id, sample_id, "skipping undecodable mp4 sample");
                        }
                    }
                }
                if !frames.is_empty() {
                    return Ok(frames);
                }
            }
        }
        Err(err) => {
            tracing::debug!(error = ?err, "mp4 header parse failed, falling back to raw box scan");
        }
    }

    let mut stbl = IsoBmffSampleTable {
        timescale: 1000,
        sample_delta: DEFAULT_FRAME_INTERVAL_MS,
        ..IsoBmffSampleTable::default()
    };
    collect_isobmff_sample_table(bytes, &mut stbl);

    let mut sample_ranges = Vec::new();
    if !stbl.sample_sizes.is_empty() && !stbl.chunk_offsets.is_empty() {
        if stbl.chunk_offsets.len() == stbl.sample_sizes.len() {
            for (&off, &sz) in stbl.chunk_offsets.iter().zip(stbl.sample_sizes.iter()) {
                sample_ranges.push((off, off.saturating_add(sz)));
            }
        } else {
            let mut cur = match stbl.chunk_offsets.first() {
                Some(&v) => v,
                None => 0,
            };
            for &sz in &stbl.sample_sizes {
                sample_ranges.push((cur, cur.saturating_add(sz)));
                cur = cur.saturating_add(sz);
            }
        }
    }

    let mut frames = Vec::new();
    for (idx, (start, end)) in sample_ranges.into_iter().enumerate() {
        let Some(slice) = bytes.get(start..end) else {
            continue;
        };
        match decode_video_sample_payload(slice) {
            Ok((width, height, data)) => {
                let timestamp_ms =
                    ((idx as u64) * stbl.sample_delta * 1000).div_euclid(stbl.timescale.max(1));
                frames.push(DecodedVideoFrameRgb8 {
                    width,
                    height,
                    timestamp_ms,
                    data,
                });
                if frames.len() >= MAX_VIDEO_FRAMES {
                    break;
                }
            }
            Err(err) => {
                tracing::trace!(error = %err, idx, "skipping undecodable isobmff sample range");
            }
        }
    }

    if frames.is_empty() {
        return Err(Error::Header(
            "ISO-BMFF MP4/MOV container contains no decodable video samples".to_owned(),
        ));
    }
    Ok(frames)
}

fn read_ebml_vint_size(slice: &[u8]) -> Option<(usize, usize)> {
    let first = *slice.first()?;
    if first == 0 {
        return None;
    }
    let width = (first.leading_zeros() as usize) + 1;
    let bytes = slice.get(..width)?;
    let mut val = u64::from(first & (0xFFu8 >> width));
    for &b in bytes.get(1..).unwrap_or(&[]) {
        val = (val << 8) | u64::from(b);
    }
    usize::try_from(val).map_or(None, |sz| Some((sz, width)))
}

fn decode_webm_mkv_frames(bytes: &[u8]) -> Result<Vec<DecodedVideoFrameRgb8>> {
    match matroska_demuxer::MatroskaFile::open(Cursor::new(bytes)) {
        Ok(mut mkv) => {
            let timestamp_scale = mkv.info().timestamp_scale().get();
            let mut frame = matroska_demuxer::Frame::default();
            let mut frames = Vec::new();
            while frames.len() < MAX_VIDEO_FRAMES && mkv.next_frame(&mut frame).unwrap_or(false) {
                match decode_video_sample_payload(&frame.data) {
                    Ok((width, height, data)) => {
                        let timestamp_ms =
                            (frame.timestamp.saturating_mul(timestamp_scale)).div_euclid(1_000_000);
                        frames.push(DecodedVideoFrameRgb8 {
                            width,
                            height,
                            timestamp_ms,
                            data,
                        });
                    }
                    Err(err) => {
                        tracing::trace!(error = %err, "skipping undecodable mkv frame");
                    }
                }
            }
            if !frames.is_empty() {
                return Ok(frames);
            }
        }
        Err(err) => {
            tracing::debug!(error = ?err, "matroska_demuxer open fell back to bounded SimpleBlock scan");
        }
    }

    let mut frames = Vec::new();
    let mut pos = 4usize;
    while pos < bytes.len() && frames.len() < MAX_VIDEO_FRAMES {
        if bytes.get(pos) == Some(&0xA3)
            && let Some((elem_size, vint_w)) =
                read_ebml_vint_size(bytes.get(pos + 1..).unwrap_or(&[]))
        {
            let data_start = pos + 1 + vint_w;
            let data_end = data_start.saturating_add(elem_size);
            if let Some(raw_block) = bytes.get(data_start..data_end)
                && let Some((_, track_vint_w)) = read_ebml_vint_size(raw_block)
                && let Some(payload) = raw_block.get(track_vint_w + 3..)
            {
                let rel_ts = if let Some(&[t0, t1]) = raw_block.get(track_vint_w..track_vint_w + 2)
                {
                    i16::from_be_bytes([t0, t1])
                } else {
                    0i16
                };
                match decode_video_sample_payload(payload) {
                    Ok((width, height, data)) => {
                        let timestamp_ms = if rel_ts > 0 {
                            match u64::try_from(rel_ts).as_ref() {
                                Ok(&val) => val,
                                Err(_overflow) => 0,
                            }
                        } else {
                            (frames.len() as u64) * DEFAULT_FRAME_INTERVAL_MS
                        };
                        frames.push(DecodedVideoFrameRgb8 {
                            width,
                            height,
                            timestamp_ms,
                            data,
                        });
                        pos = data_end;
                        continue;
                    }
                    Err(err) => {
                        tracing::trace!(error = %err, "skipping undecodable webm simpleblock");
                    }
                }
            }
        }
        pos += 1;
    }

    if frames.is_empty() {
        return Err(Error::Header(
            "Matroska/WebM container contains no decodable video blocks".to_owned(),
        ));
    }
    Ok(frames)
}

/// Alias for [`decode_video_frames_rgb8`] (`L127.A.1`).
///
/// # Errors
/// Returns an [`Error`] if the byte buffer is empty or cannot be decoded as any supported video/image format.
pub fn decode_video_frames(bytes: &[u8]) -> Result<Vec<DecodedVideoFrameRgb8>> {
    decode_video_frames_rgb8(bytes)
}

/// Decodes a video byte buffer (`MP4`/`MOV` ISO-BMFF, `WebM`/`MKV` Matroska, `GIF`, `Y4M`, `PPM`, `APNG`, or `MJPEG`) into RGB8 frames.
///
/// # Errors
/// Returns an [`Error`] if the byte buffer is empty or cannot be decoded as any supported video/image format.
pub fn decode_video_frames_rgb8(bytes: &[u8]) -> Result<Vec<DecodedVideoFrameRgb8>> {
    if bytes.is_empty() {
        return Err(Error::Header("empty video buffer".to_owned()));
    }

    // 1. Matroska / WebM EBML container (`0x1A, 0x45, 0xDF, 0xA3`)
    if bytes.starts_with(&EBML_WEBM_MAGIC) {
        return decode_webm_mkv_frames(bytes);
    }

    // 2. Animated or single-frame GIF (`GIF87a` / `GIF89a`)
    if bytes.starts_with(&GIF87_MAGIC) || bytes.starts_with(&GIF89_MAGIC) {
        let raw_frames = decode_gif_frames_rgb8(bytes)?;
        return Ok(raw_frames
            .into_iter()
            .map(
                |(width, height, timestamp_ms, data)| DecodedVideoFrameRgb8 {
                    width,
                    height,
                    timestamp_ms,
                    data,
                },
            )
            .collect());
    }

    // 3. YUV4MPEG2 (`Y4M`) video container via `y4m::Decoder`
    if bytes.starts_with(&Y4M_MAGIC) {
        return decode_y4m_frames_rgb8(bytes);
    }

    // 4. Multi-frame PPM P6 stream (`P6\n<w> <h>\n255\n<rgb_bytes>...`)
    if bytes.starts_with(&PPM_P6_MAGIC) {
        let mut cursor = 0usize;
        let mut frames = Vec::new();
        let mut frame_idx = 0u64;
        while cursor < bytes.len() && frames.len() < MAX_VIDEO_FRAMES {
            let slice = bytes.get(cursor..).unwrap_or(&[]);
            if !slice.starts_with(&PPM_P6_MAGIC) {
                break;
            }
            let mut rgb = Vec::new();
            let (w, h) = decode_ppm_into(slice, &mut rgb)?;
            let pixel_bytes = (w as usize) * (h as usize) * 3;
            let mut newlines = 0usize;
            let mut hdr_len = 0usize;
            for (i, &b) in slice.iter().enumerate() {
                if b == b'\n' {
                    newlines += 1;
                    if newlines == 3 {
                        hdr_len = i + 1;
                        break;
                    }
                }
            }
            if hdr_len == 0 || hdr_len + pixel_bytes > slice.len() {
                return Err(Error::Header("truncated multi-frame PPM stream".to_owned()));
            }
            frames.push(DecodedVideoFrameRgb8 {
                width: w,
                height: h,
                timestamp_ms: frame_idx * DEFAULT_FRAME_INTERVAL_MS,
                data: rgb,
            });
            frame_idx += 1;
            cursor += hdr_len + pixel_bytes;
        }
        if frames.is_empty() {
            return Err(Error::Header("no valid PPM frames in stream".to_owned()));
        }
        return Ok(frames);
    }

    // 5. ISO-BMFF (`MP4` / `MOV` with `ftyp`, `moov`, or `mdat` box at offset 4..8)
    if bytes.len() >= 8
        && matches!(
            bytes.get(4..8),
            Some(b"ftyp" | b"moov" | b"mdat" | b"wide" | b"free")
        )
    {
        match decode_isobmff_mp4_mov_frames(bytes) {
            Ok(mp4_frames) => return Ok(mp4_frames),
            Err(err) => tracing::debug!(error = %err, "ISO-BMFF demux fell back to frame scan"),
        }
    }

    // 6. Concatenated / multi-frame PNG stream
    let mut png_offsets = Vec::new();
    let mut search_pos = 0usize;
    while let Some(rel) = bytes
        .get(search_pos..)
        .unwrap_or(&[])
        .windows(PNG_SIGNATURE.len())
        .position(|w| w == PNG_SIGNATURE)
    {
        let abs = search_pos + rel;
        png_offsets.push(abs);
        search_pos = abs + PNG_SIGNATURE.len();
    }
    if !png_offsets.is_empty() {
        let mut frames = Vec::with_capacity(png_offsets.len());
        for (i, &start) in png_offsets.iter().enumerate() {
            let end = png_offsets.get(i + 1).copied().unwrap_or(bytes.len());
            let mut rgb = Vec::new();
            let (w, h) = decode_png_into(bytes.get(start..end).unwrap_or(&[]), &mut rgb)?;
            frames.push(DecodedVideoFrameRgb8 {
                width: w,
                height: h,
                timestamp_ms: (i as u64) * DEFAULT_FRAME_INTERVAL_MS,
                data: rgb,
            });
        }
        return Ok(frames);
    }

    // 7. MJPEG frames (`0xFF, 0xD8` .. `0xFF, 0xD9`)
    let mut jpeg_frames = Vec::new();
    let mut j_pos = 0usize;
    while let Some(rel_soi) = bytes
        .get(j_pos..)
        .unwrap_or(&[])
        .windows(JPEG_SOI_MAGIC.len())
        .position(|w| w == JPEG_SOI_MAGIC)
    {
        let soi = j_pos + rel_soi;
        if let Some(rel_eoi) = bytes
            .get(soi + 2..)
            .unwrap_or(&[])
            .windows(JPEG_EOI_MAGIC.len())
            .position(|w| w == JPEG_EOI_MAGIC)
        {
            let eoi = soi + 2 + rel_eoi + 2;
            let mut rgb = Vec::new();
            match decode_jpeg_into(bytes.get(soi..eoi).unwrap_or(&[]), &mut rgb) {
                Ok((w, h)) => {
                    jpeg_frames.push(DecodedVideoFrameRgb8 {
                        width: w,
                        height: h,
                        timestamp_ms: (jpeg_frames.len() as u64) * DEFAULT_FRAME_INTERVAL_MS,
                        data: rgb,
                    });
                }
                Err(err) => tracing::debug!(error = %err, "MJPEG candidate failed JPEG decode"),
            }
            j_pos = eoi;
        } else {
            break;
        }
    }
    if !jpeg_frames.is_empty() {
        return Ok(jpeg_frames);
    }

    Err(Error::Header(
        "undecodable video bitstream: no valid MP4/MOV, WebM, GIF, Y4M, PPM, PNG, or JPEG video frames found"
            .to_owned(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_ppm_p6() {
        let mut ppm = Vec::new();
        ppm.extend_from_slice(b"P6\n2 2\n255\n");
        ppm.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]);

        let decoded = decode_image_rgb8(&ppm).expect("valid ppm");
        assert_eq!((decoded.width, decoded.height), (2, 2));
        assert_eq!(decoded.data.len(), 12);
        assert_eq!(&decoded.data[0..3], &[255, 0, 0]);
        assert_eq!(&decoded.data[3..6], &[0, 255, 0]);
    }

    #[test]
    fn test_decode_png_rgb8() {
        let mut png_bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut png_bytes, 1, 1);
            encoder.set_color(png::ColorType::Rgb);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().expect("write png header");
            writer
                .write_image_data(&[255, 128, 64])
                .expect("write png data");
        }

        let decoded = decode_image_rgb8(&png_bytes).expect("valid png decode");
        assert_eq!((decoded.width, decoded.height), (1, 1));
        assert_eq!(decoded.data, vec![255, 128, 64]);
    }
}

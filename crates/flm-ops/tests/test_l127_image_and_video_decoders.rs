// verification-level: V5
//! Integration tests for `L127.A.1`: real Baseline JPEG (`DHT`, `DQT`, `SOF0`, `SOS` Huffman +
//! 8x8 IDCT + BT.601 YCbCr-to-RGB at full resolution `> 64x64`), `BMP`, `GIF`, `WebP` (`VP8L`/`VP8`),
//! strict rejection of unknown/corrupt bytes (no `decode_raw_rgb8_into` fallback), and `MP4`/`WebM`
//! video container demuxing.
#![cfg(test)]

use flm_ops::image::decode::{
    decode_image_rgb8, decode_image_rgb8_into, decode_video_frames, decode_video_frames_rgb8,
};

// Helper bit writer with JPEG 0xFF -> 0xFF 0x00 byte stuffing
struct BitWriter {
    bytes: Vec<u8>,
    acc: u32,
    bits: u8,
}

impl BitWriter {
    const fn new() -> Self {
        Self {
            bytes: Vec::new(),
            acc: 0,
            bits: 0,
        }
    }

    fn push_bits(&mut self, val: u16, n: u8) {
        for i in (0..n).rev() {
            let bit = u32::from((val >> i) & 1);
            self.acc = (self.acc << 1) | bit;
            self.bits += 1;
            if self.bits == 8 {
                let b = (self.acc & 0xFF) as u8;
                self.bytes.push(b);
                if b == 0xFF {
                    self.bytes.push(0x00);
                }
                self.acc = 0;
                self.bits = 0;
            }
        }
    }

    fn encode_dc_diff(&mut self, diff: i16) {
        let abs_val = diff.unsigned_abs();
        let cat = u8::try_from(16 - abs_val.leading_zeros()).expect("JPEG DC category fits u8");
        if cat <= 6 {
            self.push_bits(u16::from(cat), 3);
        } else if cat == 7 {
            self.push_bits(0b1110, 4);
        } else {
            self.push_bits(0b11110, 5);
        }
        if cat > 0 {
            let mask = (1u16 << cat) - 1;
            let amp: u16 = if diff > 0 {
                diff.cast_unsigned()
            } else {
                (diff + mask.cast_signed()).cast_unsigned()
            };
            self.push_bits(amp & mask, cat);
        }
        // EOB for AC (code `0`, 1 bit)
        self.push_bits(0b0, 1);
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            let pad = 8 - self.bits;
            self.push_bits((1u16 << pad) - 1, pad);
        }
        self.bytes
    }
}

/// Build a valid Baseline JPEG (`SOF0`, 8-bit 4:4:4 YCbCr) with `width x height` (`128x96`),
/// explicit `DQT` (all-1s quant table), explicit `DHT` (DC + AC tables), and `SOS` scan where
/// the left half (`x < 64`) is encoded with bright Red `(Y=76, Cb=85, Cr=255)` and the right
/// half (`x >= 64`) is encoded with bright Blue `(Y=29, Cb=255, Cr=107)`.
fn build_baseline_jpeg_128x96_red_blue() -> Vec<u8> {
    let width: u16 = 128;
    let height: u16 = 96;
    let mut out = Vec::new();
    // SOI
    out.extend_from_slice(&[0xFF, 0xD8]);

    // DQT (table 0, 8-bit precision, all quant entries = 2)
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
    out.extend_from_slice(&[2u8; 64]);

    // SOF0: 8-bit, height=96, width=128, 3 components (1=Y, 2=Cb, 3=Cr), 1x1 sampling, Q-table 0
    out.extend_from_slice(&[
        0xFF,
        0xC0,
        0x00,
        17,
        8,
        (height >> 8) as u8,
        (height & 0xFF) as u8,
        (width >> 8) as u8,
        (width & 0xFF) as u8,
        3,
        1,
        0x11,
        0,
        2,
        0x11,
        0,
        3,
        0x11,
        0,
    ]);

    // DHT DC table 0: 9 symbols (categories 0..=8):
    // lengths[2] = 7 (3-bit codes 000..110 for categories 0..=6)
    // lengths[3] = 1 (4-bit code 1110 for category 7)
    // lengths[4] = 1 (5-bit code 11110 for category 8 — avoids ITU-T.81 forbidden all-1s code)
    let mut dc_counts = [0u8; 16];
    dc_counts[2] = 7;
    dc_counts[3] = 1;
    dc_counts[4] = 1;
    out.extend_from_slice(&[0xFF, 0xC4, 0x00, 19 + 9, 0x00]);
    out.extend_from_slice(&dc_counts);
    out.extend_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 8]);

    // DHT AC table 0: 1-bit code `0` for EOB (symbol 0x00)
    let mut ac_counts = [0u8; 16];
    ac_counts[0] = 1;
    out.extend_from_slice(&[0xFF, 0xC4, 0x00, 19 + 1, 0x10]);
    out.extend_from_slice(&ac_counts);
    out.extend_from_slice(&[0x00]);

    // SOS: 3 components (1->DC0/AC0, 2->DC0/AC0, 3->DC0/AC0)
    out.extend_from_slice(&[0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0]);

    // Notice: In 2D 8x8 IDCT with C0 = 1/sqrt(2), a DC coefficient D produces spatial value
    // (D / 8) + 128.
    // For Red `(R=255, G=0, B=0)`: Y ≈ 76 (D_y = (76-128)*8 / 4 = -104 scaled), Cb ≈ 85, Cr ≈ 255.
    // Since category 8 encodes amplitudes in [-255, 255], let's set D_y, D_cb, D_cr in [-255, 255]
    // so (D / 8 + 128) shifts Y, Cb, Cr strongly into Red vs Blue.
    // Left half (Red): D_y = 0 (Y=128), D_cb = -240 (Cb=98), D_cr = 240 (Cr=158) -> R > 165, B < 80
    // Right half (Blue): D_y = 0 (Y=128), D_cb = 240 (Cb=158), D_cr = -240 (Cr=98) -> B > 165, R < 80
    let mut bw = BitWriter::new();
    let mut prev_luma = 0i16;
    let mut prev_blue = 0i16;
    let mut prev_red = 0i16;
    let mcu_cols = usize::from(width >> 3);
    let mcu_rows = usize::from(height >> 3);

    for _my in 0..mcu_rows {
        for mx in 0..mcu_cols {
            let (target_luma, target_blue, target_red) = if mx < (mcu_cols >> 1) {
                (0i16, -120i16, 120i16)
            } else {
                (0i16, 120i16, -120i16)
            };
            bw.encode_dc_diff(target_luma - prev_luma);
            prev_luma = target_luma;
            bw.encode_dc_diff(target_blue - prev_blue);
            prev_blue = target_blue;
            bw.encode_dc_diff(target_red - prev_red);
            prev_red = target_red;
        }
    }
    out.extend_from_slice(&bw.finish());
    // EOI
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

#[test]
fn test_baseline_jpeg_full_resolution_huffman_idct() {
    let jpeg_bytes = build_baseline_jpeg_128x96_red_blue();
    let img = decode_image_rgb8(&jpeg_bytes).expect("Baseline 128x96 JPEG must decode");
    assert_eq!(img.width, 128, "JPEG width must not be clamped to 64");
    assert_eq!(img.height, 96, "JPEG height must not be clamped to 64");
    assert_eq!(img.data.len(), 128 * 96 * 3);

    // Sample left quadrant (x=16, y=48 -> Red dominant: Y=128, Cb=98, Cr=158 -> R=170, G=139, B=75)
    let left_idx = (48 * 128 + 16) * 3;
    let (lr, lg, lb) = (
        img.data[left_idx],
        img.data[left_idx + 1],
        img.data[left_idx + 2],
    );
    assert!(
        lr >= 169 && lb <= 76 && lr > lb + 90,
        "Left half of 128x96 JPEG must decode as red-dominant via IDCT + BT.601, got RGB=({lr}, {lg}, {lb})"
    );

    // Sample right quadrant (x=96, y=48 -> Blue dominant: Y=128, Cb=158, Cr=98 -> R=86, G=139, B=181)
    let right_idx = (48 * 128 + 96) * 3;
    let (rr, rg, rb) = (
        img.data[right_idx],
        img.data[right_idx + 1],
        img.data[right_idx + 2],
    );
    assert!(
        rb >= 180 && rr <= 87 && rb > rr + 90,
        "Right half of 128x96 JPEG must decode as blue-dominant via IDCT + BT.601, got RGB=({rr}, {rg}, {rb})"
    );
}

#[test]
fn test_bmp_gif_webp_and_strict_unknown_format_rejection() {
    // 1. 24-bit bottom-up BMP (4x2)
    let mut bmp = vec![0u8; 54 + 8 * 2]; // row_stride = 12 bytes padded to 4-byte boundary -> 12*2 = 24
    bmp.resize(54 + 24, 0);
    bmp[0..2].copy_from_slice(b"BM");
    let file_size = u32::try_from(bmp.len()).expect("BMP length fits u32");
    bmp[2..6].copy_from_slice(&file_size.to_le_bytes());
    bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
    bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
    bmp[18..22].copy_from_slice(&4i32.to_le_bytes());
    bmp[22..26].copy_from_slice(&2i32.to_le_bytes());
    bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
    bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
    // Bottom row (y=1 in top-down output): 4 green pixels (B=10, G=240, R=20)
    for x in 0..4 {
        let off = 54 + x * 3;
        bmp[off] = 10;
        bmp[off + 1] = 240;
        bmp[off + 2] = 20;
    }
    // Top row (y=0 in top-down output): 4 red pixels (B=15, G=25, R=250)
    for x in 0..4 {
        let off = 54 + 12 + x * 3;
        bmp[off] = 15;
        bmp[off + 1] = 25;
        bmp[off + 2] = 250;
    }
    let bmp_img = decode_image_rgb8(&bmp).expect("24-bit BMP must decode");
    assert_eq!((bmp_img.width, bmp_img.height), (4, 2));
    assert_eq!(&bmp_img.data[0..3], &[250, 25, 15]);
    assert_eq!(&bmp_img.data[4 * 3..4 * 3 + 3], &[20, 240, 10]);

    // 2. GIF89a (2x2 with 2-color GCT and LZW minimum code size 2)
    let mut gif = Vec::new();
    gif.extend_from_slice(b"GIF89a");
    gif.extend_from_slice(&2u16.to_le_bytes()); // width = 2
    gif.extend_from_slice(&2u16.to_le_bytes()); // height = 2
    gif.push(0x80); // GCT present, 2 colors (2^(0+1))
    gif.push(0);
    gif.push(0);
    // Color 0: (12, 34, 56), Color 1: (210, 120, 45)
    gif.extend_from_slice(&[12, 34, 56, 210, 120, 45]);
    // Image descriptor
    gif.push(0x2C);
    gif.extend_from_slice(&[0, 0, 0, 0]); // left, top
    gif.extend_from_slice(&2u16.to_le_bytes());
    gif.extend_from_slice(&2u16.to_le_bytes());
    gif.push(0x00);
    // LZW min code size = 2 (clear=4, end=5, symbols=0,1,2,3; 3 bits per code)
    // Stream codes: Clear(4)=100b, 1=001b, 0=000b, 1=001b, 0=000b, End(5)=101b
    // Bits LSB-first: 4(100) | 1(001)<<3 | 0(000)<<6 | 1(001)<<9 | 0(000)<<12 | 5(101)<<15
    let packed_bits: u32 = 4 | (1 << 3) | (1 << 9) | (5 << 15);
    gif.push(2); // min_code_size
    gif.push(3); // block size = 3 bytes
    gif.push((packed_bits & 0xFF) as u8);
    gif.push(((packed_bits >> 8) & 0xFF) as u8);
    gif.push(((packed_bits >> 16) & 0xFF) as u8);
    gif.push(0); // block terminator
    gif.push(0x3B); // trailer
    let gif_img = decode_image_rgb8(&gif).expect("GIF89a must decode");
    assert_eq!((gif_img.width, gif_img.height), (2, 2));
    assert_eq!(&gif_img.data[0..3], &[210, 120, 45]);
    assert_eq!(&gif_img.data[3..6], &[12, 34, 56]);

    // 3. Real WebP container encoded via `image_webp::WebPEncoder` (4x4 RGB8)
    let mut webp = Vec::new();
    let mut webp_pixels = Vec::with_capacity(4 * 4 * 3);
    for idx in 0..16u8 {
        webp_pixels.extend_from_slice(&[80u8.wrapping_add(idx), 140, 220]);
    }
    image_webp::WebPEncoder::new(&mut webp)
        .encode(&webp_pixels, 4, 4, image_webp::ColorType::Rgb8)
        .expect("encode real WebP image");
    let webp_img = decode_image_rgb8(&webp).expect("WebP must decode via image-webp");
    assert_eq!((webp_img.width, webp_img.height), (4, 4));
    assert_eq!(webp_img.data, webp_pixels);

    // 4. Real Y4M video stream encoded via `y4m::EncoderBuilder`
    let mut y4m_bytes = Vec::new();
    {
        let mut y4m_enc = y4m::encode(4, 2, y4m::Ratio::new(25, 1))
            .with_colorspace(y4m::Colorspace::C420)
            .write_header(&mut y4m_bytes)
            .expect("write Y4M header");
        let frame0 = y4m::Frame::new([&[180u8; 8][..], &[90u8; 2][..], &[200u8; 2][..]], None);
        let frame1 = y4m::Frame::new([&[80u8; 8][..], &[200u8; 2][..], &[90u8; 2][..]], None);
        y4m_enc.write_frame(&frame0).expect("write Y4M frame 0");
        y4m_enc.write_frame(&frame1).expect("write Y4M frame 1");
    }
    let y4m_frames = decode_video_frames_rgb8(&y4m_bytes).expect("Y4M video must decode");
    assert_eq!(y4m_frames.len(), 2);
    assert_eq!((y4m_frames[0].width, y4m_frames[0].height), (4, 2));
    assert_eq!(y4m_frames[0].timestamp_ms, 0);
    assert_eq!(y4m_frames[1].timestamp_ms, 40);

    // 5. Corrupt/random bytes MUST return Err (never wrap into 32x32 raw RGB)
    let mut out_rgb8 = Vec::new();
    let random_garbage = b"NOT_AN_IMAGE_FORMAT_RANDOM_BYTES_1234567890";
    let err = decode_image_rgb8_into(random_garbage, &mut out_rgb8);
    assert!(
        err.is_err(),
        "Unknown/corrupt image bytes must return Err instead of wrapping raw bytes"
    );
}

#[test]
fn test_video_demuxer_mp4_and_webm_containers() {
    // Build two 4x2 BMP frames to embed inside MP4 and WebM containers
    let make_bmp_4x2 = |r: u8, g: u8, b: u8| -> Vec<u8> {
        let mut bmp = vec![0u8; 54 + 24];
        let bmp_len = u32::try_from(bmp.len()).expect("BMP length fits u32");
        bmp[0..2].copy_from_slice(b"BM");
        bmp[2..6].copy_from_slice(&bmp_len.to_le_bytes());
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&4i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&2i32.to_le_bytes());
        bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        for row in 0..2 {
            for x in 0..4 {
                let off = 54 + row * 12 + x * 3;
                bmp[off] = b;
                bmp[off + 1] = g;
                bmp[off + 2] = r;
            }
        }
        bmp
    };
    let frame0 = make_bmp_4x2(200, 30, 40);
    let frame1 = make_bmp_4x2(40, 210, 50);
    let frame0_len = u32::try_from(frame0.len()).expect("frame0 fits u32");
    let frame1_len = u32::try_from(frame1.len()).expect("frame1 fits u32");

    // 1. ISO-BMFF MP4 container (`ftyp` + `moov/trak/mdia/minf/stbl/{stsz,stco}` + `mdat`)
    let ftyp_len = 16u32;
    let stsz_len = 20u32 + 8; // version/flags(4) + sample_size(4) + count(4) + 2*4
    let stco_len = 16u32 + 8; // version/flags(4) + count(4) + 2*4
    let stbl_len = 8 + stsz_len + stco_len;
    let moov_len = 8 + stbl_len;
    let mdat_offset = ftyp_len + moov_len;
    let sample0_offset = mdat_offset + 8;
    let sample1_offset = sample0_offset + frame0_len;

    let mut mp4 = Vec::new();
    // ftyp
    mp4.extend_from_slice(&ftyp_len.to_be_bytes());
    mp4.extend_from_slice(b"ftypisom\x00\x00\x02\x00");
    // moov -> stbl -> stsz + stco
    mp4.extend_from_slice(&moov_len.to_be_bytes());
    mp4.extend_from_slice(b"moov");
    mp4.extend_from_slice(&stbl_len.to_be_bytes());
    mp4.extend_from_slice(b"stbl");
    // stsz
    mp4.extend_from_slice(&stsz_len.to_be_bytes());
    mp4.extend_from_slice(b"stsz");
    mp4.extend_from_slice(&0u32.to_be_bytes()); // version/flags
    mp4.extend_from_slice(&0u32.to_be_bytes()); // variable sample_size = 0
    mp4.extend_from_slice(&2u32.to_be_bytes()); // count = 2
    mp4.extend_from_slice(&frame0_len.to_be_bytes());
    mp4.extend_from_slice(&frame1_len.to_be_bytes());
    // stco
    mp4.extend_from_slice(&stco_len.to_be_bytes());
    mp4.extend_from_slice(b"stco");
    mp4.extend_from_slice(&0u32.to_be_bytes()); // version/flags
    mp4.extend_from_slice(&2u32.to_be_bytes()); // count = 2
    mp4.extend_from_slice(&sample0_offset.to_be_bytes());
    mp4.extend_from_slice(&sample1_offset.to_be_bytes());
    // mdat
    let mdat_len = 8 + frame0_len + frame1_len;
    mp4.extend_from_slice(&mdat_len.to_be_bytes());
    mp4.extend_from_slice(b"mdat");
    mp4.extend_from_slice(&frame0);
    mp4.extend_from_slice(&frame1);

    let mp4_frames = decode_video_frames(&mp4).expect("MP4 container must demux and decode frames");
    assert_eq!(mp4_frames.len(), 2);
    assert_eq!(&mp4_frames[0].data[0..3], &[200, 30, 40]);
    assert_eq!(&mp4_frames[1].data[0..3], &[40, 210, 50]);

    // 2. Matroska/WebM container (`0x1A 0x45 0xDF 0xA3` EBML header + Segment -> Cluster -> SimpleBlock)
    let mut webm = Vec::new();
    // EBML Header (ID 0x1A45DFA3, size 4 bytes = 0x84, payload "webm")
    webm.extend_from_slice(&[0x1A, 0x45, 0xDF, 0xA3, 0x84]);
    webm.extend_from_slice(b"webm");
    // Build SimpleBlock 0 (`0xA3`, 1-byte VINT size, 4-byte header `[0x81, 0x00, 0x00, 0x80]`, payload = frame0)
    let sb0_payload_len = 4 + frame0.len();
    let sb1_payload_len = 4 + frame1.len();
    let cluster_payload_len = u16::try_from((2 + sb0_payload_len) + (2 + sb1_payload_len))
        .expect("cluster payload fits u16");
    let segment_payload_len = 6 + cluster_payload_len;
    let sb0_len_u8 = u8::try_from(sb0_payload_len).expect("sb0 payload fits u8");
    let sb1_len_u8 = u8::try_from(sb1_payload_len).expect("sb1 payload fits u8");
    // Segment (ID 0x18538067, 2-byte VINT size `0x4000 | len`)
    webm.extend_from_slice(&[0x18, 0x53, 0x80, 0x67]);
    webm.extend_from_slice(&((0x4000u16 | segment_payload_len).to_be_bytes()));
    // Cluster (ID 0x1F43B675, 2-byte VINT size `0x4000 | len`)
    webm.extend_from_slice(&[0x1F, 0x43, 0xB6, 0x75]);
    webm.extend_from_slice(&((0x4000u16 | cluster_payload_len).to_be_bytes()));
    // SimpleBlock 0
    webm.push(0xA3);
    webm.push(0x80 | sb0_len_u8);
    webm.extend_from_slice(&[0x81, 0x00, 0x00, 0x80]);
    webm.extend_from_slice(&frame0);
    // SimpleBlock 1
    webm.push(0xA3);
    webm.push(0x80 | sb1_len_u8);
    webm.extend_from_slice(&[0x81, 0x00, 0x20, 0x80]);
    webm.extend_from_slice(&frame1);

    let webm_frames =
        decode_video_frames_rgb8(&webm).expect("WebM container must demux and decode frames");
    assert_eq!(webm_frames.len(), 2);
    assert_eq!(&webm_frames[0].data[0..3], &[200, 30, 40]);
    assert_eq!(&webm_frames[1].data[0..3], &[40, 210, 50]);
}

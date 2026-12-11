// verification-level: V5
//! End-to-end hermetic + real-weight verification suite for Track `L208.A`:
//! 1. Authentic `Qwen3.5-VL` `SafeTensors` (`models/qwen3.5-0.8b`, `models/qwen3.5-2b`) and
//!    `qwen3vl_merger` GGUF `mmproj` (`models/qwen3.5-9b-q4km/mmproj-BF16.gguf`).
//! 2. Authentic `Gemma-4` Clipped Vision (`gemma4_vision`) and Clipped USM Conformer Audio
//!    (`gemma4_audio`) on `models/gemma-4-e2b-it-4bit` and `models/gemma-4-e4b-it-4bit`.
//! 3. Authentic `LFM3-Omni` dual Vision (`lfm3vl`) + Audio (`lfm3a`) GGUF `mmproj`
//!    (`mmproj-d1-Omni-2B-Q8_0.gguf` + hermetic synthetic dual GGUF test).
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{
    io::Cursor,
    path::{Path, PathBuf},
    sync::Arc,
};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::Result;
use flm_model::{
    ModelConfig,
    loader::{dummy::make_dummy_model, load_model_from_dir_base, load_model_from_gguf_file},
    modules::{Linear, pocket_tts::encode_wav_pcm16_mono},
    vision::{
        ProjectorKind,
        gemma4_audio::loader::parse_gemma4_audio_config_from_safetensors,
        gemma4_vision::loader::parse_gemma4_vision_config_from_safetensors,
        load_mmproj_from_gguf_file,
        qwen3_vl::{
            Qwen3VlDeepstackMerger, Qwen3VlLayerNorm, Qwen3VlPatchMerger, Qwen3VlVisionBlock,
            Qwen3VlVisionConfig, Qwen3VlVisionEncoder, Qwen3VlVisionWeights,
            loader::{load_qwen3_vl_from_safetensors, parse_qwen3_vl_config_from_safetensors},
        },
        validate_mmproj_gguf_header,
    },
};
use flm_ops::CpuDevice;
use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GgufMetadataValue, GgufTensorType, SafeTensors, build_gguf_v3_bytes,
};
use flm_tokenizer::{BpeTokenizer, EncodeOptions, Tokenizer, load_tokenizer_from_gguf_file};
use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};

const QWEN35_VISION_START: u32 = 248_053;
const QWEN35_VISION_END: u32 = 248_054;
const QWEN35_IMAGE_PAD: u32 = 248_056;
const QWEN35_EOS: u32 = 248_044;
const QWEN35_IM_END: u32 = 248_046;

const GEMMA4_BOS: u32 = 2;
const GEMMA4_EOS: u32 = 1;
const GEMMA4_END_OF_TURN: u32 = 106;
const GEMMA4_BOI: u32 = 255_999;
const GEMMA4_IMAGE_TOKEN: u32 = 258_880;
const GEMMA4_EOI: u32 = 258_882;
const GEMMA4_BOA: u32 = 256_000;
const GEMMA4_AUDIO_TOKEN: u32 = 258_881;
const GEMMA4_EOA: u32 = 258_883;

const LFM3_IM_END: u32 = 124_900;
const LFM3_VISION_START: u32 = 125_009;
const LFM3_VISION_END: u32 = 125_010;
const LFM3_IMAGE_PAD: u32 = 125_030;
const LFM3_AUDIO_PAD: u32 = 125_031;

const ENV_L208_ASSETS_DIR: &str = "FLM_L208_ASSETS_DIR";
const ENV_LFM3_MMPROJ_PATH: &str = "FLM_LFM3_MMPROJ_PATH";
const ENV_LFM3_GGUF_PATH: &str = "FLM_LFM3_GGUF_PATH";
const REAL_SPEECH_WAV_PATH: &str = "/usr/share/sounds/speech-dispatcher/dummy-message.wav";

fn staged_lfm3_asset(env_key: &str, rel: &str) -> Option<PathBuf> {
    std::env::var_os(env_key)
        .map(PathBuf::from)
        .or_else(|| std::env::var_os(ENV_L208_ASSETS_DIR).map(|d| PathBuf::from(d).join(rel)))
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map_or_else(|| PathBuf::from("."), PathBuf::from)
}

fn encode_rgb8_png(rgb: &[u8], width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::new();
    let enc = PngEncoder::new(Cursor::new(&mut out));
    enc.write_image(rgb, width, height, ExtendedColorType::Rgb8)
        .expect("PNG encode must succeed");
    out
}

fn solid_color_png(r: u8, g: u8, b: u8, width: u32, height: u32) -> Vec<u8> {
    let rgb: Vec<u8> = std::iter::repeat_n([r, g, b], (width * height) as usize)
        .flatten()
        .collect();
    encode_rgb8_png(&rgb, width, height)
}

fn split_left_right_png(left: [u8; 3], right: [u8; 3], width: u32, height: u32) -> Vec<u8> {
    let half_w = width.div_euclid(2);
    let rgb: Vec<u8> = (0..height)
        .flat_map(|_y| (0..width).flat_map(move |x| if x < half_w { left } else { right }))
        .collect();
    encode_rgb8_png(&rgb, width, height)
}

fn black_cross_on_white_png(width: u32, height: u32) -> Vec<u8> {
    let (cx, cy, bar) = (
        width.div_euclid(2),
        height.div_euclid(2),
        width.min(height).div_euclid(8).max(4),
    );
    let rgb: Vec<u8> = (0..height)
        .flat_map(|y| {
            (0..width).flat_map(move |x| {
                let on_v = x.abs_diff(cx) <= bar && y >= bar && y + bar < height;
                let on_h = y.abs_diff(cy) <= bar && x >= bar && x + bar < width;
                if on_v || on_h {
                    [0, 0, 0]
                } else {
                    [255, 255, 255]
                }
            })
        })
        .collect();
    encode_rgb8_png(&rgb, width, height)
}

fn build_wav_silence_16khz(num_samples: usize) -> Vec<u8> {
    encode_wav_pcm16_mono(&vec![0.0_f32; num_samples], 16_000).expect("silence wav")
}

fn build_wav_sine_16khz(freq_hz: f32, num_samples: usize) -> Vec<u8> {
    let pcm: Vec<f32> = (0..num_samples)
        .map(|i| {
            let t = f32::from(u16::try_from(i).expect("u16")) / 16_000.0_f32;
            (2.0_f32 * std::f32::consts::PI * freq_hz * t).sin() * 0.6_f32
        })
        .collect();
    encode_wav_pcm16_mono(&pcm, 16_000).expect("sine wav")
}

fn build_wav_chirp_16khz(num_samples: usize) -> Vec<u8> {
    let total_t = (f32::from(u16::try_from(num_samples).expect("u16")) / 16_000.0_f32).max(0.01);
    let pcm: Vec<f32> = (0..num_samples)
        .map(|i| {
            let t = f32::from(u16::try_from(i).expect("u16")) / 16_000.0_f32;
            let phase =
                2.0_f32 * std::f32::consts::PI * (300.0_f32 * t + 1050.0_f32 * t * t / total_t);
            let env = 0.5_f32 + 0.5_f32 * (2.0_f32 * std::f32::consts::PI * 5.0_f32 * t).sin();
            phase.sin() * env * 0.7_f32
        })
        .collect();
    encode_wav_pcm16_mono(&pcm, 16_000).expect("chirp wav")
}

fn l2_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y) * (x - y))
        .sum::<f32>()
        .sqrt()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn seeded_vec(rng: &mut RomuDuoJrRand, len: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_idx| {
            let raw = u16::try_from(rng.next() >> 48).expect("16-bit lane");
            ((f32::from(raw) / 65_535.0_f32) - 0.5_f32) * 2.0_f32 * scale
        })
        .collect()
}

fn seeded_linear(
    rng: &mut RomuDuoJrRand,
    in_f: usize,
    out_f: usize,
    with_bias: bool,
    scale: f32,
) -> Linear {
    let w = seeded_vec(rng, in_f * out_f, scale);
    let b = if with_bias {
        Some(seeded_vec(rng, out_f, scale * 0.1))
    } else {
        None
    };
    Linear::new(in_f, out_f, w, b)
}

fn unit_ln(dim: usize) -> Qwen3VlLayerNorm {
    Qwen3VlLayerNorm {
        weight: vec![1.0_f32; dim],
        bias: vec![0.0_f32; dim],
    }
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn load_real_speech_clip_wav(max_samples: usize) -> Result<Option<Vec<u8>>> {
    let p = Path::new(REAL_SPEECH_WAV_PATH);
    if !p.is_file() {
        return Ok(None);
    }
    let decoded = flm_tokenizer::audio::decode_wav_or_pcm(&std::fs::read(p)?)?;
    let end = decoded.samples.len().min(max_samples);
    Ok(Some(encode_wav_pcm16_mono(
        &decoded.samples[..end],
        decoded.sample_rate,
    )?))
}

fn build_synthetic_qwen3_vl(seed: u64) -> Qwen3VlVisionEncoder {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let cfg = Qwen3VlVisionConfig {
        patch_size: 4,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        in_channels: 3,
        hidden_size: 16,
        intermediate_size: 32,
        depth: 2,
        num_heads: 4,
        num_position_embeddings: 16,
        out_hidden_size: 24,
        layer_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        image_mean: [0.5, 0.5, 0.5],
        image_std: [0.5, 0.5, 0.5],
        min_pixels: 256,
        max_pixels: 4096,
        deepstack_visual_indexes: vec![0],
    };
    let (d, inter, merged_dim) = (cfg.hidden_size, cfg.intermediate_size, cfg.merged_dim());
    let blocks = (0..cfg.depth)
        .map(|_i| Qwen3VlVisionBlock {
            norm1: unit_ln(d),
            qkv: seeded_linear(&mut rng, d, d * 3, true, 0.15),
            proj: seeded_linear(&mut rng, d, d, true, 0.15),
            norm2: unit_ln(d),
            mlp_fc1: seeded_linear(&mut rng, d, inter, true, 0.15),
            mlp_fc2: seeded_linear(&mut rng, inter, d, true, 0.15),
        })
        .collect();
    let merger = Qwen3VlPatchMerger {
        use_postshuffle_norm: false,
        norm: unit_ln(d),
        linear_fc1: seeded_linear(&mut rng, merged_dim, merged_dim, true, 0.12),
        linear_fc2: seeded_linear(&mut rng, merged_dim, cfg.out_hidden_size, true, 0.12),
    };
    let ds = Qwen3VlDeepstackMerger {
        layer_index: 0,
        merger: Qwen3VlPatchMerger {
            use_postshuffle_norm: true,
            norm: unit_ln(merged_dim),
            linear_fc1: seeded_linear(&mut rng, merged_dim, merged_dim, true, 0.12),
            linear_fc2: seeded_linear(&mut rng, merged_dim, cfg.out_hidden_size, true, 0.12),
        },
    };
    Qwen3VlVisionEncoder::new(
        cfg,
        Qwen3VlVisionWeights {
            patch_proj_static: seeded_linear(&mut rng, 4 * 4 * 3, d, true, 0.2),
            pos_embed: seeded_vec(&mut rng, 16 * d, 0.05),
            blocks,
            merger,
            deepstack_mergers: vec![ds],
        },
    )
    .expect("synthetic Qwen3VlVisionEncoder")
}

#[test]
fn test_l208_hermetic_qwen3_vl_vision_color_spatial_deepstack_and_bomb_guard() {
    let enc = build_synthetic_qwen3_vl(101);
    let red = solid_color_png(255, 0, 0, 16, 16);
    let out_r = enc.encode_image_bytes(&red, 2, 2).expect("red");
    let out_b = enc
        .encode_image_bytes(&solid_color_png(0, 0, 255, 16, 16), 2, 2)
        .expect("blue");
    let out_g = enc
        .encode_image_bytes(&solid_color_png(0, 220, 0, 16, 16), 2, 2)
        .expect("green");
    assert_eq!((out_r.num_tokens, out_r.embeddings.len()), (4, 4 * 24));
    assert_eq!(
        (
            out_r.deepstack_features.len(),
            out_r.deepstack_features[0].len()
        ),
        (1, 4 * 24)
    );
    assert_rgb_l2_distinct(
        "Qwen3Vl synthetic",
        &out_r.embeddings,
        &out_b.embeddings,
        &out_g.embeddings,
        0.1,
    );

    let split_red_blue = enc
        .encode_image_bytes(
            &split_left_right_png([255, 0, 0], [0, 0, 255], 32, 16),
            2,
            4,
        )
        .expect("rb");
    let split_blue_red = enc
        .encode_image_bytes(
            &split_left_right_png([0, 0, 255], [255, 0, 0], 32, 16),
            2,
            4,
        )
        .expect("br");
    assert_eq!(split_red_blue.num_tokens, 8);
    assert!(l2_distance(&split_red_blue.embeddings, &split_blue_red.embeddings) > 0.1);

    let mut bomb = red;
    bomb[16..20].copy_from_slice(&5_000_u32.to_be_bytes());
    bomb[20..24].copy_from_slice(&5_000_u32.to_be_bytes());
    assert_ne!(
        enc.encode_image_bytes(&bomb, 2, 2)
            .expect_err("5000x5000 PNG must fail image::Limits")
            .to_string(),
        ""
    );
}

fn write_synthetic_lfm3_dual_mmproj(path: &Path) -> Result<()> {
    use GgufMetadataValue as MV;
    let mut rng = RomuDuoJrRand::with_seed(404);
    let (d, inter, heads, kv, patch_size, proj, mels, ch) =
        (16_u64, 32_u64, 4_u64, 2_u64, 4_u64, 32_u64, 16_u64, 8_u64);
    let (hd, merged, pre_in) = (d.div_euclid(heads), d * 4, ch * mels.div_euclid(8));
    let kv_d = kv * hd;
    let mut meta: Vec<(String, MV)> = vec![
        ("general.architecture".into(), MV::String("clip".into())),
        ("clip.has_vision_encoder".into(), MV::Bool(true)),
        (
            "clip.vision.projector_type".into(),
            MV::String("lfm3vl".into()),
        ),
        ("clip.has_audio_encoder".into(), MV::Bool(true)),
        (
            "clip.audio.projector_type".into(),
            MV::String("lfm3a".into()),
        ),
    ];
    let mut push_u32 = |k: String, v: u64| meta.push((k, MV::U32(u32::try_from(v).expect("u32"))));
    for dom in ["vision", "audio"] {
        for (k, v) in [
            ("projection_dim", proj),
            ("embedding_length", d),
            ("feed_forward_length", inter),
            ("block_count", 2),
            ("attention.head_count", heads),
            ("attention.head_count_kv", kv),
        ] {
            push_u32(format!("clip.{dom}.{k}"), v);
        }
    }
    for (k, v) in [
        ("clip.vision.patch_size", patch_size),
        ("clip.vision.spatial_merge_size", 2),
        ("clip.audio.num_mel_bins", mels),
        ("clip.audio.window_size", 8),
    ] {
        push_u32(k.into(), v);
    }
    let mut specs: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
    let mut add = |name: String, dims: &[u64], fill: Option<f32>| {
        let len: usize = dims
            .iter()
            .map(|&x| usize::try_from(x).expect("usize"))
            .product();
        let vals = fill.map_or_else(|| seeded_vec(&mut rng, len, 0.2), |c| vec![c; len]);
        specs.push((name, dims.to_vec(), GgufTensorType::F32, f32_bytes(&vals)));
    };
    for (n, dims, f) in [
        (
            "v.patch_embd.weight",
            &[patch_size, patch_size, 3, d][..],
            None,
        ),
        (
            "v.patch_embd.weight.1",
            &[patch_size, patch_size, 3, d][..],
            None,
        ),
        ("v.embedding_norm.weight", &[d][..], Some(1.0)),
        ("v.blk.0.conv2d_in_proj.weight", &[d, d * 3][..], None),
        ("v.blk.0.conv2d_spatial.weight", &[3, 3, 1, d][..], None),
        ("v.blk.0.conv2d_out_proj.weight", &[d, d][..], None),
        ("a.blk.0.conv_pw1.weight", &[d, d * 3][..], None),
        ("a.blk.0.conv_dw.weight", &[3, d][..], None),
        ("a.blk.0.conv_pw2.weight", &[d, d][..], None),
        ("a.post_ln.weight", &[d][..], Some(1.0)),
    ] {
        add(n.into(), dims, f);
    }
    for (p, wd, bd, wf) in [
        ("mm.input_norm", &[d][..], &[d][..], Some(1.0)),
        ("mm.0", &[merged, merged][..], &[merged][..], None),
        ("mm.2", &[merged, proj][..], &[proj][..], None),
        ("a.conv1d.0", &[3, 3, 1, ch][..], &[1, 1, ch][..], None),
        ("a.conv1d.2", &[3, 3, 1, ch][..], &[1, 1, ch][..], None),
        ("a.conv1d.3", &[1, 1, ch, ch][..], &[1, 1, ch][..], None),
        ("a.conv1d.5", &[3, 3, 1, ch][..], &[1, 1, ch][..], None),
        ("a.conv1d.6", &[1, 1, ch, ch][..], &[1, 1, ch][..], None),
        ("a.pre_encode.out", &[pre_in, d][..], &[d][..], None),
        ("mm.a.mlp.0", &[d][..], &[d][..], Some(1.0)),
        ("mm.a.mlp.1", &[d, proj][..], &[proj][..], None),
        ("mm.a.mlp.3", &[proj, proj][..], &[proj][..], None),
    ] {
        add(format!("{p}.weight"), wd, wf);
        add(format!("{p}.bias"), bd, Some(0.0));
    }
    for pfx in ["v", "a"] {
        for blk in 0..2 {
            for (s, dims, f) in [
                ("ln1", &[d][..], Some(1.0)),
                ("ln2", &[d][..], Some(1.0)),
                ("ffn_gate", &[d, inter][..], None),
                ("ffn_up", &[d, inter][..], None),
                ("ffn_down", &[inter, d][..], None),
            ] {
                add(format!("{pfx}.blk.{blk}.{s}.weight"), dims, f);
            }
        }
        for (s, dims, f) in [
            ("attn_q", &[d, d][..], None),
            ("attn_k", &[d, kv_d][..], None),
            ("attn_v", &[d, kv_d][..], None),
            ("attn_out", &[d, d][..], None),
            ("attn_q_norm", &[hd][..], Some(1.0)),
            ("attn_k_norm", &[hd][..], Some(1.0)),
        ] {
            add(format!("{pfx}.blk.1.{s}.weight"), dims, f);
        }
    }
    let mref: Vec<(&str, MV)> = meta.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let sref: Vec<(&str, &[u64], GgufTensorType, &[u8])> = specs
        .iter()
        .map(|(n, dims, t, b)| (n.as_str(), dims.as_slice(), *t, b.as_slice()))
        .collect();
    std::fs::write(
        path,
        build_gguf_v3_bytes(&mref, &sref, GGUF_DEFAULT_ALIGNMENT)?,
    )?;
    Ok(())
}

#[test]
fn test_l208_hermetic_lfm3_dual_mmproj_lazy_vision_and_audio_roundtrip() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let mmproj_path = tmp.path().join("mmproj-lfm3-synthetic.gguf");
    write_synthetic_lfm3_dual_mmproj(&mmproj_path)?;

    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    (cfg.hidden_size, cfg.num_hidden_layers) = (32, 1);
    let mut model = make_dummy_model(Arc::new(CpuDevice::new()), &cfg);
    assert!(!model.has_vision() && !model.has_audio());

    let meta = model.register_lazy_mmproj_gguf(&mmproj_path)?;
    assert_eq!(
        (meta.projector_kind, meta.audio_projector_kind),
        (
            ProjectorKind::Lfm3VlVision,
            Some(ProjectorKind::Lfm3OmniAudio)
        )
    );
    assert!(model.has_vision() && model.has_audio() && !model.is_mmproj_materialized());

    let [red, blue, _green] = rgb_pngs(16);
    let emb_r = model.encode_image_bytes(&red, 2, 2)?;
    assert!(model.is_mmproj_materialized());
    let emb_b = model.encode_image_bytes(&blue, 2, 2)?;
    assert_eq!(emb_r.len(), 4 * 32);
    assert!(l2_distance(&emb_r, &emb_b) > 0.05);

    let aud_sil = model.encode_audio_bytes(&build_wav_silence_16khz(4800), 0)?;
    let aud_tone = model.encode_audio_bytes(&build_wav_sine_16khz(440.0, 4800), 0)?;
    assert!(!aud_sil.is_empty() && aud_sil.len().is_multiple_of(32));
    assert!(aud_tone.iter().all(|v| v.is_finite()) && l2_distance(&aud_sil, &aud_tone) > 0.05);
    Ok(())
}

#[derive(Clone, Copy)]
struct MultimodalDecodeReq<'a> {
    prefix_tokens: &'a [u32],
    media_placeholder_id: u32,
    media_embeddings: &'a [f32],
    suffix_tokens: &'a [u32],
    stop_tokens: &'a [u32],
    max_new_tokens: usize,
    scale_text_embeds: f32,
}

impl<'a> MultimodalDecodeReq<'a> {
    const fn new(
        (prefix_tokens, suffix_tokens): (&'a [u32], &'a [u32]),
        media_placeholder_id: u32,
        media_embeddings: &'a [f32],
        stop_tokens: &'a [u32],
        max_new_tokens: usize,
        scale_text_embeds: f32,
    ) -> Self {
        Self {
            prefix_tokens,
            media_placeholder_id,
            media_embeddings,
            suffix_tokens,
            stop_tokens,
            max_new_tokens,
            scale_text_embeds,
        }
    }
}

fn greedy_decode_with_multimodal_embeddings(
    model: &flm_model::Model,
    tokenizer: &dyn Tokenizer,
    req: &MultimodalDecodeReq<'_>,
) -> Result<(String, Vec<f32>)> {
    let hidden = model.config.hidden_size;
    let num_media_tokens = req.media_embeddings.len().div_euclid(hidden);
    let total_tokens = req.prefix_tokens.len() + num_media_tokens + req.suffix_tokens.len();

    let mut flat_tokens = Vec::with_capacity(total_tokens);
    flat_tokens.extend_from_slice(req.prefix_tokens);
    flat_tokens.extend(std::iter::repeat_n(
        req.media_placeholder_id,
        num_media_tokens,
    ));
    flat_tokens.extend_from_slice(req.suffix_tokens);

    let gather_scaled = |toks: &[u32], dst: &mut [f32]| -> Result<()> {
        if !toks.is_empty() {
            model.word_embeddings.embed_gather(toks, None, dst)?;
            if (req.scale_text_embeds - 1.0_f32).abs() > 1e-6 {
                for v in dst.iter_mut() {
                    *v *= req.scale_text_embeds;
                }
            }
        }
        Ok(())
    };
    let mut assembled_h = vec![0.0_f32; total_tokens * hidden];
    let media_start = req.prefix_tokens.len() * hidden;
    let media_end = media_start + req.media_embeddings.len();
    gather_scaled(req.prefix_tokens, &mut assembled_h[..media_start])?;
    assembled_h[media_start..media_end].copy_from_slice(req.media_embeddings);
    gather_scaled(req.suffix_tokens, &mut assembled_h[media_end..])?;

    let mut state = model.create_state();
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    model.forward_with_embeddings(
        &assembled_h,
        &flat_tokens,
        total_tokens,
        &mut state,
        &mut logits,
    )?;
    let first_logits = logits.clone();

    let mut generated = Vec::with_capacity(req.max_new_tokens);
    for _step in 0..req.max_new_tokens {
        let next_tok = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map_or(0_u32, |(idx, _)| {
                u32::try_from(idx).expect("vocab idx fits u32")
            });
        if req.stop_tokens.contains(&next_tok) {
            break;
        }
        generated.push(next_tok);
        model.forward(&[next_tok], &mut state, &mut logits)?;
    }
    let decoded = tokenizer.decode(&generated, true)?;
    Ok((decoded, first_logits))
}

fn assert_rgb_l2_distinct(label: &str, r: &[f32], b: &[f32], g: &[f32], min_d: f32) {
    assert!(r.iter().all(|v| v.is_finite()));
    let (rb, rg, bg) = (l2_distance(r, b), l2_distance(r, g), l2_distance(b, g));
    eprintln!("{label} L2 distances: R-B={rb:.3}, R-G={rg:.3}, B-G={bg:.3}");
    assert!(rb > min_d && rg > min_d && bg > min_d);
}

fn assert_rgb_color_answers(label: &str, r: &str, b: &str, g: &str) {
    eprintln!("=== {label}: Red={r:?} Blue={b:?} Green={g:?} ===");
    assert!(r.to_ascii_lowercase().contains("red"), "{label} Red={r:?}");
    assert!(
        b.to_ascii_lowercase().contains("blue"),
        "{label} Blue={b:?}"
    );
    assert!(
        g.to_ascii_lowercase().contains("green"),
        "{label} Green={g:?}"
    );
}

fn verify_model_rgb_pngs(
    label: &str,
    model: &flm_model::Model,
    tok: &dyn Tokenizer,
    req_tpl: &MultimodalDecodeReq<'_>,
    pngs: [&[u8]; 3],
    grid: (usize, usize),
) -> Result<()> {
    let mut ans = Vec::with_capacity(3);
    for png in pngs {
        let emb = model.encode_image_bytes(png, grid.0, grid.1)?;
        let req = MultimodalDecodeReq {
            media_embeddings: &emb,
            ..*req_tpl
        };
        ans.push(greedy_decode_with_multimodal_embeddings(model, tok, &req)?.0);
    }
    assert_rgb_color_answers(label, &ans[0], &ans[1], &ans[2]);
    Ok(())
}

fn wrap_chat_prompt(
    tok: &dyn Tokenizer,
    pre: &str,
    start_tok: u32,
    end_tok: u32,
    post: &str,
    bos: Option<u32>,
) -> Result<(Vec<u32>, Vec<u32>)> {
    let mut prefix = Vec::new();
    if let Some(b) = bos {
        prefix.push(b);
    }
    prefix.extend(tok.encode_with_options(pre, EncodeOptions::TEMPLATE_CONTINUATION)?);
    prefix.push(start_tok);
    let mut suffix = vec![end_tok];
    suffix.extend(tok.encode_with_options(post, EncodeOptions::TEMPLATE_CONTINUATION)?);
    Ok((prefix, suffix))
}

fn rgb_pngs(size: u32) -> [Vec<u8>; 3] {
    [
        solid_color_png(255, 0, 0, size, size),
        solid_color_png(0, 0, 255, size, size),
        solid_color_png(0, 200, 0, size, size),
    ]
}

fn qwen_chat_suffix(tok: &dyn Tokenizer, question: &str) -> Result<Vec<u32>> {
    let mut s = vec![QWEN35_VISION_END];
    s.extend(tok.encode_with_options(
        &format!("{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        EncodeOptions::TEMPLATE_CONTINUATION,
    )?);
    Ok(s)
}

#[test]
fn test_l208_real_qwen3_5_0_8b_vision_red_blue_green_split_and_shape() -> Result<()> {
    let dir = repo_root().join("models/qwen3.5-0.8b");
    if !dir.join("model.safetensors").is_file() || !dir.join("tokenizer.json").is_file() {
        eprintln!("Skipping real Qwen3.5-0.8B vision E2E test: checkpoint absent");
        return Ok(());
    }
    let tokenizer = BpeTokenizer::from_file(dir.join("tokenizer.json"))?;
    let model = load_model_from_dir_base(Arc::new(CpuDevice::new()), &dir)?;
    assert!(model.has_vision() && !model.is_vision_tower_materialized());

    let (prefix, color_suffix) = (
        {
            let mut p = tokenizer
                .encode_with_options("<|im_start|>user\n", EncodeOptions::TEMPLATE_CONTINUATION)?;
            p.push(QWEN35_VISION_START);
            p
        },
        qwen_chat_suffix(
            &tokenizer,
            "What single color is this solid image? Reply with one word.",
        )?,
    );
    let split_suffix = qwen_chat_suffix(
        &tokenizer,
        "This image is split vertically into two colors. What color is on the left half, and what color is on the right half?",
    )?;
    let shape_suffix = qwen_chat_suffix(
        &tokenizer,
        "What black shape is drawn on the white background?",
    )?;
    let stops = [QWEN35_EOS, QWEN35_IM_END];

    let [red_png, blue_png, green_png] = rgb_pngs(128);
    let emb_red = model.encode_image_bytes(&red_png, 4, 4)?;
    assert!(model.is_vision_tower_materialized());
    let emb_blue = model.encode_image_bytes(&blue_png, 4, 4)?;
    let emb_green = model.encode_image_bytes(&green_png, 4, 4)?;
    let emb_split = model.encode_image_bytes(
        &split_left_right_png([255, 0, 0], [0, 0, 255], 256, 128),
        4,
        8,
    )?;
    let emb_cross = model.encode_image_bytes(&black_cross_on_white_png(128, 128), 4, 4)?;
    assert_eq!((emb_red.len(), emb_split.len()), (16 * 1024, 32 * 1024));
    assert_rgb_l2_distinct("Qwen3.5-0.8B", &emb_red, &emb_blue, &emb_green, 1.0);

    let run_qwen = |emb: &[f32], suffix: &[u32], max_new: usize| {
        let req = MultimodalDecodeReq::new(
            (&prefix, suffix),
            QWEN35_IMAGE_PAD,
            emb,
            &stops,
            max_new,
            1.0,
        );
        greedy_decode_with_multimodal_embeddings(&model, &tokenizer, &req)
    };
    let (ans_red, _) = run_qwen(&emb_red, &color_suffix, 16)?;
    let (ans_blue, _) = run_qwen(&emb_blue, &color_suffix, 16)?;
    let (ans_green, _) = run_qwen(&emb_green, &color_suffix, 16)?;
    let (ans_split, _) = run_qwen(&emb_split, &split_suffix, 32)?;
    let (ans_cross, _) = run_qwen(&emb_cross, &shape_suffix, 24)?;
    assert_rgb_color_answers("REAL Qwen3.5-0.8B Vision", &ans_red, &ans_blue, &ans_green);
    eprintln!("  Split(L=Red,R=Blue) -> {ans_split:?}\n  Cross(Black/White)  -> {ans_cross:?}");
    let split_lc = ans_split.to_ascii_lowercase();
    assert!(
        split_lc.contains("red") && split_lc.contains("blue"),
        "Split={ans_split:?}"
    );
    assert!(!ans_cross.trim().is_empty(), "Cross shape output empty");
    Ok(())
}

#[test]
fn test_l208_real_qwen3_5_2b_and_9b_mmproj_vision_discrimination() -> Result<()> {
    let [red, blue, green] = rgb_pngs(128);

    let q2b_dir = repo_root().join("models/qwen3.5-2b");
    if q2b_dir.join("model.safetensors").is_file() {
        let st = SafeTensors::open(q2b_dir.join("model.safetensors"))?;
        let raw_cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(q2b_dir.join("config.json"))?)?;
        let cfg = parse_qwen3_vl_config_from_safetensors(&st, Some(&raw_cfg), 2048)?
            .expect("qwen3.5-2b must expose Qwen3-VL vision config");
        let enc = load_qwen3_vl_from_safetensors(&st, cfg, 64)?;
        let (er, eb, eg) = (
            enc.encode_image_bytes(&red, 4, 4)?,
            enc.encode_image_bytes(&blue, 4, 4)?,
            enc.encode_image_bytes(&green, 4, 4)?,
        );
        assert_eq!(er.embeddings.len(), 16 * 2048);
        assert_rgb_l2_distinct(
            "Qwen3.5-2B",
            &er.embeddings,
            &eb.embeddings,
            &eg.embeddings,
            1.0,
        );
    }

    let q9b_mmproj = repo_root().join("models/qwen3.5-9b-q4km/mmproj-BF16.gguf");
    let q9b_gguf = repo_root().join("models/qwen3.5-9b-q4km/Qwen3.5-9B-Q4_K_M.gguf");
    if q9b_mmproj.is_file() {
        let meta = validate_mmproj_gguf_header(&q9b_mmproj, 4096)?;
        assert_eq!(meta.projector_kind, ProjectorKind::Qwen3Vl);
        let pkg = load_mmproj_from_gguf_file(&q9b_mmproj)?;
        let (er, eb, eg) = (
            pkg.encode_image_bytes(&red, 2, 2)?,
            pkg.encode_image_bytes(&blue, 2, 2)?,
            pkg.encode_image_bytes(&green, 2, 2)?,
        );
        assert_eq!(er.embeddings.len(), 4 * 4096);
        assert_rgb_l2_distinct(
            "Qwen3.5-9B mmproj",
            &er.embeddings,
            &eb.embeddings,
            &eg.embeddings,
            1.0,
        );
        if q9b_gguf.is_file() {
            let tok = load_tokenizer_from_gguf_file(&q9b_gguf)?;
            let model = load_model_from_gguf_file(Arc::new(CpuDevice::new()), &q9b_gguf, None)?;
            assert!(model.has_vision() && !model.is_mmproj_materialized());
            let (prefix, suffix) = wrap_chat_prompt(
                tok.as_ref(),
                "<|im_start|>user\n",
                QWEN35_VISION_START,
                QWEN35_VISION_END,
                "What single color is this solid image? Reply with one word.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                None,
            )?;
            let stops = [QWEN35_EOS, QWEN35_IM_END];
            let req = MultimodalDecodeReq::new(
                (&prefix, &suffix),
                QWEN35_IMAGE_PAD,
                &[],
                &stops,
                12,
                1.0,
            );
            verify_model_rgb_pngs(
                "REAL Qwen3.5-9B GGUF+mmproj Vision",
                &model,
                tok.as_ref(),
                &req,
                [&red, &blue, &green],
                (2, 2),
            )?;
            assert!(model.is_mmproj_materialized());
        }
    }
    Ok(())
}

#[test]
fn test_l208_real_gemma4_e2b_vision_red_blue_green_and_audio_in() -> Result<()> {
    let e4b_dir = repo_root().join("models/gemma-4-e4b-it-4bit");
    if e4b_dir.join("model.safetensors.index.json").is_file() {
        let st_e4b = SafeTensors::open(&e4b_dir)?;
        let cfg_e4b: serde_json::Value =
            serde_json::from_slice(&std::fs::read(e4b_dir.join("config.json"))?)?;
        let v_cfg = parse_gemma4_vision_config_from_safetensors(&st_e4b, Some(&cfg_e4b), 2560)?
            .expect("gemma-4-e4b gemma4_vision");
        let a_cfg = parse_gemma4_audio_config_from_safetensors(&st_e4b, Some(&cfg_e4b), 2560)?
            .expect("gemma-4-e4b gemma4_audio");
        assert_eq!(
            (v_cfg.text_hidden_size, a_cfg.text_hidden_size),
            (2560, 2560)
        );
    }

    let dir = repo_root().join("models/gemma-4-e2b-it-4bit");
    if !dir.join("model.safetensors").is_file() || !dir.join("tokenizer.json").is_file() {
        eprintln!("Skipping real Gemma-4 E2B multimodal E2E test: checkpoint absent");
        return Ok(());
    }
    let tokenizer = BpeTokenizer::from_file(dir.join("tokenizer.json"))?;
    let model = load_model_from_dir_base(Arc::new(CpuDevice::new()), &dir)?;
    assert!(model.has_vision() && model.has_audio());
    assert!(!model.is_vision_tower_materialized() && !model.is_audio_tower_materialized());

    let embed_scale = model
        .gemma4_ext
        .as_ref()
        .map_or(1.0_f32, |ext| ext.embed_scale);
    let stops = [GEMMA4_EOS, GEMMA4_END_OF_TURN];

    let (vis_prefix, vis_suffix) = wrap_chat_prompt(
        &tokenizer,
        "<|turn>user\n",
        GEMMA4_BOI,
        GEMMA4_EOI,
        "What single color is this solid image? Reply with one word.<turn|>\n<|turn>model\n",
        Some(GEMMA4_BOS),
    )?;
    let [red_png, blue_png, green_png] = rgb_pngs(192);
    let emb_red = model.encode_image_bytes(&red_png, 4, 4)?;
    assert!(model.is_vision_tower_materialized() && !model.is_audio_tower_materialized());
    let emb_blue = model.encode_image_bytes(&blue_png, 4, 4)?;
    let emb_green = model.encode_image_bytes(&green_png, 4, 4)?;
    assert_eq!(emb_red.len(), 16 * 1536);
    assert_rgb_l2_distinct("Gemma-4 E2B Vision", &emb_red, &emb_blue, &emb_green, 1.0);
    let v_req = MultimodalDecodeReq::new(
        (&vis_prefix, &vis_suffix),
        GEMMA4_IMAGE_TOKEN,
        &[],
        &stops,
        12,
        embed_scale,
    );
    verify_model_rgb_pngs(
        "REAL Gemma-4 E2B Vision",
        &model,
        &tokenizer,
        &v_req,
        [&red_png, &blue_png, &green_png],
        (4, 4),
    )?;

    let (wav_sil, wav_440, wav_chirp) = (
        build_wav_silence_16khz(16_000),
        build_wav_sine_16khz(440.0, 16_000),
        build_wav_chirp_16khz(16_000),
    );
    let (aud_sil, aud_440, aud_chirp) = (
        model.encode_audio_bytes_native(&wav_sil)?,
        model.encode_audio_bytes_native(&wav_440)?,
        model.encode_audio_bytes_native(&wav_chirp)?,
    );
    assert!(
        model.is_audio_tower_materialized()
            && aud_sil.hidden_size == 1536
            && aud_sil.num_tokens >= 20
    );
    assert_eq!(model.encode_audio_bytes(&wav_440, 0)?, aud_440.embeddings);
    assert_rgb_l2_distinct(
        "Gemma-4 E2B Audio",
        &aud_sil.embeddings,
        &aud_440.embeddings,
        &aud_chirp.embeddings,
        1.0,
    );

    let (aud_prefix, aud_suffix) = wrap_chat_prompt(
        &tokenizer,
        "<|turn>user\n",
        GEMMA4_BOA,
        GEMMA4_EOA,
        "Transcribe or describe the sound in this audio.<turn|>\n<|turn>model\n",
        Some(GEMMA4_BOS),
    )?;
    let a_req = MultimodalDecodeReq::new(
        (&aud_prefix, &aud_suffix),
        GEMMA4_AUDIO_TOKEN,
        &[],
        &stops,
        32,
        embed_scale,
    );
    let run_gemma_aud = |emb: &[f32]| {
        greedy_decode_with_multimodal_embeddings(
            &model,
            &tokenizer,
            &MultimodalDecodeReq {
                media_embeddings: emb,
                ..a_req
            },
        )
    };
    let ((ans_sil, logits_sil), (ans_440, logits_440), (ans_chirp, logits_chirp)) = (
        run_gemma_aud(&aud_sil.embeddings)?,
        run_gemma_aud(&aud_440.embeddings)?,
        run_gemma_aud(&aud_chirp.embeddings)?,
    );
    if let Some(clip_wav) = load_real_speech_clip_wav(80_000)? {
        let aud_speech = model.encode_audio_bytes_native(&clip_wav)?;
        let (ans_speech, _) = run_gemma_aud(&aud_speech.embeddings)?;
        eprintln!(
            "  Gemma-4 E2B Real Speech ({} tok) -> {ans_speech:?}",
            aud_speech.num_tokens
        );
        let lc = ans_speech.to_ascii_lowercase();
        assert!(
            lc.contains("speech") || lc.contains("dispatcher") || lc.contains("module"),
            "Gemma-4 E2B real speech transcription failed: {ans_speech:?}"
        );
    }
    let (d_s4, d_4c) = (
        max_abs_diff(&logits_sil, &logits_440),
        max_abs_diff(&logits_440, &logits_chirp),
    );
    eprintln!(
        "=== REAL Gemma-4 E2B Audio: sil={ans_sil:?} | 440Hz={ans_440:?} | chirp={ans_chirp:?} | logit_diff=({d_s4:.4}, {d_4c:.4}) ==="
    );
    assert!(d_s4 > 0.1 && d_4c > 0.1 && !ans_440.trim().is_empty() && !ans_chirp.trim().is_empty());
    Ok(())
}

#[test]
fn test_l208_real_lfm3_omni_dual_mmproj_vision_and_audio() -> Result<()> {
    let Some(mmproj_buf) = staged_lfm3_asset(
        ENV_LFM3_MMPROJ_PATH,
        "d1_omni_2b/mmproj-d1-Omni-2B-Q8_0.gguf",
    ) else {
        return Ok(());
    };
    let mmproj_path = mmproj_buf.as_path();
    if !mmproj_path.is_file() {
        eprintln!(
            "Skipping real LFM3-Omni test: staged asset absent at {}",
            mmproj_path.display()
        );
        return Ok(());
    }
    let meta = validate_mmproj_gguf_header(mmproj_path, 2048)?;
    assert!(meta.has_vision_encoder && meta.has_audio_encoder);
    assert_eq!(meta.projector_kind, ProjectorKind::Lfm3VlVision);
    assert_eq!(
        meta.audio_projector_kind,
        Some(ProjectorKind::Lfm3OmniAudio)
    );
    assert_eq!(
        (
            meta.vision_config.out_hidden_size,
            meta.audio_projection_dim
        ),
        (2048, Some(2048))
    );

    let pkg = load_mmproj_from_gguf_file(mmproj_path)?;
    let [red, blue, green] = rgb_pngs(128);
    let (vr, vb, vg) = (
        pkg.encode_image_bytes(&red, 4, 4)?,
        pkg.encode_image_bytes(&blue, 4, 4)?,
        pkg.encode_image_bytes(&green, 4, 4)?,
    );
    assert_eq!((vr.num_tokens, vr.embeddings.len()), (16, 16 * 2048));
    assert_rgb_l2_distinct(
        "REAL LFM3-Omni lfm3vl Vision",
        &vr.embeddings,
        &vb.embeddings,
        &vg.embeddings,
        0.5,
    );

    let (asil, a440, achirp) = (
        pkg.encode_audio_bytes(&build_wav_silence_16khz(16_000))?,
        pkg.encode_audio_bytes(&build_wav_sine_16khz(440.0, 16_000))?,
        pkg.encode_audio_bytes(&build_wav_chirp_16khz(16_000))?,
    );
    assert_eq!(a440.hidden_size, 2048);
    assert!(a440.num_tokens >= 8);
    assert_rgb_l2_distinct(
        "REAL LFM3-Omni lfm3a Audio",
        &asil.embeddings,
        &a440.embeddings,
        &achirp.embeddings,
        0.5,
    );

    if let Some(llm_buf) = staged_lfm3_asset(ENV_LFM3_GGUF_PATH, "d1_omni_2b/d1-Omni-2B-Q8_0.gguf")
        && llm_buf.is_file()
    {
        let llm_path = llm_buf.as_path();
        let tok = load_tokenizer_from_gguf_file(llm_path)?;
        let model = load_model_from_gguf_file(Arc::new(CpuDevice::new()), llm_path, None)?;
        assert!(model.has_vision() && model.has_audio() && !model.is_mmproj_materialized());
        let (pfx, vis_sfx) = wrap_chat_prompt(
            tok.as_ref(),
            "<|startoftext|><|im_start|>user\n",
            LFM3_VISION_START,
            LFM3_VISION_END,
            "What single color is this solid image? Reply with one word.<|im_end|>\n<|im_start|>assistant\n<think></think>",
            None,
        )?;
        let stops = [LFM3_IM_END, tok.eos_token_id().unwrap_or(LFM3_IM_END)];
        let v_req =
            MultimodalDecodeReq::new((&pfx, &vis_sfx), LFM3_IMAGE_PAD, &[], &stops, 12, 1.0);
        verify_model_rgb_pngs(
            "REAL d1-Omni-2B Vision",
            &model,
            tok.as_ref(),
            &v_req,
            [&red, &blue, &green],
            (4, 4),
        )?;
        assert!(model.is_mmproj_materialized());
        if let Some(clip_wav) = load_real_speech_clip_wav(80_000)? {
            let (_, aud_sfx) = wrap_chat_prompt(
                tok.as_ref(),
                "",
                LFM3_VISION_START,
                LFM3_VISION_END,
                "Transcribe the spoken English in this audio.<|im_end|>\n<|im_start|>assistant\n<think></think>",
                None,
            )?;
            let aud_emb = model.encode_audio_bytes(&clip_wav, 0)?;
            let a_req = MultimodalDecodeReq::new(
                (&pfx, &aud_sfx),
                LFM3_AUDIO_PAD,
                &aud_emb,
                &stops,
                32,
                1.0,
            );
            let (aud_ans, _) =
                greedy_decode_with_multimodal_embeddings(&model, tok.as_ref(), &a_req)?;
            eprintln!("=== REAL d1-Omni-2B Audio Speech Transcript: {aud_ans:?} ===");
            let lc = aud_ans.to_ascii_lowercase();
            assert!(
                lc.contains("dummy") || lc.contains("speech") || lc.contains("dispatcher"),
                "d1-Omni-2B real speech transcription failed: {aud_ans:?}"
            );
        }
    }
    Ok(())
}

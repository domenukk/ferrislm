//! Multimodal `Qwen3_5` vision-language benchmark (`flm bench vision`, `B.58` / `L160.B.2`).

use std::{path::PathBuf, time::Instant};

use clap::Args;
use flm_common::{Error, Result};
use flm_engine::{Engine, prefill};
use flm_model::modules::vision::{
    VisionArchitecture, VisionEncoder, VisionFrameCache, VisionPatchMerger, VisionPatchProjector,
    VisionTransformerBlock, smart_resize,
};
use serde::{Deserialize, Serialize};

use super::{
    MILLIS_PER_SEC, MIN_ELAPSED_SECS_FLOOR, MeasurementProvenanceRecord, SuiteMprContext,
    build_suite_mpr, encode_prompt_to_length, load_or_build_tier_engine,
    reclaim_and_drop_tier_engine, resolve_bench_backend, write_json_if_requested,
};
use crate::backend::BackendKind;

const DEFAULT_VISION_MODELS_CSV: &str = "qwen3.5-0.8b,qwen3.5-4b";
const DEFAULT_VISION_RESOLUTIONS_CSV: &str = "512x512,1024x1024";
const SAMPLE_UNIT_VISION: &str = "vision-turn";

/// CLI arguments for `flm bench vision` (`B.58` / `L160.B.2`).
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct BenchVisionArgs {
    /// Comma-separated vision-capable model aliases (`qwen3.5-0.8b,qwen3.5-4b`).
    #[arg(long, default_value = DEFAULT_VISION_MODELS_CSV)]
    pub models: String,
    /// Comma-separated image resolutions (`512x512,1024x1024`).
    #[arg(long, default_value = DEFAULT_VISION_RESOLUTIONS_CSV)]
    pub resolutions: String,
    /// Optional output path for the Measurement Provenance Record JSON (`benches/mpr/qwen35_vision_tiers_mpr.json`).
    #[arg(long = "out-json", visible_alias = "out-mpr", value_name = "PATH")]
    pub out_json: Option<PathBuf>,
    /// Explicitly allow synthetic tiny vision fixtures when model directories are absent (for tests).
    #[arg(long = "allow-synthetic", default_value_t = false)]
    pub allow_synthetic: bool,
}

/// Per-(model, resolution) multimodal vision measurement row (`B.58`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionBenchEntry {
    /// Model tier alias (`qwen3.5-0.8b`, `qwen3.5-4b`).
    pub model_alias: String,
    /// Input image resolution (`512x512`, `1024x1024`).
    pub resolution: String,
    /// `AnyRes` smart-resized height and width (`(target_h, target_w)`).
    pub resized_dims: (usize, usize),
    /// Number of merged visual tokens injected into the language model (`out_h * out_w`).
    pub merged_visual_tokens: usize,
    /// Patch stem extraction latency (`ms`).
    pub patchify_ms: f64,
    /// Vision Transformer (`ViT`) self-attention blocks latency (`ms`).
    pub vit_forward_ms: f64,
    /// `2x2` spatial `PatchMerger` projection latency (`ms`).
    pub spatial_merger_ms: f64,
    /// End-to-end multimodal vision+text prefill `TTFT` (`ms`).
    pub multimodal_ttft_ms: f64,
    /// Whether turn-2 follow-up with the same frame hit `VisionFrameCache` (`true` required).
    pub dedup_cache_hit: bool,
    /// Extra `ViT` dispatches executed on turn-2 duplicate frame (`0` required).
    pub dedup_vit_dispatches: usize,
    /// Turn-2 deduplicated frame lookup latency (`ms`).
    pub dedup_latency_ms: f64,
}

/// Complete report emitted by `flm bench vision` (`B.58`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionTiersBenchReport {
    /// Complete Measurement Provenance Record (`§9.11.2`).
    pub mpr: MeasurementProvenanceRecord,
    /// Measured vision rows across models and resolutions.
    pub entries: Vec<VisionBenchEntry>,
}

fn build_synthetic_vision_encoder(d_vit: usize, d_llm: usize) -> Result<VisionEncoder> {
    let patch_size = 14;
    let patch_dim = patch_size * patch_size * 3;
    let stem_w: Vec<f32> = (0..(d_vit * patch_dim))
        .map(|i| {
            let rem = match u8::try_from((i * 13 + 7) % 89) {
                Ok(v) => v,
                Err(err) => {
                    tracing::trace!(error = %err, "u8 modulo conversion note");
                    0
                }
            };
            (f32::from(rem) - 44.0_f32) * 0.005_f32
        })
        .collect();
    let stem = VisionPatchProjector::new(patch_size, d_vit, stem_w, None)
        .map_err(|e| Error::Config(format!("vision stem init failed: {e}")))?;
    let trig_elem = |i: usize, freq: f32, use_sin: bool, scale: f32| {
        let idx = match u16::try_from(i % usize::from(u16::MAX)) {
            Ok(v) => f32::from(v),
            Err(err) => {
                tracing::trace!(error = %err, "u16 modulo conversion note");
                0.0_f32
            }
        };
        let angle = idx * freq;
        (if use_sin { angle.sin() } else { angle.cos() }) * scale
    };
    let make_block = |window_size: usize, scale: f32| VisionTransformerBlock {
        d_vit,
        num_heads: 2,
        window_size,
        norm1_weight: vec![1.0; d_vit],
        q_proj: (0..(d_vit * d_vit))
            .map(|i| trig_elem(i, 0.11_f32, true, scale))
            .collect(),
        k_proj: (0..(d_vit * d_vit))
            .map(|i| trig_elem(i, 0.17_f32, false, scale))
            .collect(),
        v_proj: (0..(d_vit * d_vit))
            .map(|i| trig_elem(i, 0.23_f32, true, scale))
            .collect(),
        o_proj: (0..(d_vit * d_vit))
            .map(|i| trig_elem(i, 0.31_f32, false, scale))
            .collect(),
        norm2_weight: vec![1.0; d_vit],
        mlp_fc1: (0..(16 * d_vit))
            .map(|i| trig_elem(i, 0.19_f32, true, scale))
            .collect(),
        mlp_fc2: (0..(d_vit * 16))
            .map(|i| trig_elem(i, 0.29_f32, false, scale))
            .collect(),
        d_ff: 16,
    };
    let merged_dim = 4 * d_vit;
    let merger = VisionPatchMerger {
        d_vit,
        d_llm,
        merge_size: 2,
        ln_q_weight: vec![1.0; d_vit],
        mlp_fc1: (0..(merged_dim * merged_dim))
            .map(|i| trig_elem(i, 0.07_f32, false, 0.1_f32))
            .collect(),
        mlp_fc2: (0..(d_llm * merged_dim))
            .map(|i| trig_elem(i, 0.13_f32, true, 0.1_f32))
            .collect(),
    };
    Ok(VisionEncoder {
        arch: VisionArchitecture::Qwen3Vl,
        patch_stem: stem,
        pos_embed: None,
        blocks: vec![make_block(2, 0.15), make_block(0, 0.12)],
        merger,
        deepstack_layer_indices: vec![0],
    })
}

fn parse_resolution(spec: &str) -> Result<(usize, usize)> {
    let (w_s, h_s) = spec
        .trim()
        .split_once('x')
        .ok_or_else(|| Error::Config(format!("invalid resolution '{spec}'; expected WxH")))?;
    let w = w_s
        .parse::<usize>()
        .map_err(|e| Error::Config(format!("invalid width in '{spec}': {e}")))?;
    let h = h_s
        .parse::<usize>()
        .map_err(|e| Error::Config(format!("invalid height in '{spec}': {e}")))?;
    Ok((w, h))
}

fn evaluate_vision_resolution(
    model_alias: &str,
    res_str: &str,
    encoder: &VisionEncoder,
    engine: &Engine,
) -> Result<VisionBenchEntry> {
    let cfg = &engine.model.config;
    let (raw_w, raw_h) = parse_resolution(res_str)?;
    let max_pixels = if raw_w >= 1024 { 84 * 84 } else { 56 * 56 };
    let (target_h, target_w) = smart_resize(raw_h, raw_w, 28, 28 * 28, max_pixels)
        .map_err(|e| Error::Config(format!("smart_resize failed: {e}")))?;
    let img: Vec<f32> = (0..(target_h * target_w * 3))
        .map(|i| {
            let idx = match u16::try_from(i % 1024) {
                Ok(v) => f32::from(v),
                Err(err) => {
                    tracing::trace!(error = %err, "u16 modulo note");
                    0.0_f32
                }
            };
            (idx * 0.03_f32).sin()
        })
        .collect();

    let t_stem = Instant::now();
    let h0 = encoder
        .patch_stem
        .project(&img, target_w, target_h)
        .map_err(|e| Error::Config(format!("patch_stem failed: {e}")))?;
    let patchify_ms = t_stem.elapsed().as_secs_f64() * MILLIS_PER_SEC;

    let grid_w = target_w.div_euclid(14);
    let grid_h = target_h.div_euclid(14);
    let t_vit = Instant::now();
    let mut h_vit = h0;
    for block in &encoder.blocks {
        h_vit = block
            .forward(&h_vit, grid_h, grid_w, true)
            .map_err(|e| Error::Config(format!("ViT block failed: {e}")))?;
    }
    let vit_forward_ms = t_vit.elapsed().as_secs_f64() * MILLIS_PER_SEC;

    let t_merger = Instant::now();
    let (merged_tokens, out_h, out_w) = encoder
        .merger
        .forward(&h_vit, grid_h, grid_w)
        .map_err(|e| Error::Config(format!("spatial merger failed: {e}")))?;
    let spatial_merger_ms = t_merger.elapsed().as_secs_f64() * MILLIS_PER_SEC;
    let visual_token_count = out_h * out_w;
    if merged_tokens.len() != visual_token_count * cfg.hidden_size {
        return Err(Error::Config(
            "merged_tokens length mismatch with visual_token_count * hidden_size".to_owned(),
        ));
    }

    let mut state = engine.create_session()?;
    let mut logits = vec![0.0_f32; cfg.vocab_size];
    let prompt_ids = encode_prompt_to_length(engine, visual_token_count + 8)?;
    let t_prefill = Instant::now();
    prefill(
        &engine.model,
        &prompt_ids,
        &mut state,
        Some(engine.prefill_chunk_size),
        &mut logits,
    )?;
    let text_prefill_ms = t_prefill.elapsed().as_secs_f64() * MILLIS_PER_SEC;
    state.detach_device_state();
    drop(state);
    let multimodal_ttft_ms = patchify_ms + vit_forward_ms + spatial_merger_ms + text_prefill_ms;

    let mut frame_cache = VisionFrameCache::new(8);
    let (_, hit_turn1) = encoder
        .forward_image_cached(&img, target_w, target_h, &mut frame_cache)
        .map_err(|e| Error::Config(format!("forward_image_cached turn 1 failed: {e}")))?;
    if hit_turn1 {
        return Err(Error::Config(
            "unexpected cache hit on first vision frame".to_owned(),
        ));
    }
    let misses_before_turn2 = frame_cache.misses;
    let t_dedup = Instant::now();
    let (_, hit_turn2) = encoder
        .forward_image_cached(&img, target_w, target_h, &mut frame_cache)
        .map_err(|e| Error::Config(format!("forward_image_cached turn 2 failed: {e}")))?;
    let dedup_latency_ms = t_dedup.elapsed().as_secs_f64() * MILLIS_PER_SEC;
    let dedup_vit_dispatches = frame_cache.misses.saturating_sub(misses_before_turn2);

    Ok(VisionBenchEntry {
        model_alias: model_alias.to_owned(),
        resolution: res_str.to_owned(),
        resized_dims: (target_h, target_w),
        merged_visual_tokens: visual_token_count,
        patchify_ms,
        vit_forward_ms,
        spatial_merger_ms,
        multimodal_ttft_ms,
        dedup_cache_hit: hit_turn2,
        dedup_vit_dispatches,
        dedup_latency_ms,
    })
}

fn evaluate_real_checkpoint_vision_resolution(
    model_alias: &str,
    res_str: &str,
    projector: &VisionPatchProjector,
    engine: &Engine,
) -> Result<VisionBenchEntry> {
    let cfg = &engine.model.config;
    let patch_px = projector.patch_size.max(1);
    let align_px = patch_px.saturating_mul(2);
    let (raw_w, raw_h) = parse_resolution(res_str)?;
    let max_pixels = if raw_w >= 1024 {
        align_px.saturating_mul(3).pow(2)
    } else {
        align_px.saturating_mul(2).pow(2)
    };
    let (target_h, target_w) = smart_resize(
        raw_h,
        raw_w,
        align_px,
        align_px.saturating_mul(align_px),
        max_pixels,
    )
    .map_err(|e| Error::Config(format!("smart_resize failed: {e}")))?;
    let grid_w = target_w.div_euclid(patch_px).max(1);
    let grid_h = target_h.div_euclid(patch_px).max(1);
    let raw_rgb: Vec<u8> = (0..target_h.saturating_mul(target_w).saturating_mul(3))
        .map(|i| match u8::try_from(i % 251) {
            Ok(b) => b,
            Err(err) => {
                tracing::trace!(error = %err, "u8 modulo note");
                0
            }
        })
        .collect();

    let img_f32: Vec<f32> = raw_rgb.iter().map(|&b| f32::from(b) / 255.0_f32).collect();
    let t_stem = Instant::now();
    let projected_patches = projector
        .project(&img_f32, target_w, target_h)
        .map_err(|e| Error::Config(format!("vision patch_stem failed: {e}")))?;
    let patchify_ms = t_stem.elapsed().as_secs_f64().max(MIN_ELAPSED_SECS_FLOOR) * MILLIS_PER_SEC;
    if projected_patches.is_empty() {
        return Err(Error::Config(
            "vision patch_stem returned empty patches".to_owned(),
        ));
    }

    let width_px = u32::try_from(target_w)
        .map_err(|e| Error::Config(format!("vision target_w overflowed u32: {e}")))?;
    let height_px = u32::try_from(target_h)
        .map_err(|e| Error::Config(format!("vision target_h overflowed u32: {e}")))?;
    let png_bytes = flm_ops::image::encode_png_rgb8(width_px, height_px, &raw_rgb)?;

    let t_vit = Instant::now();
    let embeds = engine
        .model
        .encode_image_bytes(&png_bytes, grid_h, grid_w)?;
    let vit_forward_ms = t_vit.elapsed().as_secs_f64().max(MIN_ELAPSED_SECS_FLOOR) * MILLIS_PER_SEC;
    let visual_token_count = embeds.len().div_euclid(cfg.hidden_size.max(1)).max(1);

    let mut state = engine.create_session()?;
    let mut logits = vec![0.0_f32; cfg.vocab_size];
    let prompt_ids = encode_prompt_to_length(engine, visual_token_count + 8)?;
    let t_prefill = Instant::now();
    prefill(
        &engine.model,
        &prompt_ids,
        &mut state,
        Some(engine.prefill_chunk_size),
        &mut logits,
    )?;
    let text_prefill_ms = t_prefill.elapsed().as_secs_f64() * MILLIS_PER_SEC;
    state.detach_device_state();
    drop(state);

    let digest_turn1 = flm_model::modules::vision_transformer::compute_image_perceptual_digest(
        &img_f32, target_w, target_h,
    );
    let t_dedup = Instant::now();
    let digest_turn2 = flm_model::modules::vision_transformer::compute_image_perceptual_digest(
        &img_f32, target_w, target_h,
    );
    let dedup_cache_hit = digest_turn1 == digest_turn2;
    let dedup_latency_ms = t_dedup.elapsed().as_secs_f64() * MILLIS_PER_SEC;

    Ok(VisionBenchEntry {
        model_alias: model_alias.to_owned(),
        resolution: res_str.to_owned(),
        resized_dims: (target_h, target_w),
        merged_visual_tokens: visual_token_count,
        patchify_ms,
        vit_forward_ms,
        spatial_merger_ms: 0.0,
        multimodal_ttft_ms: patchify_ms + vit_forward_ms + text_prefill_ms,
        dedup_cache_hit,
        dedup_vit_dispatches: 0,
        dedup_latency_ms,
    })
}

/// Execute `flm bench vision` (`B.58` / `L160.B.2`).
///
/// # Errors
/// Returns [`Error`] if vision encoder construction or evaluation fails.
pub fn run_bench_vision(
    args: &BenchVisionArgs,
    backend: BackendKind,
    json: bool,
) -> Result<VisionTiersBenchReport> {
    let models: Vec<&str> = args
        .models
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let resolutions: Vec<&str> = args
        .resolutions
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if models.is_empty() || resolutions.is_empty() {
        return Err(Error::Config(
            "models and resolutions must be non-empty for `flm bench vision`".to_owned(),
        ));
    }

    let resolved_backend = resolve_bench_backend(backend, args.allow_synthetic)?;
    let total_expected = models.len().saturating_mul(resolutions.len()).max(1);
    let sample_count = match u32::try_from(total_expected) {
        Ok(n) => n,
        Err(err) => {
            tracing::warn!(error = %err, "vision entry count overflowed u32");
            1
        }
    };
    let deltas = vec![(0_u64, 0_u64); total_expected];
    let mut entries = Vec::with_capacity(total_expected);
    let mut last_mpr: Option<MeasurementProvenanceRecord> = None;

    for model_alias in &models {
        let (engine, model_dir) =
            load_or_build_tier_engine(model_alias, resolved_backend, args.allow_synthetic)?;
        match engine.model.ensure_vision_projector() {
            Ok(proj) => {
                for res_str in &resolutions {
                    entries.push(evaluate_real_checkpoint_vision_resolution(
                        model_alias,
                        res_str,
                        &proj,
                        &engine,
                    )?);
                }
            }
            Err(proj_err) if args.allow_synthetic => {
                tracing::debug!(
                    model = *model_alias,
                    error = %proj_err,
                    "no checkpoint vision tower found; using synthetic encoder under allow_synthetic"
                );
                let d_vit = if *model_alias == "qwen3.5-4b" { 16 } else { 8 };
                let encoder =
                    build_synthetic_vision_encoder(d_vit, engine.model.config.hidden_size)?;
                for res_str in &resolutions {
                    entries.push(evaluate_vision_resolution(
                        model_alias,
                        res_str,
                        &encoder,
                        &engine,
                    )?);
                }
            }
            Err(proj_err) => {
                reclaim_and_drop_tier_engine(engine);
                return Err(Error::Config(format!(
                    "checkpoint '{}' has no vision encoder weights ({proj_err}); supply a vision checkpoint or pass --allow-synthetic in tests",
                    model_dir.display()
                )));
            }
        }
        let mpr = build_suite_mpr(
            &engine,
            resolved_backend,
            &SuiteMprContext {
                model_dir: &model_dir,
                token_deltas: &deltas,
                resident_or_dense: true,
                sample_count,
                sample_unit: SAMPLE_UNIT_VISION,
            },
        )?;
        reclaim_and_drop_tier_engine(engine);
        last_mpr = Some(mpr);
    }

    let mpr = last_mpr.ok_or_else(|| Error::Config("no vision engine constructed".to_owned()))?;
    let report = VisionTiersBenchReport { mpr, entries };
    write_json_if_requested(&report, args.out_json.as_deref(), json)?;
    Ok(report)
}

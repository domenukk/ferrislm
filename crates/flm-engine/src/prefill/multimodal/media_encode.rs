//! Direct GPU and host media-slot encoding and dynamic grid resizing helpers (`Image`, `Audio`,
//! `Video`) for multimodal `PromptPlan` prefill (`L85.B.5`, `L180.E`, `L208.B`).

use std::{borrow::Cow, sync::Arc};

use flm_common::{Error, Result, Shape};
use flm_model::model::Model;
use flm_ops::tensor::GpuTensor;
use flm_tokenizer::plan::{MediaGrid, MediaKind, MediaSlot, PlanSegment, PromptPlan};

use crate::prefill::guards;

const RGB_CHANNELS: usize = 3;
const PIXEL_U8_NORM_SCALE: f32 = 1.0 / 255.0;
const AUDIO_CONV2_STRIDE: usize = 2;
const DEFAULT_AUDIO_HOP_LENGTH: usize = 160;
const DEFAULT_AUDIO_WINDOW_SIZE: usize = 400;
const MIN_PCM_SAMPLES_FOR_MEL: usize = 1600;

/// Compute a valid [`MediaGrid`] whose `token_count()` equals `actual_rows` exactly.
///
/// Preserves the existing grid when `prev.token_count() == actual_rows`, and chooses exact
/// 2D/1D dimensions otherwise so dynamic encoders (e.g., Gemma-4 `280` tokens, Qwen3.5 dynamic
/// `gh * gw`, or variable-duration audio) never drop, pad, or mismatch rows.
#[must_use]
pub fn resize_media_grid_to_rows(
    kind: MediaKind,
    prev: MediaGrid,
    actual_rows: usize,
) -> MediaGrid {
    if actual_rows == 0 {
        return MediaGrid::new(1, 1, 1);
    }
    if prev.token_count() == actual_rows {
        return prev;
    }
    let max_u16 = usize::from(u16::MAX);
    match u16::try_from(actual_rows) {
        Ok(rows_u16) => match kind {
            MediaKind::Audio => return MediaGrid::new(1, 1, rows_u16),
            MediaKind::Image => {
                let prev_h = usize::from(prev.h);
                if prev_h > 1 && actual_rows.is_multiple_of(prev_h) {
                    match u16::try_from(actual_rows.div_euclid(prev_h)) {
                        Ok(new_w) => return MediaGrid::new(1, prev.h, new_w),
                        Err(err) => {
                            tracing::trace!(error = %err, "resized image width exceeds u16");
                        }
                    }
                }
                let mut side = 1usize;
                while side
                    .saturating_add(1)
                    .saturating_mul(side.saturating_add(1))
                    <= actual_rows
                {
                    side = side.saturating_add(1);
                }
                if side.saturating_mul(side) == actual_rows {
                    match u16::try_from(side) {
                        Ok(side_u16) => return MediaGrid::new(1, side_u16, side_u16),
                        Err(err) => {
                            tracing::trace!(error = %err, "resized square image side exceeds u16");
                        }
                    }
                }
                return MediaGrid::new(1, 1, rows_u16);
            }
            MediaKind::Video => {
                let prev_t = usize::from(prev.t);
                if prev_t > 1 && actual_rows.is_multiple_of(prev_t) {
                    match u16::try_from(actual_rows.div_euclid(prev_t)) {
                        Ok(spatial) => return MediaGrid::new(prev.t, 1, spatial),
                        Err(err) => {
                            tracing::trace!(error = %err, "resized video spatial dim exceeds u16");
                        }
                    }
                }
                return MediaGrid::new(1, 1, rows_u16);
            }
        },
        Err(err) => {
            tracing::trace!(error = %err, actual_rows, "media rows exceed u16::MAX; factoring into 2D grid");
        }
    }
    // Large row count (> u16::MAX): find exact divisor pair (h, w) <= u16::MAX.
    let mut h = max_u16;
    while h > 1 {
        if actual_rows.is_multiple_of(h) {
            let w = actual_rows.div_euclid(h);
            match (u16::try_from(h), u16::try_from(w)) {
                (Ok(h_u16), Ok(w_u16)) => return MediaGrid::new(1, h_u16, w_u16),
                (Err(err), _) | (_, Err(err)) => {
                    tracing::trace!(error = %err, h, w, "factor pair exceeds u16");
                }
            }
        }
        h = h.saturating_sub(1);
    }
    MediaGrid::new(1, u16::MAX, 1)
}

/// Rebuild a [`PromptPlan`] so every `MediaSlot` and `PlanSegment::Media` matches the actual
/// encoded row counts `slot_row_counts`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `slot_row_counts.len() < plan.media().len()`, any slot has
/// `0` rows, or the resized plan fails validation.
pub fn rebuild_prompt_plan_with_actual_row_counts(
    plan: &PromptPlan,
    slot_row_counts: &[usize],
) -> Result<PromptPlan> {
    if slot_row_counts.len() < plan.media().len() {
        return Err(Error::InvalidShape(format!(
            "slot_row_counts len ({}) < plan.media() len ({})",
            slot_row_counts.len(),
            plan.media().len()
        )));
    }
    let mut needs_rebuild = false;
    for (slot, &actual_rows) in plan.media().iter().zip(slot_row_counts.iter()) {
        if actual_rows == 0 {
            return Err(Error::InvalidShape(format!(
                "Encoded media slot {:?} produced 0 rows",
                slot.kind
            )));
        }
        if slot.grid.token_count() != actual_rows {
            needs_rebuild = true;
        }
    }
    if !needs_rebuild {
        return Ok(plan.clone());
    }

    let updated_media: Vec<MediaSlot> = plan
        .media()
        .iter()
        .zip(slot_row_counts.iter())
        .map(|(slot, &actual_rows)| {
            let mut next = slot.clone();
            next.grid = resize_media_grid_to_rows(slot.kind, slot.grid, actual_rows);
            next
        })
        .collect();

    let updated_segments: Vec<PlanSegment> = plan
        .segments()
        .iter()
        .cloned()
        .map(|seg| match seg {
            PlanSegment::Media { slot, kind, grid } => {
                let next_grid = updated_media.get(slot.as_usize()).map_or(grid, |s| s.grid);
                PlanSegment::Media {
                    slot,
                    kind,
                    grid: next_grid,
                }
            }
            other => other,
        })
        .collect();

    let mut rebuilt = PromptPlan::new(
        plan.ids().to_vec(),
        updated_segments,
        updated_media,
        plan.positions().clone(),
    );
    rebuilt.recompute_positions();
    rebuilt.validate()?;
    Ok(rebuilt)
}

/// Infer natural audio token count proportional to decoded 16 kHz PCM duration so variable-length
/// WAV/PCM inputs never fail against a hardcoded placeholder token count.
fn resolve_audio_target_tokens(raw_bytes: &[u8], fallback_tokens: usize) -> usize {
    match flm_model::modules::audio::decode_audio_to_16khz_mono_f32(raw_bytes) {
        Ok(samples) => {
            if samples.len() < MIN_PCM_SAMPLES_FOR_MEL {
                return fallback_tokens.max(1);
            }
            let mel_frames = samples
                .len()
                .saturating_sub(DEFAULT_AUDIO_WINDOW_SIZE)
                .div_euclid(DEFAULT_AUDIO_HOP_LENGTH)
                .saturating_add(1);
            mel_frames.div_euclid(AUDIO_CONV2_STRIDE).max(1)
        }
        Err(err) => {
            tracing::trace!(error = %err, "using slot grid token_count for non-PCM audio payload");
            fallback_tokens.max(1)
        }
    }
}

/// Encode a [`MediaSlot`] (`Image`, `Audio`, or `Video`) into continuous embeddings.
///
/// # Errors
/// Returns [`Error`] if the slot grid dimensions are invalid or encoder projection fails.
pub fn encode_media_slot_embeddings(model: &Model, slot: &MediaSlot) -> Result<Vec<f32>> {
    let raw_bytes = slot.resolve_payload_bytes().ok_or_else(|| {
        Error::Config(format!(
            "media slot {:?} has no payload bytes loaded",
            slot.kind
        ))
    })?;
    match slot.kind {
        MediaKind::Image => model.encode_image_bytes(
            &raw_bytes,
            usize::from(slot.grid.h),
            usize::from(slot.grid.w),
        ),
        MediaKind::Audio => model.encode_audio_bytes(&raw_bytes, slot.grid.token_count()),
        MediaKind::Video => model.encode_video_bytes(
            &raw_bytes,
            usize::from(slot.grid.t),
            usize::from(slot.grid.h),
            usize::from(slot.grid.w),
        ),
    }
}

fn encode_media_slot_dynamic_embeddings(model: &Model, slot: &MediaSlot) -> Result<Vec<f32>> {
    let raw_bytes = slot.resolve_payload_bytes().ok_or_else(|| {
        Error::Config(format!(
            "media slot {:?} has no payload bytes loaded",
            slot.kind
        ))
    })?;
    match slot.kind {
        MediaKind::Image => {
            // Native dynamic vision towers (`Gemma-4`, `Qwen3.5-VL`, `LFM3-VL`, `d1-Omni mmproj`)
            // pick authentic aspect-preserving dimensions when hinted with `(0, 0)` instead of
            // distorting images to 1D `(1, 280)` or fixed `(16, 16)` placeholder grids (`P0-2`).
            let has_native_vision = model.ensure_native_vision_encoder()?.is_some();
            let is_auto_or_1d_grid = slot.grid.h <= 1
                || slot.grid.w <= 1
                || (slot.grid.t == 1 && slot.grid.h == 16 && slot.grid.w == 16);
            if has_native_vision && is_auto_or_1d_grid {
                model.encode_image_bytes(&raw_bytes, 0, 0)
            } else {
                model.encode_image_bytes(
                    &raw_bytes,
                    usize::from(slot.grid.h),
                    usize::from(slot.grid.w),
                )
            }
        }
        MediaKind::Audio => {
            // Pass `0` for native audio towers (`Gemma-4` 25 Hz USM Conformer, `LFM3-Audio` 12.5 Hz)
            // so they emit their natural un-stretched frame count rather than nearest-neighbor
            // stretching to Whisper's 50 Hz rate (`P0-4`).
            if model.ensure_native_audio_encoder()?.is_some() {
                model.encode_audio_bytes(&raw_bytes, 0)
            } else {
                let target_tokens =
                    resolve_audio_target_tokens(&raw_bytes, slot.grid.token_count());
                model.encode_audio_bytes(&raw_bytes, target_tokens)
            }
        }
        MediaKind::Video => model.encode_video_bytes(
            &raw_bytes,
            usize::from(slot.grid.t),
            usize::from(slot.grid.h),
            usize::from(slot.grid.w),
        ),
    }
}

/// Encode any missing media slots ONCE and dynamically resize `plan`'s media grids whenever
/// `actual_rows = embeddings.len() / hidden_dim` differs from `slot.grid.token_count()`.
///
/// # Errors
/// Returns [`Error`] if encoding fails, embedding lengths are not multiples of `hidden_dim`,
/// or rebuilt plan validation fails.
pub fn resolve_dynamic_media_plan_and_embeddings<'a>(
    model: &Model,
    plan: &'a PromptPlan,
    provided_media: &[&[f32]],
) -> Result<(Cow<'a, PromptPlan>, Vec<Vec<f32>>)> {
    if plan.media().is_empty() {
        return Ok((Cow::Borrowed(plan), Vec::new()));
    }
    let hidden_dim = model.config.hidden_size;
    if hidden_dim == 0 {
        return Err(Error::InvalidShape(
            "Model hidden_size must be non-zero for multimodal prefill".to_owned(),
        ));
    }

    let mut owned_embeddings: Vec<Vec<f32>> = Vec::new();
    let mut row_counts = Vec::with_capacity(plan.media().len());

    if provided_media.is_empty() {
        owned_embeddings.reserve(plan.media().len());
        for slot in plan.media() {
            let emb = encode_media_slot_dynamic_embeddings(model, slot)?;
            if emb.is_empty() || !emb.len().is_multiple_of(hidden_dim) {
                return Err(Error::InvalidShape(format!(
                    "Encoded {:?} media embeddings len ({}) not a positive multiple of hidden_size ({hidden_dim})",
                    slot.kind,
                    emb.len()
                )));
            }
            row_counts.push(emb.len().div_euclid(hidden_dim));
            owned_embeddings.push(emb);
        }
    } else {
        if provided_media.len() < plan.media().len() {
            return Err(Error::InvalidShape(format!(
                "provided media_embeddings count ({}) < plan.media() count ({})",
                provided_media.len(),
                plan.media().len()
            )));
        }
        for (idx, (slot, &slice)) in plan.media().iter().zip(provided_media.iter()).enumerate() {
            if slice.is_empty() || !slice.len().is_multiple_of(hidden_dim) {
                return Err(Error::InvalidShape(format!(
                    "media_embeddings[{idx}] ({:?}) len ({}) not a positive multiple of hidden_size ({hidden_dim})",
                    slot.kind,
                    slice.len()
                )));
            }
            row_counts.push(slice.len().div_euclid(hidden_dim));
        }
    }

    let needs_resize = plan
        .media()
        .iter()
        .zip(row_counts.iter())
        .any(|(slot, &rows)| slot.grid.token_count() != rows);
    let effective_plan = if needs_resize {
        Cow::Owned(rebuild_prompt_plan_with_actual_row_counts(
            plan,
            &row_counts,
        )?)
    } else {
        Cow::Borrowed(plan)
    };
    Ok((effective_plan, owned_embeddings))
}

/// Encode any missing GPU media tensors ONCE and dynamically resize `plan`'s media grids when
/// the encoded tensor row count differs from `slot.grid.token_count()`.
///
/// # Errors
/// Returns [`Error`] if encoding, GPU upload, or plan resizing fails.
pub(super) fn resolve_dynamic_media_plan_and_gpu_tensors<'a>(
    model: &Model,
    plan: &'a PromptPlan,
    provided_tensors: &[&GpuTensor],
) -> Result<(Cow<'a, PromptPlan>, Vec<GpuTensor>)> {
    if plan.media().is_empty() {
        return Ok((Cow::Borrowed(plan), Vec::new()));
    }
    let hidden_dim = model.config.hidden_size;
    if hidden_dim == 0 {
        return Err(Error::InvalidShape(
            "Model hidden_size must be non-zero for GPU multimodal prefill".to_owned(),
        ));
    }
    let mut owned_tensors: Vec<GpuTensor> = Vec::new();
    let mut row_counts = Vec::with_capacity(plan.media().len());

    if provided_tensors.is_empty() {
        owned_tensors.reserve(plan.media().len());
        for slot in plan.media() {
            let tensor = encode_media_slot_gpu_tensor(model, slot)?;
            let numel = tensor.numel();
            if numel == 0 || !numel.is_multiple_of(hidden_dim) {
                return Err(Error::InvalidShape(format!(
                    "Encoded GPU {:?} tensor numel ({numel}) not a positive multiple of hidden_size ({hidden_dim})",
                    slot.kind
                )));
            }
            row_counts.push(numel.div_euclid(hidden_dim));
            owned_tensors.push(tensor);
        }
    } else {
        if provided_tensors.len() < plan.media().len() {
            return Err(Error::InvalidShape(format!(
                "provided GPU media_tensors count ({}) < plan.media() count ({})",
                provided_tensors.len(),
                plan.media().len()
            )));
        }
        for (idx, (slot, &tensor)) in plan.media().iter().zip(provided_tensors.iter()).enumerate() {
            let numel = tensor.numel();
            if numel == 0 || !numel.is_multiple_of(hidden_dim) {
                return Err(Error::InvalidShape(format!(
                    "GPU media_tensors[{idx}] ({:?}) numel ({numel}) not a positive multiple of hidden_size ({hidden_dim})",
                    slot.kind
                )));
            }
            row_counts.push(numel.div_euclid(hidden_dim));
        }
    }

    let needs_resize = plan
        .media()
        .iter()
        .zip(row_counts.iter())
        .any(|(slot, &rows)| slot.grid.token_count() != rows);
    let effective_plan = if needs_resize {
        Cow::Owned(rebuild_prompt_plan_with_actual_row_counts(
            plan,
            &row_counts,
        )?)
    } else {
        Cow::Borrowed(plan)
    };
    Ok((effective_plan, owned_tensors))
}

fn resample_rgb_nearest(
    src: &[f32],
    sw: usize,
    sh: usize,
    target_w: usize,
    target_h: usize,
) -> Vec<f32> {
    if sw == target_w && sh == target_h && src.len() == target_w * target_h * RGB_CHANNELS {
        return src.to_vec();
    }
    let mut dst = vec![0.0_f32; target_w * target_h * RGB_CHANNELS];
    if sw == 0 || sh == 0 || src.is_empty() {
        return dst;
    }
    for y in 0..target_h {
        let Some(sy) = (y * sh).checked_div(target_h.max(1)) else {
            continue;
        };
        for x in 0..target_w {
            let Some(sx) = (x * sw).checked_div(target_w.max(1)) else {
                continue;
            };
            let src_idx = (sy * sw + sx) * RGB_CHANNELS;
            let dst_idx = (y * target_w + x) * RGB_CHANNELS;
            if let (Some(s_px), Some(d_px)) = (
                src.get(src_idx..src_idx + RGB_CHANNELS),
                dst.get_mut(dst_idx..dst_idx + RGB_CHANNELS),
            ) {
                d_px.copy_from_slice(s_px);
            }
        }
    }
    dst
}

/// Encode a [`MediaSlot`] directly into a GPU-resident [`GpuTensor`].
///
/// Keeps `ViT` / `AudioEncoder` outputs on device without host readback when dimensions align (`L180.E`).
///
/// # Errors
/// Returns [`Error`] if media decoding, encoder dispatch, or tensor allocation fails.
pub fn encode_media_slot_gpu_tensor(model: &Model, slot: &MediaSlot) -> Result<GpuTensor> {
    let hidden_dim = model.config.hidden_size;
    let target_rows = slot.grid.token_count();
    let is_cpu = guards::is_cpu_device(model);

    if !is_cpu {
        match try_encode_media_slot_direct_gpu(model, slot, target_rows, hidden_dim) {
            Ok(Some(tensor)) => return Ok(tensor),
            Ok(None) => {}
            Err(err) => {
                tracing::debug!(error = %err, "Direct GPU media slot encode fell back to host upload");
            }
        }
    }

    let encoded = encode_media_slot_dynamic_embeddings(model, slot)?;
    let rows = match encoded.len().checked_div(hidden_dim.max(1)) {
        Some(n) => n.max(1),
        None => 1,
    };
    GpuTensor::from_f32(
        Arc::clone(&model.context),
        Shape::from([rows, hidden_dim]),
        &encoded,
    )
}

fn try_encode_media_slot_direct_gpu(
    model: &Model,
    slot: &MediaSlot,
    target_rows: usize,
    hidden_dim: usize,
) -> Result<Option<GpuTensor>> {
    if slot.kind == MediaKind::Image {
        if model.ensure_native_vision_encoder()?.is_some() {
            return Ok(None);
        }
        let Some(raw_bytes) = slot.resolve_payload_bytes() else {
            return Ok(None);
        };
        let projector = model.ensure_vision_projector()?;
        let kernels = model.ensure_kernels()?;
        let grid_h = usize::from(slot.grid.h);
        let grid_w = usize::from(slot.grid.w);
        if grid_h == 0 || grid_w == 0 {
            return Ok(None);
        }
        let patch_size = projector.patch_size;
        let target_w = grid_w.saturating_mul(patch_size);
        let target_h = grid_h.saturating_mul(patch_size);
        let decoded = flm_ops::image::decode_image_rgb8(&raw_bytes)?;
        let rgb_f32: Vec<f32> = decoded
            .data
            .iter()
            .map(|&b| (f32::from(b) * PIXEL_U8_NORM_SCALE) * 2.0 - 1.0)
            .collect();
        let canvas = resample_rgb_nearest(
            &rgb_f32,
            decoded.width as usize,
            decoded.height as usize,
            target_w,
            target_h,
        );
        let target_max = target_w.max(target_h);
        let (padded, pw, ph) = projector
            .resize_and_pad(&canvas, target_w, target_h, target_max)
            .map_err(|e| Error::Config(format!("resize_and_pad failed: {e}")))?;
        let exact_rgb = resample_rgb_nearest(&padded, pw, ph, target_w, target_h);
        let tensor = flm_model::modules::vision_transformer::encode_rgb_tensor_with_registry(
            &projector,
            kernels.as_ref(),
            &exact_rgb,
            target_w,
            target_h,
        )?;
        if tensor.numel() == target_rows.saturating_mul(hidden_dim) {
            return Ok(Some(tensor));
        }
        return Ok(None);
    }
    if slot.kind == MediaKind::Audio {
        if model.ensure_native_audio_encoder()?.is_some() {
            return Ok(None);
        }
        let Some(raw_bytes) = slot.resolve_payload_bytes() else {
            return Ok(None);
        };
        let audio_encoder = model.ensure_audio_encoder()?;
        let frontend = model.ensure_audio_mel_frontend()?;
        let kernels = model.ensure_kernels()?;
        let samples = flm_model::modules::audio::decode_audio_to_16khz_mono_f32(&raw_bytes)
            .map_err(|e| Error::Config(format!("audio decode failed: {e}")))?;
        if samples.len() < MIN_PCM_SAMPLES_FOR_MEL {
            return Ok(None);
        }
        let mel = frontend
            .process_gpu(kernels.as_ref(), &samples)
            .map_err(|e| Error::Config(format!("mel frontend failed: {e}")))?;
        let Some(num_mel_frames) = mel.len().checked_div(frontend.n_mels) else {
            return Ok(None);
        };
        let (Some(tensor), tok_count) = flm_model::modules::audio::encode_mel_tensor_with_registry(
            &audio_encoder,
            kernels.as_ref(),
            &mel,
            num_mel_frames,
        )?
        else {
            return Ok(None);
        };
        if tok_count > 0 && tensor.numel() == tok_count.saturating_mul(hidden_dim) {
            return Ok(Some(tensor));
        }
    }
    Ok(None)
}

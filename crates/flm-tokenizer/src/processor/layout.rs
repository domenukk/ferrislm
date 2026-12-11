//! Per-family placeholder layout algorithms for `PromptPlan` (`docs/design/multimodal_tokenizer.md` §4.3).

use flm_common::{Error, Result};

use super::types::MediaProcessorKind;
use crate::plan::{MediaGrid, MediaKind, MediaSlot, MediaSource, PromptPlan};

/// Qwen2-VL / Qwen2.5-VL vision start token ID (`<|vision_start|>`).
pub const QWEN_VISION_START: u32 = 151_652;
/// Qwen2-VL / Qwen2.5-VL vision end token ID (`<|vision_end|>`).
pub const QWEN_VISION_END: u32 = 151_653;
/// Qwen2-VL / Qwen2.5-VL image patch placeholder token ID (`<|image_pad|>`).
pub const QWEN_IMAGE_PAD: u32 = 151_655;
/// Qwen2-VL / Qwen2.5-VL video patch placeholder token ID (`<|video_pad|>`).
pub const QWEN_VIDEO_PAD: u32 = 151_656;

/// Gemma-3 newline token ID (`\n`).
pub const GEMMA_NEWLINE: u32 = 108;
/// Gemma-3 begin-of-image token ID (`<start_of_image>`).
pub const GEMMA_BOI_ID: u32 = 255_999;
/// Gemma-3 end-of-image token ID (`<end_of_image>`).
pub const GEMMA_EOI_ID: u32 = 262_144;
/// Gemma-3 visual soft token placeholder ID (`<image_soft_token>`).
pub const GEMMA_IMAGE_SOFT_ID: u32 = 262_145;

/// Pixtral image patch token ID (`[IMG]`).
pub const PIXTRAL_IMG_ID: u32 = 10;
/// Pixtral 2D row break token ID (`[IMG_BREAK]`).
pub const PIXTRAL_IMG_BREAK_ID: u32 = 12;
/// Pixtral image end token ID (`[IMG_END]`).
pub const PIXTRAL_IMG_END_ID: u32 = 13;

/// `LLaVA` generic image token ID (`<image>`).
pub const LLAVA_IMAGE_TOKEN_ID: u32 = 32_000;

/// Qwen-Audio / Omni audio start marker (`<|audio_bos|>`).
pub const AUDIO_BOS_ID: u32 = 151_647;
/// Qwen-Audio / Omni audio frame placeholder (`<|audio_pad|>`).
pub const AUDIO_PAD_ID: u32 = 151_646;
/// Qwen-Audio / Omni audio end marker (`<|audio_eos|>`).
pub const AUDIO_EOS_ID: u32 = 151_648;
/// Error message returned when media grid token count overflows u32.
const ERROR_GRID_OVERFLOW: &str = "media grid token count exceeds u32 capacity";

/// Resolved token IDs configuring per-family prompt placeholder expansion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FamilyLayoutTokens {
    /// Start marker token ID (e.g. `<|vision_start|>`, `<start_of_image>`).
    pub vision_start_id: u32,
    /// End marker token ID (e.g. `<|vision_end|>`, `<end_of_image>`, `[IMG_END]`).
    pub vision_end_id: u32,
    /// Image placeholder token ID (e.g. `<|image_pad|>`, `<image_soft_token>`, `[IMG]`).
    pub image_pad_id: u32,
    /// Video placeholder token ID.
    pub video_pad_id: u32,
    /// Optional row break token ID (`[IMG_BREAK]`).
    pub row_break_id: Option<u32>,
    /// Newline boundary token IDs (e.g. `\n\n` for Gemma-3).
    pub newline_ids: Vec<u32>,
}

impl FamilyLayoutTokens {
    /// Return the canonical default special token IDs for a given architecture family.
    #[must_use]
    pub fn default_for(kind: MediaProcessorKind) -> Self {
        match kind {
            MediaProcessorKind::Qwen2Vl | MediaProcessorKind::Qwen25Vl => Self {
                vision_start_id: QWEN_VISION_START,
                vision_end_id: QWEN_VISION_END,
                image_pad_id: QWEN_IMAGE_PAD,
                video_pad_id: QWEN_VIDEO_PAD,
                row_break_id: None,
                newline_ids: Vec::new(),
            },
            MediaProcessorKind::Gemma3 => Self {
                vision_start_id: GEMMA_BOI_ID,
                vision_end_id: GEMMA_EOI_ID,
                image_pad_id: GEMMA_IMAGE_SOFT_ID,
                video_pad_id: GEMMA_IMAGE_SOFT_ID,
                row_break_id: None,
                newline_ids: vec![GEMMA_NEWLINE, GEMMA_NEWLINE],
            },
            MediaProcessorKind::Pixtral => Self {
                vision_start_id: 0,
                vision_end_id: PIXTRAL_IMG_END_ID,
                image_pad_id: PIXTRAL_IMG_ID,
                video_pad_id: PIXTRAL_IMG_ID,
                row_break_id: Some(PIXTRAL_IMG_BREAK_ID),
                newline_ids: Vec::new(),
            },
            MediaProcessorKind::Llava
            | MediaProcessorKind::LlavaNext
            | MediaProcessorKind::Idefics3 => Self {
                vision_start_id: 0,
                vision_end_id: 0,
                image_pad_id: LLAVA_IMAGE_TOKEN_ID,
                video_pad_id: LLAVA_IMAGE_TOKEN_ID,
                row_break_id: None,
                newline_ids: Vec::new(),
            },
            MediaProcessorKind::WhisperAudio => Self {
                vision_start_id: AUDIO_BOS_ID,
                vision_end_id: AUDIO_EOS_ID,
                image_pad_id: AUDIO_PAD_ID,
                video_pad_id: AUDIO_PAD_ID,
                row_break_id: None,
                newline_ids: Vec::new(),
            },
        }
    }
}

/// Emit per-family placeholder tokens and media segments into `plan` (`docs/design/multimodal_tokenizer.md` §4.3).
///
/// - Qwen2.5-VL emits `<|vision_start|>` + `(grid_t * grid_h * grid_w)` image pad tokens + `<|vision_end|>`.
/// - Gemma-3 emits `\n\n<start_of_image>` + 256 soft tokens + `<end_of_image>\n\n` per crop view.
/// - Pixtral emits `[IMG_BREAK]` per row and `[IMG_END]`.
///
/// # Errors
/// Returns [`Error::Config`] if `grid` has zero dimensions.
pub fn layout(kind: MediaProcessorKind, grid: MediaGrid, plan: &mut PromptPlan) -> Result<()> {
    let tokens = FamilyLayoutTokens::default_for(kind);
    layout_with_tokens(kind, grid, &tokens, plan)
}

/// Emit placeholder tokens and media segments into `plan` for a specific `MediaKind`.
///
/// # Errors
/// Returns [`Error::Config`] if `grid` has zero dimensions.
pub fn layout_media(
    kind: MediaProcessorKind,
    media_kind: MediaKind,
    grid: MediaGrid,
    plan: &mut PromptPlan,
) -> Result<()> {
    let tokens = FamilyLayoutTokens::default_for(kind);
    layout_media_with_tokens(kind, media_kind, grid, &tokens, plan)
}

/// Emit placeholder tokens and media segments into `plan` using custom special token IDs.
///
/// Infers [`MediaKind::Video`] if `grid.t > 1`, otherwise [`MediaKind::Image`].
///
/// # Errors
/// Returns [`Error::Config`] if `grid` has zero dimensions.
pub fn layout_with_tokens(
    kind: MediaProcessorKind,
    grid: MediaGrid,
    tokens: &FamilyLayoutTokens,
    plan: &mut PromptPlan,
) -> Result<()> {
    let media_kind = if grid.t > 1 {
        MediaKind::Video
    } else {
        MediaKind::Image
    };
    layout_media_with_tokens(kind, media_kind, grid, tokens, plan)
}

/// Emit placeholder tokens and media segments into `plan` for a specific `MediaKind` using custom special tokens.
///
/// # Errors
/// Returns [`Error::Config`] if `grid` has zero dimensions.
pub fn layout_media_with_tokens(
    kind: MediaProcessorKind,
    media_kind: MediaKind,
    grid: MediaGrid,
    tokens: &FamilyLayoutTokens,
    plan: &mut PromptPlan,
) -> Result<()> {
    if grid.is_empty() {
        return Err(Error::Config(
            "Cannot emit layout for empty media grid".to_owned(),
        ));
    }

    match kind {
        MediaProcessorKind::Qwen2Vl | MediaProcessorKind::Qwen25Vl => {
            let pad_id = match media_kind {
                MediaKind::Video => tokens.video_pad_id,
                MediaKind::Image | MediaKind::Audio => tokens.image_pad_id,
            };
            let slot = MediaSlot::new(
                [0u8; 32],
                media_kind,
                grid,
                MediaSource::StoreRef([0u8; 32]),
            )
            .with_placeholder_id(pad_id);
            let slot_id = plan.add_media_slot(slot);

            plan.push_token(tokens.vision_start_id);
            plan.push_media_segment(slot_id, media_kind, grid);
            plan.push_token(tokens.vision_end_id);
            plan.recompute_positions();
        }
        MediaProcessorKind::Gemma3 => {
            let views = grid.t;
            let crop_grid = MediaGrid::new(1, grid.h, grid.w);

            for _view in 0..views {
                let slot = MediaSlot::new(
                    [0u8; 32],
                    MediaKind::Image,
                    crop_grid,
                    MediaSource::StoreRef([0u8; 32]),
                )
                .with_placeholder_id(tokens.image_pad_id);
                let slot_id = plan.add_media_slot(slot);

                if !tokens.newline_ids.is_empty() {
                    plan.push_tokens(&tokens.newline_ids);
                }
                plan.push_token(tokens.vision_start_id);
                plan.push_media_segment(slot_id, MediaKind::Image, crop_grid);
                plan.push_token(tokens.vision_end_id);
                if !tokens.newline_ids.is_empty() {
                    plan.push_tokens(&tokens.newline_ids);
                }
            }
            plan.recompute_positions();
        }
        MediaProcessorKind::Pixtral => {
            let cols = u32::from(grid.w);
            for _r in 0..grid.h {
                plan.push_repeat(tokens.image_pad_id, cols);
                if let Some(brk) = tokens.row_break_id {
                    plan.push_token(brk);
                }
            }
            plan.push_token(tokens.vision_end_id);
            plan.recompute_positions();
        }
        MediaProcessorKind::Llava
        | MediaProcessorKind::LlavaNext
        | MediaProcessorKind::Idefics3 => {
            let pad_id = match media_kind {
                MediaKind::Video => tokens.video_pad_id,
                MediaKind::Image | MediaKind::Audio => tokens.image_pad_id,
            };
            let total = u32::try_from(grid.token_count())
                .map_err(|err| Error::Config(format!("{ERROR_GRID_OVERFLOW}: {err}")))?;
            plan.push_repeat(pad_id, total);
            plan.recompute_positions();
        }
        MediaProcessorKind::WhisperAudio => {
            plan.push_token(tokens.vision_start_id);
            let total = u32::try_from(grid.token_count())
                .map_err(|err| Error::Config(format!("{ERROR_GRID_OVERFLOW}: {err}")))?;
            plan.push_repeat(tokens.image_pad_id, total);
            plan.push_token(tokens.vision_end_id);
            plan.recompute_positions();
        }
    }

    Ok(())
}

/// Emit video placeholder tokens as run-length `Repeat` segments into `plan` (`docs/design/multimodal_tokenizer.md` §4.3).
///
/// Emits `<|vision_start|>`, `Repeat { id: video_pad_id, count: grid.token_count }`, `<|vision_end|>`.
///
/// # Errors
/// Returns [`Error::Config`] if `grid` has zero dimensions.
pub fn layout_video_repeat(
    kind: MediaProcessorKind,
    grid: MediaGrid,
    plan: &mut PromptPlan,
) -> Result<()> {
    let tokens = FamilyLayoutTokens::default_for(kind);
    layout_video_repeat_with_tokens(kind, grid, &tokens, plan)
}

/// Emit video placeholder tokens as run-length `Repeat` segments into `plan` using custom special tokens.
///
/// # Errors
/// Returns [`Error::Config`] if `grid` has zero dimensions.
pub fn layout_video_repeat_with_tokens(
    kind: MediaProcessorKind,
    grid: MediaGrid,
    tokens: &FamilyLayoutTokens,
    plan: &mut PromptPlan,
) -> Result<()> {
    layout_repeat_with_tokens(kind, MediaKind::Video, grid, tokens, plan)
}

/// Emit per-family placeholder tokens as run-length `Repeat` segments into `plan` without registering `MediaSlot`s.
///
/// # Errors
/// Returns [`Error::Config`] if `grid` has zero dimensions.
pub fn layout_repeat(
    kind: MediaProcessorKind,
    media_kind: MediaKind,
    grid: MediaGrid,
    plan: &mut PromptPlan,
) -> Result<()> {
    let tokens = FamilyLayoutTokens::default_for(kind);
    layout_repeat_with_tokens(kind, media_kind, grid, &tokens, plan)
}

/// Emit per-family placeholder tokens as run-length `Repeat` segments into `plan` using custom special tokens.
///
/// # Errors
/// Returns [`Error::Config`] if `grid` has zero dimensions.
pub fn layout_repeat_with_tokens(
    kind: MediaProcessorKind,
    media_kind: MediaKind,
    grid: MediaGrid,
    tokens: &FamilyLayoutTokens,
    plan: &mut PromptPlan,
) -> Result<()> {
    if grid.is_empty() {
        return Err(Error::Config(
            "Cannot emit layout for empty media grid".to_owned(),
        ));
    }

    match kind {
        MediaProcessorKind::Qwen2Vl | MediaProcessorKind::Qwen25Vl => {
            let pad_id = match media_kind {
                MediaKind::Video => tokens.video_pad_id,
                MediaKind::Image | MediaKind::Audio => tokens.image_pad_id,
            };
            let total = u32::try_from(grid.token_count())
                .map_err(|err| Error::Config(format!("{ERROR_GRID_OVERFLOW}: {err}")))?;

            plan.push_token(tokens.vision_start_id);
            plan.push_repeat(pad_id, total);
            plan.push_token(tokens.vision_end_id);
            plan.recompute_positions();
        }
        MediaProcessorKind::Gemma3 => {
            let views = grid.t;
            let crop_tokens = u32::from(grid.h).saturating_mul(u32::from(grid.w));

            for _view in 0..views {
                if !tokens.newline_ids.is_empty() {
                    plan.push_tokens(&tokens.newline_ids);
                }
                plan.push_token(tokens.vision_start_id);
                plan.push_repeat(tokens.image_pad_id, crop_tokens);
                plan.push_token(tokens.vision_end_id);
                if !tokens.newline_ids.is_empty() {
                    plan.push_tokens(&tokens.newline_ids);
                }
            }
            plan.recompute_positions();
        }
        MediaProcessorKind::Pixtral => {
            let cols = u32::from(grid.w);
            for _r in 0..grid.h {
                plan.push_repeat(tokens.image_pad_id, cols);
                if let Some(brk) = tokens.row_break_id {
                    plan.push_token(brk);
                }
            }
            plan.push_token(tokens.vision_end_id);
            plan.recompute_positions();
        }
        MediaProcessorKind::Llava
        | MediaProcessorKind::LlavaNext
        | MediaProcessorKind::Idefics3 => {
            let pad_id = match media_kind {
                MediaKind::Video => tokens.video_pad_id,
                MediaKind::Image | MediaKind::Audio => tokens.image_pad_id,
            };
            let total = u32::try_from(grid.token_count())
                .map_err(|err| Error::Config(format!("{ERROR_GRID_OVERFLOW}: {err}")))?;
            plan.push_repeat(pad_id, total);
            plan.recompute_positions();
        }
        MediaProcessorKind::WhisperAudio => {
            plan.push_token(tokens.vision_start_id);
            let total = u32::try_from(grid.token_count())
                .map_err(|err| Error::Config(format!("{ERROR_GRID_OVERFLOW}: {err}")))?;
            plan.push_repeat(tokens.image_pad_id, total);
            plan.push_token(tokens.vision_end_id);
            plan.recompute_positions();
        }
    }

    Ok(())
}

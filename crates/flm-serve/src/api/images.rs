//! `OpenAI`-compatible image generation and editing REST endpoints
//! (`POST /v1/images/generations`, `POST /v1/images/edits`) (`Track L207.D`).
//!
//! Uses a mounted [`flm_model::vision::ImageGeneratorBackend`] on [`AppState`] and fails closed
//! with HTTP `503` (`image_model_not_loaded`) when no image generator weights are loaded.

#![forbid(unsafe_code)]

use std::{
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use axum::{
    Json,
    extract::State,
    http::{self, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use base64::Engine as _;
use flm_model::vision::{ImageEditRequest, ImageGenRequest};
use serde::{Deserialize, Serialize};

use crate::{
    api::audio::find_subslice,
    error::{ApiError, ErrorDetails, ErrorResponse},
    state::AppState,
};

const DEFAULT_IMAGE_WIDTH: u32 = 256;
const DEFAULT_IMAGE_HEIGHT: u32 = 256;
const MIN_IMAGE_DIM: u32 = 16;
/// Maximum generated or edited image side length in pixels (`1024`).
pub const MAX_IMAGE_GEN_DIM: u32 = 1_024;
const DEFAULT_IMAGE_COUNT: usize = 1;
/// Maximum number of images per `/v1/images/*` request (`4`).
pub const MAX_IMAGE_GEN_COUNT: usize = 4;
const MIN_STEPS: usize = 1;
/// Maximum flow-matching ODE steps per `/v1/images/*` request (`50`).
pub const MAX_IMAGE_GEN_STEPS: usize = 50;
/// Maximum combined pixel-step workload (`width * height * n * steps <= 64_000_000`).
pub const MAX_IMAGE_GEN_PIXEL_STEPS: u64 = 64_000_000;
/// Maximum raw HTTP body length accepted by `/v1/images/edits` before base64/multipart decoding (`16 MiB`).
pub const MAX_IMAGE_EDIT_BODY_BYTES: usize = 16 * 1024 * 1024;
const PNG_DATA_URI_PREFIX: &str = "data:image/png;base64,";
const ERROR_TYPE_SERVICE_UNAVAILABLE: &str = "service_unavailable";
const ERROR_CODE_IMAGE_MODEL_NOT_LOADED: &str = "image_model_not_loaded";
const ERROR_CODE_INVALID_IMAGE_INPUT: &str = "invalid_image_input";
const ERROR_CODE_IMAGE_WORK_LIMIT_EXCEEDED: &str = "image_work_limit_exceeded";
const CONTENT_TYPE_MULTIPART: &str = "multipart/form-data";
const PART_NAME_IMAGE: &str = "name=\"image\"";
const PART_NAME_PROMPT: &str = "name=\"prompt\"";
const PART_NAME_MODEL: &str = "name=\"model\"";
const PART_NAME_SIZE: &str = "name=\"size\"";
const PART_NAME_N: &str = "name=\"n\"";
const PART_NAME_RESPONSE_FORMAT: &str = "name=\"response_format\"";
const PART_NAME_STEPS: &str = "name=\"steps\"";
const PART_NAME_GUIDANCE_SCALE: &str = "name=\"guidance_scale\"";
const PART_NAME_SEED: &str = "name=\"seed\"";
const PART_NAME_STRENGTH: &str = "name=\"strength\"";

/// Response encoding format for `/v1/images/generations` and `/v1/images/edits`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageResponseFormat {
    /// Return raw base64-encoded PNG in `data[].b64_json`.
    #[default]
    B64Json,
    /// Return a `data:image/png;base64,...` URI in `data[].url`.
    Url,
}

/// Strongly-typed request payload for `POST /v1/images/generations`.
#[derive(Debug, Clone, Deserialize)]
pub struct ImageGenerationHttpRequest {
    /// Optional target image model identifier.
    #[serde(default)]
    pub model: Option<String>,
    /// Prompt describing the image to generate.
    pub prompt: String,
    /// Number of images to generate (`1..=4`, default `1`).
    #[serde(default)]
    pub n: Option<usize>,
    /// Target image dimensions as `"WxH"` (e.g. `"256x256"`, `"512x512"`, default `"256x256"`).
    #[serde(default)]
    pub size: Option<String>,
    /// Output encoding format (`"b64_json"` or `"url"`).
    #[serde(default)]
    pub response_format: Option<ImageResponseFormat>,
    /// Optional flow-matching ODE step count (`1..=50`).
    #[serde(default)]
    pub steps: Option<usize>,
    /// Optional classifier-free guidance scale (`>= 0.0`).
    #[serde(default)]
    pub guidance_scale: Option<f32>,
    /// Optional deterministic RNG seed.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Optional end-user audit identifier.
    #[serde(default)]
    pub user: Option<String>,
}

/// Strongly-typed JSON request payload for `POST /v1/images/edits` (in addition to `multipart/form-data`).
#[derive(Debug, Clone, Deserialize)]
pub struct ImageEditHttpRequest {
    /// Optional target image model identifier.
    #[serde(default)]
    pub model: Option<String>,
    /// Text edit instruction.
    pub prompt: String,
    /// Base64-encoded source image or `data:image/...;base64,...` URI.
    pub image: String,
    /// Number of edited images to generate (`1..=4`, default `1`).
    #[serde(default)]
    pub n: Option<usize>,
    /// Target output dimensions as `"WxH"`.
    #[serde(default)]
    pub size: Option<String>,
    /// Output encoding format (`"b64_json"` or `"url"`).
    #[serde(default)]
    pub response_format: Option<ImageResponseFormat>,
    /// Denoising edit strength in `(0.0, 1.0]`.
    #[serde(default)]
    pub strength: Option<f32>,
    /// Optional flow-matching ODE step count (`1..=50`).
    #[serde(default)]
    pub steps: Option<usize>,
    /// Optional classifier-free guidance scale (`>= 0.0`).
    #[serde(default)]
    pub guidance_scale: Option<f32>,
    /// Optional deterministic RNG seed.
    #[serde(default)]
    pub seed: Option<u64>,
}

/// Single image object inside [`ImagesResponse`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageDataEntry {
    /// Base64-encoded PNG bytes when `response_format == "b64_json"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    /// Inline PNG `data:image/png;base64,...` URI when `response_format == "url"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Optional revised prompt echoed by the generator.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revised_prompt: Option<String>,
}

/// `OpenAI`-compatible response payload for `/v1/images/generations` and `/v1/images/edits`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImagesResponse {
    /// Unix timestamp in seconds when images were generated.
    pub created: u64,
    /// Generated image objects.
    pub data: Vec<ImageDataEntry>,
}

fn unix_timestamp_secs() -> u64 {
    match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_secs(),
        Err(err) => {
            tracing::warn!(error = %err, "system clock precedes UNIX_EPOCH");
            Duration::ZERO.as_secs()
        }
    }
}

fn typed_image_error(
    status: StatusCode,
    message: impl Into<String>,
    err_type: &str,
    code: Option<&str>,
) -> Response {
    (
        status,
        Json(ErrorResponse {
            error: ErrorDetails {
                message: message.into(),
                r#type: err_type.to_owned(),
                param: None,
                code: code.map(str::to_owned),
            },
        }),
    )
        .into_response()
}

/// Parse an `OpenAI` `"WxH"` size string syntax (`<width>x<height>`).
///
/// # Errors
/// Returns [`ApiError::BadRequest`] if the size string cannot be parsed as positive integers.
pub fn parse_image_size(size: Option<&str>) -> Result<(u32, u32), ApiError> {
    let Some(raw) = size.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((DEFAULT_IMAGE_WIDTH, DEFAULT_IMAGE_HEIGHT));
    };
    let lower = raw.to_ascii_lowercase();
    let Some((w_str, h_str)) = lower.split_once('x') else {
        return Err(ApiError::bad_request(format!(
            "Invalid image size '{raw}': expected '<width>x<height>' (e.g. '256x256')"
        )));
    };
    let width = w_str
        .trim()
        .parse::<u32>()
        .map_err(|err| ApiError::bad_request(format!("Invalid image width '{w_str}': {err}")))?;
    let height = h_str
        .trim()
        .parse::<u32>()
        .map_err(|err| ApiError::bad_request(format!("Invalid image height '{h_str}': {err}")))?;
    if width < MIN_IMAGE_DIM || height < MIN_IMAGE_DIM {
        return Err(ApiError::bad_request(format!(
            "Image size '{raw}' below minimum supported dimension {MIN_IMAGE_DIM}"
        )));
    }
    Ok((width, height))
}

fn check_image_workload_limits(
    width: u32,
    height: u32,
    count: usize,
    steps: Option<usize>,
) -> Option<Response> {
    if width > MAX_IMAGE_GEN_DIM || height > MAX_IMAGE_GEN_DIM {
        return Some(typed_image_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!(
                "Image dimensions ({width}x{height}) exceed maximum supported dimension {MAX_IMAGE_GEN_DIM}"
            ),
            crate::names::ERROR_TYPE_INVALID_REQUEST,
            Some(ERROR_CODE_IMAGE_WORK_LIMIT_EXCEEDED),
        ));
    }
    if count == 0 || count > MAX_IMAGE_GEN_COUNT {
        return Some(typed_image_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("Field 'n' must be in 1..={MAX_IMAGE_GEN_COUNT}, got {count}"),
            crate::names::ERROR_TYPE_INVALID_REQUEST,
            Some(ERROR_CODE_IMAGE_WORK_LIMIT_EXCEEDED),
        ));
    }
    if let Some(s) = steps
        && !(MIN_STEPS..=MAX_IMAGE_GEN_STEPS).contains(&s)
    {
        return Some(typed_image_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("Field 'steps' must be in {MIN_STEPS}..={MAX_IMAGE_GEN_STEPS}, got {s}"),
            crate::names::ERROR_TYPE_INVALID_REQUEST,
            Some(ERROR_CODE_IMAGE_WORK_LIMIT_EXCEEDED),
        ));
    }
    let effective_steps = steps.unwrap_or(flm_model::vision::image_gen::DEFAULT_MOT_STEPS);
    let count_u64 = match u64::try_from(count) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(count, error = %err, "image count conversion overflow");
            return Some(typed_image_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("Field 'n' ({count}) exceeds supported range"),
                crate::names::ERROR_TYPE_INVALID_REQUEST,
                Some(ERROR_CODE_IMAGE_WORK_LIMIT_EXCEEDED),
            ));
        }
    };
    let steps_u64 = match u64::try_from(effective_steps) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(effective_steps, error = %err, "image steps conversion overflow");
            return Some(typed_image_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!("Field 'steps' ({effective_steps}) exceeds supported range"),
                crate::names::ERROR_TYPE_INVALID_REQUEST,
                Some(ERROR_CODE_IMAGE_WORK_LIMIT_EXCEEDED),
            ));
        }
    };
    let work = u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(count_u64)
        .saturating_mul(steps_u64);
    if work > MAX_IMAGE_GEN_PIXEL_STEPS {
        return Some(typed_image_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!(
                "Combined image workload ({width}x{height} * n={count} * steps={effective_steps} = {work}) exceeds maximum {MAX_IMAGE_GEN_PIXEL_STEPS}"
            ),
            crate::names::ERROR_TYPE_INVALID_REQUEST,
            Some(ERROR_CODE_IMAGE_WORK_LIMIT_EXCEEDED),
        ));
    }
    None
}

fn validate_common_params(
    prompt: &str,
    n: Option<usize>,
    guidance_scale: Option<f32>,
) -> Result<usize, ApiError> {
    if prompt.trim().is_empty() {
        return Err(ApiError::bad_request(
            "Field 'prompt' must not be empty for image endpoints",
        ));
    }
    if let Some(cfg) = guidance_scale
        && (!cfg.is_finite() || cfg < 0.0)
    {
        return Err(ApiError::bad_request(format!(
            "Field 'guidance_scale' must be finite and non-negative, got {cfg}"
        )));
    }
    Ok(n.unwrap_or(DEFAULT_IMAGE_COUNT))
}

fn authorize_explicit_model_name(
    state: &AppState,
    auth_client: Option<&crate::auth_keys::AuthenticatedClient>,
    requested_model: Option<&str>,
) -> Result<(), ApiError> {
    let Some(model) = requested_model.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    let Some(client) = auth_client else {
        return Ok(());
    };
    let ring = match state.key_ring() {
        Ok(guard) => guard,
        Err(err) => {
            tracing::warn!(error = %err, "key_ring lock poisoned during image edit model check");
            return Err(ApiError::internal(
                format!("API key ring lock error: {err}"),
                crate::names::ERROR_TYPE_SERVER,
            ));
        }
    };
    let Some(named_key) = ring.find_by_client(client) else {
        return Ok(());
    };
    if !named_key.quota.allowed_models.is_empty()
        && !named_key
            .quota
            .allowed_models
            .iter()
            .any(|m| m.eq_ignore_ascii_case(model))
    {
        return Err(crate::quota::QuotaViolation::ModelForbidden {
            client_name: named_key.name.clone(),
            model: model.to_owned(),
        }
        .into_api_error());
    }
    Ok(())
}

fn decode_base64_image_field(raw: &str) -> Result<Vec<u8>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Source image payload must not be empty".to_owned());
    }
    let b64 = trimmed
        .split_once(";base64,")
        .map_or(trimmed, |(_, tail)| tail)
        .trim();
    base64::engine::general_purpose::STANDARD
        .decode(b64)
        .or_else(|err| {
            tracing::trace!(error = %err, "padded base64 decode failed; trying unpadded");
            base64::engine::general_purpose::STANDARD_NO_PAD.decode(b64)
        })
        .map_err(|err| format!("Invalid base64 image payload: {err}"))
}

fn format_image_entry(
    png_bytes: &[u8],
    revised_prompt: Option<String>,
    response_format: ImageResponseFormat,
) -> ImageDataEntry {
    let b64 = base64::engine::general_purpose::STANDARD.encode(png_bytes);
    match response_format {
        ImageResponseFormat::B64Json => ImageDataEntry {
            b64_json: Some(b64),
            url: None,
            revised_prompt,
        },
        ImageResponseFormat::Url => ImageDataEntry {
            b64_json: None,
            url: Some(format!("{PNG_DATA_URI_PREFIX}{b64}")),
            revised_prompt,
        },
    }
}

/// Handle `POST /v1/images/generations` and `POST /images/generations`.
///
/// # Errors
/// Returns [`ApiError`] on invalid request parameters, quota failure, or internal worker failure.
pub async fn handle_images_generations(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    Json(payload): Json<ImageGenerationHttpRequest>,
) -> Result<Response, ApiError> {
    let est_tokens = payload.prompt.len().div_ceil(4).max(1);
    let (_cap, mut budget_reservation) = state.authorize_and_reserve_model_quota(
        client.as_ref().map(|axum::Extension(c)| c),
        payload.model.as_deref(),
        est_tokens,
        0,
    )?;
    let count = validate_common_params(&payload.prompt, payload.n, payload.guidance_scale)?;
    let (width, height) = parse_image_size(payload.size.as_deref())?;
    if let Some(limit_resp) = check_image_workload_limits(width, height, count, payload.steps) {
        return Ok(limit_resp);
    }

    let Some(generator) = state.image_generator.as_ref().map(Arc::clone) else {
        return Ok(typed_image_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "No image generation model weights are loaded on this server. Mount a SenseNova-U1.6-MoT or compatible image generator before calling /v1/images/generations.",
            ERROR_TYPE_SERVICE_UNAVAILABLE,
            Some(ERROR_CODE_IMAGE_MODEL_NOT_LOADED),
        ));
    };

    let response_format = match payload.response_format {
        Some(fmt) => fmt,
        None => ImageResponseFormat::B64Json,
    };
    let prompt = payload.prompt.trim().to_owned();
    let base_seed = payload.seed;
    let steps = payload.steps;
    let guidance_scale = payload.guidance_scale;

    let generated =
        tokio::task::spawn_blocking(move || -> flm_common::Result<Vec<ImageDataEntry>> {
            let mut entries = Vec::with_capacity(count);
            for idx in 0..count {
                let idx_u64 = u64::try_from(idx).unwrap_or_else(|err| {
                    tracing::trace!(error = %err, "image count idx overflow");
                    0
                });
                let req = ImageGenRequest {
                    prompt: prompt.clone(),
                    width,
                    height,
                    steps,
                    guidance_scale,
                    seed: base_seed.map(|s| s.wrapping_add(idx_u64)),
                };
                let out = generator.generate_image(&req)?;
                entries.push(format_image_entry(
                    &out.png_bytes,
                    out.revised_prompt,
                    response_format,
                ));
            }
            Ok(entries)
        })
        .await
        .map_err(|join_err| {
            ApiError::internal(
                format!("Image generation worker task failed: {join_err}"),
                crate::names::ERROR_TYPE_SERVER,
            )
        })?
        .map_err(|err| {
            ApiError::internal(
                format!("Image generation failed: {err}"),
                crate::names::ERROR_TYPE_INFERENCE,
            )
        })?;

    if let Some(ref mut reservation) = budget_reservation {
        let usage = reservation.commit_actual(est_tokens as u64);
        tracing::trace!(
            requests_last_minute = usage.requests_last_minute,
            "committed image generation quota usage"
        );
    }

    Ok(Json(ImagesResponse {
        created: unix_timestamp_secs(),
        data: generated,
    })
    .into_response())
}

struct ParsedImageEditPayload {
    model: Option<String>,
    prompt: String,
    image_bytes: Vec<u8>,
    n: Option<usize>,
    size: Option<String>,
    response_format: Option<ImageResponseFormat>,
    strength: Option<f32>,
    steps: Option<usize>,
    guidance_scale: Option<f32>,
    seed: Option<u64>,
}

fn extract_boundary(content_type: &str) -> Option<String> {
    content_type.split(';').find_map(|part| {
        part.trim()
            .strip_prefix("boundary=")
            .map(|b| b.trim_matches('"').trim().to_owned())
    })
}

fn parse_multipart_image_edit(
    content_type: &str,
    body: &[u8],
) -> Result<ParsedImageEditPayload, ApiError> {
    let boundary = extract_boundary(content_type)
        .filter(|b| !b.is_empty())
        .ok_or_else(|| {
            ApiError::bad_request("Missing multipart boundary header for /v1/images/edits")
        })?;
    let delimiter = format!("--{boundary}");
    let delim_bytes = delimiter.as_bytes();

    let mut out = ParsedImageEditPayload {
        model: None,
        prompt: String::new(),
        image_bytes: Vec::new(),
        n: None,
        size: None,
        response_format: None,
        strength: None,
        steps: None,
        guidance_scale: None,
        seed: None,
    };

    let mut cursor = 0usize;
    while let Some(rel_pos) = body
        .get(cursor..)
        .and_then(|slice| find_subslice(slice, delim_bytes))
    {
        let part_start = cursor
            .saturating_add(rel_pos)
            .saturating_add(delim_bytes.len());
        let Some(rest) = body.get(part_start..) else {
            break;
        };
        if rest.starts_with(b"--") {
            break;
        }
        let header_start = if rest.starts_with(b"\r\n") {
            part_start.saturating_add(2)
        } else if rest.starts_with(b"\n") {
            part_start.saturating_add(1)
        } else {
            part_start
        };
        let Some(part_slice) = body.get(header_start..) else {
            break;
        };
        let next_delim_rel = find_subslice(part_slice, delim_bytes).unwrap_or(part_slice.len());
        let part_content = part_slice.get(..next_delim_rel).unwrap_or(part_slice);
        cursor = header_start.saturating_add(next_delim_rel);

        let header_sep = find_subslice(part_content, b"\r\n\r\n")
            .map(|p| (p, p.saturating_add(4)))
            .or_else(|| find_subslice(part_content, b"\n\n").map(|p| (p, p.saturating_add(2))));
        let Some((hdr_end, body_start)) = header_sep else {
            continue;
        };
        let (Some(hdr_bytes), Some(mut payload)) =
            (part_content.get(..hdr_end), part_content.get(body_start..))
        else {
            continue;
        };
        if let Some(stripped) = payload.strip_suffix(b"\r\n") {
            payload = stripped;
        } else if let Some(stripped) = payload.strip_suffix(b"\n") {
            payload = stripped;
        }
        let hdr_lower = String::from_utf8_lossy(hdr_bytes).to_ascii_lowercase();
        let text_val = || String::from_utf8_lossy(payload).trim().to_owned();
        if hdr_lower.contains(PART_NAME_IMAGE) || hdr_lower.contains("filename=") {
            out.image_bytes = payload.to_vec();
        } else if hdr_lower.contains(PART_NAME_PROMPT) {
            out.prompt = text_val();
        } else if hdr_lower.contains(PART_NAME_MODEL) {
            let v = text_val();
            if !v.is_empty() {
                out.model = Some(v);
            }
        } else if hdr_lower.contains(PART_NAME_SIZE) {
            let v = text_val();
            if !v.is_empty() {
                out.size = Some(v);
            }
        } else if hdr_lower.contains(PART_NAME_N) {
            out.n = Some(text_val().parse::<usize>().map_err(|err| {
                ApiError::bad_request(format!("Invalid multipart 'n' field: {err}"))
            })?);
        } else if hdr_lower.contains(PART_NAME_RESPONSE_FORMAT) {
            let v = text_val().to_ascii_lowercase();
            out.response_format = Some(match v.as_str() {
                "url" => ImageResponseFormat::Url,
                "b64_json" => ImageResponseFormat::B64Json,
                other => {
                    return Err(ApiError::bad_request(format!(
                        "Unsupported response_format '{other}' (expected 'b64_json' or 'url')"
                    )));
                }
            });
        } else if hdr_lower.contains(PART_NAME_STEPS) {
            out.steps = Some(text_val().parse::<usize>().map_err(|err| {
                ApiError::bad_request(format!("Invalid multipart 'steps' field: {err}"))
            })?);
        } else if hdr_lower.contains(PART_NAME_GUIDANCE_SCALE) {
            out.guidance_scale = Some(text_val().parse::<f32>().map_err(|err| {
                ApiError::bad_request(format!("Invalid multipart 'guidance_scale' field: {err}"))
            })?);
        } else if hdr_lower.contains(PART_NAME_SEED) {
            out.seed = Some(text_val().parse::<u64>().map_err(|err| {
                ApiError::bad_request(format!("Invalid multipart 'seed' field: {err}"))
            })?);
        } else if hdr_lower.contains(PART_NAME_STRENGTH) {
            out.strength = Some(text_val().parse::<f32>().map_err(|err| {
                ApiError::bad_request(format!("Invalid multipart 'strength' field: {err}"))
            })?);
        }
    }
    Ok(out)
}

fn parse_image_edit_request(
    headers: &HeaderMap,
    body: &[u8],
) -> Result<ParsedImageEditPayload, ApiError> {
    let content_type = headers
        .get(http::header::CONTENT_TYPE)
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s),
            Err(err) => {
                tracing::debug!(error = %err, "non-UTF8 content-type header on /v1/images/edits");
                None
            }
        })
        .unwrap_or("application/json");
    if content_type
        .to_ascii_lowercase()
        .contains(CONTENT_TYPE_MULTIPART)
    {
        return parse_multipart_image_edit(content_type, body);
    }
    let req: ImageEditHttpRequest = serde_json::from_slice(body).map_err(|err| {
        ApiError::bad_request(format!("Invalid JSON payload for /v1/images/edits: {err}"))
    })?;
    let image_bytes = decode_base64_image_field(&req.image).map_err(ApiError::bad_request)?;
    Ok(ParsedImageEditPayload {
        model: req.model,
        prompt: req.prompt,
        image_bytes,
        n: req.n,
        size: req.size,
        response_format: req.response_format,
        strength: req.strength,
        steps: req.steps,
        guidance_scale: req.guidance_scale,
        seed: req.seed,
    })
}

/// Handle `POST /v1/images/edits` and `POST /images/edits` (supports both JSON base64 and `multipart/form-data`).
///
/// # Errors
/// Returns [`ApiError`] on malformed body, invalid image parameters, or worker failure.
pub async fn handle_images_edits(
    State(state): State<Arc<AppState>>,
    client: Option<axum::Extension<crate::auth_keys::AuthenticatedClient>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    if body.is_empty() {
        return Err(ApiError::bad_request(
            "Request body must not be empty for /v1/images/edits",
        ));
    }
    if body.len() > MAX_IMAGE_EDIT_BODY_BYTES {
        return Err(ApiError::PayloadTooLarge {
            message: format!(
                "Request body ({} bytes) exceeds /v1/images/edits limit ({MAX_IMAGE_EDIT_BODY_BYTES} bytes)",
                body.len()
            ),
        });
    }
    // Enforce API-key model authorization and quota reservation BEFORE parsing multipart/JSON/base64.
    let precheck_model = state
        .image_generator
        .as_deref()
        .map(flm_model::vision::ImageGeneratorBackend::model_id);
    let (_cap, mut budget_reservation) = state.authorize_and_reserve_model_quota(
        client.as_ref().map(|axum::Extension(c)| c),
        precheck_model,
        1,
        0,
    )?;
    let parsed = parse_image_edit_request(&headers, &body)?;
    authorize_explicit_model_name(
        &state,
        client.as_ref().map(|axum::Extension(c)| c),
        parsed.model.as_deref(),
    )?;
    let count = validate_common_params(&parsed.prompt, parsed.n, parsed.guidance_scale)?;
    if parsed.image_bytes.is_empty() {
        return Ok(typed_image_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "Source image bytes are required for /v1/images/edits",
            crate::names::ERROR_TYPE_INVALID_REQUEST,
            Some(ERROR_CODE_INVALID_IMAGE_INPUT),
        ));
    }
    if let Some(st) = parsed.strength
        && (!st.is_finite() || st <= 0.0 || st > 1.0)
    {
        return Err(ApiError::bad_request(format!(
            "Field 'strength' must lie in (0.0, 1.0], got {st}"
        )));
    }
    let (width, height) = parse_image_size(parsed.size.as_deref())?;
    if let Some(limit_resp) = check_image_workload_limits(width, height, count, parsed.steps) {
        return Ok(limit_resp);
    }
    let est_tokens = parsed.prompt.len().div_ceil(4).max(1);

    let Some(generator) = state.image_generator.as_ref().map(Arc::clone) else {
        return Ok(typed_image_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "No image generation/editing model weights are loaded on this server.",
            ERROR_TYPE_SERVICE_UNAVAILABLE,
            Some(ERROR_CODE_IMAGE_MODEL_NOT_LOADED),
        ));
    };

    let response_format = match parsed.response_format {
        Some(fmt) => fmt,
        None => ImageResponseFormat::B64Json,
    };
    let prompt = parsed.prompt.trim().to_owned();
    let src_bytes = parsed.image_bytes;
    let strength = parsed.strength;
    let steps = parsed.steps;
    let guidance_scale = parsed.guidance_scale;
    let base_seed = parsed.seed;

    let edited =
        tokio::task::spawn_blocking(move || -> Result<Vec<ImageDataEntry>, flm_common::Error> {
            let mut entries = Vec::with_capacity(count);
            for idx in 0..count {
                let idx_u64 = u64::try_from(idx).unwrap_or_else(|err| {
                    tracing::trace!(error = %err, "image edit idx overflow");
                    0
                });
                let req = ImageEditRequest {
                    prompt: prompt.clone(),
                    image_bytes: src_bytes.clone(),
                    width,
                    height,
                    strength,
                    steps,
                    guidance_scale,
                    seed: base_seed.map(|s| s.wrapping_add(idx_u64)),
                };
                let out = generator.edit_image(&req)?;
                entries.push(format_image_entry(
                    &out.png_bytes,
                    out.revised_prompt,
                    response_format,
                ));
            }
            Ok(entries)
        })
        .await
        .map_err(|join_err| {
            ApiError::internal(
                format!("Image edit worker task failed: {join_err}"),
                crate::names::ERROR_TYPE_SERVER,
            )
        })?;

    let entries = match edited {
        Ok(list) => list,
        Err(flm_common::Error::Config(msg)) => {
            return Ok(typed_image_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                msg,
                crate::names::ERROR_TYPE_INVALID_REQUEST,
                Some(ERROR_CODE_INVALID_IMAGE_INPUT),
            ));
        }
        Err(err) => {
            return Err(ApiError::internal(
                format!("Image edit failed: {err}"),
                crate::names::ERROR_TYPE_INFERENCE,
            ));
        }
    };

    if let Some(ref mut reservation) = budget_reservation {
        let usage = reservation.commit_actual(est_tokens as u64);
        tracing::trace!(
            requests_last_minute = usage.requests_last_minute,
            "committed image edit quota usage"
        );
    }

    Ok(Json(ImagesResponse {
        created: unix_timestamp_secs(),
        data: entries,
    })
    .into_response())
}

//! Command-line flag parsers for CPU threads, mlock, speculative drafting, and control vectors.

use std::path::PathBuf;

use flm_common::Result;

fn parse_logged_flag<T: std::str::FromStr>(raw: &str, flag: &str) -> Option<T>
where
    T::Err: std::fmt::Display,
{
    match raw.parse::<T>() {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::debug!(raw = %raw, error = %err, "Failed parsing {flag} argument");
            None
        }
    }
}

fn match_flag_value<'a>(
    args: &'a [String],
    idx: usize,
    flag: &str,
    prefix: &str,
) -> Option<(&'a str, usize)> {
    let arg = args.get(idx)?;
    if arg == flag {
        return Some((args.get(idx + 1)?.as_str(), 2));
    }
    Some((arg.strip_prefix(prefix)?, 1))
}

/// Scans command-line arguments for `--threads` and `--threads-batch` options (`L141.A.2`).
#[must_use]
pub fn detect_cpu_threads_flags() -> (Option<usize>, Option<usize>) {
    let (mut threads, mut threads_batch, mut i) = (None, None, 0);
    let args: Vec<String> = std::env::args().collect();
    while i < args.len() {
        if let Some((raw, step)) = match_flag_value(&args, i, "--threads", "--threads=") {
            threads = parse_logged_flag(raw, "--threads").or(threads);
            i += step;
        } else if let Some((raw, step)) =
            match_flag_value(&args, i, "--threads-batch", "--threads-batch=")
        {
            threads_batch = parse_logged_flag(raw, "--threads-batch").or(threads_batch);
            i += step;
        } else {
            i += 1;
        }
    }
    (threads, threads_batch)
}

/// Scans command-line arguments for `--mlock` flag (`L141.C.2`).
#[must_use]
pub fn detect_mlock_flag() -> bool {
    std::env::args().any(|a| a == "--mlock" || a == "--mlock=true")
}

/// Scans command-line arguments for speculative draft flags (`--model-draft`, `--draft-max`, `--draft-min`, `--draft-p-min`, `L140.C.1`, `L181.A`).
#[derive(Debug, Clone, Default)]
pub struct CliSpeculativeDraftFlags {
    /// Draft model path or identifier override (`--model-draft`).
    pub draft_model: Option<PathBuf>,
    /// Maximum draft lookahead tokens per round (`--draft-max`).
    pub draft_max: Option<usize>,
    /// Minimum draft tokens proposed before checking `draft_p_min` (`--draft-min`).
    pub draft_min: Option<usize>,
    /// Minimum greedy probability required to continue drafting (`--draft-p-min`).
    pub draft_p_min: Option<f32>,
}

/// Parses speculative draft flags (`--model-draft`, `--draft-max`, `--draft-min`, `--draft-p-min`) from `args` (`L140.C.1`, `L181.A`).
#[must_use]
pub fn parse_speculative_draft_flags_from_slice(args: &[String]) -> CliSpeculativeDraftFlags {
    let mut flags = CliSpeculativeDraftFlags::default();
    let mut i = 0usize;
    while i < args.len() {
        if let Some((raw, step)) = match_flag_value(
            args,
            i,
            flm_config::schema::FLAG_FIT_MODEL_DRAFT,
            flm_config::schema::FLAG_FIT_MODEL_DRAFT_EQ,
        ) {
            flags.draft_model = Some(PathBuf::from(raw));
            i += step;
        } else if let Some((raw, step)) = match_flag_value(args, i, "--draft-max", "--draft-max=") {
            flags.draft_max = parse_logged_flag(raw, "--draft-max").or(flags.draft_max);
            i += step;
        } else if let Some((raw, step)) = match_flag_value(args, i, "--draft-min", "--draft-min=") {
            flags.draft_min = parse_logged_flag(raw, "--draft-min").or(flags.draft_min);
            i += step;
        } else if let Some((raw, step)) =
            match_flag_value(args, i, "--draft-p-min", "--draft-p-min=")
        {
            flags.draft_p_min = parse_logged_flag(raw, "--draft-p-min").or(flags.draft_p_min);
            i += step;
        } else {
            i += 1;
        }
    }
    flags
}

/// Scans command-line arguments for speculative draft flags (`L140.C.1`, `L181.A`).
#[must_use]
pub fn detect_speculative_draft_flags() -> CliSpeculativeDraftFlags {
    let args: Vec<String> = std::env::args().collect();
    parse_speculative_draft_flags_from_slice(&args)
}

/// Applies speculative CLI overrides onto [`flm_config::schema::SpeculativeConfig`] (`L140.C.1`).
pub fn apply_speculative_cli_overrides(
    spec: &mut flm_config::schema::SpeculativeConfig,
    flags: &CliSpeculativeDraftFlags,
) {
    if let Some(ref m) = flags.draft_model {
        spec.draft_model = Some(m.to_string_lossy().into_owned());
    }
    if let Some(max) = flags.draft_max {
        spec.draft_max = Some(max);
    }
    if let Some(min) = flags.draft_min {
        spec.draft_min = Some(min);
    }
    if let Some(p) = flags.draft_p_min {
        match flm_config::sampling::FiniteF64::new(f64::from(p)) {
            Ok(fp) => spec.draft_p_min = Some(fp),
            Err(err) => tracing::debug!(error = %err, "Failed converting draft_p_min to FiniteF64"),
        }
    }
}

/// Long flag name for unscaled control vector (`--control-vector`).
pub const CONTROL_VECTOR_FLAG: &str = "--control-vector";
/// Long flag name for scaled control vector (`--control-vector-scaled`).
pub const CONTROL_VECTOR_SCALED_FLAG: &str = "--control-vector-scaled";
/// Long flag name for inclusive control vector layer range (`--control-vector-layer-range`).
pub const CONTROL_VECTOR_LAYER_RANGE_FLAG: &str = "--control-vector-layer-range";

/// Scanned command-line overrides for `[adapters]` control vectors (`L145.D.1`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CliControlVectorFlags {
    /// Control vector entries specified via `--control-vector` and `--control-vector-scaled`.
    pub control_vectors: Vec<flm_config::ControlVectorEntryConfig>,
    /// Inclusive `[start, end]` layer range specified via `--control-vector-layer-range`.
    pub control_vector_layers: Option<[usize; 2]>,
}

static CURRENT_CONTROL_VECTOR_OVERRIDES: std::sync::RwLock<Option<CliControlVectorFlags>> =
    std::sync::RwLock::new(None);

/// Set thread-safe explicit control-vector CLI overrides (`L145.D.1`).
pub fn set_cli_control_vector_overrides(overrides: Option<CliControlVectorFlags>) {
    match CURRENT_CONTROL_VECTOR_OVERRIDES.write() {
        Ok(mut guard) => *guard = overrides,
        Err(poisoned) => *poisoned.into_inner() = overrides,
    }
}

/// Retrieve explicit control-vector overrides if set, or parse from process arguments (`L145.D.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if CLI arguments contain malformed control-vector flags.
pub fn active_control_vector_overrides() -> Result<CliControlVectorFlags> {
    let explicit = match CURRENT_CONTROL_VECTOR_OVERRIDES.read() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };
    match explicit {
        Some(flags) => Ok(flags),
        None => detect_control_vector_flags(),
    }
}

/// Detect `--control-vector`, `--control-vector-scaled`, and `--control-vector-layer-range` from `std::env::args()` (`L145.D.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if any flag value is malformed.
pub fn detect_control_vector_flags() -> Result<CliControlVectorFlags> {
    let args: Vec<String> = std::env::args().collect();
    parse_control_vector_flags_from_slice(&args)
}

/// Parse `--control-vector`, `--control-vector-scaled`, and `--control-vector-layer-range` from an argument slice (`L145.D.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if any flag value is malformed or `start > end`.
pub fn parse_control_vector_flags_from_slice(args: &[String]) -> Result<CliControlVectorFlags> {
    let mut flags = CliControlVectorFlags::default();
    let mut i = 0usize;
    while let Some(arg) = args.get(i) {
        if let Some((raw, step)) =
            match_flag_value(args, i, CONTROL_VECTOR_FLAG, "--control-vector=")
        {
            flags
                .control_vectors
                .push(flm_config::ControlVectorEntryConfig::unscaled(raw));
            i += step;
            continue;
        }
        if arg == CONTROL_VECTOR_SCALED_FLAG
            && let Some(next_arg) = args.get(i + 1)
        {
            if let Some(third_arg) = args.get(i + 2)
                && let Ok(scale) = third_arg.parse::<f32>()
            {
                if !scale.is_finite() {
                    return Err(flm_common::Error::Config(format!(
                        "--control-vector-scaled scale must be finite, got {scale}"
                    )));
                }
                flags
                    .control_vectors
                    .push(flm_config::ControlVectorEntryConfig::new(next_arg, scale));
                i += 3;
                continue;
            }
            let spec = flm_engine::ControlVectorSpec::parse_scaled_token(next_arg)?;
            flags
                .control_vectors
                .push(flm_config::ControlVectorEntryConfig::new(
                    spec.path.to_string_lossy().into_owned(),
                    spec.scale,
                ));
            i += 2;
            continue;
        }
        if let Some(stripped) = arg.strip_prefix("--control-vector-scaled=") {
            let spec = flm_engine::ControlVectorSpec::parse_scaled_token(stripped)?;
            flags
                .control_vectors
                .push(flm_config::ControlVectorEntryConfig::new(
                    spec.path.to_string_lossy().into_owned(),
                    spec.scale,
                ));
            i += 1;
            continue;
        }
        if arg == CONTROL_VECTOR_LAYER_RANGE_FLAG
            && let Some(next_arg) = args.get(i + 1)
        {
            if let Some(third_arg) = args.get(i + 2)
                && let (Ok(start), Ok(end)) =
                    (next_arg.parse::<usize>(), third_arg.parse::<usize>())
            {
                let range = flm_engine::ControlVectorLayerRange::new(start, end)?;
                flags.control_vector_layers = Some([range.start, range.end]);
                i += 3;
                continue;
            }
            let range = parse_layer_range_token(next_arg)?;
            flags.control_vector_layers = Some([range.start, range.end]);
            i += 2;
            continue;
        }
        if let Some(stripped) = arg.strip_prefix("--control-vector-layer-range=") {
            let range = parse_layer_range_token(stripped)?;
            flags.control_vector_layers = Some([range.start, range.end]);
            i += 1;
            continue;
        }
        i += 1;
    }
    Ok(flags)
}

fn parse_layer_range_token(raw: &str) -> Result<flm_engine::ControlVectorLayerRange> {
    let trimmed = raw.trim();
    let parts = trimmed
        .split_once("..=")
        .or_else(|| trimmed.split_once(".."))
        .or_else(|| trimmed.split_once(','))
        .or_else(|| trimmed.split_once(':'))
        .or_else(|| trimmed.split_once('-'));
    let Some((start_s, end_s)) = parts else {
        return Err(flm_common::Error::Config(format!(
            "invalid --control-vector-layer-range '{raw}': expected '<START> <END>' or '<START>..<END>'"
        )));
    };
    let start = start_s.trim().parse::<usize>().map_err(|e| {
        flm_common::Error::Config(format!(
            "invalid start layer '{start_s}' in --control-vector-layer-range '{raw}': {e}"
        ))
    })?;
    let end = end_s.trim().parse::<usize>().map_err(|e| {
        flm_common::Error::Config(format!(
            "invalid end layer '{end_s}' in --control-vector-layer-range '{raw}': {e}"
        ))
    })?;
    flm_engine::ControlVectorLayerRange::new(start, end)
}

/// Apply parsed control-vector CLI flags onto [`flm_config::AdaptersConfig`] (`L145.D.1`).
pub fn apply_control_vector_cli_overrides(
    adapters: &mut flm_config::AdaptersConfig,
    flags: &CliControlVectorFlags,
) {
    if !flags.control_vectors.is_empty() {
        adapters.control_vectors.clone_from(&flags.control_vectors);
    }
    if let Some(range) = flags.control_vector_layers {
        adapters.control_vector_layers = Some(range);
    }
}

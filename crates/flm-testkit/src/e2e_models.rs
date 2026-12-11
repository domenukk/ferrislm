//! Real-checkpoint discovery and answer checks for the end-to-end inference suites (`L149.E.1`).
//!
//! A checkpoint is any directory under the checkpoint root that holds `config.json` and at least
//! one `.safetensors` file, so no suite names a model. The root is the workspace `models/`
//! directory unless [`ENV_E2E_MODELS_DIR`] overrides it, and [`ENV_E2E_MODELS`] narrows a run to
//! named checkpoint directories. Checkpoints above a small weight budget load only with
//! [`ENV_TEST_REAL_WEIGHTS`] or [`ENV_E2E_REQUIRE_MODELS`] set, keeping the default suite within
//! the `AGENTS.md` §10 RAM budget. With [`ENV_E2E_REQUIRE_MODELS`] set, every checkpoint runs and
//! finding none is an error rather than a skip, so a missing checkpoint cannot pass as green.

use std::{
    env::{self, VarError},
    fmt, fs, io,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use serde::Deserialize;

use crate::gpu::{
    DEVICE_NAME_CPU, DEVICE_NAME_VULKAN, ENV_REQUIRE_GPU, ENV_TEST_REAL_WEIGHTS, env_flag_enabled,
    real_weights_enabled, require_gpu_env,
};

/// Set to `1` to run every checkpoint and fail, rather than skip, when none is found.
pub const ENV_E2E_REQUIRE_MODELS: &str = "FLM_E2E_REQUIRE_MODELS";
/// Checkpoint root replacing the workspace `models/` directory.
pub const ENV_E2E_MODELS_DIR: &str = "FLM_E2E_MODELS_DIR";
/// Comma-separated checkpoint directory names to run; every other checkpoint is left out.
pub const ENV_E2E_MODELS: &str = "FLM_E2E_MODELS";

/// Question every checkpoint must answer.
pub const FACT_PROMPT: &str = "What is the capital of France? Answer in one word.";
/// Word the answer must contain, compared case-insensitively.
pub const FACT_ANSWER: &str = "Paris";
/// Generation budget: room for a one-sentence answer, too small for a reasoning trace.
pub const FACT_MAX_TOKENS: u32 = 32;

/// Largest checkpoint, in weight bytes, that runs without an opt-in.
const DEFAULT_SUITE_MAX_WEIGHT_BYTES: u64 = 256 * 1024 * 1024;
/// Workspace checkpoint root, relative to this crate.
const WORKSPACE_MODELS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models");
const CONFIG_FILE: &str = "config.json";
const TOKENIZER_FILE: &str = "tokenizer.json";
const SINGLE_SHARD_WEIGHTS_FILE: &str = "model.safetensors";
const SHARDED_WEIGHTS_INDEX_FILE: &str = "model.safetensors.index.json";
const SAFETENSORS_EXTENSION: &str = "safetensors";
const MODEL_LIST_SEPARATOR: char = ',';
/// Characters that reach the user only through raw tokenizer pieces or broken UTF-8: the
/// replacement character, the byte-level BPE space `Ġ` and the `SentencePiece` space `▁`.
const RAW_PIECE_MARKERS: [char; 3] = ['\u{FFFD}', '\u{0120}', '\u{2581}'];
/// Report verdicts of a passing and a failing row.
const VERDICT_PASS: &str = "PASS";
const VERDICT_FAIL: &str = "FAIL";

/// Failure to discover checkpoints or to pass a matrix.
#[derive(Debug, thiserror::Error)]
pub enum E2eError {
    /// No checkpoint was found while [`ENV_E2E_REQUIRE_MODELS`] is set.
    #[error("{ENV_E2E_REQUIRE_MODELS} is set but no checkpoint was found under {}", .root.display())]
    NoCheckpoints {
        /// Checkpoint root that was scanned.
        root: PathBuf,
    },
    /// [`ENV_E2E_MODELS`] names directories that are not checkpoints.
    #[error("{ENV_E2E_MODELS} names {missing:?}, which are not checkpoints under {}", .root.display())]
    UnknownModels {
        /// Checkpoint root that was scanned.
        root: PathBuf,
        /// Requested names without a checkpoint.
        missing: Vec<String>,
    },
    /// An environment variable is set but not valid Unicode.
    #[error("{name} is not valid Unicode: {source}")]
    Env {
        /// Variable name.
        name: &'static str,
        /// Underlying error.
        source: VarError,
    },
    /// A directory or file could not be read.
    #[error("cannot read {}: {source}", .path.display())]
    Io {
        /// Path that failed.
        path: PathBuf,
        /// Underlying error.
        source: io::Error,
    },
    /// A checkpoint's `tokenizer.json` is not valid JSON.
    #[error("cannot parse {}: {source}", .path.display())]
    Tokenizer {
        /// Tokenizer file.
        path: PathBuf,
        /// Underlying error.
        source: serde_json::Error,
    },
    /// No Vulkan device is available while [`ENV_REQUIRE_GPU`] is set.
    #[error("{ENV_REQUIRE_GPU} is set but no Vulkan device is available: {detail}")]
    VulkanRequired {
        /// Why the device probe failed.
        detail: String,
    },
    /// At least one matrix row failed; carries the full report.
    #[error("{0}")]
    RowsFailed(String),
}

const fn default_true() -> bool {
    true
}

/// `added_tokens` of a Hugging Face `tokenizer.json`.
#[derive(Deserialize)]
struct TokenizerAddedTokens {
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
}

#[derive(Deserialize)]
struct AddedToken {
    content: String,
    #[serde(default = "default_true")]
    special: bool,
}

/// A local checkpoint under test.
#[derive(Clone, Debug)]
pub struct E2eModel {
    name: String,
    dir: PathBuf,
    weight_bytes: u64,
    /// Added-token texts (template, role, tool and think tags) that must never reach the user.
    markers: Vec<String>,
}

impl E2eModel {
    fn load(name: String, dir: PathBuf, weight_bytes: u64) -> Result<Self, E2eError> {
        let path = dir.join(TOKENIZER_FILE);
        let raw = fs::read(&path).map_err(|source| E2eError::Io {
            path: path.clone(),
            source,
        })?;
        let parsed: TokenizerAddedTokens =
            serde_json::from_slice(&raw).map_err(|source| E2eError::Tokenizer { path, source })?;
        let markers = parsed
            .added_tokens
            .into_iter()
            .filter(|token| token.special)
            .map(|token| token.content)
            .filter(|content| !content.trim().is_empty())
            .collect();
        Ok(Self {
            name,
            dir,
            weight_bytes,
            markers,
        })
    }

    /// Checkpoint directory name, used as the model name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Checkpoint directory.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Checks one generated answer.
    ///
    /// # Errors
    /// Describes the first problem found: leaked added-token text (template, role, tool or think
    /// tags), a raw tokenizer piece or broken UTF-8, or an answer that does not name
    /// [`FACT_ANSWER`].
    pub fn check_answer(&self, answer: &str) -> Result<(), String> {
        if let Some(marker) = self
            .markers
            .iter()
            .find(|marker| answer.contains(marker.as_str()))
        {
            return Err(format!("leaked {marker:?} into {answer:?}"));
        }
        if let Some(raw) = RAW_PIECE_MARKERS.iter().find(|raw| answer.contains(**raw)) {
            return Err(format!("raw tokenizer piece {raw:?} in {answer:?}"));
        }
        if !answer.to_lowercase().contains(&FACT_ANSWER.to_lowercase()) {
            return Err(format!("{answer:?} does not name {FACT_ANSWER:?}"));
        }
        Ok(())
    }
}

/// Checks that a repeated greedy generation reproduced the first one exactly.
///
/// # Errors
/// Quotes both texts when they differ.
pub fn check_repeatable(first: &str, again: &str) -> Result<(), String> {
    if first == again {
        Ok(())
    } else {
        Err(format!(
            "greedy output changed between identical requests: {first:?} then {again:?}"
        ))
    }
}

/// Every checkpoint under the root, sorted by directory name and narrowed by [`ENV_E2E_MODELS`].
fn discover_checkpoints() -> Result<Vec<E2eModel>, E2eError> {
    let explicit_root = env::var_os(ENV_E2E_MODELS_DIR).map(PathBuf::from);
    let root = explicit_root
        .clone()
        .unwrap_or_else(|| PathBuf::from(WORKSPACE_MODELS_DIR));
    let wanted = requested_model_names()?;
    let mut models = Vec::new();
    for (name, dir, weight_bytes) in checkpoint_dirs(&root, explicit_root.is_some())? {
        if wanted.as_ref().is_none_or(|wanted| wanted.contains(&name)) {
            models.push(E2eModel::load(name, dir, weight_bytes)?);
        }
    }
    if let Some(wanted) = wanted {
        let missing: Vec<String> = wanted
            .into_iter()
            .filter(|name| models.iter().all(|model| model.name != *name))
            .collect();
        if !missing.is_empty() {
            return Err(E2eError::UnknownModels { root, missing });
        }
    }
    if models.is_empty() && env_flag_enabled(ENV_E2E_REQUIRE_MODELS) {
        return Err(E2eError::NoCheckpoints { root });
    }
    Ok(models)
}

fn requested_model_names() -> Result<Option<Vec<String>>, E2eError> {
    match env::var(ENV_E2E_MODELS) {
        Ok(list) => Ok(Some(
            list.split(MODEL_LIST_SEPARATOR)
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
                .collect(),
        )),
        Err(VarError::NotPresent) => Ok(None),
        Err(source) => Err(E2eError::Env {
            name: ENV_E2E_MODELS,
            source,
        }),
    }
}

/// Checkpoint directories under `root` as `(name, dir, weight bytes)`, sorted by name. A missing
/// default root holds none; a missing explicit root is an error.
fn checkpoint_dirs(
    root: &Path,
    explicit_root: bool,
) -> Result<Vec<(String, PathBuf, u64)>, E2eError> {
    let io_error = |source| E2eError::Io {
        path: root.to_path_buf(),
        source,
    };
    let entries = match fs::read_dir(root) {
        Ok(entries) => entries,
        Err(err) if err.kind() == io::ErrorKind::NotFound && !explicit_root => {
            return Ok(Vec::new());
        }
        Err(source) => return Err(io_error(source)),
    };
    let mut checkpoints = Vec::new();
    for entry in entries {
        let entry = entry.map_err(io_error)?;
        let dir = entry.path();
        if !dir.join(CONFIG_FILE).is_file() {
            continue;
        }
        if !dir.join(SINGLE_SHARD_WEIGHTS_FILE).is_file()
            && !dir.join(SHARDED_WEIGHTS_INDEX_FILE).is_file()
        {
            continue;
        }
        let weight_bytes = safetensors_bytes(&dir)?;
        if weight_bytes > 0 {
            let name = entry.file_name().to_string_lossy().into_owned();
            checkpoints.push((name, dir, weight_bytes));
        }
    }
    checkpoints.sort();
    Ok(checkpoints)
}

/// Total size of the `.safetensors` files in `dir`.
fn safetensors_bytes(dir: &Path) -> Result<u64, E2eError> {
    let io_error = |source| E2eError::Io {
        path: dir.to_path_buf(),
        source,
    };
    let mut total = 0;
    for entry in fs::read_dir(dir).map_err(io_error)? {
        let entry = entry.map_err(io_error)?;
        if entry
            .path()
            .extension()
            .is_some_and(|extension| extension == SAFETENSORS_EXTENSION)
        {
            total += entry.metadata().map_err(io_error)?.len();
        }
    }
    Ok(total)
}

/// Compute backend of one matrix row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum E2eBackend {
    /// Host CPU reference path.
    Cpu,
    /// Vulkan compute device (Mesa Lavapipe on hosts without a GPU).
    Vulkan,
}

impl E2eBackend {
    /// Name used by `flm --backend` and in reports.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cpu => DEVICE_NAME_CPU,
            Self::Vulkan => DEVICE_NAME_VULKAN,
        }
    }
}

impl fmt::Display for E2eBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Outcome of one (checkpoint, backend) row: the checked answer or the failure.
#[derive(Debug)]
struct E2eRow {
    model: String,
    backend: E2eBackend,
    elapsed: Duration,
    outcome: Result<String, String>,
}

/// Per-row results of one entry point's inference matrix.
///
/// A failing row does not stop the others, so one report shows every broken checkpoint.
#[derive(Debug)]
pub struct E2eMatrix {
    entry_point: &'static str,
    rows: Vec<E2eRow>,
    notes: Vec<String>,
}

impl E2eMatrix {
    /// Starts an empty matrix for `entry_point`, for example `"flm run"`.
    #[must_use]
    pub const fn new(entry_point: &'static str) -> Self {
        Self {
            entry_point,
            rows: Vec::new(),
            notes: Vec::new(),
        }
    }

    /// Discovers the checkpoints to run and notes each one that is skipped.
    ///
    /// Checkpoints above the default weight budget run only with [`ENV_TEST_REAL_WEIGHTS`] or
    /// [`ENV_E2E_REQUIRE_MODELS`] set.
    ///
    /// # Errors
    /// Returns [`E2eError::NoCheckpoints`] when nothing is found and [`ENV_E2E_REQUIRE_MODELS`] is
    /// set, [`E2eError::UnknownModels`] when [`ENV_E2E_MODELS`] names a directory that is not a
    /// checkpoint, and [`E2eError::Env`], [`E2eError::Io`] or [`E2eError::Tokenizer`] when the
    /// configuration or a checkpoint cannot be read.
    pub fn models(&mut self) -> Result<Vec<E2eModel>, E2eError> {
        let discovered = discover_checkpoints()?;
        if discovered.is_empty() {
            self.notes.push(format!(
                "no checkpoint found; set {ENV_E2E_REQUIRE_MODELS}=1 to fail instead of skipping"
            ));
        }
        let opted_in = env_flag_enabled(ENV_E2E_REQUIRE_MODELS) || real_weights_enabled();
        let (run, skipped): (Vec<E2eModel>, Vec<E2eModel>) = discovered
            .into_iter()
            .partition(|model| opted_in || model.weight_bytes <= DEFAULT_SUITE_MAX_WEIGHT_BYTES);
        for model in skipped {
            self.notes.push(format!(
                "{} skipped: {} B of weights exceeds {DEFAULT_SUITE_MAX_WEIGHT_BYTES} B; set \
                 {ENV_TEST_REAL_WEIGHTS}=1 or {ENV_E2E_REQUIRE_MODELS}=1 to run it",
                model.name, model.weight_bytes
            ));
        }
        Ok(run)
    }

    /// Whether the Vulkan rows run, given the outcome of a Vulkan device probe.
    ///
    /// A failed probe skips the Vulkan rows, noted in the report, unless [`ENV_REQUIRE_GPU`] is
    /// set.
    ///
    /// # Errors
    /// Returns [`E2eError::VulkanRequired`] when the probe failed and [`ENV_REQUIRE_GPU`] is set.
    pub fn vulkan_available(&mut self, vulkan_probe: Result<(), String>) -> Result<bool, E2eError> {
        match vulkan_probe {
            Ok(()) => Ok(true),
            Err(detail) if require_gpu_env() => Err(E2eError::VulkanRequired { detail }),
            Err(detail) => {
                self.notes.push(format!(
                    "{DEVICE_NAME_VULKAN} rows skipped, no device: {detail}"
                ));
                Ok(false)
            }
        }
    }

    /// Backends to run: the CPU always, Vulkan as decided by [`Self::vulkan_available`].
    ///
    /// # Errors
    /// Propagates [`Self::vulkan_available`] errors.
    pub fn backends(
        &mut self,
        vulkan_probe: Result<(), String>,
    ) -> Result<Vec<E2eBackend>, E2eError> {
        Ok(if self.vulkan_available(vulkan_probe)? {
            vec![E2eBackend::Cpu, E2eBackend::Vulkan]
        } else {
            vec![E2eBackend::Cpu]
        })
    }

    /// Records one row that started at `started`.
    pub fn record(
        &mut self,
        model: &E2eModel,
        backend: E2eBackend,
        started: Instant,
        outcome: Result<String, String>,
    ) {
        self.rows.push(E2eRow {
            model: model.name.clone(),
            backend,
            elapsed: started.elapsed(),
            outcome,
        });
    }

    /// Renders the report.
    ///
    /// # Errors
    /// Returns [`E2eError::RowsFailed`] carrying the report when any row failed.
    pub fn finish(self) -> Result<String, E2eError> {
        let report = self.to_string();
        if self.rows.iter().any(|row| row.outcome.is_err()) {
            Err(E2eError::RowsFailed(report))
        } else {
            Ok(report)
        }
    }
}

impl fmt::Display for E2eMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let passed: usize = self
            .rows
            .iter()
            .map(|row| match &row.outcome {
                Ok(_ans) => 1usize,
                Err(_err) => 0usize,
            })
            .sum();
        writeln!(
            f,
            "{}: {passed} of {} rows passed",
            self.entry_point,
            self.rows.len()
        )?;
        for row in &self.rows {
            let (verdict, detail) = match &row.outcome {
                Ok(answer) => (VERDICT_PASS, format!("{answer:?}")),
                Err(problem) => (VERDICT_FAIL, problem.clone()),
            };
            let (model, backend, elapsed) = (&row.model, row.backend, row.elapsed);
            writeln!(
                f,
                "  {verdict} {model} on {backend} in {elapsed:.1?}: {detail}"
            )?;
        }
        for note in &self.notes {
            writeln!(f, "  note: {note}")?;
        }
        Ok(())
    }
}

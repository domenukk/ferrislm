// verification-level: V5
//! `L149.E.1`: `flm run` answers a known fact on every local checkpoint, on CPU and Vulkan.
//!
//! Each row runs the real `flm` binary twice with greedy sampling and checks the streamed answer
//! a user sees: it names the fact, leaks no template, role, tool or think tags, and repeats
//! exactly. Checkpoints are discovered by `flm_testkit::e2e_models`; set
//! `FLM_E2E_REQUIRE_MODELS=1` to fail when none is present. Real checkpoints need an optimised
//! build: `cargo test --release -p flm-cli --test test_e2e_real_checkpoint_inference`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};

use flm_engine::device::{DevicePreference, select_compute_device};
use flm_testkit::e2e_models::{
    E2eBackend, E2eMatrix, E2eModel, ENV_E2E_MODELS, ENV_E2E_MODELS_DIR, FACT_ANSWER,
    FACT_MAX_TOKENS, FACT_PROMPT, check_repeatable,
};
use serde::Deserialize;

const FLM_BIN: &str = env!("CARGO_BIN_EXE_flm");
const ENTRY_POINT: &str = "flm run";
const FIXTURE_MANIFEST_FILE: &str = "fixture_manifest.json";
const DEFAULT_COMPACT_CHECKPOINT_REL: &str = "../../models/qwen3.5-0.8b";
const TOKENIZER_FILE: &str = "tokenizer.json";
const SAFETENSORS_EXT: &str = "safetensors";
const MAX_CPU_REF_WEIGHT_BYTES: u64 = 256 * 1024 * 1024;
const RAW_PIECE_MARKERS: [char; 3] = ['\u{FFFD}', '\u{0120}', '\u{2581}'];
/// Status lines `flm run` prints before the streamed answer (`crates/flm-cli/src/cmd/run.rs`).
const STATUS_LINE_PREFIXES: [&str; 2] = ["ExecutionPlan: ", "FitPlan: "];
/// Trailing `stderr` lines quoted when a run fails.
const STDERR_TAIL_LINES: usize = 20;

const fn default_true() -> bool {
    true
}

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

/// Runs `flm run` once on `model_dir` and returns the streamed answer.
fn flm_run_dir(model_dir: &Path, backend: E2eBackend) -> Result<String, String> {
    let output = Command::new(FLM_BIN)
        .arg("run")
        .arg(model_dir)
        .args(["--prompt", FACT_PROMPT])
        .args(["--max-tokens", &FACT_MAX_TOKENS.to_string()])
        .args(["--greedy", "--no-thinking"])
        .args(["--backend", backend.name()])
        .stdin(Stdio::null())
        .output()
        .map_err(|err| format!("cannot spawn {FLM_BIN}: {err}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let lines: Vec<&str> = stderr.lines().collect();
        let tail = lines
            .iter()
            .skip(lines.len().saturating_sub(STDERR_TAIL_LINES))
            .copied()
            .collect::<Vec<_>>()
            .join("\n");
        return Err(format!("`flm run` exited with {}:\n{tail}", output.status));
    }
    let stdout =
        String::from_utf8(output.stdout).map_err(|err| format!("stdout is not UTF-8: {err}"))?;
    Ok(streamed_answer(&stdout))
}

/// Runs `flm run` once and returns the streamed answer.
fn flm_run(model: &E2eModel, backend: E2eBackend) -> Result<String, String> {
    flm_run_dir(model.dir(), backend)
}

/// Drops the status lines that precede the streamed answer.
fn streamed_answer(stdout: &str) -> String {
    stdout
        .lines()
        .skip_while(|line| {
            STATUS_LINE_PREFIXES
                .iter()
                .any(|prefix| line.starts_with(prefix))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn run_row(model: &E2eModel, backend: E2eBackend) -> Result<String, String> {
    let answer = flm_run(model, backend)?;
    model.check_answer(&answer)?;
    check_repeatable(&answer, &flm_run(model, backend)?)?;
    Ok(answer)
}

fn probe_vulkan() -> Result<(), String> {
    select_compute_device(DevicePreference::Vulkan)
        .map(drop)
        .map_err(|err| err.to_string())
}

fn checkpoint_weight_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0_u64;
    for entry in entries {
        let Ok(entry) = entry else { continue };
        if entry
            .path()
            .extension()
            .is_some_and(|ext| ext == SAFETENSORS_EXT)
            && let Ok(meta) = entry.metadata()
        {
            total = total.saturating_add(meta.len());
        }
    }
    total
}

fn check_answer_for_dir(model_dir: &Path, answer: &str) -> Result<(), String> {
    let tok_path = model_dir.join(TOKENIZER_FILE);
    let raw = fs::read(&tok_path).map_err(|err| format!("read {}: {err}", tok_path.display()))?;
    let parsed: TokenizerAddedTokens = serde_json::from_slice(&raw)
        .map_err(|err| format!("parse {}: {err}", tok_path.display()))?;
    for tok in parsed.added_tokens {
        if tok.special && !tok.content.trim().is_empty() && answer.contains(tok.content.as_str()) {
            return Err(format!("leaked {:?} into {answer:?}", tok.content));
        }
    }
    if let Some(raw_piece) = RAW_PIECE_MARKERS.iter().find(|c| answer.contains(**c)) {
        return Err(format!("raw tokenizer piece {raw_piece:?} in {answer:?}"));
    }
    if !answer.to_lowercase().contains(&FACT_ANSWER.to_lowercase()) {
        return Err(format!("{answer:?} does not name {FACT_ANSWER:?}"));
    }
    Ok(())
}

fn default_compact_checkpoint_dir() -> Option<PathBuf> {
    if std::env::var_os(ENV_E2E_MODELS_DIR).is_some() || std::env::var_os(ENV_E2E_MODELS).is_some()
    {
        return None;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(DEFAULT_COMPACT_CHECKPOINT_REL);
    (dir.join(TOKENIZER_FILE).is_file() && checkpoint_weight_bytes(&dir) > 0).then_some(dir)
}

#[test]
fn flm_run_answers_on_every_local_checkpoint_and_backend() {
    let mut matrix = E2eMatrix::new(ENTRY_POINT);
    let models: Vec<E2eModel> = matrix
        .models()
        .unwrap_or_else(|err| panic!("{err}"))
        .into_iter()
        .filter(|m| !m.dir().join(FIXTURE_MANIFEST_FILE).is_file())
        .collect();
    let backends = matrix
        .backends(probe_vulkan())
        .unwrap_or_else(|err| panic!("{err}"));
    for model in &models {
        let weight_bytes = checkpoint_weight_bytes(model.dir());
        for &backend in &backends {
            if backend == E2eBackend::Cpu && weight_bytes > MAX_CPU_REF_WEIGHT_BYTES {
                continue;
            }
            let started = Instant::now();
            let outcome = run_row(model, backend);
            matrix.record(model, backend, started, outcome);
        }
    }
    if models.is_empty()
        && backends.contains(&E2eBackend::Vulkan)
        && let Some(compact_dir) = default_compact_checkpoint_dir()
    {
        let first = flm_run_dir(&compact_dir, E2eBackend::Vulkan)
            .unwrap_or_else(|err| panic!("compact Vulkan flm run failed: {err}"));
        check_answer_for_dir(&compact_dir, &first)
            .unwrap_or_else(|err| panic!("compact Vulkan answer validation failed: {err}"));
        let second = flm_run_dir(&compact_dir, E2eBackend::Vulkan)
            .unwrap_or_else(|err| panic!("compact Vulkan repeat flm run failed: {err}"));
        check_repeatable(&first, &second)
            .unwrap_or_else(|err| panic!("compact Vulkan repeatability failed: {err}"));
    }
    let report = matrix.finish().unwrap_or_else(|err| panic!("{err}"));
    println!("{report}");
}

// verification-level: V7
//! Acceptance and Gate R regression tests for `L163.A.1` & `B.67`:
//! 1. `scripts/bench_vs_llama.py::llama_tokens` passes `--no-escape` to `llama-tokenize` so raw
//!    file corpora containing literal `\x64` (`C:\Program Files (x86)\Windows Kits\10\Lib\...\x64`)
//!    are tokenized identically to `llama-perplexity -f` (which reads raw file bytes without
//!    `string_process_escapes`).
//! 2. `scripts/bench_vs_llama.py` enforces release-binary validation (`validate_flm_binary`),
//!    prefix-cache-busting Ollama prompts (`build_uncached_ollama_prompt`), multi-backend cell
//!    isolation (`Cell.backend`), 3-way Ollama summary columns, and `--per-chunk` NLL gating.
//! 3. Causal prefix cancellation (`NLL(whole_chunk) - NLL(first_half_chunk)`) matches teacher-forced
//!    second-half `decode_step` NLL to within `1e-9` nats/token when `--no-escape` preserves the
//!    4-token `\x64` sequence (`[29905, 29916, 29953, 29946]`), and breaches `0.01` nats/token
//!    under Gate R when `--no-escape` is omitted (`[29881]`, shifting the scored window by 9 tokens).
#![cfg(test)]

use std::{path::PathBuf, process::Command};

use flm_common::{Error, Result};
use flm_engine::{
    decode::decode_step,
    eval::{
        GOLDEN_SEEDED_MODEL_SEED, build_seeded_test_engine, negative_log_likelihood_f64, perplexity,
    },
};

/// Llama `SentencePiece` token IDs for literal `\`, `x`, `6`, `4` (`--no-escape`).
const LITERAL_X64_TOKENS: [u32; 4] = [29905, 29916, 29953, 29946];

/// Llama `SentencePiece` token ID for escaped `'d'` (`0x64`) when `--no-escape` is omitted.
const ESCAPED_X64_TOKEN: u32 = 29881;

/// Maximum allowed per-token mean NLL drift (nats/token) on chunk 9 (`L163.A.1`).
const MAX_CHUNK9_NATS_PER_TOK_DIFF: f64 = 0.01;

/// Exact causal cancellation identity tolerance (`whole - prefix` vs direct teacher-forced second half).
const CAUSAL_CANCELLATION_IDENTITY_TOL: f64 = 1e-9;

/// Construct a deterministic 64-token slice modeling chunk 9's three Windows SDK `\x64` paths
/// (`\um\x64`, `\lib\x64\uwp`, `\ucrt\x64`) followed by continuation tokens.
fn build_chunk9_token_streams() -> (Vec<u32>, Vec<u32>) {
    let prefix: [u32; 6] = [315, 29905, 1389, 29905, 395, 29905];
    let between_1_2: [u32; 5] = [29905, 7654, 29905, 1042, 29905];
    let between_2_3: [u32; 6] = [29905, 29884, 9123, 29905, 8812, 29905];
    let tail: [u32; 35] = [
        411, 523, 619, 731, 845, 912, 1033, 1147, 1261, 1379, 1483, 1597, 1709, 1823, 1931, 2053,
        2161, 2273, 2389, 2503, 2617, 2731, 2843, 2957, 3067, 3181, 3299, 3413, 3527, 3643, 3761,
        3877, 3989, 4111, 4229,
    ];

    let mut unescaped = Vec::with_capacity(64);
    unescaped.extend_from_slice(&prefix);
    unescaped.extend_from_slice(&LITERAL_X64_TOKENS);
    unescaped.extend_from_slice(&between_1_2);
    unescaped.extend_from_slice(&LITERAL_X64_TOKENS);
    unescaped.extend_from_slice(&between_2_3);
    unescaped.extend_from_slice(&LITERAL_X64_TOKENS);
    unescaped.extend_from_slice(&tail);

    // When `llama-tokenize` runs without `--no-escape`, each 4-token `\x64` collapses to `29881`
    // (`'d'`), shifting all subsequent tokens left by 9 positions and pulling 9 extra trailing
    // tokens into the 64-token chunk window.
    let mut escaped = Vec::with_capacity(64);
    escaped.extend_from_slice(&prefix);
    escaped.push(ESCAPED_X64_TOKEN);
    escaped.extend_from_slice(&between_1_2);
    escaped.push(ESCAPED_X64_TOKEN);
    escaped.extend_from_slice(&between_2_3);
    escaped.push(ESCAPED_X64_TOKEN);
    escaped.extend_from_slice(&tail);
    escaped.extend_from_slice(&[4337, 4447, 4561, 4673, 4787, 4899, 5011, 5123, 5237]);

    (unescaped, escaped)
}

#[test]
fn test_l163_bench_vs_llama_script_no_escape_ollama_uncached_multi_backend_and_per_chunk_gate()
-> Result<()> {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let script_path = repo_root.join("scripts/bench_vs_llama.py");
    let py_check = r#"
import importlib.util, pathlib, sys, tempfile

script_path = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("bench_vs_llama", script_path)
mod = importlib.util.module_from_spec(spec)
sys.modules["bench_vs_llama"] = mod
spec.loader.exec_module(mod)

# 1. Verify debug binary rejection safeguard (`validate_flm_binary`).
try:
    mod.validate_flm_binary(pathlib.Path("/repo/target/debug/flm"))
    raise AssertionError("validate_flm_binary must reject target/debug/flm by default")
except ValueError:
    pass
mod.validate_flm_binary(pathlib.Path("/repo/target/debug/flm"), allow_debug=True)
mod.validate_flm_binary(pathlib.Path("/repo/target/release/flm"))

# 2. Verify `build_uncached_ollama_prompt` generates distinct prompts across every (round, rep).
prompts = {
    mod.build_uncached_ollama_prompt(64, round_idx, rep_idx)
    for round_idx in range(2)
    for rep_idx in range(3)
}
assert len(prompts) == 6, f"expected 6 distinct uncached prompts, got {len(prompts)}"

# 3. Verify `summarize` and `write_reports` isolate backends and include Ollama medians.
cell_cpu = mod.Cell("stories15M.gguf", 4, mod.Phase.PROMPT, 128, backend="cpu")
cell_vk = mod.Cell("stories15M.gguf", 4, mod.Phase.PROMPT, 128, backend="vulkan")
assert cell_cpu != cell_vk
samples = [
    mod.Sample(mod.Engine.FLM, cell_cpu, 22000.0, 10.0, 0, 10.0, 11.0),
    mod.Sample(mod.Engine.LLAMA, cell_cpu, 15000.0, 10.0, 0, 10.0, 11.0),
    mod.Sample(mod.Engine.OLLAMA, cell_cpu, 3000.0, 10.0, 0, 10.0, 11.0),
    mod.Sample(mod.Engine.FLM, cell_vk, 45000.0, 10.0, 0, 10.0, 11.0),
    mod.Sample(mod.Engine.LLAMA, cell_vk, 38000.0, 10.0, 0, 10.0, 11.0),
]
verdicts = mod.summarize(samples)
assert len(verdicts) == 2
assert verdicts[0].cell.backend == "cpu"
assert verdicts[0].ollama_median == 3000.0
assert abs(verdicts[0].flm_over_ollama - (22000.0 / 3000.0)) < 1e-6
assert verdicts[1].cell.backend == "vulkan"
assert verdicts[1].ollama_median is None
with tempfile.TemporaryDirectory() as tmp:
    out_dir = pathlib.Path(tmp)
    mod.write_reports(out_dir, verdicts, samples, [])
    md = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "backend" in md and "ollama t/s" in md and "vulkan" in md

# 4. Verify `llama_tokens` passes `--no-escape` and `cmd_ppl_gate --per-chunk` gates chunk NLL.
captured_tokenize_cmds = []
def fake_run_pass(cmd, env=None, with_stderr=False):
    if "llama-tokenize" in cmd[0]:
        captured_tokenize_cmds.append(list(cmd))
        return "[" + ", ".join(str(i + 1) for i in range(16)) + "]"
    if "llama-perplexity" in cmd[0]:
        return "[1]7.389056,\nFinal estimate: PPL = 7.3891 +/- 0.1"
    # flm eval --ppl: 16 tokens -> whole has 15 scored tokens, prefix (first=4, len=5) has 4 scored tokens.
    # Scored in chunk = 15 - 4 = 11 tokens; target NLL = 2.0 nats/tok -> whole=30.0, prefix=8.0 -> diff=22.0.
    ids_file = pathlib.Path(cmd[cmd.index("--ppl") + 1])
    tok_list = [int(x) for x in ids_file.read_text().split()]
    scored = len(tok_list) - 1
    nll_sum = scored * 2.0
    return f"nll_sum={nll_sum:.6f} tokens={scored}"

mod.run = fake_run_pass
args_pass = mod.parse_args([
    "--flm", "/repo/target/release/flm",
    "--llama-bin-dir", "/bin",
    "ppl-gate",
    "--model", "tinyllama.gguf",
    "--corpus", "corpus.txt",
    "--ctx", "8",
    "--per-chunk",
])
rc_pass = mod.cmd_ppl_gate(args_pass)
assert rc_pass == 0, f"expected PASS (0), got {rc_pass}"
assert "--no-escape" in captured_tokenize_cmds[0], f"missing --no-escape: {captured_tokenize_cmds[0]}"

# Gate R: if chunk NLL shifts by +0.2724 nats/tok (as when --no-escape is omitted on chunk 9),
# `cmd_ppl_gate --per-chunk` must return non-zero (FAIL).
def fake_run_shifted(cmd, env=None, with_stderr=False):
    if "llama-tokenize" in cmd[0]:
        return "[" + ", ".join(str(i + 1) for i in range(16)) + "]"
    if "llama-perplexity" in cmd[0]:
        return "[1]7.389056,\nFinal estimate: PPL = 7.3891 +/- 0.1"
    ids_file = pathlib.Path(cmd[cmd.index("--ppl") + 1])
    tok_list = [int(x) for x in ids_file.read_text().split()]
    scored = len(tok_list) - 1
    rate = 2.2724 if scored > 4 else 2.0
    return f"nll_sum={scored * rate:.6f} tokens={scored}"

mod.run = fake_run_shifted
rc_fail = mod.cmd_ppl_gate(args_pass)
assert rc_fail == 1, f"Gate R: shifted chunk NLL must fail ppl-gate (got {rc_fail})"
"#;

    let output = Command::new("python3")
        .arg("-c")
        .arg(py_check)
        .arg(&script_path)
        .output()
        .map_err(Error::Io)?;
    assert!(
        output.status.success(),
        "bench_vs_llama.py unit & Gate R checks failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(())
}

#[test]
fn test_l163_chunk9_causal_prefix_cancellation_and_gate_r_shift_detection() -> Result<()> {
    let (unescaped_raw, escaped_raw) = build_chunk9_token_streams();
    assert_eq!(unescaped_raw.len(), 64);
    assert_eq!(escaped_raw.len(), 64);

    let mut engine = build_seeded_test_engine(GOLDEN_SEEDED_MODEL_SEED)?;
    let vocab_size = u32::try_from(engine.model.config.vocab_size).map_err(|err| {
        Error::InvalidShape(format!("vocab_size conversion failed in test: {err}"))
    })?;
    let bos_token = 1_u32 % vocab_size;
    let unescaped_ids: Vec<u32> = unescaped_raw.iter().map(|&t| t % vocab_size).collect();
    let escaped_ids: Vec<u32> = escaped_raw.iter().map(|&t| t % vocab_size).collect();

    // 1. Compute reference per-token NLLs on the scored second half `(first + 1)..n_ctx` (`33..64`,
    //    31 scored targets) using direct teacher-forced `decode_step` with BOS in slot 0, matching
    //    `llama-perplexity -c 64`.
    let n_ctx = 64usize;
    let first = n_ctx >> 1;
    let mut chunk_with_bos = Vec::with_capacity(n_ctx);
    chunk_with_bos.push(bos_token);
    if let Some(tail) = unescaped_ids.get(1..n_ctx) {
        chunk_with_bos.extend_from_slice(tail);
    }

    let mut ref_session = engine.create_session()?;
    let mut logits = vec![0.0_f32; engine.model.config.vocab_size];
    let mut direct_second_half_nll_sum = 0.0_f64;
    let mut direct_scored_tokens = 0_u32;
    for step_idx in 0..(chunk_with_bos.len() - 1) {
        let input_tok = chunk_with_bos.get(step_idx).copied().unwrap_or(bos_token);
        let target_offset = step_idx + 1;
        decode_step(&engine.model, input_tok, &mut ref_session, &mut logits)?;
        if target_offset > first {
            let target_tok = chunk_with_bos
                .get(target_offset)
                .copied()
                .unwrap_or(bos_token);
            direct_second_half_nll_sum +=
                negative_log_likelihood_f64(&logits, target_tok as usize)?;
            direct_scored_tokens += 1;
        }
    }
    assert_eq!(direct_scored_tokens, 31);
    let direct_mean_nll = direct_second_half_nll_sum / f64::from(direct_scored_tokens);

    // 2. Compute the same chunk's NLL via `bench_vs_llama.py::cmd_ppl_gate`'s causal cancellation:
    //    `whole_report = perplexity(chunk_with_bos, ctx=64, stride=64)` minus
    //    `prefix_report = perplexity(chunk_with_bos[..=first], ctx=33, stride=33)`.
    let whole_report = perplexity(&mut engine, &chunk_with_bos, n_ctx, n_ctx)?;
    let prefix_slice = chunk_with_bos.get(..=first).unwrap_or(&chunk_with_bos);
    let prefix_report = perplexity(
        &mut engine,
        prefix_slice,
        prefix_slice.len(),
        prefix_slice.len(),
    )?;
    let cancelled_scored = whole_report.tokens.saturating_sub(prefix_report.tokens);
    assert_eq!(cancelled_scored, u64::from(direct_scored_tokens));
    let cancelled_mean_nll =
        (whole_report.nll_sum - prefix_report.nll_sum) / f64::from(direct_scored_tokens);

    let identity_diff = (cancelled_mean_nll - direct_mean_nll).abs();
    assert!(
        identity_diff <= CAUSAL_CANCELLATION_IDENTITY_TOL,
        "causal prefix cancellation NLL ({cancelled_mean_nll:.9}) must equal direct second-half NLL ({direct_mean_nll:.9}) within {CAUSAL_CANCELLATION_IDENTITY_TOL} (diff={identity_diff:.3e})"
    );

    // 3. Gate R: when `--no-escape` is omitted (`escaped_ids`), the 3 `\x64` collapses shift the
    //    scored window `[33..64]` by 9 tokens and cause the chunk NLL to diverge by > 0.01 nats/tok.
    let mut escaped_chunk_with_bos = Vec::with_capacity(n_ctx);
    escaped_chunk_with_bos.push(bos_token);
    if let Some(tail) = escaped_ids.get(1..n_ctx) {
        escaped_chunk_with_bos.extend_from_slice(tail);
    }
    let escaped_whole = perplexity(&mut engine, &escaped_chunk_with_bos, n_ctx, n_ctx)?;
    let escaped_prefix_slice = escaped_chunk_with_bos
        .get(..=first)
        .unwrap_or(&escaped_chunk_with_bos);
    let escaped_prefix = perplexity(
        &mut engine,
        escaped_prefix_slice,
        escaped_prefix_slice.len(),
        escaped_prefix_slice.len(),
    )?;
    let escaped_mean_nll =
        (escaped_whole.nll_sum - escaped_prefix.nll_sum) / f64::from(direct_scored_tokens);
    let escaped_drift = (escaped_mean_nll - direct_mean_nll).abs();
    assert!(
        escaped_drift > MAX_CHUNK9_NATS_PER_TOK_DIFF,
        "Gate R: 9-token shift from missing --no-escape must breach {MAX_CHUNK9_NATS_PER_TOK_DIFF} nats/tok (got {escaped_drift:.4})"
    );

    Ok(())
}

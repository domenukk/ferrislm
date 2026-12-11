// verification-level: V5
//! Hermetic prompt test suite for ferrisLM (`L8.8`, `L182.B`,
//! `docs/design/conformance_and_benchmarks.md` §9.6).
//!
//! Asserts Trap T1 clamp guard fires == 0 across reasoning, code generation,
//! multilingual UTF-8 roundtrip, and long-context prompts, while guaranteeing
//! zero writes to the repository working tree during `cargo test`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock, atomic::Ordering},
};

use flm_common::{GenerationConfig, Result};
use flm_engine::{
    Engine, SessionState, decode_step, prefill, sample_greedy,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::ModelConfig;
use flm_testkit::{
    gpu::require_gpu_env,
    tiny_model::TinyModelSpec,
    tiny_tokenizer::{TINY_MODEL_VOCAB_SIZE, write_tiny_tokenizer},
};
use flm_tokenizer::{BpeTokenizer, ChatMessage, ChatTemplate, ThinkingOption, Tokenizer};
use gpu_compute::ComputeDevice;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const PARENT_REL: &str = "../..";
const EDGE0_MODELS_REL: &str = "models/edge0-8b";
const TOKENIZER_FILENAME: &str = "tokenizer.json";
const SAFETENSORS_FILENAME: &str = "model.safetensors";
const REPO_SNAPSHOTS_REL: &str = "tests/snapshots";
const SNAPSHOTS_SUBDIR: &str = "snapshots";
const SNAPSHOT_FILE_PREFIX: &str = "prompt_";
const SNAPSHOT_FILE_EXT: &str = ".json";

const SEED_PROMPT_SUITE_MODEL: u64 = 0x182B_0808_5EED;
const HERMETIC_NUM_LAYERS: usize = 2;
const HERMETIC_NUM_EXPERTS: usize = 8;
const HERMETIC_HIDDEN_SIZE: usize = 64;
const HERMETIC_INTERMEDIATE_SIZE: usize = 128;
const HERMETIC_GROUP_SIZE: usize = 64;
const HERMETIC_MAX_POS_EMBEDDINGS: usize = 1024;

const DECODE_STEPS: usize = 4;
const PREVIEW_TOKEN_COUNT: usize = 10;
const MIN_LONG_CONTEXT_TOKENS: usize = 80;
const DOC_PREVIEW_CHARS: usize = 80;

const THINK_OPEN_TAG: &str = "<think>";
const DOMAIN_REASONING: &str = "reasoning";
const DOMAIN_CODE_GENERATION: &str = "code_generation";
const DOMAIN_LONG_CONTEXT: &str = "long_context";
const DOMAIN_MULTILINGUAL_PREFIX: &str = "multilingual_";
const DOMAIN_HERMETIC_PROBE: &str = "hermetic_probe";

const PROMPT_REASONING: &str = "A farmer has 15 sheep, and all but 8 die. How many sheep are left alive? Think through this step by step.";
const PROMPT_CODE_GEN: &str =
    "Write a Python function to compute GCD:\n\ndef gcd(a: int, b: int) -> int:\n";
const PROMPT_LONG_DOC: &str = "In high-throughput large language model inference architectures, memory bandwidth is the primary computational bottleneck during the autoregressive token generation phase. Mixture of Experts (MoE) architectures alleviate this constraint by conditionally activating a sparse subset of expert weights per token. The Flm architecture partitions expert weights into contiguous 4-bit affine quantized slices and streams required bundles on-demand through memory-mapped I/O, maintaining throughput within a strict 1.1 GB memory budget.\n\nQuestion: What is the primary bottleneck in LLM inference? Answer:";

const MULTILINGUAL_SAMPLES: [(&str, &str); 4] = [
    ("chinese", "你好，请解释混合专家模型（MoE）的优势。"),
    (
        "japanese",
        "こんにちは。人工知能の発展について教えてください。",
    ),
    (
        "french",
        "Bonjour le monde! La tour Eiffel est magnifique à Paris.",
    ),
    (
        "german",
        "Guten Tag! Flm ist eine schnelle Inferenz-Engine für Sprachmodelle.",
    ),
];

type TestEnginePair = (Arc<Engine>, Arc<dyn Tokenizer>);

fn repo_root() -> PathBuf {
    let candidate = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(PARENT_REL);
    if candidate.join(REPO_SNAPSHOTS_REL).is_dir() {
        candidate
    } else {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    }
}

fn real_models_dir() -> PathBuf {
    repo_root().join(EDGE0_MODELS_REL)
}

fn build_compute_device() -> Result<Arc<dyn ComputeDevice>> {
    match gpu_compute::vulkan::Context::new() {
        Ok(vk) => Ok(Arc::new(vk)),
        Err(err) => {
            if require_gpu_env() {
                return Err(flm_common::Error::Compute(format!(
                    "FLM_REQUIRE_GPU set and Vulkan Context::new failed: {err}"
                )));
            }
            tracing::info!(
                error = %err,
                "Vulkan unavailable in test_prompt_suite; falling back to CpuDevice"
            );
            Ok(Arc::new(flm_ops::CpuDevice::new()))
        }
    }
}

fn load_hermetic_tiny_tokenizer() -> Result<Arc<dyn Tokenizer>> {
    let tmp = tempfile::tempdir()?;
    let tok_path = write_tiny_tokenizer(tmp.path(), TINY_MODEL_VOCAB_SIZE)?;
    let tok = BpeTokenizer::from_file(&tok_path)?;
    let arc: Arc<dyn Tokenizer> = Arc::new(tok);
    Ok(arc)
}

fn build_hermetic_engine(ctx: Arc<dyn ComputeDevice>) -> Result<TestEnginePair> {
    let tok = load_hermetic_tiny_tokenizer()?;
    let spec = TinyModelSpec {
        num_layers: HERMETIC_NUM_LAYERS,
        num_experts: HERMETIC_NUM_EXPERTS,
        hidden_size: HERMETIC_HIDDEN_SIZE,
        intermediate_size: HERMETIC_INTERMEDIATE_SIZE,
        group_size: HERMETIC_GROUP_SIZE,
        vocab_size: tok.vocab_size(),
    };
    let mut cfg = ModelConfig::from_json_str(&spec.config_json_string())?;
    cfg.max_position_embeddings = HERMETIC_MAX_POS_EMBEDDINGS;
    let model = Arc::new(build_seeded_random_model(
        ctx,
        &cfg,
        SEED_PROMPT_SUITE_MODEL,
    ));
    let engine = Engine::new(model, Arc::clone(&tok), GenerationConfig::default())?;
    Ok((Arc::new(engine), tok))
}

fn init_test_engine() -> Result<TestEnginePair> {
    let ctx = build_compute_device()?;
    let real_dir = real_models_dir();
    if flm_testkit::real_weights_enabled() && real_dir.join(SAFETENSORS_FILENAME).is_file() {
        let tok_path = real_dir.join(TOKENIZER_FILENAME);
        let tok: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::from_file(&tok_path)?);
        let engine = Engine::load(ctx, real_dir)?;
        return Ok((Arc::new(engine), tok));
    }
    build_hermetic_engine(ctx)
}

fn get_test_engine() -> TestEnginePair {
    static SHARED: OnceLock<TestEnginePair> = OnceLock::new();
    SHARED
        .get_or_init(|| init_test_engine().expect("initialize prompt suite engine"))
        .clone()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PromptSnapshot {
    domain: String,
    prompt: String,
    input_tokens_len: usize,
    first_10_token_ids: Vec<u32>,
    generated_token_ids: Vec<u32>,
    decoded_output: String,
    t1_clip_guard_fires: usize,
}

#[derive(Debug, Clone)]
struct PromptRunResult {
    generated_tokens: Vec<u32>,
    decoded_output: String,
    t1_fires: usize,
}

fn write_and_verify_snapshot_in_dir(
    base_dir: &Path,
    domain: &str,
    prompt: &str,
    tokens: &[u32],
    res: &PromptRunResult,
) -> std::io::Result<(PathBuf, PromptSnapshot)> {
    let snapshots_dir = base_dir.join(SNAPSHOTS_SUBDIR);
    std::fs::create_dir_all(&snapshots_dir)?;
    let snapshot = PromptSnapshot {
        domain: domain.to_owned(),
        prompt: prompt.to_owned(),
        input_tokens_len: tokens.len(),
        first_10_token_ids: tokens.iter().copied().take(PREVIEW_TOKEN_COUNT).collect(),
        generated_token_ids: res.generated_tokens.clone(),
        decoded_output: res.decoded_output.clone(),
        t1_clip_guard_fires: res.t1_fires,
    };
    let json = serde_json::to_string_pretty(&snapshot)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
    let file_path =
        snapshots_dir.join(format!("{SNAPSHOT_FILE_PREFIX}{domain}{SNAPSHOT_FILE_EXT}"));
    std::fs::write(&file_path, &json)?;
    let roundtrip_text = std::fs::read_to_string(&file_path)?;
    let roundtrip: PromptSnapshot = serde_json::from_str(&roundtrip_text)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
    if roundtrip != snapshot {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "PromptSnapshot JSON round-trip mismatch",
        ));
    }
    Ok((file_path, roundtrip))
}

/// Persists a `PromptSnapshot` strictly inside an isolated `tempfile::TempDir`,
/// verifying serialization round-trip without touching any repository directory.
fn save_snapshot(
    domain: &str,
    prompt: &str,
    tokens: &[u32],
    res: &PromptRunResult,
) -> std::io::Result<PromptSnapshot> {
    let tmp = tempfile::tempdir()?;
    let root = repo_root();
    assert!(
        !tmp.path().starts_with(&root),
        "Hermetic snapshot tempdir {} must live outside repository root {}",
        tmp.path().display(),
        root.display()
    );
    let (_written_path, snapshot) =
        write_and_verify_snapshot_in_dir(tmp.path(), domain, prompt, tokens, res)?;
    Ok(snapshot)
}

fn run_prompt_inference(
    engine: &Engine,
    tokenizer: &dyn Tokenizer,
    prompt_tokens: &[u32],
    num_decode: usize,
) -> Result<PromptRunResult> {
    let mut session = SessionState::from_config(&engine.model.config);
    let mut logits = vec![0.0f32; engine.model.config.vocab_size];

    prefill(
        &engine.model,
        prompt_tokens,
        &mut session,
        None,
        &mut logits,
    )?;
    assert_eq!(session.step, prompt_tokens.len());
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "Prefill logits must be finite"
    );

    let mut gen_tokens = Vec::with_capacity(num_decode);
    let mut curr = sample_greedy(&logits)?;
    gen_tokens.push(curr);

    for _ in 1..num_decode {
        decode_step(&engine.model, curr, &mut session, &mut logits)?;
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "Decode logits must be finite"
        );
        curr = sample_greedy(&logits)?;
        gen_tokens.push(curr);
    }

    let decoded = tokenizer.decode(&gen_tokens, false)?;
    let t1_fires = engine.model.clip_guard_counter.load(Ordering::Relaxed);
    Ok(PromptRunResult {
        generated_tokens: gen_tokens,
        decoded_output: decoded,
        t1_fires,
    })
}

fn fingerprint_directory(dir: &Path) -> std::io::Result<BTreeMap<String, (u64, [u8; 32])>> {
    let mut out = BTreeMap::new();
    if !dir.exists() {
        return Ok(out);
    }
    for entry_res in std::fs::read_dir(dir)? {
        let entry = entry_res?;
        let path = entry.path();
        if path.is_file() {
            let bytes = std::fs::read(&path)?;
            let mut hasher = Sha256::new();
            hasher.update(&bytes);
            let digest: [u8; 32] = hasher.finalize().into();
            let name = entry.file_name().to_string_lossy().into_owned();
            let byte_len = u64::try_from(bytes.len()).expect("file length fits u64");
            out.insert(name, (byte_len, digest));
        }
    }
    Ok(out)
}

#[test]
fn test_prompt_reasoning_domain() {
    let (engine, tokenizer) = get_test_engine();
    let tpl = ChatTemplate::new().with_thinking(ThinkingOption::On);
    let formatted = tpl
        .render(&[ChatMessage::user(PROMPT_REASONING)], true)
        .expect("Render reasoning chat template");
    assert!(
        formatted.contains(THINK_OPEN_TAG),
        "Must contain thinking block opening tag"
    );

    let prompt_tokens = tokenizer.encode(&formatted, true).expect("encode prompt");
    assert!(!prompt_tokens.is_empty(), "Prompt tokens must not be empty");

    let res = run_prompt_inference(&engine, tokenizer.as_ref(), &prompt_tokens, DECODE_STEPS)
        .expect("Run reasoning prompt inference");
    assert_eq!(res.t1_fires, 0, "Trap T1 clamp guard must not fire");
    assert_eq!(res.generated_tokens.len(), DECODE_STEPS);

    let s =
        save_snapshot(DOMAIN_REASONING, PROMPT_REASONING, &prompt_tokens, &res).expect("snapshot");
    assert_eq!(s.domain, DOMAIN_REASONING);
    assert_eq!(s.t1_clip_guard_fires, 0);
}

#[test]
fn test_prompt_code_generation_domain() {
    let (engine, tokenizer) = get_test_engine();
    let prompt_tokens = tokenizer
        .encode(PROMPT_CODE_GEN, true)
        .expect("encode code prompt");
    assert_ne!(prompt_tokens.len(), 0);

    let res = run_prompt_inference(&engine, tokenizer.as_ref(), &prompt_tokens, DECODE_STEPS)
        .expect("Run code generation prompt inference");
    assert_eq!(res.t1_fires, 0, "Trap T1 clamp guard must not fire");
    assert_eq!(res.generated_tokens.len(), DECODE_STEPS);

    let s = save_snapshot(
        DOMAIN_CODE_GENERATION,
        PROMPT_CODE_GEN,
        &prompt_tokens,
        &res,
    )
    .expect("snapshot");
    assert_eq!(s.domain, DOMAIN_CODE_GENERATION);
    assert_eq!(s.generated_token_ids.len(), DECODE_STEPS);
    assert_eq!(s.t1_clip_guard_fires, 0);
}

#[test]
fn test_prompt_multilingual_domain() {
    let (engine, tokenizer) = get_test_engine();

    for (lang, text) in MULTILINGUAL_SAMPLES {
        let tokens = tokenizer.encode(text, true).expect("encode multilingual");
        assert!(
            !tokens.is_empty(),
            "Language {lang} tokens must not be empty"
        );
        let roundtrip = tokenizer.decode(&tokens, true).expect("decode tokens");
        assert_eq!(
            roundtrip, text,
            "Language {lang} must round-trip losslessly"
        );

        let res = run_prompt_inference(&engine, tokenizer.as_ref(), &tokens, DECODE_STEPS)
            .expect("Run multilingual prompt inference");
        assert_eq!(
            res.t1_fires, 0,
            "Trap T1 clamp guard must not fire for {lang}"
        );
        assert_eq!(res.generated_tokens.len(), DECODE_STEPS);

        let domain = format!("{DOMAIN_MULTILINGUAL_PREFIX}{lang}");
        let s = save_snapshot(&domain, text, &tokens, &res).expect("snapshot");
        assert_eq!(s.domain, domain);
        assert_eq!(s.t1_clip_guard_fires, 0);
    }
}

#[test]
fn test_prompt_long_context_domain() {
    let (engine, tokenizer) = get_test_engine();
    let prompt_tokens = tokenizer
        .encode(PROMPT_LONG_DOC, true)
        .expect("encode long prompt");
    assert!(
        prompt_tokens.len() >= MIN_LONG_CONTEXT_TOKENS,
        "Must have >= {MIN_LONG_CONTEXT_TOKENS} tokens, got {}",
        prompt_tokens.len()
    );

    let res = run_prompt_inference(&engine, tokenizer.as_ref(), &prompt_tokens, DECODE_STEPS)
        .expect("Run long context prompt inference");
    assert_eq!(res.t1_fires, 0, "Trap T1 clamp guard must not fire");
    assert_eq!(res.generated_tokens.len(), DECODE_STEPS);

    let preview = format!(
        "{}... [len {} chars]",
        &PROMPT_LONG_DOC[..DOC_PREVIEW_CHARS],
        PROMPT_LONG_DOC.len()
    );
    let s =
        save_snapshot(DOMAIN_LONG_CONTEXT, &preview, &prompt_tokens, &res).expect("save snapshot");
    assert_eq!(s.domain, DOMAIN_LONG_CONTEXT);
    assert_eq!(s.generated_token_ids.len(), DECODE_STEPS);
    assert_eq!(s.t1_clip_guard_fires, 0);
}

#[test]
fn test_prompt_suite_snapshot_io_is_strictly_hermetic() {
    let root_snapshots = repo_root().join(REPO_SNAPSHOTS_REL);
    let crate_snapshots = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(REPO_SNAPSHOTS_REL);

    let before_root = fingerprint_directory(&root_snapshots).expect("fingerprint root snapshots");
    let before_crate =
        fingerprint_directory(&crate_snapshots).expect("fingerprint crate snapshots");
    assert!(
        !before_root.is_empty(),
        "Committed tests/snapshots fixtures must exist in repository"
    );

    // Validate all committed snapshot fixtures deserialize cleanly and record 0 T1 clamp fires.
    for file_name in before_root.keys() {
        let path = root_snapshots.join(file_name);
        let content = std::fs::read_to_string(&path).expect("read committed snapshot JSON");
        let parsed: PromptSnapshot =
            serde_json::from_str(&content).expect("parse committed snapshot JSON");
        assert_eq!(
            parsed.t1_clip_guard_fires, 0,
            "Committed snapshot {file_name} must have 0 T1 clamp fires"
        );
        assert!(
            !parsed.generated_token_ids.is_empty(),
            "Committed snapshot {file_name} must record generated tokens"
        );
    }

    // Exercise isolated TempDir lifecycle and verify cleanup on drop + zero repo mutation.
    let probe_res = PromptRunResult {
        generated_tokens: vec![17, 42, 99, 128],
        decoded_output: "hermetic output".to_owned(),
        t1_fires: 0,
    };
    let escaped_tmp_path = {
        let tmp = tempfile::tempdir().expect("create isolated tempdir");
        let (written, snap) = write_and_verify_snapshot_in_dir(
            tmp.path(),
            DOMAIN_HERMETIC_PROBE,
            "probe prompt",
            &[3, 14, 15, 92],
            &probe_res,
        )
        .expect("write snapshot into isolated tempdir");
        assert!(written.is_file(), "Snapshot file must exist inside TempDir");
        assert_eq!(snap.domain, DOMAIN_HERMETIC_PROBE);
        tmp.path().to_path_buf()
    };
    assert!(
        !escaped_tmp_path.exists(),
        "TempDir must remove ephemeral snapshot directory on drop"
    );

    let after_root = fingerprint_directory(&root_snapshots).expect("re-fingerprint root snapshots");
    let after_crate =
        fingerprint_directory(&crate_snapshots).expect("re-fingerprint crate snapshots");
    assert_eq!(
        before_root, after_root,
        "tests/snapshots must remain byte-identical during cargo test"
    );
    assert_eq!(
        before_crate, after_crate,
        "crates/flm-cli/tests/snapshots must remain byte-identical during cargo test"
    );
}

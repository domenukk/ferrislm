#![forbid(unsafe_code)]
//! Shared cross-platform, cross-process-safe test fixture helpers for `flm-tokenizer` integration tests.

use std::{
    fs::{self, OpenOptions},
    path::{Path, PathBuf},
    process::Command,
    sync::{
        Mutex, OnceLock, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

use flm_get::{HubClientConfig, HubTransport, ReqwestHubTransport};
use tempfile::TempDir;

const EDGE0_8B_TOKENIZER_URL: &str =
    "https://huggingface.co/Edge0/Edge0-8B-A1B-preview/resolve/main/tokenizer.json";

static IN_PROCESS_DOWNLOAD_LOCK: Mutex<()> = Mutex::new(());
static PART_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Which tokenizer test fixture directory to resolve or materialize.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TokenizerFixtureKind {
    /// Optional `models/edge0-8b` directory (downloads `tokenizer.json` via `flm-get` under `File::lock` when opted in).
    OptionalEdge08b,
    /// `flm-tiny` Bailing fixture (`0x9F, 0xA0, 0xAD` omitted) generated via `scripts/gen_tiny_hf_fixture.py`.
    FlmTiny,
    /// Standard `tiny-flm` fixture (full UTF-8/emoji coverage) generated via `scripts/gen_tiny_hf_fixture.py`.
    TinyFlm,
    /// `models/minicpm5-2b` directory or synthesized `TempDir` fixture with `<|im_start|>`/`<|im_end|>`.
    Minicpm5_2b,
}

fn find_python_bin() -> &'static str {
    ["python3", "python"]
        .into_iter()
        .find(|candidate| {
            Command::new(candidate)
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success())
        })
        .unwrap_or("python3")
}

fn should_download_optional_models() -> bool {
    [
        "FLM_TEST_REAL_WEIGHTS",
        "FLM_E2E_REQUIRE_MODELS",
        "FLM_DOWNLOAD_TEST_MODELS",
    ]
    .into_iter()
    .any(|k| std::env::var(k).is_ok_and(|v| v == "1"))
}

fn edge0_8b_base_dir() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidate = manifest_dir.join("../../models/edge0-8b");
    if candidate.exists() {
        candidate
    } else {
        PathBuf::from("models/edge0-8b")
    }
}

fn resolve_optional_edge0_8b_dir() -> Option<PathBuf> {
    let base_dir = edge0_8b_base_dir();
    let tok_path = base_dir.join("tokenizer.json");
    if tok_path.is_file() {
        return Some(base_dir);
    }
    if !should_download_optional_models() {
        return None;
    }
    let _in_proc = IN_PROCESS_DOWNLOAD_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if tok_path.is_file() {
        return Some(base_dir);
    }
    fs::create_dir_all(&base_dir).expect("create models/edge0-8b dir");
    let lock_path = base_dir.join(".tokenizer_download.lock");
    let lock_file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .expect("open cross-process download lockfile");
    lock_file
        .lock()
        .expect("acquire cross-platform std::fs::File::lock");
    if tok_path.is_file() {
        return Some(base_dir);
    }
    let seq = PART_COUNTER.fetch_add(1, Ordering::Relaxed);
    let part_path = base_dir.join(format!(".tokenizer.json.{}.{seq}.part", std::process::id()));
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build current-thread tokio runtime for flm-get download");
    let bytes = rt
        .block_on(async {
            let transport = ReqwestHubTransport::from_config(&HubClientConfig::default());
            transport.get_json(EDGE0_8B_TOKENIZER_URL, None).await
        })
        .unwrap_or_else(|err| {
            panic!("failed downloading {EDGE0_8B_TOKENIZER_URL} via flm-get: {err}")
        });
    fs::write(&part_path, &bytes).expect("write downloaded tokenizer.json part file");
    fs::rename(&part_path, &tok_path).expect("atomic rename tokenizer.json part file");
    drop(lock_file);
    Some(base_dir)
}

const BAILING_ARCH_MARKER: &str = "FlmForCausalLM";
const CONFIG_JSON_NAME: &str = "config.json";
const TOKENIZER_JSON_NAME: &str = "tokenizer.json";

fn is_bailing_flm_tiny_dir(dir: &Path) -> bool {
    if !dir.join(TOKENIZER_JSON_NAME).is_file() {
        return false;
    }
    match fs::read_to_string(dir.join(CONFIG_JSON_NAME)) {
        Ok(cfg_text) => cfg_text.contains(BAILING_ARCH_MARKER),
        Err(_err) => false,
    }
}

fn resolve_flm_tiny_dir() -> PathBuf {
    static TINY_DIR: OnceLock<TempDir> = OnceLock::new();
    let on_disk = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/flm-tiny");
    if is_bailing_flm_tiny_dir(&on_disk) {
        return on_disk;
    }
    TINY_DIR
        .get_or_init(|| {
            let td = TempDir::new().expect("create flm-tiny temp dir");
            let out_dir = td.path().join("flm-tiny");
            let script =
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/gen_tiny_hf_fixture.py");
            let status = Command::new(find_python_bin())
                .arg(&script)
                .arg(&out_dir)
                .status()
                .expect("run gen_tiny_hf_fixture.py");
            assert!(status.success(), "gen_tiny_hf_fixture.py failed");
            td
        })
        .path()
        .join("flm-tiny")
}

fn resolve_tiny_flm_dir() -> PathBuf {
    static TINY_FLM_DIR: OnceLock<TempDir> = OnceLock::new();
    TINY_FLM_DIR
        .get_or_init(|| {
            let td = TempDir::new().expect("create tiny-flm temp dir");
            let script =
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/gen_tiny_hf_fixture.py");
            let status = Command::new(find_python_bin())
                .arg(&script)
                .arg(td.path())
                .status()
                .expect("run gen_tiny_hf_fixture.py");
            assert!(status.success(), "gen_tiny_hf_fixture.py failed");
            td
        })
        .path()
        .to_path_buf()
}

#[derive(serde::Serialize)]
struct SynthAddedToken<'a> {
    id: u32,
    content: &'a str,
    single_word: bool,
    lstrip: bool,
    rstrip: bool,
    normalized: bool,
    special: bool,
}

#[derive(serde::Serialize)]
struct SynthBpeModel<'a> {
    #[serde(rename = "type")]
    model_type: &'a str,
    vocab: std::collections::BTreeMap<String, u32>,
    merges: Vec<String>,
}

#[derive(serde::Serialize)]
struct SynthTokenizerJson<'a> {
    version: &'a str,
    added_tokens: Vec<SynthAddedToken<'a>>,
    model: SynthBpeModel<'a>,
}

#[derive(serde::Serialize)]
struct SynthTokenizerConfig<'a> {
    bos_token: &'a str,
    eos_token: &'a str,
}

fn resolve_minicpm5_2b_dir() -> PathBuf {
    static MINICPM_DIR: OnceLock<TempDir> = OnceLock::new();
    let on_disk = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/minicpm5-2b");
    if on_disk.join("tokenizer.json").is_file() {
        return on_disk;
    }
    MINICPM_DIR
        .get_or_init(|| {
            let td = TempDir::new().expect("create minicpm5-2b temp dir");
            let tmpl_src = on_disk.join("chat_template.tmpl.md");
            if tmpl_src.is_file() {
                fs::copy(&tmpl_src, td.path().join("chat_template.tmpl.md"))
                    .expect("copy minicpm5-2b chat_template.tmpl.md");
            }
            let mut vocab = std::collections::BTreeMap::new();
            let mut next_id = 0_u32;
            for ch in (' '..='~').chain(['\n', '\t']) {
                vocab.insert(ch.to_string(), next_id);
                next_id += 1;
            }
            let im_start_id = next_id;
            vocab.insert("<|im_start|>".to_owned(), im_start_id);
            let im_end_id = im_start_id + 1;
            vocab.insert("<|im_end|>".to_owned(), im_end_id);
            let tok_json = SynthTokenizerJson {
                version: "1.0",
                added_tokens: vec![
                    SynthAddedToken {
                        id: im_start_id,
                        content: "<|im_start|>",
                        single_word: false,
                        lstrip: false,
                        rstrip: false,
                        normalized: false,
                        special: true,
                    },
                    SynthAddedToken {
                        id: im_end_id,
                        content: "<|im_end|>",
                        single_word: false,
                        lstrip: false,
                        rstrip: false,
                        normalized: false,
                        special: true,
                    },
                ],
                model: SynthBpeModel {
                    model_type: "BPE",
                    vocab,
                    merges: Vec::new(),
                },
            };
            let cfg_json = SynthTokenizerConfig {
                bos_token: "<|im_start|>",
                eos_token: "<|im_end|>",
            };
            fs::write(
                td.path().join("tokenizer.json"),
                serde_json::to_vec_pretty(&tok_json).expect("serialize minicpm5-2b tokenizer.json"),
            )
            .expect("write minicpm5-2b tokenizer.json");
            fs::write(
                td.path().join("tokenizer_config.json"),
                serde_json::to_vec_pretty(&cfg_json)
                    .expect("serialize minicpm5-2b tokenizer_config.json"),
            )
            .expect("write minicpm5-2b tokenizer_config.json");
            td
        })
        .path()
        .to_path_buf()
}

/// Resolves or materializes the requested [`TokenizerFixtureKind`].
pub(crate) fn resolve_fixture_dir(kind: TokenizerFixtureKind) -> Option<PathBuf> {
    let all_kinds = [
        TokenizerFixtureKind::OptionalEdge08b,
        TokenizerFixtureKind::FlmTiny,
        TokenizerFixtureKind::TinyFlm,
        TokenizerFixtureKind::Minicpm5_2b,
    ];
    assert!(all_kinds.contains(&kind));
    match kind {
        TokenizerFixtureKind::OptionalEdge08b => resolve_optional_edge0_8b_dir(),
        TokenizerFixtureKind::FlmTiny => Some(resolve_flm_tiny_dir()),
        TokenizerFixtureKind::TinyFlm => Some(resolve_tiny_flm_dir()),
        TokenizerFixtureKind::Minicpm5_2b => Some(resolve_minicpm5_2b_dir()),
    }
}

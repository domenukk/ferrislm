//! Named constants for `flm-get` endpoints, timeouts, environment variables, and markers.

/// Default base URL for Hugging Face Hub.
pub const DEFAULT_HF_BASE_URL: &str = "https://huggingface.co";

/// Alternate official `www.` base URL for Hugging Face Hub.
pub const OFFICIAL_HF_WWW_BASE_URL: &str = "https://www.huggingface.co";

/// Default base URL for `ModelScope` Hub.
pub const DEFAULT_MODELSCOPE_BASE_URL: &str = "https://modelscope.cn";

/// Default git revision (branch) for model repositories.
pub const DEFAULT_REVISION: &str = "main";

/// Default HTTP User-Agent header sent by `flm-get` client.
pub const DEFAULT_USER_AGENT: &str = concat!("ferrisLM-get/", env!("CARGO_PKG_VERSION"));

/// Environment variable name for Hugging Face authentication token.
pub const ENV_HF_TOKEN: &str = "HF_TOKEN";

/// Fallback environment variable name for Hugging Face authentication token.
pub const ENV_HUGGING_FACE_HUB_TOKEN: &str = "HUGGING_FACE_HUB_TOKEN";

/// Environment variable name for overriding the default Hugging Face endpoint URL.
pub const ENV_HF_ENDPOINT: &str = "HF_ENDPOINT";

/// Environment variable name to enforce offline airplane mode.
pub const ENV_FLM_OFFLINE: &str = "FLM_OFFLINE";

/// Environment variable name for Hugging Face offline mode compatibility.
pub const ENV_HF_HUB_OFFLINE: &str = "HF_HUB_OFFLINE";

/// Default streaming write buffer chunk size (1 MiB).
pub const DEFAULT_CHUNK_SIZE_BYTES: usize = 1024 * 1024;

/// Default maximum retry attempts on transient network or range errors.
pub const DEFAULT_MAX_RETRIES: usize = 6;

/// Default file size threshold (`200 MiB`) at or above which `execute_single_file_attempt`
/// partitions transfers into `N` concurrent byte ranges (`L106.H.1`).
pub const MULTIPART_THRESHOLD_BYTES: u64 = 200 * 1024 * 1024;

/// Default minimum byte size per part (`100 MiB`) for multi-stream range transfers (`L106.H.1`).
pub const MIN_MULTIPART_PART_BYTES: u64 = 100 * 1024 * 1024;

/// Default maximum number of concurrent byte-range parts (`16`, `L106.H.1`).
pub const MAX_MULTIPART_PARTS: usize = 16;

/// Default per-part hard-error retry budget (`6` attempts; stall reconnects do not decrement this budget, `L106.H.1`).
pub const DEFAULT_PART_HARD_RETRY_BUDGET: usize = 6;

/// Maximum per-part stall reconnect attempts (`16`) before incrementing the hard-error retry budget (`L106.H.1`).
pub const MAX_PART_STALL_RECONNECTS: usize = 16;

/// Maximum `.safetensors` JSON header byte length (`100 MiB`) buffered in RAM before alignment padding.
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100 * 1024 * 1024;

/// Default HTTP connect timeout in seconds.
pub const DEFAULT_CONNECT_TIMEOUT_SECS: u64 = 30;

/// Default base retry backoff in milliseconds.
pub const DEFAULT_RETRY_BACKOFF_MS: u64 = 1000;

/// Default upper bound on repository files transferred concurrently by `download_repo` (`L84.D.1`).
pub const MAX_PARALLEL_FILE_DOWNLOADS: usize = 4;

/// Reason attached to `HubError::UnsupportedPlatform` when a filesystem repository download is
/// requested on `wasm32`, where only the OPFS path of `flm-web` can store model files (`L84.D.3`).
pub const WASM32_FILESYSTEM_DOWNLOAD_UNSUPPORTED: &str =
    "filesystem repository download is unavailable on wasm32; use the flm-web OPFS hub client";

/// Minimum elapsed seconds before calculating throughput metrics to prevent division by near-zero.
pub const MIN_ELAPSED_SECS_FOR_METRICS: f64 = 0.0001;

/// Milliseconds per second for time conversions.
pub const MILLISECONDS_PER_SECOND: f64 = 1000.0;

/// Marker filename written to target model directory while download is in progress.
pub const FILE_DOWNLOADING_MARKER: &str = ".downloading";

/// Marker filename written to target model directory if download fails.
pub const FILE_FAILED_MARKER: &str = ".failed";

/// Sidecar JSON filename recording verified file sizes and cryptographic digests (`L67.4.6`).
pub const FILE_VERIFIED_MANIFEST: &str = ".flm_verified.json";

/// Canonical schema version for `.flm_verified.json` (`L67.4.6`).
pub const VERIFIED_MANIFEST_SCHEMA_VERSION: u32 = 1;

/// Temporary file suffix appended during active downloads before atomic rename.
pub const PART_SUFFIX: &str = ".part";

/// Canonical Hugging Face repository owner for `edge0-8b` and `edge0-35b` models.
pub const DEFAULT_HF_OWNER: &str = "Edge0"; // edge0-8b / edge0-35b

/// Canonical Hugging Face repository ID for short model alias `edge0-8b`.
pub const ALIAS_REPO_8B: &str = "Edge0/Edge0-8B-A1B-preview";

/// Canonical Hugging Face repository ID for short model alias `edge0-35b`.
pub const ALIAS_REPO_35B: &str = "Edge0/Edge0-35B-A3B-preview";

/// Canonical Hugging Face repository ID for short model alias `edge0-32b` (alias for 35B preview).
pub const ALIAS_REPO_32B: &str = "Edge0/Edge0-35B-A3B-preview";

/// Canonical Hugging Face repository ID for short model alias `edge0-120b` (`Q3_K` `StrataPack`).
pub const ALIAS_REPO_120B: &str = "Edge0/Edge0-120B-q3k";

/// Canonical Hugging Face repository ID for short model alias `edge0-120b-nvfp4` (`NVFP4` `StrataPack`).
pub const ALIAS_REPO_120B_NVFP4: &str = "Edge0/Edge0-120B-NVFP4";

/// Canonical Hugging Face repository ID for short model alias `edge0-145b` (`Q3_K` `StrataPack`).
pub const ALIAS_REPO_145B: &str = "Edge0/Edge0-145B-q3k";

/// Canonical Hugging Face repository ID for short model alias `edge0-145b-nvfp4` (`NVFP4` `StrataPack`).
pub const ALIAS_REPO_145B_NVFP4: &str = "Edge0/Edge0-145B-NVFP4";

/// Canonical Hugging Face repository ID for short model alias `gemma-4-e2b` (`Gemma-4-E2B` 4-bit).
pub const ALIAS_REPO_GEMMA4_E2B: &str = "mlx-community/gemma-4-e2b-it-4bit";

/// Canonical Hugging Face repository ID for short model alias `gemma-4-e4b` (`Gemma-4-E4B` 4-bit).
pub const ALIAS_REPO_GEMMA4_E4B: &str = "lmstudio-community/gemma-4-E4B-it-MLX-4bit";

/// Canonical Hugging Face repository ID for short model alias `qwen3.5-0.8b` (`Qwen3.5-0.8B` 4-bit).
pub const ALIAS_REPO_QWEN35_0_8B: &str = "mlx-community/Qwen3.5-0.8B-MLX-4bit";

/// Canonical Hugging Face repository ID for short model alias `qwen3.5-2b` (`Qwen3.5-2B` 4-bit).
pub const ALIAS_REPO_QWEN35_2B: &str = "mlx-community/Qwen3.5-2B-MLX-4bit";

/// Canonical Hugging Face repository ID for short model alias `qwen3.5-4b` (`Qwen3.5-4B` 4-bit).
pub const ALIAS_REPO_QWEN35_4B: &str = "mlx-community/Qwen3.5-4B-MLX-4bit";

/// Canonical Hugging Face repository ID for short model alias `qwen3.5-9b` (`Qwen3.5-9B` 4-bit).
pub const ALIAS_REPO_QWEN35_9B: &str = "lmstudio-community/Qwen3.5-9B-MLX-4bit";

/// Canonical Hugging Face repository ID for short model alias `qwen3.8-27b` (`Qwen3.8-27B` 4-bit).
pub const ALIAS_REPO_QWEN38_27B: &str = "lmstudio-community/Qwen3.8-27B-MLX-4bit";

/// Canonical Hugging Face repository ID for short model alias `inkling-2-mini` (`Inkling-2-Mini` GGUF).
pub const ALIAS_REPO_INKLING2_MINI: &str = "unsloth/Inkling-2-Mini-GGUF";

/// Canonical Hugging Face repository ID for short model alias `gigachat4-37b` (`GigaChat4-37B-A4B` 4-bit).
pub const ALIAS_REPO_GIGACHAT4_37B: &str = "Xylolabs/GigaChat4-37B-A4B-MLX-4bit";

/// Short model alias string for the 8B model.
pub const SHORT_ALIAS_8B: &str = "edge0-8b";

/// Short model alias string for the 35B model.
pub const SHORT_ALIAS_35B: &str = "edge0-35b";

/// Short model alias string for the 32B model (colloquial alias for the 35B preview).
pub const SHORT_ALIAS_32B: &str = "edge0-32b";

/// Short model alias string for `Edge0-120B` (`Q3_K` `StrataPack`).
pub const SHORT_ALIAS_120B: &str = "edge0-120b";

/// Short model alias string for `Edge0-120B` (`NVFP4` `StrataPack`).
pub const SHORT_ALIAS_120B_NVFP4: &str = "edge0-120b-nvfp4";

/// Short model alias string for `Edge0-145B` (`Q3_K` `StrataPack`).
pub const SHORT_ALIAS_145B: &str = "edge0-145b";

/// Short model alias string for `Edge0-145B` (`NVFP4` `StrataPack`).
pub const SHORT_ALIAS_145B_NVFP4: &str = "edge0-145b-nvfp4";

/// Short model alias string for `Gemma-4-E2B` (4-bit).
pub const SHORT_ALIAS_GEMMA4_E2B: &str = "gemma-4-e2b";

/// Short model alias string for `Gemma-4-E4B` (4-bit).
pub const SHORT_ALIAS_GEMMA4_E4B: &str = "gemma-4-e4b";

/// Short model alias string for `Qwen3.5-0.8B` (4-bit).
pub const SHORT_ALIAS_QWEN35_0_8B: &str = "qwen3.5-0.8b";

/// Short model alias string for `Qwen3.5-2B` (4-bit).
pub const SHORT_ALIAS_QWEN35_2B: &str = "qwen3.5-2b";

/// Short model alias string for `Qwen3.5-4B` (4-bit).
pub const SHORT_ALIAS_QWEN35_4B: &str = "qwen3.5-4b";

/// Short model alias string for `Qwen3.5-9B` (4-bit).
pub const SHORT_ALIAS_QWEN35_9B: &str = "qwen3.5-9b";

/// Short model alias string for `Qwen3.8-27B` (4-bit).
pub const SHORT_ALIAS_QWEN38_27B: &str = "qwen3.8-27b";

/// Short model alias string for `Inkling-2-Mini` (GGUF).
pub const SHORT_ALIAS_INKLING2_MINI: &str = "inkling-2-mini";

/// Short model alias string for `GigaChat4-37B-A4B` (4-bit).
pub const SHORT_ALIAS_GIGACHAT4_37B: &str = "gigachat4-37b";

/// Host total physical RAM ceiling (`24 GiB`) at or below which `StrataDownloadProfile::Auto`
/// selects `StrataDownloadProfile::MobileLowRam` (`L191.A`).
pub const STRATA_AUTO_LOW_RAM_THRESHOLD_BYTES: u64 = 24 * 1024 * 1024 * 1024;

/// Minimum file size (`256 MiB`) at or above which cross-directory LFS deduplication may trust
/// an older `.flm_verified.json` record without re-streaming the entire blob (`L191.A`).
pub const LFS_DEDUP_MANIFEST_TRUST_MIN_BYTES: u64 = 256 * 1024 * 1024;

/// Expected ASCII hex character length of a Git LFS SHA-256 `oid` (`64`, `L191.A`).
pub const LFS_SHA256_HEX_LEN: usize = 64;

/// Free-space margin required on top of a download's own size, so that a completed
/// transfer never leaves the target filesystem with nothing left.
pub const DISK_BUDGET_MARGIN_BYTES: u64 = 64 * 1024 * 1024;

/// Numerator for the `1.05x` (`105 / 100`) storage quota preflight requirement (`L67.4.7`).
pub const QUOTA_HEADROOM_NUMERATOR: u128 = 105;

/// Denominator for the `1.05x` (`105 / 100`) storage quota preflight requirement (`L67.4.7`).
pub const QUOTA_HEADROOM_DENOMINATOR: u128 = 100;

/// HTTP status code `401 Unauthorized`.
pub const HTTP_STATUS_UNAUTHORIZED: u16 = 401;

/// HTTP status code `403 Forbidden`.
pub const HTTP_STATUS_FORBIDDEN: u16 = 403;

/// HTTP status code `404 Not Found`.
pub const HTTP_STATUS_NOT_FOUND: u16 = 404;

/// HTTP status code `416 Range Not Satisfiable`.
pub const HTTP_STATUS_RANGE_NOT_SATISFIABLE: u16 = 416;

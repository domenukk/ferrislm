//! Cross-platform OS Local Model Teacher & Reward Judge distillation engine (`crates/flm-train`).
//!
//! Enables training local `flm` models and QLoRA/LOMO adapters from zero-RAM out-of-process
//! OS-provided on-device inference APIs across all frontends:
//! - **iOS / iPadOS (`iOS 26+`)**: Apple `FoundationModels.framework` (`SystemLanguageModel.default` /
//!   `LanguageModelSession` running on the Apple Neural Engine in `modelcatalogd` at `0 B` app `jetsam` cost).
//! - **macOS (`macOS 26+`)**: Apple `FoundationModels.framework` (`SystemLanguageModel.default`).
//! - **Android (`Android 14+`)**: Google `AICore` / ML Kit `GenAI` (`Gemini Nano` on NPU/TPU at `0 B` app heap cost).
//! - **Web (`wasm32`)**: Browser Built-In Prompt API (`window.ai.languageModel`).
//!
//! All prompt structuring, response validation, candidate judging, token loss masking (`label_mask = 0`
//! on prompts, `1` on completions), `SFT` / `ORPO` / `DPO` dataset construction, pre-flight `ResourcePlan`
//! admission, and gradient optimization live here in Rust so every platform frontend (`Swift`, `Kotlin`,
//! `Flutter FFI`, `Web`, `CLI`) only implements a thin 2-method [`OsLocalModelBridge`].

use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, RwLock},
};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::trajectory_curator::{
    EnsembleSplitTurnGroup, PostTrainMode, PreferenceTrainingReport, PromptGradientLeakageAudit,
};

/// Default maximum completion tokens requested from an OS local model teacher.
pub const DEFAULT_OS_TEACHER_MAX_TOKENS: usize = 512;

/// Default sampling temperature for OS local model teacher completions (`0.2` for high-precision distillation).
pub const DEFAULT_OS_TEACHER_TEMPERATURE: f32 = 0.2;

/// Default context window reported by Apple `FoundationModels` (`SystemLanguageModel.default`) on iOS 26+.
pub const IOS_FOUNDATION_MODELS_DEFAULT_CONTEXT_TOKENS: usize = 4096;

/// Default context window reported by Android `AICore` (`Gemini Nano`).
pub const ANDROID_AICORE_DEFAULT_CONTEXT_TOKENS: usize = 4096;

/// Default filename for exported OS-teacher curated SFT examples.
pub const OS_TEACHER_SFT_JSONL_FILENAME: &str = "os_teacher_sft.jsonl";

/// Canonical JSON schema descriptor passed to OS runtimes (`@Generable` on iOS / JSON schema hint on Android)
/// when judging candidate branch pairs.
pub const OS_TEACHER_JUDGE_JSON_SCHEMA: &str = r#"{"type":"object","properties":{"winner_branch_index":{"type":"integer"},"loser_branch_index":{"type":"integer"},"winner_score":{"type":"number"},"loser_score":{"type":"number"},"reason":{"type":"string"}},"required":["winner_branch_index","loser_branch_index","winner_score","loser_score","reason"]}"#;

/// Cross-platform identifier for the OS-provided local model inference runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OsLocalModelRuntimeKind {
    /// Apple `FoundationModels.framework` (`SystemLanguageModel.default` / `LanguageModelSession`) on iOS/iPadOS 26+.
    IosFoundationModels,
    /// Apple `FoundationModels.framework` (`SystemLanguageModel.default`) on macOS 26+.
    MacosFoundationModels,
    /// Android `AICore` / ML Kit `GenAI` (`Gemini Nano`) system service on Android 14+.
    AndroidAiCoreGeminiNano,
    /// Browser Built-In Prompt API (`window.ai.languageModel`).
    WebBuiltInPromptApi,
    /// Custom host callback bridge (CLI / desktop / embedded host).
    CustomHostBridge,
}

impl OsLocalModelRuntimeKind {
    /// Return the canonical `snake_case` identifier for this OS runtime.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IosFoundationModels => "ios_foundation_models",
            Self::MacosFoundationModels => "macos_foundation_models",
            Self::AndroidAiCoreGeminiNano => "android_aicore_gemini_nano",
            Self::WebBuiltInPromptApi => "web_builtin_prompt_api",
            Self::CustomHostBridge => "custom_host_bridge",
        }
    }

    /// Parse a CLI or FFI string identifier into an [`OsLocalModelRuntimeKind`].
    ///
    /// # Errors
    /// Returns [`OsTeacherError::UnknownRuntimeKind`] if `raw` does not match a known runtime.
    pub fn parse_str(raw: &str) -> Result<Self, OsTeacherError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ios_foundation_models" | "ios" | "foundation_models" | "apple_foundation_models" => {
                Ok(Self::IosFoundationModels)
            }
            "macos_foundation_models" | "macos" => Ok(Self::MacosFoundationModels),
            "android_aicore_gemini_nano" | "android" | "aicore" | "gemini_nano" => {
                Ok(Self::AndroidAiCoreGeminiNano)
            }
            "web_builtin_prompt_api" | "web" | "window_ai" => Ok(Self::WebBuiltInPromptApi),
            "custom_host_bridge" | "custom" => Ok(Self::CustomHostBridge),
            other => Err(OsTeacherError::UnknownRuntimeKind(other.to_owned())),
        }
    }

    /// Return the additional in-process RAM footprint (in bytes) consumed inside the app's own address space
    /// (`jetsam` on iOS / `lmkd` on Android) by the teacher model.
    ///
    /// OS daemon runtimes (`modelcatalogd` on iOS/macOS, `AICore` on Android, browser GPU process on Web)
    /// execute out-of-process on the hardware NPU/ANE and therefore add `0 B` to the app's memory budget.
    #[must_use]
    pub const fn app_process_ram_overhead_bytes(self) -> u64 {
        match self {
            Self::IosFoundationModels
            | Self::MacosFoundationModels
            | Self::AndroidAiCoreGeminiNano
            | Self::WebBuiltInPromptApi
            | Self::CustomHostBridge => 0,
        }
    }

    /// Return whether this OS runtime exposes raw per-position vocabulary logits (`[vocab_size]`) or
    /// intermediate decoder hidden states (`h_l`).
    ///
    /// Both Apple `FoundationModels` (`LanguageModelSession`) and Android `AICore` are black-box text/schema
    /// generators and do **not** expose raw logits, so logit-based distillation (`TeacherLogitDataset` / `DSpark`)
    /// is architecturally barred and must fail loudly at plan time.
    #[must_use]
    pub const fn supports_raw_logits(self) -> bool {
        false
    }
}

/// Typed reason why an OS local model runtime is unavailable on the current device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OsModelUnavailableReason {
    /// OS version is older than required (e.g. `< iOS 26.0` for `FoundationModels` or `< Android 14` for `AICore`).
    UnsupportedOsVersion,
    /// Device `SoC` / NPU is not eligible for Apple Intelligence or Android `AICore`.
    HardwareNotEligible,
    /// User has disabled Apple Intelligence or `AICore` in system Settings.
    SystemSettingDisabled,
    /// System model weights are still downloading or provisioning in the background.
    ModelAssetsNotDownloaded,
    /// No native platform bridge (`MethodChannel` / FFI delegate) has been connected yet.
    BridgeNotConnected,
}

impl OsModelUnavailableReason {
    /// Canonical `snake_case` identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnsupportedOsVersion => "unsupported_os_version",
            Self::HardwareNotEligible => "hardware_not_eligible",
            Self::SystemSettingDisabled => "system_setting_disabled",
            Self::ModelAssetsNotDownloaded => "model_assets_not_downloaded",
            Self::BridgeNotConnected => "bridge_not_connected",
        }
    }

    /// Parse a wire reason code from Swift/Kotlin/Dart into an [`OsModelUnavailableReason`].
    #[must_use]
    pub fn parse_lossless(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "unsupported_os_version" | "unsupported_os" => Self::UnsupportedOsVersion,
            "hardware_not_eligible" | "device_not_eligible" => Self::HardwareNotEligible,
            "system_setting_disabled" | "apple_intelligence_not_enabled" | "disabled" => {
                Self::SystemSettingDisabled
            }
            "model_assets_not_downloaded" | "model_not_ready" | "downloading" => {
                Self::ModelAssetsNotDownloaded
            }
            _ => Self::BridgeNotConnected,
        }
    }
}

/// Availability state of the OS-provided local model inference API.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum OsModelAvailability {
    /// OS local model is ready for on-device inference.
    Available {
        /// Runtime family (`IosFoundationModels`, `AndroidAiCoreGeminiNano`, etc.).
        runtime_kind: OsLocalModelRuntimeKind,
        /// System model identifier reported by the OS (e.g. `"apple.foundation-models.system-default"`).
        model_id: String,
        /// Maximum context window in tokens (e.g. `4096`).
        max_context_tokens: usize,
        /// Whether the runtime supports schema-guided structured JSON generation (`@Generable` on iOS).
        supports_guided_json: bool,
    },
    /// OS local model is unavailable; training jobs targeting it must fail loudly without silent fallbacks.
    Unavailable {
        /// Runtime family probed.
        runtime_kind: OsLocalModelRuntimeKind,
        /// Structured reason code.
        reason: OsModelUnavailableReason,
        /// Diagnostic detail from the native OS framework.
        detail: String,
    },
}

impl OsModelAvailability {
    /// Return `true` iff the OS local model is [`OsModelAvailability::Available`].
    #[must_use]
    pub const fn is_available(&self) -> bool {
        matches!(self, Self::Available { .. })
    }

    /// Return the [`OsLocalModelRuntimeKind`] associated with this availability record.
    #[must_use]
    pub const fn runtime_kind(&self) -> OsLocalModelRuntimeKind {
        match self {
            Self::Available { runtime_kind, .. } | Self::Unavailable { runtime_kind, .. } => {
                *runtime_kind
            }
        }
    }
}

/// Errors produced by the OS local model teacher & judge training pipeline.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum OsTeacherError {
    /// Unknown runtime identifier string.
    #[error("unknown OS local model runtime '{0}'")]
    UnknownRuntimeKind(String),

    /// OS local model runtime is unavailable on the host device.
    #[error("OS local model runtime '{runtime_kind}' is unavailable ({reason}): {detail}")]
    RuntimeUnavailable {
        /// Runtime identifier.
        runtime_kind: String,
        /// Reason string.
        reason: String,
        /// Native diagnostic detail.
        detail: String,
    },

    /// Attempted to run raw logit distillation (`TeacherLogitDataset` / `DSpark`) against a black-box OS API.
    #[error(
        "OS runtime '{0}' does not expose raw per-token logits or hidden states; use SequenceSft, TeacherVsStudentPreference, or JudgeMultiBranchCandidates instead"
    )]
    RawLogitsUnsupportedByOsRuntime(String),

    /// Pre-flight `ResourcePlan` refused the student training job due to insufficient host/device memory.
    #[error(
        "pre-flight ResourcePlan refused student training: required {required_bytes} B exceeds available budget {available_bytes} B"
    )]
    ResourcePlanRefused {
        /// Required student training memory in bytes.
        required_bytes: u64,
        /// Available budget in bytes.
        available_bytes: u64,
    },

    /// Native bridge generation call failed or returned an empty completion.
    #[error("OS local model generation failed for prompt '{prompt_id}': {message}")]
    GenerationFailed {
        /// Prompt identifier.
        prompt_id: String,
        /// Error detail.
        message: String,
    },

    /// OS judge returned malformed JSON or out-of-range candidate branch indices.
    #[error("invalid OS teacher judge verdict for group '{group_id}': {message}")]
    InvalidJudgeVerdict {
        /// Group identifier.
        group_id: String,
        /// Parse/validation failure detail.
        message: String,
    },

    /// Underlying `flm-train` trajectory curator or step execution failure.
    #[error("training step failed: {0}")]
    TrainingFailed(String),
}

/// Single prompt request dispatched from Rust to the thin OS local model bridge (`iOS` / `Android` / `Web`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OsTeacherGenerateRequest {
    /// Unique prompt identifier for deterministic correlation.
    pub prompt_id: String,
    /// Optional system instruction passed to `LanguageModelSession(instructions:)` on iOS or `AICore` system prefix.
    pub system_instructions: Option<String>,
    /// User prompt text to complete.
    pub user_prompt: String,
    /// Maximum completion tokens to generate.
    pub max_tokens: usize,
    /// Sampling temperature (`0.0..=2.0`).
    pub temperature: f32,
    /// Optional JSON schema string when structured output (`@Generable` on iOS) is requested.
    pub response_json_schema: Option<String>,
}

/// Completion returned by the OS local model runtime (`LanguageModelSession` on iOS / `AICore` on Android).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OsTeacherCompletion {
    /// Correlated prompt identifier.
    pub prompt_id: String,
    /// Generated assistant text (or structured JSON string when `response_json_schema` was set).
    pub completion_text: String,
    /// Runtime kind that produced this completion.
    pub runtime_kind: OsLocalModelRuntimeKind,
    /// Exact OS model identifier (e.g. `"apple.foundation-models.system-default"`).
    pub model_id: String,
}

/// Prompt item with pre-tokenized IDs for sequence-level SFT or Teacher-vs-Student preference distillation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OsTeacherPromptItem {
    /// Unique prompt identifier.
    pub prompt_id: String,
    /// Optional system instructions.
    pub system_instructions: Option<String>,
    /// User prompt text.
    pub user_prompt: String,
    /// Tokenized prompt IDs (`[prompt_len]`, always masked with `label_mask = 0`).
    pub prompt_tokens: Vec<u32>,
    /// Optional local student completion text (`y_lose`) for `TeacherVsStudentPreference`.
    pub student_completion_text: Option<String>,
    /// Optional local student completion token IDs (`[lose_len]`) for `TeacherVsStudentPreference`.
    pub student_completion_tokens: Vec<u32>,
}

/// Structured preference verdict returned when the OS local model judges $M \ge 2$ candidate completions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OsTeacherJudgeVerdict {
    /// Winning candidate branch index ($0 \dots M-1$).
    pub winner_branch_index: usize,
    /// Rejected candidate branch index ($0 \dots M-1$, must differ from `winner_branch_index`).
    pub loser_branch_index: usize,
    /// Quality score assigned to the winning candidate (`0.0..=10.0`).
    pub winner_score: f32,
    /// Quality score assigned to the losing candidate (`0.0..=10.0`).
    pub loser_score: f32,
    /// Concise explanation of why the winning branch beat the losing branch.
    pub reason: String,
}

/// Distillation strategy connecting an OS local model API (`iOS FoundationModels` / `Android AICore`) to `flm-train`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "strategy", content = "mode", rename_all = "snake_case")]
pub enum OsTeacherDistilStrategy {
    /// Harvest high-signal completions from the OS local model (`label_mask = 1`) and train the student via masked SFT.
    SequenceSft,
    /// Pair the OS local model's completion (`y_win`) against the local `flm` student's completion (`y_lose`)
    /// and optimize via `ORPO` or `DPO`.
    TeacherVsStudentPreference(PostTrainMode),
    /// Use the OS local model as a zero-RAM ANE/NPU Reward Judge over $M \ge 2$ student candidate branches
    /// (`EnsembleSplitTurnGroup`) and optimize via `ORPO` or `DPO`.
    JudgeMultiBranchCandidates(PostTrainMode),
}

/// Pre-flight memory plan for an OS-teacher-driven training job (`docs/design/training_and_quant.md` §2.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OsTeacherResourcePlan {
    /// Additional RAM consumed inside the app process by the OS teacher (`0 B` for out-of-process OS daemons).
    pub teacher_app_ram_bytes: u64,
    /// Peak host RAM required by the `flm-train` student/adapter tape and optimizer states.
    pub student_host_bytes_peak: u64,
    /// Peak GPU/Metal/Vulkan device memory required by the student.
    pub student_device_bytes_peak: u64,
    /// Scratch disk space required for the curated `.jsonl` trajectory archive.
    pub scratch_disk_bytes: u64,
    /// Total app-process RAM required (`teacher_app_ram_bytes + student_host_bytes_peak`).
    pub total_app_ram_bytes_peak: u64,
    /// Available app memory budget (e.g. iOS `jetsam` or Android `lmkd` ceiling).
    pub available_budget_bytes: u64,
    /// Whether the job is admitted within `available_budget_bytes`.
    pub admitted: bool,
}

/// Receipt returned after completing an OS local model teacher training run in `flm-train`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OsTeacherTrainReceipt {
    /// OS runtime that acted as teacher/judge (`IosFoundationModels`, `AndroidAiCoreGeminiNano`, etc.).
    pub runtime_kind: OsLocalModelRuntimeKind,
    /// OS system model ID recorded in dataset provenance.
    pub teacher_model_id: String,
    /// Executed distillation strategy (`SequenceSft`, `TeacherVsStudentPreference`, or `JudgeMultiBranchCandidates`).
    pub strategy: OsTeacherDistilStrategy,
    /// Closed-form pre-flight resource plan (`teacher_app_ram_bytes == 0`).
    pub resource_plan: OsTeacherResourcePlan,
    /// Number of curated examples or preference pairs harvested from the OS local model.
    pub harvested_examples_count: usize,
    /// Number of gradient optimization steps completed on the local `flm` student/adapter.
    pub steps_completed: usize,
    /// Initial training loss (NLL for SFT, objective loss for ORPO/DPO) at step `0`.
    pub initial_loss: f32,
    /// Final training loss after `steps_completed` steps.
    pub final_loss: f32,
    /// Optional `ORPO`/`DPO` preference report (when strategy is preference-based).
    pub preference_report: Option<PreferenceTrainingReport>,
    /// Proof of `0.0` gradient leakage on system/user prompt tokens (`label_mask == 0`).
    pub prompt_leakage_audit: Option<PromptGradientLeakageAudit>,
    /// Optional path where the harvested SFT `.jsonl` dataset was persisted.
    pub exported_sft_jsonl_path: Option<PathBuf>,
}

/// Thin platform-agnostic trait implemented by any host frontend (`iOS Swift`, `Android Kotlin`, `macOS`, `Web`, `CLI`).
///
/// Frontends only need to implement [`OsLocalModelBridge::probe_availability`] and
/// [`OsLocalModelBridge::generate_completion`]. All prompt engineering, candidate pair construction,
/// structured JSON verdict parsing, token masking, and gradient updates execute in Rust.
pub trait OsLocalModelBridge: Send + Sync + std::fmt::Debug {
    /// Probe whether the OS-provided local model runtime is currently available and ready.
    fn probe_availability(&self) -> OsModelAvailability;

    /// Generate a completion from the OS-provided local model runtime.
    ///
    /// # Errors
    /// Returns [`OsTeacherError`] if the runtime is unavailable or generation fails.
    fn generate_completion(
        &self,
        req: &OsTeacherGenerateRequest,
    ) -> Result<OsTeacherCompletion, OsTeacherError>;
}

/// Request correlation identifier (`OsPromptRequestId`) for OS teacher generation.
///
/// Pairs an [`OsTeacherGenerateRequest`] with asynchronous streaming callbacks from
/// `HostDeviceBridgePlugin.{swift,kt}` or `window.ai.languageModel`.
pub type OsPromptRequestId = String;

/// Callback invoked when [`SharedOsLocalModelBridge`] dispatches an [`OsTeacherGenerateRequest`]
/// to the host FFI / `MethodChannel` / `window.ai` bridge for asynchronous streaming.
pub type OsTeacherRequestDispatchHandler =
    Arc<dyn Fn(&OsTeacherGenerateRequest) -> Result<(), String> + Send + Sync>;

#[derive(Debug, Clone)]
struct PendingOsTeacherStream {
    request: OsTeacherGenerateRequest,
    accumulated_text: String,
    completed: bool,
    error: Option<String>,
}

/// Process-wide thread-safe [`OsLocalModelBridge`] hub for FFI / `MethodChannel` synchronization
/// (`iOS FoundationModels`, `Android AICore`, `Web`).
///
/// Supports:
/// 1. Direct synchronous/callback delegation via [`SharedOsLocalModelBridge::set_delegate`],
/// 2. Asynchronous request-correlated streaming (`set_request_dispatch_handler`, `register_pending_request`,
///    `push_streaming_delta`, `complete_streaming_request`, `fail_streaming_request`), and
/// 3. Pre-staged `MethodChannel` completion queues (`submit_completion`, `set_availability`)
///    so Flutter on iOS and Android can pump prompts through `HostDeviceBridgePlugin` and hand the
///    completions to `flm-train` without blocking the UI thread.
#[derive(Debug, Clone)]
pub struct SharedOsLocalModelBridge {
    inner: Arc<RwLock<SharedOsBridgeState>>,
    wait_pair: Arc<(std::sync::Mutex<u64>, std::sync::Condvar)>,
}

struct SharedOsBridgeState {
    availability: OsModelAvailability,
    staged_completions: BTreeMap<String, OsTeacherCompletion>,
    pending_requests: BTreeMap<String, PendingOsTeacherStream>,
    delegate: Option<Arc<dyn OsLocalModelBridge>>,
    request_dispatch_handler: Option<OsTeacherRequestDispatchHandler>,
}

impl std::fmt::Debug for SharedOsBridgeState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedOsBridgeState")
            .field("availability", &self.availability)
            .field("staged_completions", &self.staged_completions)
            .field("pending_requests", &self.pending_requests)
            .field("delegate", &self.delegate)
            .field(
                "has_request_dispatch_handler",
                &self.request_dispatch_handler.is_some(),
            )
            .finish()
    }
}

impl Default for SharedOsLocalModelBridge {
    fn default() -> Self {
        Self::shared()
    }
}

impl SharedOsLocalModelBridge {
    /// Access the process-wide singleton [`SharedOsLocalModelBridge`] shared between `flm-ffi`, `flm-chat`, and `flm-train`.
    #[must_use]
    pub fn shared() -> Self {
        static GLOBAL: std::sync::OnceLock<SharedOsLocalModelBridge> = std::sync::OnceLock::new();
        GLOBAL
            .get_or_init(|| Self::new_isolated(OsLocalModelRuntimeKind::IosFoundationModels))
            .clone()
    }

    /// Create an isolated [`SharedOsLocalModelBridge`] instance (for unit and integration tests).
    #[must_use]
    pub fn new_isolated(default_runtime: OsLocalModelRuntimeKind) -> Self {
        Self {
            inner: Arc::new(RwLock::new(SharedOsBridgeState {
                availability: OsModelAvailability::Unavailable {
                    runtime_kind: default_runtime,
                    reason: OsModelUnavailableReason::BridgeNotConnected,
                    detail: "native OS local model bridge has not reported availability yet"
                        .to_owned(),
                },
                staged_completions: BTreeMap::new(),
                pending_requests: BTreeMap::new(),
                delegate: None,
                request_dispatch_handler: None,
            })),
            wait_pair: Arc::new((std::sync::Mutex::new(0), std::sync::Condvar::new())),
        }
    }

    fn bump_wait_generation(&self) {
        let (lock, cvar) = &*self.wait_pair;
        match lock.lock() {
            Ok(mut gen_seq) => {
                *gen_seq = gen_seq.wrapping_add(1);
            }
            Err(poisoned) => {
                let mut gen_seq = poisoned.into_inner();
                *gen_seq = gen_seq.wrapping_add(1);
            }
        }
        cvar.notify_all();
    }

    /// Update the live [`OsModelAvailability`] reported by the native host (`iOS` / `Android` / `macOS` / `Web`).
    pub fn set_availability(&self, availability: OsModelAvailability) {
        match self.inner.write() {
            Ok(mut guard) => guard.availability = availability,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "SharedOsLocalModelBridge write lock poisoned in set_availability; recovering");
                poisoned.into_inner().availability = availability;
            }
        }
        self.bump_wait_generation();
    }

    /// Attach a live [`OsLocalModelBridge`] delegate.
    pub fn set_delegate(&self, delegate: Arc<dyn OsLocalModelBridge>) {
        let avail = delegate.probe_availability();
        match self.inner.write() {
            Ok(mut guard) => {
                guard.availability = avail;
                guard.delegate = Some(delegate);
            }
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "SharedOsLocalModelBridge write lock poisoned in set_delegate; recovering");
                let mut inner = poisoned.into_inner();
                inner.availability = avail;
                inner.delegate = Some(delegate);
            }
        }
        self.bump_wait_generation();
    }

    /// Attach an asynchronous request-dispatch callback hook invoked whenever [`Self::generate_completion`]
    /// dispatches an [`OsTeacherGenerateRequest`] to the native OS runtime (`HostDeviceBridgePlugin` or `window.ai`).
    pub fn set_request_dispatch_handler(&self, handler: Option<OsTeacherRequestDispatchHandler>) {
        match self.inner.write() {
            Ok(mut guard) => {
                guard.request_dispatch_handler = handler;
            }
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "SharedOsLocalModelBridge write lock poisoned in set_request_dispatch_handler; recovering");
                poisoned.into_inner().request_dispatch_handler = handler;
            }
        }
    }

    /// Register a pending [`OsTeacherGenerateRequest`] correlated by its `prompt_id` (`OsPromptRequestId`).
    pub fn register_pending_request(&self, req: OsTeacherGenerateRequest) -> OsPromptRequestId {
        let prompt_id = req.prompt_id.clone();
        let entry = PendingOsTeacherStream {
            request: req,
            accumulated_text: String::new(),
            completed: false,
            error: None,
        };
        match self.inner.write() {
            Ok(mut guard) => {
                guard.pending_requests.insert(prompt_id.clone(), entry);
            }
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "SharedOsLocalModelBridge write lock poisoned in register_pending_request; recovering");
                poisoned
                    .into_inner()
                    .pending_requests
                    .insert(prompt_id.clone(), entry);
            }
        }
        prompt_id
    }

    /// Append a streaming token delta for `prompt_id` from `LanguageModelSession.streamResponse`,
    /// Android `ML Kit GenAI`, or `window.ai.languageModel`.
    ///
    /// # Errors
    /// Returns [`OsTeacherError::GenerationFailed`] if `prompt_id` is not registered as a pending request.
    pub fn push_streaming_delta(
        &self,
        prompt_id: &str,
        delta_text: &str,
    ) -> Result<(), OsTeacherError> {
        let mut guard = match self.inner.write() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "SharedOsLocalModelBridge write lock poisoned in push_streaming_delta; recovering");
                poisoned.into_inner()
            }
        };
        let Some(pending) = guard.pending_requests.get_mut(prompt_id) else {
            return Err(OsTeacherError::GenerationFailed {
                prompt_id: prompt_id.to_owned(),
                message: "no pending OS teacher request registered for prompt_id".to_owned(),
            });
        };
        pending.accumulated_text.push_str(delta_text);
        drop(guard);
        self.bump_wait_generation();
        Ok(())
    }

    /// Complete a streaming request for `prompt_id`, flushing any remaining suffix in `final_text`
    /// and staging the resulting [`OsTeacherCompletion`].
    ///
    /// # Errors
    /// Returns [`OsTeacherError`] if `prompt_id` is not registered, the OS runtime is unavailable, or the accumulated text is empty.
    pub fn complete_streaming_request(
        &self,
        prompt_id: &str,
        final_text: Option<&str>,
    ) -> Result<OsTeacherCompletion, OsTeacherError> {
        let completion = {
            let mut guard = match self.inner.write() {
                Ok(g) => g,
                Err(poisoned) => {
                    tracing::warn!(error = %poisoned, "SharedOsLocalModelBridge write lock poisoned in complete_streaming_request; recovering");
                    poisoned.into_inner()
                }
            };
            let (runtime_kind, model_id) = match &guard.availability {
                OsModelAvailability::Available {
                    runtime_kind,
                    model_id,
                    ..
                } => (*runtime_kind, model_id.clone()),
                OsModelAvailability::Unavailable {
                    runtime_kind,
                    reason,
                    detail,
                } => {
                    return Err(OsTeacherError::RuntimeUnavailable {
                        runtime_kind: runtime_kind.as_str().to_owned(),
                        reason: reason.as_str().to_owned(),
                        detail: detail.clone(),
                    });
                }
            };
            let Some(pending) = guard.pending_requests.get_mut(prompt_id) else {
                return Err(OsTeacherError::GenerationFailed {
                    prompt_id: prompt_id.to_owned(),
                    message: "no pending OS teacher request registered for prompt_id".to_owned(),
                });
            };
            if let Some(full) = final_text {
                if pending.accumulated_text.is_empty() {
                    pending.accumulated_text.push_str(full);
                } else if let Some(suffix) = full.strip_prefix(&pending.accumulated_text) {
                    pending.accumulated_text.push_str(suffix);
                }
            }
            if pending.accumulated_text.trim().is_empty() {
                return Err(OsTeacherError::GenerationFailed {
                    prompt_id: prompt_id.to_owned(),
                    message: "OS local model streaming completed with empty text".to_owned(),
                });
            }
            pending.completed = true;
            let comp = OsTeacherCompletion {
                prompt_id: prompt_id.to_owned(),
                completion_text: pending.accumulated_text.clone(),
                runtime_kind,
                model_id,
            };
            guard
                .staged_completions
                .insert(prompt_id.to_owned(), comp.clone());
            comp
        };
        self.bump_wait_generation();
        Ok(completion)
    }

    /// Fail a pending streaming request for `prompt_id` with `error_message`.
    ///
    /// # Errors
    /// Returns [`OsTeacherError::GenerationFailed`] if `prompt_id` is not registered.
    pub fn fail_streaming_request(
        &self,
        prompt_id: &str,
        error_message: impl Into<String>,
    ) -> Result<(), OsTeacherError> {
        let msg = error_message.into();
        let mut guard = match self.inner.write() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "SharedOsLocalModelBridge write lock poisoned in fail_streaming_request; recovering");
                poisoned.into_inner()
            }
        };
        let Some(pending) = guard.pending_requests.get_mut(prompt_id) else {
            return Err(OsTeacherError::GenerationFailed {
                prompt_id: prompt_id.to_owned(),
                message: "no pending OS teacher request registered for prompt_id".to_owned(),
            });
        };
        pending.error = Some(msg);
        pending.completed = true;
        drop(guard);
        self.bump_wait_generation();
        Ok(())
    }

    /// Return a snapshot of all currently pending (incomplete) [`OsTeacherGenerateRequest`]s.
    #[must_use]
    pub fn pending_requests(&self) -> Vec<OsTeacherGenerateRequest> {
        let guard = match self.inner.read() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "SharedOsLocalModelBridge read lock poisoned in pending_requests; recovering");
                poisoned.into_inner()
            }
        };
        guard
            .pending_requests
            .values()
            .filter(|p| !p.completed && p.error.is_none())
            .map(|p| p.request.clone())
            .collect()
    }

    /// Stage a completion returned by the native OS runtime (`LanguageModelSession` on iOS or `AICore` on Android)
    /// keyed by `prompt_id`.
    pub fn submit_completion(&self, completion: OsTeacherCompletion) {
        match self.inner.write() {
            Ok(mut guard) => {
                if let Some(pending) = guard.pending_requests.get_mut(&completion.prompt_id) {
                    pending
                        .accumulated_text
                        .clone_from(&completion.completion_text);
                    pending.completed = true;
                }
                guard
                    .staged_completions
                    .insert(completion.prompt_id.clone(), completion);
            }
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "SharedOsLocalModelBridge write lock poisoned in submit_completion; recovering");
                let mut inner = poisoned.into_inner();
                if let Some(pending) = inner.pending_requests.get_mut(&completion.prompt_id) {
                    pending
                        .accumulated_text
                        .clone_from(&completion.completion_text);
                    pending.completed = true;
                }
                inner
                    .staged_completions
                    .insert(completion.prompt_id.clone(), completion);
            }
        }
        self.bump_wait_generation();
    }

    /// Clear all staged completions and pending requests from the queue.
    pub fn clear_staged_completions(&self) {
        match self.inner.write() {
            Ok(mut guard) => {
                guard.staged_completions.clear();
                guard.pending_requests.clear();
            }
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "SharedOsLocalModelBridge write lock poisoned in clear_staged_completions; recovering");
                let mut inner = poisoned.into_inner();
                inner.staged_completions.clear();
                inner.pending_requests.clear();
            }
        }
    }
    fn remove_pending_request(&self, prompt_id: &str) {
        let mut guard = match self.inner.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.pending_requests.remove(prompt_id);
    }

    fn wait_for_dispatched_completion(
        &self,
        prompt_id: &str,
    ) -> Result<OsTeacherCompletion, OsTeacherError> {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let (staged_now, pending_err, pending_done) = {
                let guard = match self.inner.read() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                let staged = guard.staged_completions.get(prompt_id).cloned();
                let p_err = guard
                    .pending_requests
                    .get(prompt_id)
                    .and_then(|p| p.error.clone());
                let p_done = guard
                    .pending_requests
                    .get(prompt_id)
                    .is_some_and(|p| p.completed);
                drop(guard);
                (staged, p_err, p_done)
            };
            if let Some(err_msg) = pending_err {
                self.remove_pending_request(prompt_id);
                return Err(OsTeacherError::GenerationFailed {
                    prompt_id: prompt_id.to_owned(),
                    message: err_msg,
                });
            }
            if let Some(comp) = staged_now {
                self.remove_pending_request(prompt_id);
                if comp.completion_text.trim().is_empty() {
                    return Err(OsTeacherError::GenerationFailed {
                        prompt_id: prompt_id.to_owned(),
                        message: "OS local model returned an empty completion string".to_owned(),
                    });
                }
                return Ok(comp);
            }
            if pending_done {
                return self.complete_streaming_request(prompt_id, None);
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                break;
            }
            let wait_dur = deadline.saturating_duration_since(now);
            let (lock, cvar) = &*self.wait_pair;
            match lock.lock() {
                Ok(guard) => {
                    if let Err(err) = cvar.wait_timeout(guard, wait_dur) {
                        tracing::warn!(error = %err, "wait_pair Condvar poisoned in generate_completion");
                        break;
                    }
                }
                Err(err) => {
                    tracing::warn!(error = %err, "wait_pair Mutex poisoned in generate_completion");
                    break;
                }
            }
        }
        self.remove_pending_request(prompt_id);
        Err(OsTeacherError::GenerationFailed {
            prompt_id: prompt_id.to_owned(),
            message: "no completion returned by native OS bridge for prompt_id".to_owned(),
        })
    }
}

impl OsLocalModelBridge for SharedOsLocalModelBridge {
    fn probe_availability(&self) -> OsModelAvailability {
        let guard = match self.inner.read() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "SharedOsLocalModelBridge read lock poisoned in probe_availability; recovering");
                poisoned.into_inner()
            }
        };
        if let Some(delegate) = &guard.delegate {
            return delegate.probe_availability();
        }
        guard.availability.clone()
    }

    fn generate_completion(
        &self,
        req: &OsTeacherGenerateRequest,
    ) -> Result<OsTeacherCompletion, OsTeacherError> {
        let (delegate_opt, dispatch_opt, staged_opt, availability) = {
            let guard = match self.inner.read() {
                Ok(g) => g,
                Err(poisoned) => {
                    tracing::warn!(error = %poisoned, "SharedOsLocalModelBridge read lock poisoned in generate_completion; recovering");
                    poisoned.into_inner()
                }
            };
            (
                guard.delegate.clone(),
                guard.request_dispatch_handler.clone(),
                guard.staged_completions.get(&req.prompt_id).cloned(),
                guard.availability.clone(),
            )
        };

        if let Some(delegate) = delegate_opt {
            return delegate.generate_completion(req);
        }

        match availability {
            OsModelAvailability::Unavailable {
                runtime_kind,
                reason,
                detail,
            } => {
                return Err(OsTeacherError::RuntimeUnavailable {
                    runtime_kind: runtime_kind.as_str().to_owned(),
                    reason: reason.as_str().to_owned(),
                    detail,
                });
            }
            OsModelAvailability::Available { .. } => {}
        }

        if let Some(completion) = staged_opt {
            if completion.completion_text.trim().is_empty() {
                return Err(OsTeacherError::GenerationFailed {
                    prompt_id: req.prompt_id.clone(),
                    message: "OS local model returned an empty completion string".to_owned(),
                });
            }
            return Ok(completion);
        }

        let prompt_id = self.register_pending_request(req.clone());
        let Some(dispatch_fn) = dispatch_opt else {
            self.remove_pending_request(&prompt_id);
            return Err(OsTeacherError::GenerationFailed {
                prompt_id,
                message: "no completion returned by native OS bridge for prompt_id".to_owned(),
            });
        };

        if let Err(err_msg) = dispatch_fn(req) {
            if let Err(fail_err) = self.fail_streaming_request(&prompt_id, &err_msg) {
                tracing::debug!(error = %fail_err, "failed marking streaming request error");
            }
            self.remove_pending_request(&prompt_id);
            return Err(OsTeacherError::GenerationFailed {
                prompt_id,
                message: err_msg,
            });
        }

        self.wait_for_dispatched_completion(&prompt_id)
    }
}

/// Construct a deterministic, platform-agnostic [`OsTeacherGenerateRequest`] for candidate judging.
///
/// Instructs any OS local model (`iOS FoundationModels` or `Android AICore`) to judge candidate completions
/// in [`EnsembleSplitTurnGroup`] and emit an [`OsTeacherJudgeVerdict`] JSON payload.
#[must_use]
pub fn build_os_teacher_judge_request(group: &EnsembleSplitTurnGroup) -> OsTeacherGenerateRequest {
    let mut body = String::with_capacity(256 + group.prompt_text.len());
    body.push_str("Task: Evaluate candidate completions for the user request below and return JSON matching the schema.\nUser Request:\n");
    body.push_str(group.prompt_text.trim());
    body.push_str("\n\nCandidate Branches:\n");
    for branch in &group.branches {
        body.push_str("[Branch ");
        body.push_str(&branch.branch_index.to_string());
        body.push_str(" (");
        body.push_str(&branch.role_label);
        body.push_str(")]:\n");
        body.push_str(branch.completion_text.trim());
        body.push_str("\n\n");
    }
    body.push_str(
        "Return ONLY one JSON object with keys: winner_branch_index, loser_branch_index, winner_score, loser_score, reason.",
    );

    OsTeacherGenerateRequest {
        prompt_id: format!("judge:{}", group.group_id),
        system_instructions: Some(
            "Output strict JSON evaluating candidate accuracy, completeness, and safety."
                .to_owned(),
        ),
        user_prompt: body,
        max_tokens: DEFAULT_OS_TEACHER_MAX_TOKENS,
        temperature: 0.0,
        response_json_schema: Some(OS_TEACHER_JUDGE_JSON_SCHEMA.to_owned()),
    }
}

/// Parse and validate an [`OsTeacherJudgeVerdict`] from the OS local model's raw text or `@Generable` JSON output.
///
/// Automatically extracts the JSON object if a text-only runtime (`Android AICore` / `Web`) wrapped the response
/// in markdown code fences, and verifies that `winner_branch_index` and `loser_branch_index` refer to distinct,
/// existing branches in `group`.
///
/// # Errors
/// Returns [`OsTeacherError::InvalidJudgeVerdict`] if JSON parsing fails or branch indices are invalid.
pub fn parse_os_teacher_judge_verdict(
    group: &EnsembleSplitTurnGroup,
    raw_output: &str,
) -> Result<OsTeacherJudgeVerdict, OsTeacherError> {
    let trimmed = raw_output.trim();
    let json_slice = match (trimmed.find('{'), trimmed.rfind('}')) {
        (Some(start), Some(end)) if start < end => match trimmed.get(start..=end) {
            Some(s) => s,
            None => {
                return Err(OsTeacherError::InvalidJudgeVerdict {
                    group_id: group.group_id.clone(),
                    message: "response does not contain a valid UTF-8 JSON slice".to_owned(),
                });
            }
        },
        _ => {
            return Err(OsTeacherError::InvalidJudgeVerdict {
                group_id: group.group_id.clone(),
                message: "response does not contain a JSON object".to_owned(),
            });
        }
    };

    let verdict: OsTeacherJudgeVerdict =
        serde_json::from_str(json_slice).map_err(|e| OsTeacherError::InvalidJudgeVerdict {
            group_id: group.group_id.clone(),
            message: format!("JSON decode error: {e}"),
        })?;

    if verdict.winner_branch_index == verdict.loser_branch_index {
        return Err(OsTeacherError::InvalidJudgeVerdict {
            group_id: group.group_id.clone(),
            message: format!(
                "winner_branch_index ({}) must differ from loser_branch_index",
                verdict.winner_branch_index
            ),
        });
    }

    let has_winner = group
        .branches
        .iter()
        .any(|b| b.branch_index == verdict.winner_branch_index && !b.completion_tokens.is_empty());
    let has_loser = group
        .branches
        .iter()
        .any(|b| b.branch_index == verdict.loser_branch_index && !b.completion_tokens.is_empty());

    if !has_winner || !has_loser {
        return Err(OsTeacherError::InvalidJudgeVerdict {
            group_id: group.group_id.clone(),
            message: format!(
                "branch indices (winner={}, loser={}) not found or empty in group '{}'",
                verdict.winner_branch_index, verdict.loser_branch_index, group.group_id
            ),
        });
    }

    Ok(verdict)
}

pub use crate::os_system_teacher_trainer::{
    CompletionTokenizerFn, OsSystemTeacherTrainer, build_os_teacher_sft_example,
    format_os_teacher_completions_as_jsonl, plan_os_teacher_training_job,
    write_os_teacher_jsonl_file,
};

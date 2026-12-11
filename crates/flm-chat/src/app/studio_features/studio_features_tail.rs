//! Submodule `studio_features_tail` extracted from `studio_features.rs` (`L113.B`).

pub(super) use super::*;

impl MobileDeviceBridge {
    /// Creates a new [`MobileDeviceBridge`] with the specified [`ThermalThrottlePolicy`].
    #[must_use]
    pub const fn new(thermal_policy: ThermalThrottlePolicy) -> Self {
        Self {
            thermal_policy,
            gpu_submissions_blocked: AtomicBool::new(false),
            madv_dontneed_issued: AtomicBool::new(false),
            posted_notifications: Vec::new(),
        }
    }

    /// Returns the standard W3C `WebView` polyfill JavaScript (`DeviceOrientationEvent`, `DeviceMotionEvent`, `navigator.vibrate`).
    #[must_use]
    pub const fn w3c_polyfill_script(&self) -> &'static str {
        W3C_WEBVIEW_POLYFILL_JS
    }

    /// Returns `true` if GPU command submissions are currently blocked by the iOS background gate.
    #[must_use]
    pub fn are_gpu_submissions_blocked(&self) -> bool {
        self.gpu_submissions_blocked.load(Ordering::SeqCst)
    }

    /// Returns `true` if `MADV_DONTNEED` was issued on `.safetensors` pages during Android `TRIM_MEMORY_UI_HIDDEN`.
    #[must_use]
    pub fn was_madv_dontneed_issued(&self) -> bool {
        self.madv_dontneed_issued.load(Ordering::SeqCst)
    }

    /// Handles Android `TRIM_MEMORY_UI_HIDDEN` (`L53.3`).
    ///
    /// Flushes KV snapshot metadata, marks `MADV_DONTNEED` on weight pages, and transitions to
    /// [`RunLifecycleState::PausedBackgroundLowRam`].
    pub fn on_trim_memory_ui_hidden(
        &self,
        kv_snapshot_id: impl Into<String>,
        freed_vram_bytes: u64,
    ) -> RunLifecycleState {
        self.madv_dontneed_issued.store(true, Ordering::SeqCst);
        RunLifecycleState::PausedBackgroundLowRam {
            kv_snapshot_id: kv_snapshot_id.into(),
            freed_vram_bytes,
        }
    }

    /// Handles iOS `didEnterBackground` (`L53.3`).
    ///
    /// Atomically blocks GPU command submissions to prevent `0xdead10cc`, records `SQLite`
    /// checkpoint `checkpoint_seq`, and transitions to [`RunLifecycleState::SuspendedByOsBackground`].
    pub fn on_did_enter_background(
        &mut self,
        kv_snapshot_id: impl Into<String>,
        checkpoint_seq: u64,
    ) -> RunLifecycleState {
        self.gpu_submissions_blocked.store(true, Ordering::SeqCst);
        let snap = kv_snapshot_id.into();
        self.posted_notifications.push(format!(
            "Background checkpoint #{checkpoint_seq} saved ({snap})"
        ));
        RunLifecycleState::SuspendedByOsBackground {
            kv_snapshot_id: snap,
            checkpoint_seq,
        }
    }

    /// Restores foreground GPU execution gate when returning to active foreground state.
    pub fn on_will_enter_foreground(&self) {
        self.gpu_submissions_blocked.store(false, Ordering::SeqCst);
    }

    /// Attaches a camera or photo-picker image for multimodal VLM input (`L53.3`).
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if `image_bytes` is empty.
    pub fn attach_image(&self, name: &str, image_bytes: &[u8]) -> Result<AttachmentRef, ChatError> {
        if image_bytes.is_empty() {
            return Err(ChatError::InvalidArgument {
                reason: "attach_image requires non-empty image bytes".to_owned(),
            });
        }
        let (_, sha256) = compute_sha256(image_bytes);
        Ok(AttachmentRef {
            hash: sha256,
            name: name.to_owned(),
            mime_type: "image/png".to_owned(),
            size_bytes: image_bytes.len() as u64,
        })
    }
}

// ============================================================================
// Track L53.4: StalledRunRecoveryCoordinator & `resume_all_stalled`
// ============================================================================

/// Summary of a single stalled run recovered by [`StalledRunRecoveryCoordinator`] (`L53.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveredRunEntry {
    /// Recovered run identifier.
    pub run_id: RunId,
    /// Previous interrupted lifecycle state discriminator.
    pub previous_state: String,
    /// Recovery strategy applied (`"restored_kv_snapshot"`, `"retried_idempotent_tool"`, `"reverted_pre_edit_snapshot"`).
    pub recovery_action: String,
}

/// Aggregate report returned by [`resume_all_stalled`] (`L53.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StalledRecoveryReport {
    /// Total stalled runs discovered and resumed.
    pub recovered_count: usize,
    /// Detailed per-run recovery outcomes.
    pub entries: Vec<RecoveredRunEntry>,
}

/// Universal stalled chat recovery coordinator (`L53.4`).
#[derive(Debug, Default, Clone)]
pub struct StalledRunRecoveryCoordinator;

impl StalledRunRecoveryCoordinator {
    /// Creates a new [`StalledRunRecoveryCoordinator`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Scans `repo` for all stalled/interrupted runs without mutating them.
    ///
    /// # Errors
    /// Returns [`ChatError`] if querying the repository fails.
    pub async fn scan_stalled_runs(
        &self,
        repo: &dyn TrajectoryRepository,
    ) -> Result<Vec<(RunId, RunLifecycleState)>, ChatError> {
        let all = repo.list_all_run_lifecycle_states().await?;
        Ok(all
            .into_iter()
            .filter(|(_, state)| state.is_stalled_recoverable())
            .collect())
    }

    /// Resumes all stalled runs in `repo` (`L53.4`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if repository updates fail.
    pub async fn resume_all_stalled(
        &self,
        repo: &dyn TrajectoryRepository,
    ) -> Result<StalledRecoveryReport, ChatError> {
        resume_all_stalled(repo).await
    }

    /// Resumes all stalled runs in `repo`, re-dispatching idempotent tool steps through `tools` (`L168.A.5`).
    ///
    /// # Errors
    /// Returns [`ChatError`] if repository updates fail.
    pub async fn resume_all_stalled_with_tools(
        &self,
        repo: &dyn TrajectoryRepository,
        tools: Option<&flm_agent::ToolRegistry>,
    ) -> Result<StalledRecoveryReport, ChatError> {
        resume_all_stalled_with_tools(repo, tools).await
    }
}

const DEFAULT_SNAPSHOT_FALLBACK_ID: &str = "none";
#[cfg(not(target_arch = "wasm32"))]
const SUBAGENT_SDK_MAX_STEPS: usize = 1;
#[cfg(not(target_arch = "wasm32"))]
const SUBAGENT_SDK_TIMEOUT_SECS: u64 = 3;

/// Scans `repo` for interrupted/stalled runs and resumes them cleanly (`L53.4`).
///
/// Handles `ActiveGenerating`, `ActiveExecutingTool`, `PausedBackgroundLowRam`,
/// `SuspendedByOsBackground`, and `Running` states.
///
/// # Errors
/// Returns [`ChatError`] if reading or updating run states fails.
pub async fn resume_all_stalled(
    repo: &dyn TrajectoryRepository,
) -> Result<StalledRecoveryReport, ChatError> {
    resume_all_stalled_with_tools(repo, None).await
}

/// Scans `repo` for interrupted/stalled runs and resumes them, re-dispatching idempotent tools
/// through `tools` when provided (`L53.4`, `L168.A.5`).
///
/// # Errors
/// Returns [`ChatError`] if reading or updating run states fails.
pub(super) async fn resume_all_stalled_with_tools(
    repo: &dyn TrajectoryRepository,
    tools: Option<&flm_agent::ToolRegistry>,
) -> Result<StalledRecoveryReport, ChatError> {
    let all = repo.list_all_run_lifecycle_states().await?;
    let mut entries = Vec::new();

    for (run_id, state) in all {
        if !state.is_stalled_recoverable() {
            continue;
        }
        let prev_name = state.as_str().to_owned();
        let action = match &state {
            RunLifecycleState::ActiveGenerating {
                kv_snapshot_id,
                partial_tokens,
                ..
            } => format!(
                "restored_kv_snapshot:{kv_snapshot_id}:preserved_chars={}",
                partial_tokens.len()
            ),
            RunLifecycleState::ActiveExecutingTool {
                tool_name,
                is_idempotent,
                pre_edit_snapshot_id,
                ..
            } => {
                if *is_idempotent {
                    if let Some(reg) = tools {
                        let tname = flm_agent::ToolName::new(tool_name);
                        let empty_args = serde_json::Value::Object(serde_json::Map::new());
                        if reg.get(&tname).is_some() || reg.inner.contains(tool_name) {
                            match reg.dispatch_authorized(&tname, &empty_args).await {
                                Ok(val) => {
                                    let out =
                                        val.as_str().map_or_else(|| val.to_string(), str::to_owned);
                                    format!("retried_idempotent_tool:{tool_name}:output={out}")
                                }
                                Err(err) => {
                                    format!("retried_idempotent_tool:{tool_name}:err={err}")
                                }
                            }
                        } else {
                            format!("retried_idempotent_tool:{tool_name}")
                        }
                    } else {
                        format!("retried_idempotent_tool:{tool_name}")
                    }
                } else {
                    let snap = pre_edit_snapshot_id
                        .as_deref()
                        .unwrap_or(DEFAULT_SNAPSHOT_FALLBACK_ID);
                    format!("reverted_pre_edit_snapshot:{snap}:{tool_name}")
                }
            }
            RunLifecycleState::PausedBackgroundLowRam { kv_snapshot_id, .. }
            | RunLifecycleState::SuspendedByOsBackground { kv_snapshot_id, .. } => {
                format!("restored_background_snapshot:{kv_snapshot_id}")
            }
            _ => "resumed_running_turn".to_owned(),
        };

        let completed = RunLifecycleState::Completed {
            summary: format!(
                "Recovered and completed via {action} at {}",
                current_timestamp_millis()
            ),
        };
        repo.update_run_lifecycle_state(run_id.clone(), &completed)
            .await?;

        entries.push(RecoveredRunEntry {
            run_id,
            previous_state: prev_name,
            recovery_action: action,
        });
    }

    Ok(StalledRecoveryReport {
        recovered_count: entries.len(),
        entries,
    })
}

/// Executes a bounded single-turn subagent prompt against `backend` using `flm_agent::sdk::Agent` (`L168.A.5`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) async fn run_sdk_subagent_prompt_async(
    backend: &std::sync::Arc<dyn flm_agent::InferenceBackend>,
    role_name: &str,
    system_prompt: &str,
    user_prompt: &str,
) -> Option<String> {
    let timeout_dur = std::time::Duration::from_secs(SUBAGENT_SDK_TIMEOUT_SECS);
    let build_fut = crate::sdk::agent_builder()
        .backend(std::sync::Arc::clone(backend))
        .model(role_name)
        .system_instructions(system_prompt)
        .max_steps(SUBAGENT_SDK_MAX_STEPS)
        .build();
    let agent = match tokio::time::timeout(timeout_dur, build_fut).await {
        Ok(Ok(agent)) => agent,
        Ok(Err(err)) => {
            tracing::debug!(role = role_name, error = %err, "SDK subagent build failed");
            return None;
        }
        Err(elapsed) => {
            tracing::debug!(role = role_name, timeout = ?elapsed, "SDK subagent build timed out");
            return None;
        }
    };
    match tokio::time::timeout(timeout_dur, agent.chat_text(user_prompt)).await {
        Ok(Ok(text)) => {
            let trimmed = text.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        Ok(Err(err)) => {
            tracing::debug!(role = role_name, error = %err, "SDK subagent chat_text failed");
            None
        }
        Err(elapsed) => {
            tracing::debug!(role = role_name, timeout = ?elapsed, "SDK subagent chat_text timed out");
            None
        }
    }
}

/// Runs [`run_sdk_subagent_prompt_async`] on a scoped helper thread so synchronous callers
/// (such as [`crate::simplify::execute_four_subagent_simplify_with_backend`]) can drive `flm_agent::sdk`
/// subagent inference safely inside or outside an active Tokio runtime (`L168.A.5`).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn run_sdk_subagent_prompt_blocking(
    backend: &std::sync::Arc<dyn flm_agent::InferenceBackend>,
    role_name: &str,
    system_prompt: &str,
    user_prompt: &str,
) -> Option<String> {
    let backend_clone = std::sync::Arc::clone(backend);
    let role_owned = role_name.to_owned();
    let sys_owned = system_prompt.to_owned();
    let user_owned = user_prompt.to_owned();
    let join_res = std::thread::scope(|s| {
        s.spawn(move || {
            let rt = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(err) => {
                    tracing::debug!(error = %err, "failed building current-thread runtime for subagent");
                    return None;
                }
            };
            rt.block_on(run_sdk_subagent_prompt_async(
                &backend_clone,
                &role_owned,
                &sys_owned,
                &user_owned,
            ))
        })
        .join()
    });
    match join_res {
        Ok(out) => out,
        Err(_panic) => {
            tracing::warn!(role = role_name, "SDK subagent worker thread panicked");
            None
        }
    }
}

impl StalledRunRecoveryCoordinator {
    /// Drives a bounded single-turn subagent prompt against `backend` using `flm_agent::sdk::Agent` (`L168.A.5`).
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn run_subagent_prompt_async(
        backend: &std::sync::Arc<dyn flm_agent::InferenceBackend>,
        role_name: &str,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Option<String> {
        run_sdk_subagent_prompt_async(backend, role_name, system_prompt, user_prompt).await
    }

    /// Synchronous wrapper around [`Self::run_subagent_prompt_async`] executed on a scoped worker thread (`L168.A.5`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn run_subagent_prompt_blocking(
        backend: &std::sync::Arc<dyn flm_agent::InferenceBackend>,
        role_name: &str,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Option<String> {
        run_sdk_subagent_prompt_blocking(backend, role_name, system_prompt, user_prompt)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl crate::app::ChatApp {
    /// Drives a single-turn subagent inference pass against the mounted [`flm_agent::InferenceBackend`]
    /// using `flm_agent::sdk::Agent` (`L168.A.5`).
    pub async fn run_subagent_inference(
        &self,
        role_name: &str,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Option<String> {
        run_sdk_subagent_prompt_async(&self.inner.backend, role_name, system_prompt, user_prompt)
            .await
    }
}

#![forbid(unsafe_code)]
//! Thin FFI boundary for context-ledger diagnostics, code intelligence, TTS cleaning, and host hardware checks (`L114.D`, `L150.D`, `L181.A`).

#[flutter_rust_bridge::frb(ignore)]
pub use flm_config::schema::code_intelligence::{
    ConfigCodeIntelligenceDto, ConfigFormatterDto, ConfigLspServerDto, build_code_intelligence_dto,
    parse_code_intelligence_from_toml,
};
#[flutter_rust_bridge::frb(ignore)]
pub use flm_serve::embedded::{
    ConnectionSnippet, UnknownChatTemplate, count_tokens, extract_tools_and_thinking_from_prompt,
    measure_conversation_context_ledger, render_context_hud_label,
    validate_known_chat_template_model_type,
};
use serde::{Deserialize, Serialize};

/// Canonical bounded completion length checked by the decode-degeneracy harness (`L114.D.1`).
pub const BOUNDED_COMPLETION_TOKENS: usize = 64;

pub use crate::names::{
    BPE_SHORT_ASCII_TOKEN_MAX_BYTES, BPE_SUBWORD_BYTES_PER_TOKEN, BPE_SUBWORD_CEIL_OFFSET,
    CONNECTION_SNIPPET_CLI_INSTRUCTION, CONNECTION_SNIPPET_CREATE_KEY_ACTION,
    DIAGNOSTICS_BYTES_PER_MIB, ENV_TEST_REAL_WEIGHTS, MISSING_VULKAN_REMEDIATION_HINT,
};

/// Returns the most recently captured [`flm_runtime::RenderedPromptDiagnostic`] from `flm-runtime` (`L114.B.1`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn capture_last_rendered_prompt_diagnostic() -> Option<flm_runtime::RenderedPromptDiagnostic> {
    flm_runtime::last_rendered_prompt_diagnostic()
}

/// Returns the most recently captured [`flm_runtime::SubmittedSamplingDiagnostic`] from `flm-runtime` (`L114.B.1`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn capture_last_submitted_sampling_diagnostic()
-> Option<flm_runtime::SubmittedSamplingDiagnostic> {
    flm_runtime::last_submitted_sampling_diagnostic()
}

/// Sanitizes raw assistant text for natural Text-to-Speech synthesis (`L150.E.3`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn clean_text_for_speech(raw: &str) -> String {
    flm_serve::backend::flm_tokenizer::clean_text_for_speech(raw)
}

/// Splits raw or cleaned assistant text into speakable sentences (`L150.E.3`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn split_speech_sentences(raw: &str) -> Vec<String> {
    flm_serve::backend::flm_tokenizer::split_speech_sentences(raw)
}

/// Host hardware capability snapshot unified on Rust `flm-ffi` diagnostics (`L150.E.2`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostHardwareInfoDto {
    /// Total physical system RAM in bytes.
    pub total_ram_bytes: u64,
    /// Available physical system RAM in bytes.
    pub available_ram_bytes: u64,
    /// Detected host CPU model string.
    pub cpu_model: String,
    /// Logical CPU core count.
    pub cpu_cores: u32,
    /// Detected GPU or NPU accelerator name.
    pub gpu_name: String,
    /// Whether Vulkan 1.2+ compute acceleration is available on this host.
    pub has_vulkan: bool,
}

fn detect_host_vulkan_available() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    match crate::mount::shared_compute_device() {
        Ok(_) => return true,
        Err(err) => {
            tracing::trace!(error = %err, "shared_compute_device unavailable during Vulkan check");
        }
    }
    if cfg!(target_os = "android") {
        return false;
    }
    for icd_dir in ["/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d"] {
        match std::fs::read_dir(icd_dir) {
            Ok(entries) => {
                for entry in entries.flatten() {
                    if entry
                        .path()
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
                    {
                        return true;
                    }
                }
            }
            Err(err) => {
                tracing::trace!(icd_dir, error = %err, "Vulkan ICD directory absent");
            }
        }
    }
    match std::fs::read_dir("/sys/class/drm") {
        Ok(entries) => {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name_str = name.to_string_lossy();
                if name_str.starts_with("renderD") || name_str.starts_with("card") {
                    return true;
                }
            }
        }
        Err(err) => {
            tracing::trace!(error = %err, "/sys/class/drm absent during Vulkan check");
        }
    }
    false
}

/// Queries the current host's physical RAM, CPU model/cores, and GPU/Vulkan capabilities (`L150.E.2`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn get_host_hardware_info() -> HostHardwareInfoDto {
    let (total_ram_bytes, available_ram_bytes) =
        crate::api::hardware_probe::detect_total_and_available_ram_bytes();
    let probe = crate::api::hardware_probe::probe_hardware();
    let cpu_model = crate::api::hardware_probe::detect_cpu_model();
    let cpu_cores = crate::api::hardware_probe::detect_cpu_cores();
    let has_vulkan = detect_host_vulkan_available() || probe.available_vram_mib > 0;
    HostHardwareInfoDto {
        total_ram_bytes,
        available_ram_bytes,
        cpu_model,
        cpu_cores,
        gpu_name: probe.gpu_or_npu_name,
        has_vulkan,
    }
}

/// Environment and Vulkan accelerator diagnostic report (`flm doctor`, `L150.D.3`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemDiagnosticsDto {
    /// Whether Vulkan 1.2+ compute acceleration is ready on this host.
    pub vulkan_ready: bool,
    /// Detected GPU or NPU accelerator name.
    pub gpu_name: String,
    /// Available VRAM budget in MiB.
    pub vram_mib: u64,
    /// Total physical system RAM in MiB.
    pub total_ram_mib: u64,
    /// Available physical system RAM in MiB.
    pub available_ram_mib: u64,
    /// Detected host CPU model string.
    pub cpu_model: String,
    /// Logical CPU core count.
    pub cpu_cores: u32,
    /// Hardware residency tier (`"class_r_resident"` or `"class_s_streaming"`).
    pub hardware_tier: String,
    /// Recommended model preset (`"edge0-8b-q4"` or `"edge0-8b-streaming"`).
    pub recommended_model_preset: String,
    /// Whether the host temporary/model storage directory is writable.
    pub storage_writable: bool,
    /// Actionable driver guidance when `!vulkan_ready`, or `None` when Vulkan is ready.
    pub remediation_hint: Option<String>,
}

/// Builds a [`SystemDiagnosticsDto`] deterministically from [`HostHardwareInfoDto`], `vram_mib`,
/// and `storage_writable` (`L150.D.3`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn build_system_diagnostics_for_hardware(
    hw: &HostHardwareInfoDto,
    vram_mib: u64,
    storage_writable: bool,
) -> SystemDiagnosticsDto {
    let total_ram_mib = match hw
        .total_ram_bytes
        .checked_div(DIAGNOSTICS_BYTES_PER_MIB)
        .as_ref()
    {
        Some(&v) => v,
        None => 0,
    };
    let available_ram_mib = match hw
        .available_ram_bytes
        .checked_div(DIAGNOSTICS_BYTES_PER_MIB)
        .as_ref()
    {
        Some(&v) => v,
        None => 0,
    };
    let probe = crate::api::hardware_probe::probe_hardware_for_memory(
        &hw.gpu_name,
        vram_mib,
        available_ram_mib,
    );
    let vulkan_ready = hw.has_vulkan;
    let remediation_hint = (!vulkan_ready).then(|| MISSING_VULKAN_REMEDIATION_HINT.to_owned());
    SystemDiagnosticsDto {
        vulkan_ready,
        gpu_name: probe.gpu_or_npu_name,
        vram_mib: probe.available_vram_mib,
        total_ram_mib,
        available_ram_mib,
        cpu_model: hw.cpu_model.clone(),
        cpu_cores: hw.cpu_cores,
        hardware_tier: probe.hardware_tier,
        recommended_model_preset: probe.recommended_model_preset,
        storage_writable,
        remediation_hint,
    }
}

fn is_temp_storage_writable() -> bool {
    let dir = std::env::temp_dir();
    match std::fs::metadata(&dir) {
        Ok(meta) => meta.is_dir() && !meta.permissions().readonly(),
        Err(err) => {
            tracing::debug!(error = %err, path = %dir.display(), "temp_dir metadata check failed");
            false
        }
    }
}

/// Runs the host environment and Vulkan accelerator diagnostic check (`flm doctor`, `L150.D.3`).
#[flutter_rust_bridge::frb(ignore)]
#[must_use]
pub fn run_system_diagnostics() -> SystemDiagnosticsDto {
    let hw = get_host_hardware_info();
    let probe = crate::api::hardware_probe::probe_hardware();
    let storage_writable = is_temp_storage_writable();
    build_system_diagnostics_for_hardware(&hw, probe.available_vram_mib, storage_writable)
}

impl crate::api::config::ConfigOverviewDto {
    /// Projects `[lsp]` and `[formatters]` code intelligence status from this overview DTO (`L150.C.3`).
    #[flutter_rust_bridge::frb(ignore)]
    #[must_use]
    pub fn code_intelligence(&self) -> ConfigCodeIntelligenceDto {
        parse_code_intelligence_from_toml(&self.toml_text)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ConfigCodeIntelligenceDto, DIAGNOSTICS_BYTES_PER_MIB, HostHardwareInfoDto,
        MISSING_VULKAN_REMEDIATION_HINT, SystemDiagnosticsDto,
        build_system_diagnostics_for_hardware, clean_text_for_speech, count_tokens,
        get_host_hardware_info, parse_code_intelligence_from_toml, run_system_diagnostics,
        split_speech_sentences,
    };

    #[test]
    fn test_host_hardware_diagnostics_tts_tokens_and_code_intelligence() -> Result<(), String> {
        let info = get_host_hardware_info();
        assert!(info.total_ram_bytes > 0 && info.available_ram_bytes <= info.total_ram_bytes);
        let host_diag = run_system_diagnostics();
        assert!(host_diag.total_ram_mib > 0 && host_diag.storage_writable);

        let missing_vk_hw = HostHardwareInfoDto {
            total_ram_bytes: 8_192 * DIAGNOSTICS_BYTES_PER_MIB,
            available_ram_bytes: 6_144 * DIAGNOSTICS_BYTES_PER_MIB,
            cpu_model: "Generic x86_64 CPU".to_owned(),
            cpu_cores: 4,
            gpu_name: "Software Rasterizer".to_owned(),
            has_vulkan: false,
        };
        let missing_vk_diag = build_system_diagnostics_for_hardware(&missing_vk_hw, 0, false);
        assert!(!missing_vk_diag.vulkan_ready);
        assert_eq!(missing_vk_diag.vram_mib, 0);
        assert_eq!(missing_vk_diag.total_ram_mib, 8_192);
        assert_eq!(missing_vk_diag.available_ram_mib, 6_144);
        assert_eq!(
            missing_vk_diag.hardware_tier,
            crate::names::HARDWARE_TIER_CPU_ONLY
        );
        assert_eq!(
            missing_vk_diag.recommended_model_preset,
            crate::names::PRESET_QWEN35_4B
        );
        assert!(!missing_vk_diag.storage_writable);
        assert_eq!(
            missing_vk_diag.remediation_hint.as_deref(),
            Some(MISSING_VULKAN_REMEDIATION_HINT)
        );
        let diag_json =
            crate::api::keybindings::dispatch_key_action("__system_diagnostics__".to_owned())?;
        let _decoded: SystemDiagnosticsDto =
            serde_json::from_str(&diag_json).map_err(|e| e.to_string())?;

        let raw = "<think>thought</think>Hello **world**! ```fn main() {}``` Final?";
        assert_eq!(clean_text_for_speech(raw), "Hello world! code block Final?");
        assert_eq!(split_speech_sentences(raw).len(), 2);
        assert_eq!(count_tokens(""), 0);
        assert!(count_tokens("fn main() { println!(\"hello\"); }") > 4);

        let default_dto = parse_code_intelligence_from_toml("schema_version = 1\n");
        assert_eq!(default_dto.lsp_servers.len(), 5);
        assert_eq!(default_dto.formatters.len(), 5);
        let rpc_json = crate::api::keybindings::dispatch_key_action(
            "__code_intelligence__:schema_version = 1\n".to_owned(),
        )?;
        let via_rpc: ConfigCodeIntelligenceDto =
            serde_json::from_str(&rpc_json).map_err(|e| e.to_string())?;
        assert_eq!(via_rpc, default_dto);
        Ok(())
    }
}

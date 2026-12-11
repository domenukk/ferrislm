import '../../../core/services/tts_service.dart';
import '../../../core/theme/app_theme_mode.dart';
import '../../../rust/api/config.dart' as frb_config;
import '../models/agent_config.dart';
import '../models/mcp_server_ui_model.dart';
import '../models/settings_category.dart';
import '../presentation/backend_picker.dart';
import 'autoresume_policy.dart';
import 'orchestrator_subagent_mode_option.dart';
import 'python_tools_sandbox_policy.dart';
import 'trajectory_maintenance_policy.dart';
import 'wgpu_shader_bounds_option.dart';

export 'orchestrator_subagent_mode_option.dart';
export 'python_tools_sandbox_policy.dart';
export 'trajectory_maintenance_policy.dart';
export 'wgpu_shader_bounds_option.dart';

/// Interface implemented by tier slot enums (`ModelTierSlotOption`) exposing a canonical TOML/wire `slug`.
abstract interface class ModelTierSlotSlug {
  /// Canonical wire/TOML tier slot identifier (`"tiny"`, `"small"`, `"large_cloud"`, etc.).
  String get slug;
}

/// Common strongly-typed contract implemented by all settings, tier, scheduling,
/// MoE, agent, and hardware configuration patches (`L181.D`).
abstract interface class SettingsGatewayPatch {
  /// Validates patch invariants, throwing [ArgumentError] or [FormatException] when invalid.
  void validate();
}

/// Closed set of settings mutations the Flutter UI can request.
///
/// Each variant maps one-to-one onto a Rust `ConfigPatch` constructor exposed over the FFI;
/// the Rust layer validates and persists, the UI only ever sees the resulting snapshot.
sealed class SettingsPatch implements SettingsGatewayPatch {
  const SettingsPatch();

  @override
  void validate() {}
}

/// `[ext] ui.theme_mode`.
final class ThemeModePatch extends SettingsPatch {
  const ThemeModePatch(this.mode);
  final AppThemeMode mode;
}

/// `[session].autoresume`.
final class AutoresumePatch extends SettingsPatch {
  const AutoresumePatch(this.policy);
  final AutoresumePolicy policy;
}

/// `[session]` trajectory compression, artifact cleanup, and retention settings.
final class TrajectoryMaintenancePatch extends SettingsPatch {
  const TrajectoryMaintenancePatch(this.config);
  final TrajectoryMaintenanceConfig config;
}

/// `[tools]` Python sandbox settings (`python_enable_requests`, `python_enable_vfs`, `[tools.python_enabled_tools]`).
final class PythonToolsSandboxPatch extends SettingsPatch {
  const PythonToolsSandboxPatch(this.config);
  final PythonToolsSandboxConfig config;
}

/// `[voice].tts_response_mode`.
final class TtsResponseModePatch extends SettingsPatch {
  const TtsResponseModePatch(this.mode);
  final TtsResponseMode mode;
}

/// `routing.default`, expressed through the UI's backend mode and optional configured remote backend ID.
final class DefaultBackendPatch extends SettingsPatch {
  const DefaultBackendPatch(this.mode, {this.remoteBackendId});
  final InferenceBackendMode mode;
  final String? remoteBackendId;

  /// Effective `routing.default` identifier preserving custom `[[backends.remote]]` IDs (`"gemini"`, `"openai"`, `"anthropic"`, `"corp"`, etc.).
  String get effectiveRoutingTarget {
    if (mode == InferenceBackendMode.remoteServer) {
      final String? cleanId = remoteBackendId?.trim();
      if (cleanId != null &&
          cleanId.isNotEmpty &&
          InferenceBackendMode.isRemoteRoutingTarget(cleanId)) {
        return cleanId;
      }
    }
    return mode.routingTarget;
  }
}

/// Maps the UI backend mode onto the Rust `routing.default` identifier.
extension InferenceBackendRoutingTarget on InferenceBackendMode {
  /// `"local"` for on-device and in-browser execution, the remote backend id otherwise.
  String get routingTarget => switch (this) {
        InferenceBackendMode.remoteServer =>
          InferenceBackendMode.remoteServer.wireName,
        InferenceBackendMode.localOnDevice ||
        InferenceBackendMode.webGpuBrowser =>
          InferenceBackendMode.localOnDevice.wireName,
      };
}

/// `[backends.remote[0]].endpoint`.
final class RemoteEndpointPatch extends SettingsPatch {
  const RemoteEndpointPatch(this.endpoint);
  final String endpoint;
}

/// `[backends.remote[0]].default_model` (`null` or empty string clears the default model).
final class RemoteDefaultModelPatch extends SettingsPatch {
  const RemoteDefaultModelPatch(this.model);
  final String? model;
}

/// `[backends.remote[0]].provider` (`null` or empty string clears the provider override).
final class RemoteProviderPatch extends SettingsPatch {
  const RemoteProviderPatch(this.provider);
  final String? provider;
}

/// `[backends.local].max_context`.
final class LocalMaxContextPatch extends SettingsPatch {
  const LocalMaxContextPatch(this.tokens);
  final int tokens;
}

/// `sampling.temperature`.
final class SamplingTemperaturePatch extends SettingsPatch {
  const SamplingTemperaturePatch(this.value);
  final double value;
}

/// `sampling.top_p`.
final class SamplingTopPPatch extends SettingsPatch {
  const SamplingTopPPatch(this.value);
  final double value;
}

/// `sampling.max_output_tokens`.
final class SamplingMaxOutputTokensPatch extends SettingsPatch {
  const SamplingMaxOutputTokensPatch(this.tokens);
  final int tokens;
}

/// `sampling.seed`; `null` clears the pinned seed.
final class SamplingSeedPatch extends SettingsPatch {
  const SamplingSeedPatch(this.seed);
  final int? seed;
}

/// `[ext] assistant.active_preset`.
final class ActivePresetPatch extends SettingsPatch {
  const ActivePresetPatch(this.presetId);
  final String presetId;
}

/// `routing.allowed_models`.
final class AllowedModelsPatch extends SettingsPatch {
  const AllowedModelsPatch(this.models);
  final List<String> models;
}

/// `[tools].allow_agent_config_edit`.
final class AllowAgentConfigEditPatch extends SettingsPatch {
  const AllowAgentConfigEditPatch(this.allow);
  final bool allow;
}

/// `[tools.enabled_tools].<tool>`.
final class ToolEnabledPatch extends SettingsPatch {
  const ToolEnabledPatch({required this.tool, required this.enabled});
  final String tool;
  final bool enabled;
}

/// `[mcp.servers.<id>].enabled`.
final class McpServerEnabledPatch extends SettingsPatch {
  const McpServerEnabledPatch({required this.serverId, required this.enabled});
  final String serverId;
  final bool enabled;
}

/// Import of a standard `mcp.json` document into `[mcp]`.
final class ImportMcpJsonPatch extends SettingsPatch {
  const ImportMcpJsonPatch(this.json);
  final String json;
}

/// `[mcp].server_exposure_scope`.
final class McpServerExposureScopePatch extends SettingsPatch {
  const McpServerExposureScopePatch(this.scope);

  /// Validates and parses a wire value into a [McpServerExposureScopePatch].
  ///
  /// Throws [ArgumentError] if [wire] does not match any valid scope wire value.
  factory McpServerExposureScopePatch.fromWire(String wire) =>
      McpServerExposureScopePatch(McpServerExposureScopeUi.fromWire(wire));

  final McpServerExposureScopeUi scope;

  /// Validates that [scope] is a valid enum member.
  @override
  void validate() {
    if (!McpServerExposureScopeUi.values.contains(scope)) {
      throw ArgumentError.value(
        scope,
        'scope',
        'Invalid MCP server exposure scope: $scope',
      );
    }
  }
}

/// `[mcp].server_auth_token` (`null` or empty string clears the token).
final class McpServerAuthTokenPatch extends SettingsPatch {
  const McpServerAuthTokenPatch(this.token);
  final String? token;
}

/// `[ext] ui.onboarding_completed`.
final class OnboardingCompletedPatch extends SettingsPatch {
  const OnboardingCompletedPatch(this.completed);
  final bool completed;
}

/// `[ext] ui.microphone_permission_granted`.
final class MicrophonePermissionPatch extends SettingsPatch {
  const MicrophonePermissionPatch(this.granted);
  final bool granted;
}

/// `[ext] ui.background_service_permission_granted`.
final class BackgroundServicePermissionPatch extends SettingsPatch {
  const BackgroundServicePermissionPatch(this.granted);
  final bool granted;
}

/// `[execution].default_mode`: the mode every new session starts in.
final class DefaultSessionModePatch extends SettingsPatch {
  const DefaultSessionModePatch(this.mode);
  final SessionExecutionMode mode;
}

/// `[ext] ui.settings.last_category`: the Settings page to reopen on.
final class SettingsLastCategoryPatch extends SettingsPatch {
  const SettingsLastCategoryPatch(this.category);
  final SettingsCategory category;
}

/// `[shell].use_internal_shell`: whether the built-in `flm-box` shell is selected (`L108.B.1`).
final class ShellUseInternalShellPatch extends SettingsPatch {
  const ShellUseInternalShellPatch(this.useInternalShell);
  final bool useInternalShell;
}

/// `[shell].command_patterns` allowlist (`L147.A.2`).
final class ShellCommandPatternsPatch extends SettingsPatch {
  const ShellCommandPatternsPatch(this.patterns);
  final List<String> patterns;
}

/// `[policy].<className>` permission class default decision (`L147.A.2`).
final class PolicyClassDecisionPatch extends SettingsPatch {
  const PolicyClassDecisionPatch({
    required this.className,
    required this.decision,
  });
  final String className;
  final PolicyDecisionOption decision;
}

/// `[policy.tool_overrides].<tool>` per-tool decision override (`L147.A.2`).
final class PolicyToolOverridePatch extends SettingsPatch {
  const PolicyToolOverridePatch({
    required this.tool,
    required this.decision,
  });
  final String tool;
  final PolicyDecisionOption decision;
}

/// `[filesystem.allowlist].files` canonical file allowlist (`L147.A.2`).
final class PolicyAllowlistFilesPatch extends SettingsPatch {
  const PolicyAllowlistFilesPatch(this.files);
  final List<String> files;
}

/// `[filesystem.allowlist].directories` canonical directory prefix allowlist (`L147.A.2`).
final class PolicyAllowlistDirectoriesPatch extends SettingsPatch {
  const PolicyAllowlistDirectoriesPatch(this.directories);
  final List<String> directories;
}

/// `[network].allow_lan_access` private RFC 1918 LAN access toggle (`L147.A.2`).
final class SandboxAllowLanPatch extends SettingsPatch {
  const SandboxAllowLanPatch(this.allowLan);
  final bool allowLan;
}

/// `[policy]` sandbox resource limits (`L147.A.2`).
final class SandboxLimitsPatch extends SettingsPatch {
  const SandboxLimitsPatch({
    required this.maxToolMemoryMb,
    required this.maxPythonSuspensions,
    required this.maxTraversalEntries,
  });
  final int maxToolMemoryMb;
  final int maxPythonSuspensions;
  final int maxTraversalEntries;
}

/// `[backends.local].model_path` (`L181.D`).
final class LocalModelPathPatch extends SettingsPatch {
  const LocalModelPathPatch(this.path);
  final String path;

  @override
  void validate() {
    if (path.trim().isEmpty) {
      throw ArgumentError.value(
          path, 'path', 'Local model path must not be empty.');
    }
  }
}

/// `[ext].ui.redact_secrets_in_logs` (`L181.D`).
final class RedactSecretsInLogsPatch extends SettingsPatch {
  const RedactSecretsInLogsPatch(this.redact);
  final bool redact;
}

/// `[ext]."session.ephemeral"` orthogonal don't-save-history privacy toggle.
///
/// Writes `"true"` when [ephemeral] is `true` and removes the key when `false`.
final class SessionEphemeralPatch extends SettingsPatch {
  const SessionEphemeralPatch(this.ephemeral);
  final bool ephemeral;
}

/// `[shell].enabled_on_mobile` (`L181.D`).
final class ShellEnabledOnMobilePatch extends SettingsPatch {
  const ShellEnabledOnMobilePatch(this.enabled);
  final bool enabled;
}

/// `[shell].termux_bridge_enabled` (`L181.D`).
final class ShellTermuxBridgeEnabledPatch extends SettingsPatch {
  const ShellTermuxBridgeEnabledPatch(this.enabled);
  final bool enabled;
}

/// `[shell].default_engine` (`L181.D`).
final class ShellDefaultEnginePatch extends SettingsPatch {
  const ShellDefaultEnginePatch(this.engine);
  final String engine;
}

/// `[memory]` coexistence mode / `max_total_bytes` and `[ext]` UI budget tunables (`L181.D`).
final class MemoryBudgetSettingsPatch extends SettingsPatch {
  const MemoryBudgetSettingsPatch({
    this.coexistenceMode,
    this.customMaxRamBytes,
    this.clearCustomMaxRamBytes = false,
    this.maxRssGib,
    this.vramHeadroomMib,
    this.classSChunkSize,
  });

  final String? coexistenceMode;
  final int? customMaxRamBytes;
  final bool clearCustomMaxRamBytes;
  final int? maxRssGib;
  final int? vramHeadroomMib;
  final int? classSChunkSize;
}

/// `[model_tiers].orchestrator_subagent_mode` (`L194.B`).
final class OrchestratorSubagentModePatch extends SettingsPatch {
  const OrchestratorSubagentModePatch(this.mode);
  final OrchestratorSubagentModeOption mode;
}

/// `[engine].wgpu_shader_bounds` (`L192.B`).
final class WgpuShaderBoundsPatch extends SettingsPatch {
  const WgpuShaderBoundsPatch(this.policy);
  final WgpuShaderBoundsOption policy;
}

/// Raw `agent.toml` document update (`ConfigPatch::RawToml`).
final class RawTomlPatch extends SettingsPatch {
  const RawTomlPatch(this.toml);
  final String toml;
}

/// Maps the UI session mode onto the closed FFI enum and back.
extension SessionExecutionModeWire on SessionExecutionMode {
  /// FFI representation of this mode.
  frb_config.ConfigSessionMode get configSessionMode => switch (this) {
        SessionExecutionMode.standard => frb_config.ConfigSessionMode.standard,
        SessionExecutionMode.anonymous =>
          frb_config.ConfigSessionMode.anonymous,
        SessionExecutionMode.yolo => frb_config.ConfigSessionMode.yolo,
        SessionExecutionMode.planReadOnly =>
          frb_config.ConfigSessionMode.planReadOnly,
      };
}

/// Maps the closed FFI session mode onto the UI enum.
extension ConfigSessionModeUi on frb_config.ConfigSessionMode {
  /// UI representation of this mode.
  SessionExecutionMode get sessionExecutionMode => switch (this) {
        frb_config.ConfigSessionMode.standard => SessionExecutionMode.standard,
        frb_config.ConfigSessionMode.anonymous =>
          SessionExecutionMode.anonymous,
        frb_config.ConfigSessionMode.yolo => SessionExecutionMode.yolo,
        frb_config.ConfigSessionMode.planReadOnly =>
          SessionExecutionMode.planReadOnly,
      };
}

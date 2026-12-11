import '../../../core/constants/models_backend_constants.dart';

/// How the orchestrator picks models for spawned subagent waves
/// (`[model_tiers].orchestrator_subagent_mode`, `L194.B`).
///
/// Mirrors `flm_config::tiers::OrchestratorSubagentMode`; [wireName] is the
/// canonical `snake_case` TOML/FFI spelling.
enum OrchestratorSubagentModeOption {
  auto(
    wireName: ModelsBackendConstants.orchestratorModeAutoWire,
    displayName: ModelsBackendConstants.orchestratorModeAutoLabel,
    description: ModelsBackendConstants.orchestratorModeAutoDescription,
  ),
  preferSmallSubagents(
    wireName: ModelsBackendConstants.orchestratorModePreferSmallSubagentsWire,
    displayName: ModelsBackendConstants.orchestratorModePreferSmallLabel,
    description: ModelsBackendConstants.orchestratorModePreferSmallDescription,
  ),
  forceSharedPrefill(
    wireName: ModelsBackendConstants.orchestratorModeForceSharedPrefillWire,
    displayName: ModelsBackendConstants.orchestratorModeForceSharedLabel,
    description: ModelsBackendConstants.orchestratorModeForceSharedDescription,
  ),
  disabled(
    wireName: ModelsBackendConstants.orchestratorModeDisabledWire,
    displayName: ModelsBackendConstants.orchestratorModeDisabledLabel,
    description: ModelsBackendConstants.orchestratorModeDisabledDescription,
  );

  const OrchestratorSubagentModeOption({
    required this.wireName,
    required this.displayName,
    required this.description,
  });

  /// Canonical `snake_case` wire spelling shared with `agent.toml`, CLI, and FFI.
  final String wireName;

  /// Friendly label for Settings selectors.
  final String displayName;

  /// Concise plain-English explanation shown beneath the label.
  final String description;

  /// Parses a canonical wire spelling (or accepted Rust `FromStr` alias),
  /// returning `null` for an unknown value.
  static OrchestratorSubagentModeOption? tryParseWire(String raw) {
    final String normalized = raw.trim().toLowerCase().replaceAll('-', '_');
    return switch (normalized) {
      ModelsBackendConstants.orchestratorModeAutoWire =>
        OrchestratorSubagentModeOption.auto,
      ModelsBackendConstants.orchestratorModePreferSmallSubagentsWire ||
      ModelsBackendConstants.orchestratorModePreferSmallAliasWire =>
        OrchestratorSubagentModeOption.preferSmallSubagents,
      ModelsBackendConstants.orchestratorModeForceSharedPrefillWire ||
      ModelsBackendConstants.orchestratorModeSharedPrefillAliasWire =>
        OrchestratorSubagentModeOption.forceSharedPrefill,
      ModelsBackendConstants.orchestratorModeDisabledWire =>
        OrchestratorSubagentModeOption.disabled,
      _ => null,
    };
  }

  /// Parses [raw] or falls back to [OrchestratorSubagentModeOption.auto].
  static OrchestratorSubagentModeOption fromWireOrDefault(String raw) =>
      tryParseWire(raw) ?? OrchestratorSubagentModeOption.auto;
}

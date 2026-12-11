import '../../../rust/api/config.dart' as frb_config;
import 'settings_patch.dart';
import 'toml_config_mutator_helpers.dart';

/// Typed `[agent]` runtime loop and tool execution tunables DTO (`L150.B.3`).
final class ConfigAgentTunablesDto {
  const ConfigAgentTunablesDto({
    this.maxTurnSteps = defaultMaxTurnSteps,
    this.toolTimeoutSecs = defaultToolTimeoutSecs,
    this.asyncUpgradeThresholdMs = defaultAsyncUpgradeThresholdMs,
  });

  static const int defaultMaxTurnSteps = 25;
  static const int minMaxTurnSteps = 1;
  static const int maxMaxTurnSteps = 200;
  static const int maxTurnStepsStep = 1;
  static const int maxSchemaMaxTurnSteps = 500;

  static const int defaultToolTimeoutSecs = 30;
  static const int minToolTimeoutSecs = 5;
  static const int maxToolTimeoutSecs = 600;
  static const int toolTimeoutStepSecs = 5;
  static const int minSchemaToolTimeoutSecs = 1;
  static const int maxSchemaToolTimeoutSecs = 86400;

  static const int defaultAsyncUpgradeThresholdMs = 2500;
  static const int minAsyncUpgradeThresholdMs = 500;
  static const int maxAsyncUpgradeThresholdMs = 30000;
  static const int asyncUpgradeThresholdStepMs = 500;
  static const int minSchemaAsyncUpgradeThresholdMs = 100;
  static const int maxSchemaAsyncUpgradeThresholdMs = 600000;

  final int maxTurnSteps;
  final int toolTimeoutSecs;
  final int asyncUpgradeThresholdMs;

  ConfigAgentTunablesDto copyWith({
    int? maxTurnSteps,
    int? toolTimeoutSecs,
    int? asyncUpgradeThresholdMs,
  }) {
    return ConfigAgentTunablesDto(
      maxTurnSteps: maxTurnSteps ?? this.maxTurnSteps,
      toolTimeoutSecs: toolTimeoutSecs ?? this.toolTimeoutSecs,
      asyncUpgradeThresholdMs:
          asyncUpgradeThresholdMs ?? this.asyncUpgradeThresholdMs,
    );
  }

  /// Extracts `[agent]` loop and tool execution tunables from canonical `agent.toml` text.
  static ConfigAgentTunablesDto fromTomlText(String tomlText) {
    final Map<String, String> section =
        TomlConfigTextHelpers.extractSectionMap(tomlText, 'agent');
    if (section.isEmpty) {
      return const ConfigAgentTunablesDto();
    }
    return ConfigAgentTunablesDto(
      maxTurnSteps:
          int.tryParse(section['max_turn_steps'] ?? '') ?? defaultMaxTurnSteps,
      toolTimeoutSecs: int.tryParse(section['tool_timeout_secs'] ?? '') ??
          defaultToolTimeoutSecs,
      asyncUpgradeThresholdMs:
          int.tryParse(section['async_upgrade_threshold_ms'] ?? '') ??
              defaultAsyncUpgradeThresholdMs,
    );
  }

  /// Updates or inserts the `[agent]` table keys in `tomlText`.
  String applyToTomlText(String tomlText) {
    String updated = TomlConfigTextHelpers.upsertSectionKey(
      tomlText,
      'agent',
      'max_turn_steps',
      '$maxTurnSteps',
    );
    updated = TomlConfigTextHelpers.upsertSectionKey(
      updated,
      'agent',
      'tool_timeout_secs',
      '$toolTimeoutSecs',
    );
    return TomlConfigTextHelpers.upsertSectionKey(
      updated,
      'agent',
      'async_upgrade_threshold_ms',
      '$asyncUpgradeThresholdMs',
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConfigAgentTunablesDto &&
          runtimeType == other.runtimeType &&
          maxTurnSteps == other.maxTurnSteps &&
          toolTimeoutSecs == other.toolTimeoutSecs &&
          asyncUpgradeThresholdMs == other.asyncUpgradeThresholdMs;

  @override
  int get hashCode => Object.hash(
        maxTurnSteps,
        toolTimeoutSecs,
        asyncUpgradeThresholdMs,
      );
}

/// Extension projecting `[agent]` tunables on [frb_config.ConfigOverviewDto] (`L150.B.3`).
extension ConfigOverviewDtoAgentTunablesExtension
    on frb_config.ConfigOverviewDto {
  /// Resolved `[agent]` runtime loop and tool execution tunables.
  ConfigAgentTunablesDto get agentTunables =>
      ConfigAgentTunablesDto.fromTomlText(tomlText);
}

/// Typed patch updating `[agent]` runtime loop and tool execution tunables (`L150.B.3`).
final class AgentTunablesPatch implements SettingsGatewayPatch {
  const AgentTunablesPatch({
    required this.maxTurnSteps,
    required this.toolTimeoutSecs,
    required this.asyncUpgradeThresholdMs,
  });

  final int maxTurnSteps;
  final int toolTimeoutSecs;
  final int asyncUpgradeThresholdMs;

  /// Validates `[agent]` bounds (`max_turn_steps >= 1`, `tool_timeout_secs >= 1`, `async_upgrade_threshold_ms >= 100`).
  @override
  void validate() {
    if (maxTurnSteps < ConfigAgentTunablesDto.minMaxTurnSteps ||
        maxTurnSteps > ConfigAgentTunablesDto.maxSchemaMaxTurnSteps) {
      throw ArgumentError.value(
        maxTurnSteps,
        'maxTurnSteps',
        'agent.max_turn_steps must be in ${ConfigAgentTunablesDto.minMaxTurnSteps}..=${ConfigAgentTunablesDto.maxSchemaMaxTurnSteps}',
      );
    }
    if (toolTimeoutSecs < ConfigAgentTunablesDto.minSchemaToolTimeoutSecs ||
        toolTimeoutSecs > ConfigAgentTunablesDto.maxSchemaToolTimeoutSecs) {
      throw ArgumentError.value(
        toolTimeoutSecs,
        'toolTimeoutSecs',
        'agent.tool_timeout_secs must be in ${ConfigAgentTunablesDto.minSchemaToolTimeoutSecs}..=${ConfigAgentTunablesDto.maxSchemaToolTimeoutSecs}',
      );
    }
    if (asyncUpgradeThresholdMs <
            ConfigAgentTunablesDto.minSchemaAsyncUpgradeThresholdMs ||
        asyncUpgradeThresholdMs >
            ConfigAgentTunablesDto.maxSchemaAsyncUpgradeThresholdMs) {
      throw ArgumentError.value(
        asyncUpgradeThresholdMs,
        'asyncUpgradeThresholdMs',
        'agent.async_upgrade_threshold_ms must be in ${ConfigAgentTunablesDto.minSchemaAsyncUpgradeThresholdMs}..=${ConfigAgentTunablesDto.maxSchemaAsyncUpgradeThresholdMs}',
      );
    }
  }

  ConfigAgentTunablesDto toDto() => ConfigAgentTunablesDto(
        maxTurnSteps: maxTurnSteps,
        toolTimeoutSecs: toolTimeoutSecs,
        asyncUpgradeThresholdMs: asyncUpgradeThresholdMs,
      );

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AgentTunablesPatch &&
          runtimeType == other.runtimeType &&
          toDto() == other.toDto();

  @override
  int get hashCode => toDto().hashCode;
}

/// Strongly-typed `[agent]` runtime loop and tool execution patch factory (`L150.B.3`).
abstract final class SettingsAgentTunablesPatch {
  static AgentTunablesPatch agentTunables({
    required int maxTurnSteps,
    required int toolTimeoutSecs,
    required int asyncUpgradeThresholdMs,
  }) =>
      AgentTunablesPatch(
        maxTurnSteps: maxTurnSteps,
        toolTimeoutSecs: toolTimeoutSecs,
        asyncUpgradeThresholdMs: asyncUpgradeThresholdMs,
      );

  static AgentTunablesPatch fromDto(ConfigAgentTunablesDto dto) =>
      AgentTunablesPatch(
        maxTurnSteps: dto.maxTurnSteps,
        toolTimeoutSecs: dto.toolTimeoutSecs,
        asyncUpgradeThresholdMs: dto.asyncUpgradeThresholdMs,
      );
}

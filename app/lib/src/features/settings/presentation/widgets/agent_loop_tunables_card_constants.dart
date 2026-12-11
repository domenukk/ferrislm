import 'package:flutter/foundation.dart';

import '../../../../core/constants/agent_settings_constants.dart';
import '../../data/agent_tunables_config_patches.dart';

/// Semantic constants, provenance keys, and division helpers for [AgentLoopTunablesCard]
/// and its section components.
@immutable
abstract final class AgentLoopTunablesCardConstants {
  static const String maxTurnStepsProvenanceKey = 'agent.max_turn_steps';
  static const String toolTimeoutProvenanceKey = 'agent.tool_timeout_secs';
  static const String asyncThresholdProvenanceKey =
      'agent.async_upgrade_threshold_ms';

  static const String stepsSuffix = ' steps';
  static const String secondsSuffix = 's';
  static const String millisecondsSuffix = 'ms';

  static const int maxTurnStepsDivisions =
      ConfigAgentTunablesDto.maxMaxTurnSteps -
          ConfigAgentTunablesDto.minMaxTurnSteps;

  static const int toolTimeoutDivisions =
      (ConfigAgentTunablesDto.maxToolTimeoutSecs -
              ConfigAgentTunablesDto.minToolTimeoutSecs) ~/
          ConfigAgentTunablesDto.toolTimeoutStepSecs;

  static const int asyncThresholdDivisions =
      (ConfigAgentTunablesDto.maxAsyncUpgradeThresholdMs -
              ConfigAgentTunablesDto.minAsyncUpgradeThresholdMs) ~/
          ConfigAgentTunablesDto.asyncUpgradeThresholdStepMs;

  static String maxTurnStepsCaption({
    int defaultSteps = ConfigAgentTunablesDto.defaultMaxTurnSteps,
    int minSteps = ConfigAgentTunablesDto.minMaxTurnSteps,
    int maxSteps = ConfigAgentTunablesDto.maxMaxTurnSteps,
  }) {
    return '${AgentSettingsConstants.maxTurnStepsCaption} ($minSteps–$maxSteps, default $defaultSteps).';
  }

  static String toolTimeoutCaption({
    int defaultSecs = ConfigAgentTunablesDto.defaultToolTimeoutSecs,
    int minSecs = ConfigAgentTunablesDto.minToolTimeoutSecs,
    int maxSecs = ConfigAgentTunablesDto.maxToolTimeoutSecs,
  }) {
    return '${AgentSettingsConstants.toolTimeoutCaption} ($minSecs–$maxSecs$secondsSuffix, default $defaultSecs$secondsSuffix).';
  }

  static String asyncThresholdCaption({
    int defaultMs = ConfigAgentTunablesDto.defaultAsyncUpgradeThresholdMs,
    int minMs = ConfigAgentTunablesDto.minAsyncUpgradeThresholdMs,
    int maxMs = ConfigAgentTunablesDto.maxAsyncUpgradeThresholdMs,
  }) {
    return '${AgentSettingsConstants.asyncThresholdCaption} ($minMs–$maxMs$millisecondsSuffix, default $defaultMs$millisecondsSuffix).';
  }
}

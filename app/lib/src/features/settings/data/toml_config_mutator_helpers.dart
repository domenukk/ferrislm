import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint;

import '../../../core/constants/models_backend_constants.dart';
import '../../../rust/api/config.dart' as frb_config;
import '../models/mcp_server_ui_model.dart';
import 'orchestrator_subagent_mode_option.dart';
import 'wgpu_shader_bounds_option.dart';

/// Pure text, JSON salvage, and TOML section parsing/mutation helpers for [`TomlConfigMutator`].
abstract final class TomlConfigTextHelpers {
  /// Extracts typed field from JSON map with error salvage logging.
  static T? extractField<T>(
    Map<String, dynamic> map,
    String key,
    void Function()? onFieldCorrupted,
  ) {
    if (!map.containsKey(key) || map[key] == null) {
      return null;
    }
    final Object? value = map[key];
    if (value is T) {
      return value;
    }
    debugPrint(
      '[TomlConfigMutator] Salvage skipped corrupted field "$key": expected $T, got ${value.runtimeType}',
    );
    onFieldCorrupted?.call();
    return null;
  }

  /// Best-effort salvage for partially truncated or malformed JSON payloads without regexes.
  static Map<String, dynamic> salvagePartialJsonMap(String raw) {
    final Map<String, dynamic> salvaged = <String, dynamic>{};
    int cursor = 0;
    while (cursor < raw.length) {
      final int keyStart = raw.indexOf('"', cursor);
      if (keyStart < 0) break;
      final int keyEnd = _findClosingQuote(raw, keyStart + 1);
      if (keyEnd < 0) break;
      final String key = raw.substring(keyStart + 1, keyEnd);
      int colonIdx = keyEnd + 1;
      while (colonIdx < raw.length && _isWhitespace(raw.codeUnitAt(colonIdx))) {
        colonIdx++;
      }
      if (colonIdx >= raw.length || raw.codeUnitAt(colonIdx) != 0x3A) {
        cursor = keyEnd + 1;
        continue;
      }
      int valStart = colonIdx + 1;
      while (valStart < raw.length && _isWhitespace(raw.codeUnitAt(valStart))) {
        valStart++;
      }
      if (valStart >= raw.length) break;
      final int? valEnd = _findJsonValueEnd(raw, valStart);
      if (valEnd == null || valEnd <= valStart) {
        cursor = valStart + 1;
        continue;
      }
      final String rawVal = raw.substring(valStart, valEnd).trim();
      try {
        salvaged[key] = jsonDecode(rawVal);
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[TomlConfigMutator] Skipping unsalvageable token for key "$key": $err\n$stackTrace',
        );
      }
      cursor = valEnd;
    }
    return salvaged;
  }

  static bool _isWhitespace(int codeUnit) =>
      codeUnit == 0x20 ||
      codeUnit == 0x09 ||
      codeUnit == 0x0A ||
      codeUnit == 0x0D;

  static int _findClosingQuote(String s, int fromIndex) {
    bool escaped = false;
    for (int i = fromIndex; i < s.length; i++) {
      final int cu = s.codeUnitAt(i);
      if (escaped) {
        escaped = false;
        continue;
      }
      if (cu == 0x5C) {
        escaped = true;
        continue;
      }
      if (cu == 0x22) {
        return i;
      }
    }
    return -1;
  }

  static int? _findJsonValueEnd(String s, int start) {
    final int first = s.codeUnitAt(start);
    if (first == 0x22) {
      final int endQuote = _findClosingQuote(s, start + 1);
      return endQuote >= 0 ? endQuote + 1 : null;
    }
    if (first == 0x5B || first == 0x7B) {
      final int closeChar = first == 0x5B ? 0x5D : 0x7D;
      int depth = 0;
      bool inString = false;
      bool escaped = false;
      for (int i = start; i < s.length; i++) {
        final int cu = s.codeUnitAt(i);
        if (escaped) {
          escaped = false;
          continue;
        }
        if (cu == 0x5C && inString) {
          escaped = true;
          continue;
        }
        if (cu == 0x22) {
          inString = !inString;
          continue;
        }
        if (inString) continue;
        if (cu == first) depth++;
        if (cu == closeChar) {
          depth--;
          if (depth == 0) return i + 1;
        }
      }
      return null;
    }
    int i = start;
    while (i < s.length) {
      final int cu = s.codeUnitAt(i);
      if (cu == 0x2C || cu == 0x7D || cu == 0x5D || _isWhitespace(cu)) {
        break;
      }
      i++;
    }
    return i > start ? i : null;
  }

  static String stripInlineComment(String rawValue) {
    bool inQuotes = false;
    for (int i = 0; i < rawValue.length; i++) {
      final int cu = rawValue.codeUnitAt(i);
      if (cu == 0x22) {
        inQuotes = !inQuotes;
      } else if (cu == 0x23 && !inQuotes) {
        return rawValue.substring(0, i).trim();
      }
    }
    return rawValue.trim();
  }

  static String stripQuotes(String raw) {
    final String trimmed = raw.trim();
    if (trimmed.length >= 2 &&
        ((trimmed.startsWith('"') && trimmed.endsWith('"')) ||
            (trimmed.startsWith("'") && trimmed.endsWith("'")))) {
      return trimmed.substring(1, trimmed.length - 1);
    }
    return trimmed;
  }

  static Map<String, String> extractSectionMap(
    String tomlText,
    String targetSection,
  ) {
    final Map<String, String> entries = <String, String>{};
    String currentSection = '';
    for (final String rawLine in tomlText.split('\n')) {
      final String trimmed = rawLine.trim();
      if (trimmed.isEmpty || trimmed.startsWith('#')) {
        continue;
      }
      if (trimmed.startsWith('[') && trimmed.endsWith(']')) {
        currentSection = trimmed.substring(1, trimmed.length - 1).trim();
        continue;
      }
      if (currentSection != targetSection) {
        continue;
      }
      final int eqIdx = trimmed.indexOf('=');
      if (eqIdx <= 0) continue;
      final String key = trimmed.substring(0, eqIdx).trim();
      final String val = stripInlineComment(trimmed.substring(eqIdx + 1));
      entries[key] = val;
    }
    return entries;
  }

  /// Extracts `[scheduling]` values from canonical `agent.toml` text.
  static frb_config.ConfigSchedulingSectionDto parseSchedulingFromToml(
    String tomlText,
  ) {
    final Map<String, String> section =
        extractSectionMap(tomlText, 'scheduling');
    final int quantumTokens =
        int.tryParse(section['quantum_tokens'] ?? '') ?? 64;
    final int interactiveWeight =
        int.tryParse(section['interactive_weight'] ?? '') ?? 4;
    final int backgroundWeight =
        int.tryParse(section['background_weight'] ?? '') ?? 2;
    final int bulkWeight = int.tryParse(section['bulk_weight'] ?? '') ?? 1;
    final int? maxConcurrentRuns =
        int.tryParse(section['max_concurrent_runs'] ?? '');
    return frb_config.ConfigSchedulingSectionDto(
      quantumTokens: BigInt.from(quantumTokens),
      interactiveWeight: interactiveWeight,
      backgroundWeight: backgroundWeight,
      bulkWeight: bulkWeight,
      maxConcurrentRuns:
          maxConcurrentRuns != null ? BigInt.from(maxConcurrentRuns) : null,
    );
  }

  /// Extracts `[engine.moe]` values from canonical `agent.toml` text.
  static frb_config.ConfigEngineMoeDto parseEngineMoeFromToml(String tomlText) {
    final Map<String, String> section =
        extractSectionMap(tomlText, 'engine.moe');
    final int minK = int.tryParse(section['min_k'] ?? '') ?? 1;
    final int maxK = int.tryParse(section['max_k'] ?? '') ?? 4;
    final double topPExperts =
        double.tryParse(section['top_p_experts'] ?? '') ?? 0.9;
    final double localityBiasDelta =
        double.tryParse(section['locality_bias_delta'] ?? '') ?? 0.1;
    final int maxColdExpertsPerLayer =
        int.tryParse(section['max_cold_experts_per_layer'] ?? '') ?? 2;
    final double singletonMissWeightFloor =
        double.tryParse(section['singleton_miss_weight_floor'] ?? '') ?? 0.05;
    return frb_config.ConfigEngineMoeDto(
      minK: BigInt.from(minK),
      maxK: BigInt.from(maxK),
      topPExperts: topPExperts,
      localityBiasDelta: localityBiasDelta,
      maxColdExpertsPerLayer: BigInt.from(maxColdExpertsPerLayer),
      singletonMissWeightFloor: singletonMissWeightFloor,
    );
  }

  /// Extracts `[model_tiers].orchestrator_subagent_mode` from canonical `agent.toml` text.
  static String parseOrchestratorSubagentModeFromToml(String tomlText) {
    final Map<String, String> section = extractSectionMap(
      tomlText,
      ModelsBackendConstants.modelTiersTomlSection,
    );
    final String? raw =
        section[ModelsBackendConstants.orchestratorSubagentModeTomlKey];
    if (raw == null) {
      return OrchestratorSubagentModeOption.auto.wireName;
    }
    return OrchestratorSubagentModeOption.fromWireOrDefault(
      stripQuotes(raw),
    ).wireName;
  }

  /// Extracts `[engine].wgpu_shader_bounds` from canonical `agent.toml` text.
  static String parseWgpuShaderBoundsFromToml(String tomlText) {
    final Map<String, String> section = extractSectionMap(
      tomlText,
      ModelsBackendConstants.engineTomlSection,
    );
    final String? raw = section[ModelsBackendConstants.wgpuShaderBoundsTomlKey];
    if (raw == null) {
      return WgpuShaderBoundsOption.checked.wireName;
    }
    return WgpuShaderBoundsOption.fromWireOrDefault(stripQuotes(raw)).wireName;
  }

  /// Extracts `[agent]` tunables from canonical `agent.toml` text.
  static frb_config.ConfigAgentTunablesDto parseAgentTunablesFromToml(
    String tomlText,
  ) {
    final Map<String, String> section = extractSectionMap(tomlText, 'agent');
    final int maxTurnSteps =
        int.tryParse(section['max_turn_steps'] ?? '') ?? 30;
    final int toolTimeoutSecs =
        int.tryParse(section['tool_timeout_secs'] ?? '') ?? 120;
    final int asyncUpgradeThresholdMs =
        int.tryParse(section['async_upgrade_threshold_ms'] ?? '') ?? 5000;
    return frb_config.ConfigAgentTunablesDto(
      maxTurnSteps: BigInt.from(maxTurnSteps),
      toolTimeoutSecs: BigInt.from(toolTimeoutSecs),
      asyncUpgradeThresholdMs: BigInt.from(asyncUpgradeThresholdMs),
    );
  }

  /// Inserts, updates, or removes (`valueLiteral == null`) a `key = valueLiteral` entry inside `[section]` of [rawToml] without regexes.
  static String upsertSectionKey(
    String rawToml,
    String section,
    String key,
    String? valueLiteral,
  ) {
    final String targetHeader = '[$section]';
    final List<String> lines = rawToml.split('\n');
    final List<String> out = <String>[];
    bool inTargetSection = false;
    bool foundSection = false;
    bool handledKey = false;

    for (final String rawLine in lines) {
      final String trimmed = rawLine.trim();
      if (trimmed.startsWith('[') && trimmed.endsWith(']')) {
        if (inTargetSection) {
          if (!handledKey && valueLiteral != null) {
            out.add('$key = $valueLiteral');
            handledKey = true;
          }
          inTargetSection = false;
        }
        if (trimmed == targetHeader) {
          inTargetSection = true;
          foundSection = true;
        }
        out.add(rawLine);
        continue;
      }

      if (inTargetSection && trimmed.isNotEmpty && !trimmed.startsWith('#')) {
        final int eqIdx = trimmed.indexOf('=');
        if (eqIdx > 0 && trimmed.substring(0, eqIdx).trim() == key) {
          handledKey = true;
          if (valueLiteral != null) {
            out.add('$key = $valueLiteral');
          }
          continue;
        }
      }

      out.add(rawLine);
    }

    if (inTargetSection && !handledKey && valueLiteral != null) {
      out.add('$key = $valueLiteral');
    } else if (!foundSection && valueLiteral != null) {
      final String trimmedToml = rawToml.trimRight();
      final String prefix = trimmedToml.isEmpty ? '' : '$trimmedToml\n\n';
      return '$prefix$targetHeader\n$key = $valueLiteral\n';
    }

    return out.join('\n');
  }

  /// Updates or inserts `allowed_models` in `[routing]` of a TOML document.
  static String updateAllowedModelsInToml(String toml, List<String> models) {
    final String modelsToml =
        '[${models.map((String m) => '"$m"').join(', ')}]';
    return upsertSectionKey(toml, 'routing', 'allowed_models', modelsToml);
  }

  /// Updates or inserts `use_internal_shell` in `[shell]` of a TOML document.
  static String updateShellUseInternalShellInToml(
    String toml,
    bool useInternalShell,
  ) {
    return upsertSectionKey(
      toml,
      'shell',
      'use_internal_shell',
      '$useInternalShell',
    );
  }

  /// Updates or inserts MCP server exposure scope in `[mcp]` of a TOML document.
  static String updateMcpExposureScopeInToml(
    String toml,
    McpServerExposureScopeUi scope,
  ) {
    final bool expose = scope != McpServerExposureScopeUi.disabled;
    final String withScope = upsertSectionKey(
      toml,
      'mcp',
      'server_exposure_scope',
      '"${scope.wireValue}"',
    );
    return upsertSectionKey(
      withScope,
      'mcp',
      'expose_builtin_tools_as_server',
      '$expose',
    );
  }

  /// Extracts built-in + custom `[agents.<slug>]` preset IDs from [tomlText] without regexes.
  static List<String> extractPresetIdsFromToml(
    String tomlText, {
    required List<String> defaultPresetIds,
  }) {
    final List<String> presets = List<String>.from(defaultPresetIds);
    for (final String rawLine in tomlText.split('\n')) {
      final String line = rawLine.trim();
      if (line.startsWith('[') &&
          !line.startsWith('[[') &&
          line.endsWith(']')) {
        final String section = line.substring(1, line.length - 1).trim();
        if (section.startsWith('agents.')) {
          final String id =
              stripQuotes(section.substring('agents.'.length).trim());
          if (id.isNotEmpty && !id.contains('.') && !presets.contains(id)) {
            presets.add(id);
          }
        }
      }
    }
    return presets;
  }

  /// Updates, inserts, or removes MCP server auth token in `[mcp]` of a TOML document.
  static String updateMcpAuthTokenInToml(
    String toml,
    String? token,
  ) {
    final String cleanToken = (token ?? '').trim();
    return upsertSectionKey(
      toml,
      'mcp',
      'server_auth_token',
      cleanToken.isEmpty ? null : '"$cleanToken"',
    );
  }
}

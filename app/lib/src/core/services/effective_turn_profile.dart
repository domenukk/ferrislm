import 'dart:convert';

import 'package:flutter/foundation.dart' show immutable, mapEquals;

import '../../features/composer/models/builtin_tool_descriptors_generated.dart';
import '../../features/settings/data/sampling_defaults_config_dto.dart';
import '../../features/settings/data/tune_assistant_toml_codec.dart';
import '../../features/settings/models/preset_persona_info.dart';
import '../../features/settings/models/settings_state.dart';
import 'client_network_tool_wire.dart';
import 'remote_backend_wire_keys.dart';
import 'sampling_parameters.dart';

/// Resolved per-turn profile combining `systemPrompt`, sampling parameters, and thinking default.
@immutable
final class EffectiveTurnProfile {
  final String? systemPrompt;
  final double temperature;
  final double topP;
  final int? topK;
  final int? maxOutputTokens;
  final int? seed;
  final bool? enableThinking;

  const EffectiveTurnProfile({
    this.systemPrompt,
    this.temperature = PresetPersonaInfo.fallbackDefaultTemperature,
    this.topP = PresetPersonaInfo.fallbackDefaultTopP,
    this.topK = ConfigSamplingSectionDto.defaultTopK,
    this.maxOutputTokens = PresetPersonaInfo.fallbackDefaultMaxTokens,
    this.seed,
    this.enableThinking,
  });

  /// Projects this profile's resolved sampling values into [SamplingParameters].
  SamplingParameters toSamplingParameters() => SamplingParameters(
        temperature: temperature,
        topP: topP,
        topK: topK,
        maxOutputTokens: maxOutputTokens,
        seed: seed,
      );

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is EffectiveTurnProfile &&
          other.systemPrompt == systemPrompt &&
          other.temperature == temperature &&
          other.topP == topP &&
          other.topK == topK &&
          other.maxOutputTokens == maxOutputTokens &&
          other.seed == seed &&
          other.enableThinking == enableThinking;

  @override
  int get hashCode => Object.hash(
        systemPrompt,
        temperature,
        topP,
        topK,
        maxOutputTokens,
        seed,
        enableThinking,
      );
}

/// Pre-extracted immutable profile & sampling snapshot derived from [SettingsState].
///
/// Enforces canonical precedence:
/// `per_model > global explicit sampling > custom [agents.<slug>] profile > assistant default`.
@immutable
final class EffectiveTurnProfileConfig {
  static const String _kSamplingSectionMarker = '[sampling';
  static const String _kAgentsSectionMarker = '[agents.';
  static const String _kExtSectionMarker = '[ext]';
  static const String _kProvenanceDefaultLayer = 'default';
  static const String _kProvTemperature = 'sampling.temperature';
  static const String _kProvTopP = 'sampling.top_p';
  static const String _kProvMaxOutputTokens = 'sampling.max_output_tokens';
  static const String _kCloudModelPrefix = 'cloud:';
  static const String _kDeepReasoningPresetId = 'thinking_on';
  static const String _kDeepReasoningPresetAliasId = 'deep_reasoning';
  static const String _kHyphen = '-';
  static const String _kUnderscore = '_';
  static const String _kLegacyDefaultPresetId = 'default';
  static const double _kFloatEps = 1e-6;
  static const Set<String> _kThinkingPresetIds = <String>{
    _kDeepReasoningPresetId,
    _kDeepReasoningPresetAliasId,
  };

  final String activePreset;
  final double globalTemperature;
  final double globalTopP;
  final int? globalTopK;
  final int globalMaxOutputTokens;
  final int? globalSeed;
  final bool hasExplicitGlobalTemperature;
  final bool hasExplicitGlobalTopP;
  final bool hasExplicitGlobalMaxOutputTokens;
  final bool hasExplicitGlobalSeed;
  final Map<String, CustomPersonaProfile> customProfilesBySlug;
  final Map<String, ModelSamplingOverride> perModelOverrides;

  const EffectiveTurnProfileConfig({
    this.activePreset = PresetPersonaInfo.defaultAssistantId,
    this.globalTemperature = ConfigSamplingSectionDto.defaultTemperature,
    this.globalTopP = ConfigSamplingSectionDto.defaultTopP,
    this.globalTopK = ConfigSamplingSectionDto.defaultTopK,
    this.globalMaxOutputTokens = ConfigSamplingSectionDto.defaultOutputCap,
    this.globalSeed,
    this.hasExplicitGlobalTemperature = false,
    this.hasExplicitGlobalTopP = false,
    this.hasExplicitGlobalMaxOutputTokens = false,
    this.hasExplicitGlobalSeed = false,
    this.customProfilesBySlug = const <String, CustomPersonaProfile>{},
    this.perModelOverrides = const <String, ModelSamplingOverride>{},
  });

  static bool _hasProvenanceEntry(SettingsState state, String dotKey) {
    final String? layer = state.rustConfigProvenance[dotKey]?.trim();
    return layer != null && layer.isNotEmpty;
  }

  static bool _hasExplicitProvenance(SettingsState state, String dotKey) {
    final String? layer =
        state.rustConfigProvenance[dotKey]?.trim().toLowerCase();
    return layer != null &&
        layer.isNotEmpty &&
        layer != _kProvenanceDefaultLayer;
  }

  /// Extracts an [EffectiveTurnProfileConfig] from [state] without re-parsing
  /// unrelated TOML tables when `[sampling]` / `[agents.*]` / `[ext]` are absent.
  factory EffectiveTurnProfileConfig.fromSettingsState(SettingsState state) {
    final String toml = state.rustConfigToml;
    final bool hasSamplingToml = toml.contains(_kSamplingSectionMarker) ||
        toml.contains(_kExtSectionMarker);
    final bool hasAgentsToml = toml.contains(_kAgentsSectionMarker);

    final ModelSamplingOverride tomlGlobal = hasSamplingToml
        ? TuneAssistantTomlCodec.parseGlobalSampling(toml)
        : ModelSamplingOverride.empty;
    final ConfigSamplingSectionDto samplingSection = hasSamplingToml
        ? ConfigSamplingSectionDto.fromToml(toml)
        : const ConfigSamplingSectionDto();
    final Map<String, ModelSamplingOverride> perModel = hasSamplingToml
        ? TuneAssistantTomlCodec.parseAllPerModelSampling(toml)
        : const <String, ModelSamplingOverride>{};
    final List<CustomPersonaProfile> parsedProfiles = hasAgentsToml
        ? TuneAssistantTomlCodec.parseCustomPersonas(toml)
        : const <CustomPersonaProfile>[];
    final Map<String, CustomPersonaProfile> profilesBySlug =
        <String, CustomPersonaProfile>{
      for (final CustomPersonaProfile p in parsedProfiles)
        _normalizeSlug(p.slug): p,
    };

    final bool hasExplicitTemp = tomlGlobal.temperature != null ||
        _hasExplicitProvenance(state, _kProvTemperature) ||
        (!_hasProvenanceEntry(state, _kProvTemperature) &&
            (state.temperature - ConfigSamplingSectionDto.defaultTemperature)
                    .abs() >
                _kFloatEps);
    final bool hasExplicitTopP = tomlGlobal.topP != null ||
        _hasExplicitProvenance(state, _kProvTopP) ||
        (!_hasProvenanceEntry(state, _kProvTopP) &&
            (state.topP - ConfigSamplingSectionDto.defaultTopP).abs() >
                _kFloatEps);
    final bool hasExplicitMaxOut = tomlGlobal.maxOutputTokens != null ||
        _hasExplicitProvenance(state, _kProvMaxOutputTokens) ||
        (!_hasProvenanceEntry(state, _kProvMaxOutputTokens) &&
            state.maxOutputTokens != ConfigSamplingSectionDto.defaultOutputCap);
    final bool hasExplicitSeed = tomlGlobal.seed != null || state.seed != null;

    return EffectiveTurnProfileConfig(
      activePreset: state.activePreset.trim().isEmpty
          ? PresetPersonaInfo.defaultAssistantId
          : state.activePreset.trim(),
      globalTemperature: tomlGlobal.temperature ?? state.temperature,
      globalTopP: tomlGlobal.topP ?? state.topP,
      globalTopK: samplingSection.topK,
      globalMaxOutputTokens:
          tomlGlobal.maxOutputTokens ?? state.maxOutputTokens,
      globalSeed: tomlGlobal.seed ?? state.seed,
      hasExplicitGlobalTemperature: hasExplicitTemp,
      hasExplicitGlobalTopP: hasExplicitTopP,
      hasExplicitGlobalMaxOutputTokens: hasExplicitMaxOut,
      hasExplicitGlobalSeed: hasExplicitSeed,
      customProfilesBySlug: Map<String, CustomPersonaProfile>.unmodifiable(
        profilesBySlug,
      ),
      perModelOverrides: Map<String, ModelSamplingOverride>.unmodifiable(
        perModel,
      ),
    );
  }

  static String _normalizeSlug(String raw) =>
      raw.trim().toLowerCase().replaceAll(_kHyphen, _kUnderscore);

  ModelSamplingOverride? _lookupPerModel(String? modelId) {
    final String? clean = modelId?.trim();
    if (clean == null || clean.isEmpty || perModelOverrides.isEmpty) {
      return null;
    }
    final ModelSamplingOverride? direct = perModelOverrides[clean];
    if (direct != null) {
      return direct;
    }
    if (clean.startsWith(_kCloudModelPrefix)) {
      final String stripped = clean.substring(_kCloudModelPrefix.length).trim();
      final ModelSamplingOverride? strippedMatch = perModelOverrides[stripped];
      if (strippedMatch != null) {
        return strippedMatch;
      }
    }
    return null;
  }

  CustomPersonaProfile? _lookupCustomProfile(String? presetId) {
    final String effectiveSlug = _resolveEffectivePresetSlug(presetId);
    return customProfilesBySlug[effectiveSlug];
  }

  String _resolveEffectivePresetSlug(String? presetId) {
    final String? candidate = presetId?.trim();
    if (candidate != null &&
        candidate.isNotEmpty &&
        candidate != _kLegacyDefaultPresetId) {
      return _normalizeSlug(candidate);
    }
    return _normalizeSlug(activePreset);
  }

  /// Resolves the effective turn profile using strict precedence:
  /// `per_model > global explicit sampling > custom [agents.<slug>] profile > assistant default`.
  EffectiveTurnProfile resolve({
    String? modelId,
    String? presetId,
    bool? explicitEnableThinking,
    double? explicitTemperature,
    double? explicitTopP,
    int? explicitMaxOutputTokens,
  }) {
    final String effectivePresetSlug = _resolveEffectivePresetSlug(presetId);
    final CustomPersonaProfile? customProfile = _lookupCustomProfile(presetId);
    final ModelSamplingOverride? perModel = _lookupPerModel(modelId);

    final String? rawPrompt = customProfile?.systemPrompt.trim();
    final String? systemPrompt =
        (rawPrompt != null && rawPrompt.isNotEmpty) ? rawPrompt : null;

    final double resolvedTemperature = explicitTemperature ??
        perModel?.temperature ??
        (hasExplicitGlobalTemperature
            ? globalTemperature
            : (customProfile?.temperature ??
                PresetPersonaInfo.fallbackDefaultTemperature));
    final double resolvedTopP = explicitTopP ??
        perModel?.topP ??
        (hasExplicitGlobalTopP
            ? globalTopP
            : (customProfile?.topP ?? PresetPersonaInfo.fallbackDefaultTopP));
    final int resolvedMaxOutputTokens = explicitMaxOutputTokens ??
        perModel?.maxOutputTokens ??
        (hasExplicitGlobalMaxOutputTokens
            ? globalMaxOutputTokens
            : PresetPersonaInfo.fallbackDefaultMaxTokens);
    final int? resolvedSeed =
        perModel?.seed ?? (hasExplicitGlobalSeed ? globalSeed : null);
    final bool? resolvedThinking = explicitEnableThinking ??
        (_kThinkingPresetIds.contains(effectivePresetSlug) ? true : null);

    return EffectiveTurnProfile(
      systemPrompt: systemPrompt,
      temperature: resolvedTemperature,
      topP: resolvedTopP,
      topK: globalTopK,
      maxOutputTokens: resolvedMaxOutputTokens,
      seed: resolvedSeed,
      enableThinking: resolvedThinking,
    );
  }

  /// Resolves default sampling parameters for this configuration without a specific model override.
  SamplingParameters toDefaultSamplingParameters() =>
      resolve().toSamplingParameters();

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is EffectiveTurnProfileConfig &&
          other.activePreset == activePreset &&
          other.globalTemperature == globalTemperature &&
          other.globalTopP == globalTopP &&
          other.globalTopK == globalTopK &&
          other.globalMaxOutputTokens == globalMaxOutputTokens &&
          other.globalSeed == globalSeed &&
          other.hasExplicitGlobalTemperature == hasExplicitGlobalTemperature &&
          other.hasExplicitGlobalTopP == hasExplicitGlobalTopP &&
          other.hasExplicitGlobalMaxOutputTokens ==
              hasExplicitGlobalMaxOutputTokens &&
          other.hasExplicitGlobalSeed == hasExplicitGlobalSeed &&
          mapEquals(other.customProfilesBySlug, customProfilesBySlug) &&
          mapEquals(other.perModelOverrides, perModelOverrides);

  @override
  int get hashCode => Object.hash(
        activePreset,
        globalTemperature,
        globalTopP,
        globalTopK,
        globalMaxOutputTokens,
        globalSeed,
        hasExplicitGlobalTemperature,
        hasExplicitGlobalTopP,
        hasExplicitGlobalMaxOutputTokens,
        hasExplicitGlobalSeed,
        Object.hashAllUnordered(customProfilesBySlug.entries),
        Object.hashAllUnordered(perModelOverrides.entries),
      );
}

/// Canonical tool enablement filter shared by WebGPU and Remote client backends.
abstract final class EffectiveToolFilter {
  static const String _kStatusKey = 'status';
  static const String _kStatusError = 'error';
  static const String _kCodeKey = 'code';
  static const String _kCodeToolDisabled = 'tool_disabled';
  static const String _kToolKey = 'tool';
  static const String _kErrorKey = 'error';

  static const String _kToolReadFile = 'read_file';
  static const String _kToolFileRead = 'file_read';
  static const String _kToolFsRead = 'fs_read';
  static const String _kToolWriteFile = 'write_file';
  static const String _kToolFileWrite = 'file_write';
  static const String _kToolFsWrite = 'fs_write';
  static const String _kToolWorkspaceWriteFile = 'workspace_write_file';
  static const String _kToolShell = 'shell';
  static const String _kToolBash = 'bash';
  static const String _kToolWebFetch = 'web_fetch';
  static const String _kToolHttpFetch = 'http_fetch';
  static const String _kToolRunScript = 'run_script';
  static const String _kToolPython = 'python';
  static const String _kToolGrep = 'grep';
  static const String _kToolSearchFiles = 'search_files';
  static const String _kToolGlob = 'glob';
  static const String _kToolFindFiles = 'find_files';

  static const Map<String, List<String>> _kAliasGroups = <String, List<String>>{
    _kToolReadFile: <String>[_kToolReadFile, _kToolFileRead, _kToolFsRead],
    _kToolFileRead: <String>[_kToolReadFile, _kToolFileRead, _kToolFsRead],
    _kToolFsRead: <String>[_kToolReadFile, _kToolFileRead, _kToolFsRead],
    _kToolWriteFile: <String>[
      _kToolWriteFile,
      _kToolFileWrite,
      _kToolFsWrite,
      _kToolWorkspaceWriteFile,
    ],
    _kToolFileWrite: <String>[
      _kToolWriteFile,
      _kToolFileWrite,
      _kToolFsWrite,
      _kToolWorkspaceWriteFile,
    ],
    _kToolFsWrite: <String>[
      _kToolWriteFile,
      _kToolFileWrite,
      _kToolFsWrite,
      _kToolWorkspaceWriteFile,
    ],
    _kToolWorkspaceWriteFile: <String>[
      _kToolWriteFile,
      _kToolFileWrite,
      _kToolFsWrite,
      _kToolWorkspaceWriteFile,
    ],
    _kToolShell: <String>[_kToolShell, _kToolBash],
    _kToolBash: <String>[_kToolShell, _kToolBash],
    _kToolWebFetch: <String>[_kToolWebFetch, _kToolHttpFetch],
    _kToolHttpFetch: <String>[_kToolWebFetch, _kToolHttpFetch],
    _kToolRunScript: <String>[_kToolRunScript, _kToolPython],
    _kToolPython: <String>[_kToolRunScript, _kToolPython],
    _kToolGrep: <String>[_kToolGrep, _kToolSearchFiles],
    _kToolSearchFiles: <String>[_kToolGrep, _kToolSearchFiles],
    _kToolGlob: <String>[_kToolGlob, _kToolFindFiles],
    _kToolFindFiles: <String>[_kToolGlob, _kToolFindFiles],
  };

  /// Derives an allowed tool-name set from `SettingsState.enabledTools`, or
  /// returns `null` when no tool is explicitly disabled (all tools allowed).
  static Set<String>? fromConfigMap(Map<String, bool> configEnabledTools) {
    if (configEnabledTools.isEmpty ||
        !configEnabledTools.values.contains(false)) {
      return null;
    }
    final Set<String> allowed = <String>{
      for (final CanonicalBuiltinToolDescriptor d in GeneratedBuiltinTools.all)
        d.wireName.trim().toLowerCase(),
      for (final RemoteClientToolName t in RemoteClientToolName.values)
        t.wireName.trim().toLowerCase(),
      for (final ClientNetworkTool t in ClientNetworkTool.values)
        t.wireName.trim().toLowerCase(),
      for (final List<String> group in _kAliasGroups.values) ...group,
      for (final MapEntry<String, bool> entry in configEnabledTools.entries)
        if (entry.value) entry.key.trim().toLowerCase(),
    };
    for (final MapEntry<String, bool> entry in configEnabledTools.entries) {
      if (entry.value) continue;
      final String norm = entry.key.trim().toLowerCase();
      allowed.remove(norm);
      final List<String>? aliases = _kAliasGroups[norm];
      if (aliases != null) {
        allowed.removeAll(aliases);
      }
    }
    return Set<String>.unmodifiable(allowed);
  }

  /// Normalizes an explicit allowlist of tool names, returning `null` if [raw] is `null`.
  static Set<String>? normalizeAllowlist(Set<String>? raw) {
    if (raw == null) return null;
    return Set<String>.unmodifiable(<String>{
      for (final String name in raw)
        if (name.trim().isNotEmpty) name.trim().toLowerCase(),
    });
  }

  /// Returns `true` when [toolName] is permitted under [enabledTools] (`null` allows all).
  static bool isToolAllowed(String toolName, Set<String>? enabledTools) {
    if (enabledTools == null) return true;
    final String norm = toolName.trim().toLowerCase();
    if (norm.isEmpty) return false;
    if (enabledTools.contains(norm)) return true;
    final List<String>? aliases = _kAliasGroups[norm];
    if (aliases != null) {
      for (final String alias in aliases) {
        if (enabledTools.contains(alias)) return true;
      }
    }
    return false;
  }

  /// Builds a structured JSON error payload when a disabled tool is invoked.
  static String disabledToolErrorJson(String toolName) =>
      jsonEncode(<String, Object?>{
        _kStatusKey: _kStatusError,
        _kCodeKey: _kCodeToolDisabled,
        _kToolKey: toolName,
        _kErrorKey: "Tool '$toolName' is disabled in settings.",
      });
}

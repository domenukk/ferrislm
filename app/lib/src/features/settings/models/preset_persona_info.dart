import 'package:flutter/material.dart';

import '../../../core/constants/assistant_settings_constants.dart';
import '../data/tune_assistant_toml_codec.dart';

/// Preset definition for system prompt and reasoning tuning (`PresetRegistry` in `flm-chat`).
class PresetPersonaInfo {
  /// Canonical fallback temperature matching `Preset::default_assistant()` in `presets.rs`.
  static const double fallbackDefaultTemperature = 0.30;

  /// Canonical fallback top-p matching `Preset::default_assistant()` in `presets.rs`.
  static const double fallbackDefaultTopP = 0.90;

  /// Canonical fallback max output tokens matching `Preset::default_assistant()` in `presets.rs`.
  static const int fallbackDefaultMaxTokens =
      AssistantSettingsConstants.presetFallbackMaxTokens;

  /// Canonical built-in default assistant persona identifier.
  static const String defaultAssistantId = 'assistant';

  final String id;
  final String title;
  final String subtitle;
  final IconData icon;
  final bool isCustom;
  final String? systemPrompt;
  final double? temperature;
  final double? topP;

  /// Effective preset default sampling temperature matching `crates/flm-chat/src/app/presets.rs`.
  final double defaultTemperature;

  /// Effective preset default nucleus sampling `top_p` matching `crates/flm-chat/src/app/presets.rs`.
  final double defaultTopP;

  /// Effective preset default maximum output tokens matching `crates/flm-chat/src/app/presets.rs`.
  final int defaultMaxTokens;

  const PresetPersonaInfo({
    required this.id,
    required this.title,
    required this.subtitle,
    required this.icon,
    this.isCustom = false,
    this.systemPrompt,
    this.temperature,
    this.topP,
    this.defaultTemperature = fallbackDefaultTemperature,
    this.defaultTopP = fallbackDefaultTopP,
    this.defaultMaxTokens = fallbackDefaultMaxTokens,
  });

  static const List<PresetPersonaInfo> builtInPersonas = <PresetPersonaInfo>[
    PresetPersonaInfo(
      id: defaultAssistantId,
      title: 'Helpful Assistant',
      subtitle: 'Balanced everyday problem-solving and writing',
      icon: Icons.chat_bubble_outline_rounded,
      defaultTemperature: fallbackDefaultTemperature,
      defaultTopP: fallbackDefaultTopP,
      defaultMaxTokens: fallbackDefaultMaxTokens,
    ),
  ];

  static final Set<String> builtInIds = Set<String>.unmodifiable(
    builtInPersonas.map((PresetPersonaInfo p) => p.id),
  );

  static PresetPersonaInfo? tryFind(String id) {
    final String normalized = id.trim().toLowerCase().replaceAll('-', '_');
    for (final PresetPersonaInfo persona in builtInPersonas) {
      if (persona.id == id || persona.id == normalized) {
        return persona;
      }
    }
    return null;
  }

  /// Resolves metadata for any preset ID (including custom `[agents.<name>]` profiles in `agent.toml`).
  static PresetPersonaInfo resolveForId(
    String id, {
    CustomPersonaProfile? customProfile,
  }) {
    final PresetPersonaInfo? known = tryFind(id);
    if (known != null) {
      return known;
    }
    if (customProfile != null) {
      return PresetPersonaInfo(
        id: customProfile.slug,
        title: customProfile.name,
        subtitle: customProfile.description.isNotEmpty
            ? customProfile.description
            : 'Custom agent profile (${customProfile.slug})',
        icon: Icons.smart_toy_outlined,
        isCustom: true,
        systemPrompt: customProfile.systemPrompt,
        temperature: customProfile.temperature,
        topP: customProfile.topP,
        defaultTemperature:
            customProfile.temperature ?? fallbackDefaultTemperature,
        defaultTopP: customProfile.topP ?? fallbackDefaultTopP,
        defaultMaxTokens: fallbackDefaultMaxTokens,
      );
    }
    final String label = id
        .split(RegExp(r'[_\-\s]+'))
        .where((String s) => s.isNotEmpty)
        .map((String s) => '${s[0].toUpperCase()}${s.substring(1)}')
        .join(' ');
    return PresetPersonaInfo(
      id: id,
      title: label.isEmpty ? id : label,
      subtitle: 'Saved profile ($id)',
      icon: Icons.smart_toy_outlined,
      isCustom: false,
      defaultTemperature: fallbackDefaultTemperature,
      defaultTopP: fallbackDefaultTopP,
      defaultMaxTokens: fallbackDefaultMaxTokens,
    );
  }

  /// Extracts custom `[agents.<name>]` profile IDs from `agent.toml`.
  static List<String> extractCustomAgentIdsFromToml(String tomlText) {
    return TuneAssistantTomlCodec.parseCustomPersonas(tomlText)
        .map((CustomPersonaProfile p) => p.slug)
        .toList(growable: false);
  }

  /// Builds the dynamic list of presets from `settings.availablePresets` and `[agents.<name>]` in `agent.toml`.
  static List<PresetPersonaInfo> resolveList(
    List<String> availablePresets, {
    String rustConfigToml = '',
  }) {
    final List<CustomPersonaProfile> customProfiles =
        TuneAssistantTomlCodec.parseCustomPersonas(rustConfigToml);
    final Map<String, CustomPersonaProfile> customBySlug =
        <String, CustomPersonaProfile>{
      for (final CustomPersonaProfile p in customProfiles) p.slug: p,
    };

    final Set<String> seen = <String>{};
    final List<PresetPersonaInfo> resolved = <PresetPersonaInfo>[];
    for (final PresetPersonaInfo builtin in builtInPersonas) {
      if (seen.add(builtin.id)) {
        resolved.add(builtin);
      }
    }
    for (final String id in availablePresets) {
      if (seen.add(id)) {
        resolved.add(resolveForId(id, customProfile: customBySlug[id]));
      }
    }
    for (final CustomPersonaProfile custom in customProfiles) {
      if (seen.add(custom.slug)) {
        resolved.add(resolveForId(custom.slug, customProfile: custom));
      }
    }
    return resolved;
  }

  /// Converts this persona into an editable [CustomPersonaProfile].
  CustomPersonaProfile toCustomProfile() {
    return CustomPersonaProfile(
      slug: id,
      name: title,
      description: subtitle,
      systemPrompt: systemPrompt ?? '',
      temperature: temperature,
      topP: topP,
    );
  }
}

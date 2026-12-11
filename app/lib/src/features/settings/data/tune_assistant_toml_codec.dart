import 'dart:convert';

import 'package:flutter/foundation.dart' show immutable;

import '../../../core/constants/assistant_settings_constants.dart';
import 'toml_config_mutator_helpers.dart';

/// Strongly-typed custom persona profile stored under `[agents.<slug>]` in `agent.toml`.
@immutable
class CustomPersonaProfile {
  final String slug;
  final String name;
  final String description;
  final String systemPrompt;
  final double? temperature;
  final double? topP;

  const CustomPersonaProfile({
    required this.slug,
    required this.name,
    required this.description,
    required this.systemPrompt,
    this.temperature,
    this.topP,
  });

  /// Converts a human persona title into a canonical TOML table key slug (`[a-z0-9_]`).
  static String slugify(String raw) {
    final StringBuffer buf = StringBuffer();
    bool lastWasUnderscore = false;
    final String lower = raw.trim().toLowerCase();
    for (int i = 0; i < lower.length; i++) {
      final int cu = lower.codeUnitAt(i);
      final bool isLowerAlpha = cu >= 0x61 && cu <= 0x7A;
      final bool isDigit = cu >= 0x30 && cu <= 0x39;
      if (isLowerAlpha || isDigit) {
        buf.writeCharCode(cu);
        lastWasUnderscore = false;
      } else if ((cu == 0x5F || cu == 0x2D || cu == 0x20 || cu == 0x2E) &&
          buf.isNotEmpty &&
          !lastWasUnderscore) {
        buf.write('_');
        lastWasUnderscore = true;
      }
    }
    final String result = buf.toString();
    return result.endsWith('_')
        ? result.substring(0, result.length - 1)
        : result;
  }

  /// Validates that [slug] is a non-empty bare TOML key (`[A-Za-z0-9_-]+`).
  static bool isValidSlug(String slug) {
    if (slug.isEmpty) return false;
    for (int i = 0; i < slug.length; i++) {
      final int cu = slug.codeUnitAt(i);
      final bool ok = (cu >= 0x61 && cu <= 0x7A) ||
          (cu >= 0x41 && cu <= 0x5A) ||
          (cu >= 0x30 && cu <= 0x39) ||
          cu == 0x5F ||
          cu == 0x2D;
      if (!ok) return false;
    }
    return true;
  }

  /// Renders this profile as a canonical `[agents.<slug>]` TOML table.
  String toTomlSection() {
    final StringBuffer out = StringBuffer()..writeln('[agents.$slug]');
    if (name.trim().isNotEmpty) {
      out.writeln(
        'name = "${TuneAssistantTomlCodec.escapeTomlBasicString(name.trim())}"',
      );
    }
    if (description.trim().isNotEmpty) {
      out.writeln(
        'description = "${TuneAssistantTomlCodec.escapeTomlBasicString(description.trim())}"',
      );
    }
    if (systemPrompt.trim().isNotEmpty) {
      out.writeln(
        'system_prompt = "${TuneAssistantTomlCodec.escapeTomlBasicString(systemPrompt.trim())}"',
      );
    }
    if (temperature != null) {
      out.writeln('temperature = ${temperature!.toStringAsFixed(2)}');
    }
    if (topP != null) {
      out.writeln('top_p = ${topP!.toStringAsFixed(2)}');
    }
    return out.toString().trimRight();
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is CustomPersonaProfile &&
          other.slug == slug &&
          other.name == name &&
          other.description == description &&
          other.systemPrompt == systemPrompt &&
          other.temperature == temperature &&
          other.topP == topP;

  @override
  int get hashCode =>
      Object.hash(slug, name, description, systemPrompt, temperature, topP);
}

/// Outcome of parsing an imported TOML or JSON persona payload.
sealed class PersonaImportResult {
  const PersonaImportResult();
}

/// One or more validated [CustomPersonaProfile] records ready to persist.
final class PersonaImportSuccess extends PersonaImportResult {
  final List<CustomPersonaProfile> profiles;

  const PersonaImportSuccess(this.profiles);
}

/// Validation failure describing why the import payload could not be applied.
final class PersonaImportFailure extends PersonaImportResult {
  final String message;

  const PersonaImportFailure(this.message);
}

/// Strongly-typed per-model sampling overrides stored under `[sampling.per_model."<model_id>"]`.
@immutable
class ModelSamplingOverride {
  final double? temperature;
  final double? topP;
  final int? maxOutputTokens;
  final int? seed;
  final bool hasSection;

  const ModelSamplingOverride({
    this.temperature,
    this.topP,
    this.maxOutputTokens,
    this.seed,
    this.hasSection = false,
  });

  static const ModelSamplingOverride empty = ModelSamplingOverride();

  bool get hasAnyOverride =>
      temperature != null ||
      topP != null ||
      maxOutputTokens != null ||
      seed != null;

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ModelSamplingOverride &&
          other.temperature == temperature &&
          other.topP == topP &&
          other.maxOutputTokens == maxOutputTokens &&
          other.seed == seed &&
          other.hasSection == hasSection;

  @override
  int get hashCode =>
      Object.hash(temperature, topP, maxOutputTokens, seed, hasSection);
}

/// Deterministic, regex-free TOML & JSON codec for `[agents.<slug>]` custom personas
/// and `[sampling.per_model."<model_id>"]` sampling overrides in `agent.toml`.
abstract final class TuneAssistantTomlCodec {
  static const String _agentsPrefix = 'agents.';
  static const String _samplingSection = 'sampling';
  static const String _perModelPrefix = 'sampling.per_model.';
  static const String _keyTemperature = 'temperature';
  static const String _keyTopP = 'top_p';
  static const String _keyMaxOutputTokens = 'max_output_tokens';
  static const String _keyMaxTokensAlias = 'max_tokens';
  static const String _keySeed = 'seed';

  /// Escapes a Dart string for a TOML double-quoted basic string literal.
  static String escapeTomlBasicString(String raw) {
    final StringBuffer buf = StringBuffer();
    for (int i = 0; i < raw.length; i++) {
      final int cu = raw.codeUnitAt(i);
      switch (cu) {
        case 0x5C: // \
          buf.write(r'\\');
        case 0x22: // "
          buf.write(r'\"');
        case 0x0A: // \n
          buf.write(r'\n');
        case 0x0D: // \r
          buf.write(r'\r');
        case 0x09: // \t
          buf.write(r'\t');
        default:
          buf.writeCharCode(cu);
      }
    }
    return buf.toString();
  }

  /// Unescapes a TOML basic (`"..."`) or literal (`'...'`) string value.
  static String unescapeTomlString(String rawValue) {
    final String trimmed = rawValue.trim();
    if (trimmed.length >= 6 &&
        trimmed.startsWith('"""') &&
        trimmed.endsWith('"""')) {
      final String inner = trimmed.substring(3, trimmed.length - 3);
      return _unescapeBasicBody(
        inner.startsWith('\n') ? inner.substring(1) : inner,
      );
    }
    if (trimmed.length >= 6 &&
        trimmed.startsWith("'''") &&
        trimmed.endsWith("'''")) {
      final String inner = trimmed.substring(3, trimmed.length - 3);
      return inner.startsWith('\n') ? inner.substring(1) : inner;
    }
    if (trimmed.length >= 2 &&
        trimmed.startsWith('"') &&
        trimmed.endsWith('"')) {
      return _unescapeBasicBody(trimmed.substring(1, trimmed.length - 1));
    }
    if (trimmed.length >= 2 &&
        trimmed.startsWith("'") &&
        trimmed.endsWith("'")) {
      return trimmed.substring(1, trimmed.length - 1);
    }
    return trimmed;
  }

  static String _unescapeBasicBody(String body) {
    final StringBuffer out = StringBuffer();
    for (int i = 0; i < body.length; i++) {
      final int cu = body.codeUnitAt(i);
      if (cu == 0x5C && i + 1 < body.length) {
        final int next = body.codeUnitAt(++i);
        switch (next) {
          case 0x6E: // n
            out.write('\n');
          case 0x72: // r
            out.write('\r');
          case 0x74: // t
            out.write('\t');
          case 0x22: // "
            out.write('"');
          case 0x5C: // \
            out.write(r'\');
          default:
            out.writeCharCode(next);
        }
      } else {
        out.writeCharCode(cu);
      }
    }
    return out.toString();
  }

  /// Parses all `[agents.<slug>]` tables from [rawToml].
  static List<CustomPersonaProfile> parseCustomPersonas(String rawToml) {
    final Map<String, Map<String, String>> tables = _parseSections(rawToml);
    final List<CustomPersonaProfile> profiles = <CustomPersonaProfile>[];
    for (final MapEntry<String, Map<String, String>> entry in tables.entries) {
      final String header = entry.key;
      if (!header.startsWith(_agentsPrefix)) continue;
      final String slug =
          unescapeTomlString(header.substring(_agentsPrefix.length).trim());
      if (slug.contains('.') || !CustomPersonaProfile.isValidSlug(slug)) {
        continue;
      }
      final Map<String, String> fields = entry.value;
      final String name = fields['name'] != null
          ? unescapeTomlString(fields['name']!)
          : _titleCaseSlug(slug);
      final String description = fields['description'] != null
          ? unescapeTomlString(fields['description']!)
          : '';
      final String systemPrompt = fields['system_prompt'] != null
          ? unescapeTomlString(fields['system_prompt']!)
          : '';
      final double? temperature = fields['temperature'] != null
          ? double.tryParse(fields['temperature']!.trim())
          : null;
      final double? topP = fields['top_p'] != null
          ? double.tryParse(fields['top_p']!.trim())
          : null;
      profiles.add(
        CustomPersonaProfile(
          slug: slug,
          name: name.trim().isEmpty ? _titleCaseSlug(slug) : name.trim(),
          description: description.trim(),
          systemPrompt: systemPrompt,
          temperature: temperature,
          topP: topP,
        ),
      );
    }
    return profiles;
  }

  /// Inserts or replaces `[agents.<profile.slug>]` inside [rawToml].
  static String upsertCustomPersona(
    String rawToml,
    CustomPersonaProfile profile,
  ) {
    return _replaceOrAppendSection(
      rawToml,
      targetHeaderMatcher: (String header) =>
          header == '$_agentsPrefix${profile.slug}' ||
          header == '$_agentsPrefix"${profile.slug}"',
      replacementSection: profile.toTomlSection(),
    );
  }

  /// Removes `[agents.<slug>]` from [rawToml].
  static String deleteCustomPersona(String rawToml, String slug) {
    return _replaceOrAppendSection(
      rawToml,
      targetHeaderMatcher: (String header) =>
          header == '$_agentsPrefix$slug' || header == '$_agentsPrefix"$slug"',
      replacementSection: null,
    );
  }

  /// Formats [profiles] into a clean exportable TOML document.
  static String exportPersonasToml(List<CustomPersonaProfile> profiles) {
    return '${profiles.map((CustomPersonaProfile p) => p.toTomlSection()).join('\n\n')}\n';
  }

  /// Parses and validates imported personas from either TOML (`[agents.<slug>]`) or JSON.
  static PersonaImportResult parseImportedPersonas(String rawInput) {
    final String trimmed = rawInput.trim();
    if (trimmed.isEmpty) {
      return const PersonaImportFailure(
        'Paste a [agents.<slug>] TOML block or JSON persona definition first.',
      );
    }

    if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
      if (!trimmed.startsWith('[agents.')) {
        return _parseJsonPersonas(trimmed);
      }
    }

    final List<CustomPersonaProfile> parsed = parseCustomPersonas(trimmed);
    if (parsed.isEmpty) {
      return const PersonaImportFailure(
        'No valid [agents.<slug>] section found. Include a header like [agents.reviewer].',
      );
    }
    for (final CustomPersonaProfile profile in parsed) {
      final String? err = validateProfile(profile);
      if (err != null) {
        return PersonaImportFailure(err);
      }
    }
    return PersonaImportSuccess(parsed);
  }

  /// Validates a [CustomPersonaProfile] against Rust `flm-config` bounds.
  static String? validateProfile(CustomPersonaProfile profile) {
    if (!CustomPersonaProfile.isValidSlug(profile.slug)) {
      return 'Invalid persona slug "${profile.slug}". Use letters, digits, "_" or "-".';
    }
    if (profile.name.trim().isEmpty) {
      return 'Persona "${profile.slug}" must include a non-empty name.';
    }
    final double? temp = profile.temperature;
    if (temp != null &&
        (!temp.isFinite ||
            temp < AssistantSettingsConstants.minTemperature ||
            temp > AssistantSettingsConstants.maxTemperature)) {
      return 'Temperature for "${profile.name}" must be between '
          '${AssistantSettingsConstants.minTemperature} and '
          '${AssistantSettingsConstants.maxTemperature}.';
    }
    final double? topP = profile.topP;
    if (topP != null &&
        (!topP.isFinite ||
            topP <= 0.0 ||
            topP > AssistantSettingsConstants.maxTopP)) {
      return 'Top-P for "${profile.name}" must be between '
          '${AssistantSettingsConstants.minTopP} and '
          '${AssistantSettingsConstants.maxTopP}.';
    }
    return null;
  }

  /// Canonical TOML table header name (without outer `[` `]`) for per-model sampling overrides.
  static String perModelSectionName(String modelId) =>
      '$_perModelPrefix"${escapeTomlBasicString(modelId.trim())}"';

  static bool _matchesPerModelHeader(String header, String modelId) {
    final String cleanId = modelId.trim();
    if (!header.startsWith(_perModelPrefix)) return false;
    final String rawKey = header.substring(_perModelPrefix.length).trim();
    return unescapeTomlString(rawKey) == cleanId;
  }

  static ModelSamplingOverride _samplingOverrideFromMap(
    Map<String, String> map,
  ) {
    final double? temperature = map[_keyTemperature] != null
        ? double.tryParse(map[_keyTemperature]!.trim())
        : null;
    final double? topP =
        map[_keyTopP] != null ? double.tryParse(map[_keyTopP]!.trim()) : null;
    final String? rawMaxTokens =
        map[_keyMaxOutputTokens] ?? map[_keyMaxTokensAlias];
    final int? maxOutputTokens =
        rawMaxTokens != null ? int.tryParse(rawMaxTokens.trim()) : null;
    final int? seed =
        map[_keySeed] != null ? int.tryParse(map[_keySeed]!.trim()) : null;
    return ModelSamplingOverride(
      temperature: temperature,
      topP: topP,
      maxOutputTokens: maxOutputTokens,
      seed: seed,
      hasSection: true,
    );
  }

  /// Reads explicit global `[sampling]` user overrides from [rawToml].
  static ModelSamplingOverride parseGlobalSampling(String rawToml) {
    if (rawToml.trim().isEmpty) return ModelSamplingOverride.empty;
    final Map<String, Map<String, String>> sections = _parseSections(rawToml);
    final Map<String, String>? map = sections[_samplingSection];
    if (map == null) return ModelSamplingOverride.empty;
    return _samplingOverrideFromMap(map);
  }

  /// Removes explicit global `[sampling]` slider overrides (`temperature`, `top_p`,
  /// `max_output_tokens`, `max_tokens`, `seed`) from [rawToml], dropping an empty
  /// `[sampling]` table while preserving any unrelated keys such as `top_k`.
  static String removeGlobalSampling(String rawToml) {
    if (rawToml.trim().isEmpty) return rawToml;
    String updated = rawToml;
    for (final String key in const <String>[
      _keyTemperature,
      _keyTopP,
      _keyMaxOutputTokens,
      _keyMaxTokensAlias,
      _keySeed,
    ]) {
      updated = TomlConfigTextHelpers.upsertSectionKey(
        updated,
        _samplingSection,
        key,
        null,
      );
    }
    final Map<String, String> remaining =
        TomlConfigTextHelpers.extractSectionMap(updated, _samplingSection);
    if (remaining.isEmpty) {
      return _replaceOrAppendSection(
        updated,
        targetHeaderMatcher: (String header) => header == _samplingSection,
        replacementSection: null,
      );
    }
    return updated;
  }

  /// Reads all `[sampling.per_model."<modelId>"]` overrides from [rawToml].
  static Map<String, ModelSamplingOverride> parseAllPerModelSampling(
    String rawToml,
  ) {
    if (rawToml.trim().isEmpty || !rawToml.contains(_perModelPrefix)) {
      return const <String, ModelSamplingOverride>{};
    }
    final Map<String, Map<String, String>> sections = _parseSections(rawToml);
    final Map<String, ModelSamplingOverride> result =
        <String, ModelSamplingOverride>{};
    for (final MapEntry<String, Map<String, String>> entry
        in sections.entries) {
      if (!entry.key.startsWith(_perModelPrefix)) continue;
      final String rawKey = entry.key.substring(_perModelPrefix.length).trim();
      final String modelId = unescapeTomlString(rawKey).trim();
      if (modelId.isEmpty) continue;
      final ModelSamplingOverride parsed =
          _samplingOverrideFromMap(entry.value);
      if (parsed.hasAnyOverride) {
        result[modelId] = parsed;
      }
    }
    return result;
  }

  /// Reads `[sampling.per_model."<modelId>"]` overrides from [rawToml].
  static ModelSamplingOverride parsePerModelSampling(
    String rawToml,
    String modelId,
  ) {
    final String cleanId = modelId.trim();
    if (cleanId.isEmpty) return ModelSamplingOverride.empty;
    final Map<String, Map<String, String>> sections = _parseSections(rawToml);
    for (final MapEntry<String, Map<String, String>> entry
        in sections.entries) {
      if (!_matchesPerModelHeader(entry.key, cleanId)) continue;
      return _samplingOverrideFromMap(entry.value);
    }
    return ModelSamplingOverride.empty;
  }

  /// Upserts one or more sampling fields under `[sampling.per_model."<modelId>"]` in [rawToml].
  static String upsertPerModelSampling(
    String rawToml,
    String modelId, {
    double? temperature,
    double? topP,
    int? maxOutputTokens,
    int? seed,
    bool clearSeed = false,
  }) {
    final String cleanId = modelId.trim();
    if (cleanId.isEmpty) return rawToml;
    final ModelSamplingOverride existing =
        parsePerModelSampling(rawToml, cleanId);
    final double? nextTemp = temperature ?? existing.temperature;
    final double? nextTopP = topP ?? existing.topP;
    final int? nextMaxTokens = maxOutputTokens ?? existing.maxOutputTokens;
    final int? nextSeed = clearSeed ? null : (seed ?? existing.seed);

    if (nextTemp == null &&
        nextTopP == null &&
        nextMaxTokens == null &&
        nextSeed == null) {
      return removePerModelSampling(rawToml, cleanId);
    }

    final StringBuffer section = StringBuffer()
      ..writeln('[${perModelSectionName(cleanId)}]');
    if (nextTemp != null) {
      section.writeln('temperature = ${nextTemp.toStringAsFixed(2)}');
    }
    if (nextTopP != null) {
      section.writeln('top_p = ${nextTopP.toStringAsFixed(2)}');
    }
    if (nextMaxTokens != null) {
      section.writeln('max_output_tokens = $nextMaxTokens');
    }
    if (nextSeed != null) {
      section.writeln('seed = $nextSeed');
    }
    return _replaceOrAppendSection(
      rawToml,
      targetHeaderMatcher: (String header) =>
          _matchesPerModelHeader(header, cleanId),
      replacementSection: section.toString().trimRight(),
    );
  }

  /// Removes `[sampling.per_model."<modelId>"]` cleanly from [rawToml].
  static String removePerModelSampling(String rawToml, String modelId) {
    final String cleanId = modelId.trim();
    if (cleanId.isEmpty) return rawToml;
    return _replaceOrAppendSection(
      rawToml,
      targetHeaderMatcher: (String header) =>
          _matchesPerModelHeader(header, cleanId),
      replacementSection: null,
    );
  }

  static PersonaImportResult _parseJsonPersonas(String rawJson) {
    final Object? decoded;
    try {
      decoded = jsonDecode(rawJson);
    } on FormatException catch (err) {
      return PersonaImportFailure('Invalid JSON syntax: ${err.message}');
    }
    final List<CustomPersonaProfile> profiles = <CustomPersonaProfile>[];
    if (decoded is List<Object?>) {
      for (int i = 0; i < decoded.length; i++) {
        final Object? entry = decoded[i];
        if (entry is! Map<String, Object?>) {
          return PersonaImportFailure(
            'JSON array entry #${i + 1} must be an object.',
          );
        }
        final ({CustomPersonaProfile? profile, String? error}) res =
            _profileFromJsonMap(entry);
        if (res.error != null) return PersonaImportFailure(res.error!);
        profiles.add(res.profile!);
      }
    } else if (decoded is Map<String, Object?>) {
      final Object? agentsMap = decoded['agents'];
      if (agentsMap is Map<String, Object?>) {
        for (final MapEntry<String, Object?> e in agentsMap.entries) {
          if (e.value is! Map<String, Object?>) {
            return PersonaImportFailure(
              'Agent "${e.key}" must map to a JSON object.',
            );
          }
          final ({CustomPersonaProfile? profile, String? error}) res =
              _profileFromJsonMap(
            e.value! as Map<String, Object?>,
            fallbackSlug: e.key,
          );
          if (res.error != null) return PersonaImportFailure(res.error!);
          profiles.add(res.profile!);
        }
      } else {
        final ({CustomPersonaProfile? profile, String? error}) res =
            _profileFromJsonMap(decoded);
        if (res.error != null) return PersonaImportFailure(res.error!);
        profiles.add(res.profile!);
      }
    } else {
      return const PersonaImportFailure(
        'JSON import must be an object or an array of persona objects.',
      );
    }
    if (profiles.isEmpty) {
      return const PersonaImportFailure('No persona definitions found.');
    }
    return PersonaImportSuccess(profiles);
  }

  static ({CustomPersonaProfile? profile, String? error}) _profileFromJsonMap(
    Map<String, Object?> map, {
    String? fallbackSlug,
  }) {
    final String rawName =
        (map['name'] ?? map['title'] ?? '').toString().trim();
    final String rawSlug =
        (map['slug'] ?? map['id'] ?? fallbackSlug ?? '').toString().trim();
    final String slug = rawSlug.isNotEmpty
        ? CustomPersonaProfile.slugify(rawSlug)
        : CustomPersonaProfile.slugify(rawName);
    if (!CustomPersonaProfile.isValidSlug(slug)) {
      return (
        profile: null,
        error: 'Each persona must provide a valid "name" or "slug".',
      );
    }
    final String name = rawName.isNotEmpty ? rawName : _titleCaseSlug(slug);
    final String description =
        (map['description'] ?? map['subtitle'] ?? '').toString().trim();
    final String systemPrompt =
        (map['system_prompt'] ?? map['systemPrompt'] ?? '').toString();
    final Object? rawTemp = map['temperature'];
    final double? temperature = rawTemp is num
        ? rawTemp.toDouble()
        : (rawTemp is String ? double.tryParse(rawTemp.trim()) : null);
    if (rawTemp != null && temperature == null) {
      return (
        profile: null,
        error: 'Invalid temperature value for "$name".',
      );
    }
    final Object? rawTopP = map['top_p'] ?? map['topP'];
    final double? topP = rawTopP is num
        ? rawTopP.toDouble()
        : (rawTopP is String ? double.tryParse(rawTopP.trim()) : null);
    if (rawTopP != null && topP == null) {
      return (
        profile: null,
        error: 'Invalid top_p value for "$name".',
      );
    }
    final CustomPersonaProfile profile = CustomPersonaProfile(
      slug: slug,
      name: name,
      description: description,
      systemPrompt: systemPrompt,
      temperature: temperature,
      topP: topP,
    );
    final String? validationError = validateProfile(profile);
    if (validationError != null) {
      return (profile: null, error: validationError);
    }
    return (profile: profile, error: null);
  }

  static Map<String, Map<String, String>> _parseSections(String rawToml) {
    final Map<String, Map<String, String>> sections =
        <String, Map<String, String>>{};
    final List<String> lines = rawToml.split('\n');
    String currentSection = '';
    int i = 0;
    while (i < lines.length) {
      final String trimmed = lines[i].trim();
      i++;
      if (trimmed.isEmpty || trimmed.startsWith('#')) continue;
      if (trimmed.startsWith('[') &&
          !trimmed.startsWith('[[') &&
          trimmed.endsWith(']')) {
        currentSection = trimmed.substring(1, trimmed.length - 1).trim();
        sections.putIfAbsent(currentSection, () => <String, String>{});
        continue;
      }
      if (trimmed.startsWith('[[') && trimmed.endsWith(']]')) {
        currentSection = trimmed;
        continue;
      }
      if (currentSection.isEmpty) continue;
      final int eqIdx = trimmed.indexOf('=');
      if (eqIdx <= 0) continue;
      final String key = trimmed.substring(0, eqIdx).trim();
      String rawVal = trimmed.substring(eqIdx + 1).trim();
      if (rawVal.startsWith('"""') &&
          (rawVal.length < 6 || !rawVal.endsWith('"""'))) {
        final StringBuffer ml = StringBuffer(rawVal);
        while (i < lines.length) {
          final String nextLine = lines[i++];
          ml
            ..write('\n')
            ..write(nextLine);
          if (nextLine.trimRight().endsWith('"""')) break;
        }
        rawVal = ml.toString();
      } else {
        rawVal = TomlConfigTextHelpers.stripInlineComment(rawVal);
      }
      sections[currentSection]?[key] = rawVal;
    }
    return sections;
  }

  static String _replaceOrAppendSection(
    String rawToml, {
    required bool Function(String header) targetHeaderMatcher,
    required String? replacementSection,
  }) {
    final List<String> lines = rawToml.split('\n');
    final List<String> out = <String>[];
    bool skipping = false;
    bool replaced = false;

    for (final String line in lines) {
      final String trimmed = line.trim();
      final bool isAnyTableHeader =
          trimmed.startsWith('[') && trimmed.endsWith(']');
      if (isAnyTableHeader) {
        final bool isStandardTable = !trimmed.startsWith('[[');
        final String header = isStandardTable
            ? trimmed.substring(1, trimmed.length - 1).trim()
            : '';
        if (skipping) {
          skipping = false;
        }
        if (isStandardTable && targetHeaderMatcher(header)) {
          skipping = true;
          if (!replaced && replacementSection != null) {
            if (out.isNotEmpty && out.last.trim().isNotEmpty) {
              out.add('');
            }
            out.addAll(replacementSection.split('\n'));
            replaced = true;
          }
          continue;
        }
      }
      if (!skipping) {
        out.add(line);
      }
    }

    if (!replaced && replacementSection != null) {
      while (out.isNotEmpty && out.last.trim().isEmpty) {
        out.removeLast();
      }
      if (out.isNotEmpty) {
        out.add('');
      }
      out.addAll(replacementSection.split('\n'));
    }

    final List<String> collapsed = <String>[];
    int consecutiveBlank = 0;
    for (final String line in out) {
      if (line.trim().isEmpty) {
        consecutiveBlank++;
        if (consecutiveBlank <= 1 && collapsed.isNotEmpty) {
          collapsed.add('');
        }
      } else {
        consecutiveBlank = 0;
        collapsed.add(line);
      }
    }
    while (collapsed.isNotEmpty && collapsed.last.trim().isEmpty) {
      collapsed.removeLast();
    }
    return collapsed.isEmpty ? '' : '${collapsed.join('\n')}\n';
  }

  static String _titleCaseSlug(String slug) {
    final List<String> parts = <String>[];
    final StringBuffer current = StringBuffer();
    for (int i = 0; i < slug.length; i++) {
      final int cu = slug.codeUnitAt(i);
      if (cu == 0x5F || cu == 0x2D || cu == 0x20) {
        if (current.isNotEmpty) {
          parts.add(current.toString());
          current.clear();
        }
      } else {
        current.writeCharCode(cu);
      }
    }
    if (current.isNotEmpty) {
      parts.add(current.toString());
    }
    if (parts.isEmpty) return slug;
    return parts
        .map((String s) => '${s[0].toUpperCase()}${s.substring(1)}')
        .join(' ');
  }
}

import '../../../rust/api/config.dart' as frb_config;
import 'settings_patch.dart';
import 'toml_config_mutator_helpers.dart';

/// Preset options for the `[hub]` download mirror endpoint (`L150.F.1`).
enum HubMirrorPreset {
  /// Official HuggingFace Hub (`https://huggingface.co`).
  official,

  /// HF-Mirror community mirror (`https://hf-mirror.com`).
  hfMirror,

  /// User-defined custom mirror endpoint URL.
  custom,
}

/// Typed `[hub]` download mirror endpoint, parallel file transfer cap, and token status DTO (`L150.F.1`).
final class ConfigHubSectionDto {
  const ConfigHubSectionDto({
    this.endpoint,
    this.maxParallelFiles = defaultMaxParallelFiles,
    this.hasToken = false,
  });

  static const String officialEndpoint = 'https://huggingface.co';
  static const String hfMirrorEndpoint = 'https://hf-mirror.com';
  static const int defaultMaxParallelFiles = 4;
  static const int minMaxParallelFiles = 1;
  static const int maxMaxParallelFiles = 16;
  static const String _defaultSecretRef = 'keychain:hf-token';

  final String? endpoint;
  final int maxParallelFiles;
  final bool hasToken;

  /// Effective endpoint URL (defaults to [officialEndpoint] when [endpoint] is null or empty).
  String get effectiveEndpoint {
    final String? trimmed = endpoint?.trim();
    if (trimmed == null || trimmed.isEmpty) {
      return officialEndpoint;
    }
    return trimmed;
  }

  /// Resolves which [HubMirrorPreset] matches [endpoint].
  HubMirrorPreset get preset {
    final String? trimmed = endpoint?.trim();
    if (trimmed == null || trimmed.isEmpty || trimmed == officialEndpoint) {
      return HubMirrorPreset.official;
    }
    if (trimmed == hfMirrorEndpoint) {
      return HubMirrorPreset.hfMirror;
    }
    return HubMirrorPreset.custom;
  }

  /// Validates a candidate hub endpoint URL string, returning an error message if invalid or `null` if valid.
  static String? validateEndpointUrl(String? rawUrl) {
    if (rawUrl == null) {
      return null;
    }
    final String trimmed = rawUrl.trim();
    if (trimmed.isEmpty) {
      return null;
    }
    final String? rest = trimmed.startsWith('https://')
        ? trimmed.substring('https://'.length)
        : trimmed.startsWith('http://')
            ? trimmed.substring('http://'.length)
            : null;
    if (rest == null) {
      return 'Endpoint URL must start with https:// or http://';
    }
    final String host = rest.split('/').first.trim();
    if (host.isEmpty || host.contains(' ')) {
      return 'Endpoint URL must include a valid hostname after https:// or http://';
    }
    return null;
  }

  ConfigHubSectionDto copyWith({
    String? endpoint,
    bool clearEndpoint = false,
    int? maxParallelFiles,
    bool? hasToken,
  }) {
    return ConfigHubSectionDto(
      endpoint: clearEndpoint ? null : (endpoint ?? this.endpoint),
      maxParallelFiles: maxParallelFiles ?? this.maxParallelFiles,
      hasToken: hasToken ?? this.hasToken,
    );
  }

  /// Extracts `[hub]` values from canonical `agent.toml` text, falling back to schema defaults.
  static ConfigHubSectionDto fromTomlText(String tomlText) {
    final Map<String, String> section =
        TomlConfigTextHelpers.extractSectionMap(tomlText, 'hub');
    if (section.isEmpty) {
      return const ConfigHubSectionDto();
    }
    String? endpoint;
    if (section.containsKey('endpoint')) {
      final String unquoted = _unquoteTomlString(section['endpoint']!);
      endpoint = unquoted.isEmpty ? null : unquoted;
    }
    final int maxParallelFiles =
        int.tryParse(section['max_parallel_files'] ?? '') ??
            defaultMaxParallelFiles;
    final String rawTok = section['token_ref'] ?? section['token'] ?? '';
    final bool hasToken = _unquoteTomlString(rawTok).isNotEmpty;
    return ConfigHubSectionDto(
      endpoint: endpoint,
      maxParallelFiles: maxParallelFiles,
      hasToken: hasToken,
    );
  }

  static String _unquoteTomlString(String raw) {
    String value = raw.trim();
    if ((value.startsWith('"') && value.endsWith('"')) ||
        (value.startsWith("'") && value.endsWith("'"))) {
      if (value.length >= 2) {
        value = value.substring(1, value.length - 1);
      }
    }
    return value.replaceAll(r'\\', r'\').replaceAll(r'\"', '"').trim();
  }

  /// Updates or inserts the `[hub]` table keys in `tomlText`.
  ///
  /// When [hasToken] is `true` and [token] is `null`, any existing `token_ref`
  /// in `tomlText` (such as `env:HF_TOKEN` or `keychain:hf-token`) is preserved.
  String applyToTomlText(String tomlText, {String? token}) {
    final String? preservedTokenRef =
        (hasToken && token == null) ? _extractExistingTokenRef(tomlText) : null;
    final String? cleanEndpoint = endpoint?.trim();
    final String? endpointLiteral = (cleanEndpoint != null &&
            cleanEndpoint.isNotEmpty)
        ? '"${cleanEndpoint.replaceAll(r'\', r'\\').replaceAll('"', r'\"')}"'
        : null;
    String updated = TomlConfigTextHelpers.upsertSectionKey(
      tomlText,
      'hub',
      'endpoint',
      endpointLiteral,
    );
    updated = TomlConfigTextHelpers.upsertSectionKey(
      updated,
      'hub',
      'max_parallel_files',
      '$maxParallelFiles',
    );
    String? tokenLiteral;
    if (hasToken) {
      final String rawToken = (token != null && token.trim().isNotEmpty)
          ? token.trim()
          : (preservedTokenRef ?? _defaultSecretRef);
      final String tokenRef =
          (rawToken.startsWith('env:') || rawToken.startsWith('keychain:'))
              ? rawToken
              : _defaultSecretRef;
      final String escapedRef =
          tokenRef.replaceAll(r'\', r'\\').replaceAll('"', r'\"');
      tokenLiteral = '"$escapedRef"';
    }
    return TomlConfigTextHelpers.upsertSectionKey(
      updated,
      'hub',
      'token_ref',
      tokenLiteral,
    );
  }

  static String? _extractExistingTokenRef(String tomlText) {
    final Map<String, String> section =
        TomlConfigTextHelpers.extractSectionMap(tomlText, 'hub');
    final String? raw = section['token_ref'];
    if (raw == null) {
      return null;
    }
    final String unquoted = _unquoteTomlString(raw);
    return unquoted.isEmpty ? null : unquoted;
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConfigHubSectionDto &&
          runtimeType == other.runtimeType &&
          endpoint == other.endpoint &&
          maxParallelFiles == other.maxParallelFiles &&
          hasToken == other.hasToken;

  @override
  int get hashCode => Object.hash(endpoint, maxParallelFiles, hasToken);
}

/// Extension projecting `[hub]` settings on [frb_config.ConfigOverviewDto] (`L150.F.1`).
extension ConfigOverviewDtoHubExtension on frb_config.ConfigOverviewDto {
  /// Resolved `[hub]` mirror endpoint, parallel file transfer cap, and token status.
  ConfigHubSectionDto get hub => ConfigHubSectionDto.fromTomlText(tomlText);
}

/// Typed patch updating `[hub]` mirror endpoint, parallel file transfer cap, and token (`L150.F.1`).
final class HubSettingsPatch implements SettingsGatewayPatch {
  const HubSettingsPatch({
    this.endpoint,
    this.maxParallelFiles,
    this.token,
  });

  final String? endpoint;
  final int? maxParallelFiles;
  final String? token;

  /// Validates that [endpoint] starts with `https://` or `http://` (when non-empty)
  /// and [maxParallelFiles] is within `1..=16`.
  @override
  void validate() {
    final String? urlError = ConfigHubSectionDto.validateEndpointUrl(endpoint);
    if (urlError != null) {
      throw ArgumentError.value(endpoint, 'endpoint', urlError);
    }
    if (maxParallelFiles != null &&
        (maxParallelFiles! < ConfigHubSectionDto.minMaxParallelFiles ||
            maxParallelFiles! > ConfigHubSectionDto.maxMaxParallelFiles)) {
      throw ArgumentError.value(
        maxParallelFiles,
        'maxParallelFiles',
        'hub.max_parallel_files must be in ${ConfigHubSectionDto.minMaxParallelFiles}..=${ConfigHubSectionDto.maxMaxParallelFiles}',
      );
    }
  }

  static const String _wirePrefixV2 = 'hub_settings:v2';
  static const String _wireModeKeep = 'keep';
  static const String _wireModeClear = 'clear';
  static const String _wireModeSetPrefix = 'set:';

  ConfigHubSectionDto toDto({ConfigHubSectionDto? base}) {
    final String? cleanEndpoint = endpoint == null
        ? base?.endpoint
        : (endpoint!.trim().isNotEmpty ? endpoint!.trim() : null);
    final int resolvedParallel = maxParallelFiles ??
        base?.maxParallelFiles ??
        ConfigHubSectionDto.defaultMaxParallelFiles;
    final bool resolvedHasToken =
        token == null ? (base?.hasToken ?? false) : token!.trim().isNotEmpty;
    return ConfigHubSectionDto(
      endpoint: cleanEndpoint,
      maxParallelFiles: resolvedParallel,
      hasToken: resolvedHasToken,
    );
  }

  /// Serializes this patch as a versioned, percent-encoded `hub_settings:v2|...`
  /// policy string distinguishing `keep` (`null`), `clear` (`''`), and
  /// `set:<encoded>` so `env:HF_TOKEN` / `keychain:hf-token` + `https://...`
  /// never collide on `:` and omitted tokens never wipe a stored token.
  String toWirePolicy() {
    final String endpointSeg = endpoint == null
        ? _wireModeKeep
        : (endpoint!.trim().isEmpty
            ? _wireModeClear
            : '$_wireModeSetPrefix${Uri.encodeComponent(endpoint!.trim())}');
    final String parallelSeg =
        maxParallelFiles != null ? '$maxParallelFiles' : _wireModeKeep;
    final String tokenSeg = token == null
        ? _wireModeKeep
        : (token!.trim().isEmpty
            ? _wireModeClear
            : '$_wireModeSetPrefix${Uri.encodeComponent(token!.trim())}');
    return '$_wirePrefixV2|$endpointSeg|$parallelSeg|$tokenSeg';
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is HubSettingsPatch &&
          runtimeType == other.runtimeType &&
          endpoint == other.endpoint &&
          maxParallelFiles == other.maxParallelFiles &&
          token == other.token;

  @override
  int get hashCode => Object.hash(endpoint, maxParallelFiles, token);
}

/// Strongly-typed `[hub]` configuration patch factory (`L150.F.1`).
abstract final class SettingsHubPatch {
  static HubSettingsPatch hubSettings({
    String? endpoint,
    int? maxParallelFiles,
    String? token,
  }) =>
      HubSettingsPatch(
        endpoint: endpoint,
        maxParallelFiles: maxParallelFiles,
        token: token,
      );

  static HubSettingsPatch fromDto(
    ConfigHubSectionDto dto, {
    String? token,
  }) =>
      HubSettingsPatch(
        endpoint: dto.endpoint,
        maxParallelFiles: dto.maxParallelFiles,
        token: token,
      );
}

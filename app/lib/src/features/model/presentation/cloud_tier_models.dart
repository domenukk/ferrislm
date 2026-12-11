import 'package:flutter/foundation.dart' show immutable, kIsWeb;
import 'package:flutter/material.dart' show IconData, Icons, TargetPlatform;

import '../../../core/constants/app_constants.dart';
import '../../../core/constants/models_backend_constants.dart';
import '../../../rust/api/catalogue.dart' as frb_catalogue;
import '../../composer/models/model_tier_descriptors_generated.dart';
import '../../settings/data/settings_patch.dart';
import 'widgets/onboarding_svg_icons.dart';

const int _kTokensPerKib = 1024;
const int _kTokensPerMib = _kTokensPerKib * _kTokensPerKib;
const int _kMetricThousand = 1000;
const int _kDecimalHundredKThreshold = 100 * _kMetricThousand;

const String _kHttpScheme = 'http';
const String _kHttpsScheme = 'https';
const String _kSchemeAuthoritySeparator = '://';
const String _kTrailingFqdnDot = '.';
const String _kConsecutiveDots = '..';
const String _kUserInfoAtSign = '@';
const String _kBackslash = r'\';
const int _kMinValidPort = 1;
const int _kMaxValidPort = 65535;
const int _kAsciiSpace = 0x20;
const int _kAsciiDelete = 0x7F;
const int _kC1ControlStart = 0x80;
const int _kC1ControlEnd = 0x9F;
const int _kAsciiDigitZero = 0x30;
const int _kAsciiDigitNine = 0x39;
const int _kAsciiUpperA = 0x41;
const int _kAsciiUpperZ = 0x5A;
const int _kAsciiLowerA = 0x61;
const int _kAsciiLowerZ = 0x7A;
const int _kAsciiHyphen = 0x2D;
const int _kAsciiDot = 0x2E;
const int _kAsciiUnderscore = 0x5F;

bool _isWhitespaceOrControlCodePoint(int codePoint) {
  if (codePoint <= _kAsciiSpace || codePoint == _kAsciiDelete) {
    return true;
  }
  if (codePoint >= _kC1ControlStart && codePoint <= _kC1ControlEnd) {
    return true;
  }
  return codePoint == 0x00A0 ||
      codePoint == 0x1680 ||
      (codePoint >= 0x2000 && codePoint <= 0x200A) ||
      codePoint == 0x2028 ||
      codePoint == 0x2029 ||
      codePoint == 0x202F ||
      codePoint == 0x205F ||
      codePoint == 0x3000;
}

bool _isValidTcpPortString(String portStr) {
  if (portStr.isEmpty) {
    return false;
  }
  for (int i = 0; i < portStr.length; i++) {
    final int cu = portStr.codeUnitAt(i);
    if (cu < _kAsciiDigitZero || cu > _kAsciiDigitNine) {
      return false;
    }
  }
  final int? port = int.tryParse(portStr);
  return port != null && port >= _kMinValidPort && port <= _kMaxValidPort;
}

bool _isValidAsciiHostnameChar(int cu) {
  return (cu >= _kAsciiLowerA && cu <= _kAsciiLowerZ) ||
      (cu >= _kAsciiUpperA && cu <= _kAsciiUpperZ) ||
      (cu >= _kAsciiDigitZero && cu <= _kAsciiDigitNine) ||
      cu == _kAsciiDot ||
      cu == _kAsciiHyphen ||
      cu == _kAsciiUnderscore;
}

/// Validates [rawUrl] against `crates/flm-chat/src/remote_providers/url_parse.rs` rules
/// and returns the canonical lowercase authority host (with at most one trailing FQDN `.` stripped),
/// or `null` if [rawUrl] is malformed.
String? extractCanonicalRemoteEndpointHost(String rawUrl) {
  if (rawUrl.contains(_kBackslash)) {
    return null;
  }
  final String trimmed = rawUrl.trim();
  if (trimmed.isEmpty) {
    return null;
  }
  for (final int cp in trimmed.runes) {
    if (_isWhitespaceOrControlCodePoint(cp)) {
      return null;
    }
  }

  final int fragmentIdx = trimmed.indexOf('#');
  final String beforeFragment =
      fragmentIdx >= 0 ? trimmed.substring(0, fragmentIdx) : trimmed;
  final int queryIdx = beforeFragment.indexOf('?');
  final String originAndPath =
      queryIdx >= 0 ? beforeFragment.substring(0, queryIdx) : beforeFragment;

  final int schemeIdx = originAndPath.indexOf(_kSchemeAuthoritySeparator);
  if (schemeIdx <= 0) {
    return null;
  }
  final String scheme = originAndPath.substring(0, schemeIdx).toLowerCase();
  if (scheme != _kHttpScheme && scheme != _kHttpsScheme) {
    return null;
  }
  final String afterScheme =
      originAndPath.substring(schemeIdx + _kSchemeAuthoritySeparator.length);
  final int slashIdx = afterScheme.indexOf('/');
  final String authority =
      slashIdx >= 0 ? afterScheme.substring(0, slashIdx) : afterScheme;
  if (authority.isEmpty || authority.contains(_kUserInfoAtSign)) {
    return null;
  }

  if (authority.startsWith('[')) {
    final int closeBracket = authority.indexOf(']');
    if (closeBracket < 0) {
      return null;
    }
    final String ipv6Raw = authority.substring(1, closeBracket);
    final String tail = authority.substring(closeBracket + 1);
    try {
      Uri.parseIPv6Address(ipv6Raw);
    } on FormatException {
      return null;
    }
    if (tail.isNotEmpty) {
      if (!tail.startsWith(':') || !_isValidTcpPortString(tail.substring(1))) {
        return null;
      }
    }
    return '[${ipv6Raw.toLowerCase()}]';
  }

  final int lastColon = authority.lastIndexOf(':');
  final String hostPart;
  if (lastColon >= 0) {
    hostPart = authority.substring(0, lastColon);
    if (hostPart.contains(':')) {
      return null;
    }
    final String portStr = authority.substring(lastColon + 1);
    if (!_isValidTcpPortString(portStr)) {
      return null;
    }
  } else {
    hostPart = authority;
  }

  final String strippedFqdn = hostPart.endsWith(_kTrailingFqdnDot)
      ? hostPart.substring(0, hostPart.length - _kTrailingFqdnDot.length)
      : hostPart;
  if (strippedFqdn.isEmpty ||
      strippedFqdn.startsWith(_kTrailingFqdnDot) ||
      strippedFqdn.endsWith(_kTrailingFqdnDot) ||
      strippedFqdn.contains(_kConsecutiveDots)) {
    return null;
  }
  for (int i = 0; i < strippedFqdn.length; i++) {
    if (!_isValidAsciiHostnameChar(strippedFqdn.codeUnitAt(i))) {
      return null;
    }
  }
  return strippedFqdn.toLowerCase();
}

/// Cloud provider presets (`Google`, `Anthropic`, `OpenAI`, `Mistral`, `OpenRouter`, `Groq`, `DeepSeek`, `flm-serve`, `Custom`).
enum CloudProviderPresetOption {
  google(
    'google',
    'Google Gemini',
    'https://generativelanguage.googleapis.com/v1beta',
    'https://generativelanguage.googleapis.com/v1beta',
    'env:GEMINI_API_KEY',
    'AIzaSy...',
    Icons.auto_awesome_rounded,
  ),
  anthropic(
    'anthropic',
    'Anthropic Claude',
    'https://api.anthropic.com/v1',
    'https://api.anthropic.com',
    'env:ANTHROPIC_API_KEY',
    'sk-ant-...',
    Icons.psychology_rounded,
  ),
  openai(
    'openai',
    'OpenAI',
    'https://api.openai.com/v1',
    'https://api.openai.com',
    'env:OPENAI_API_KEY',
    'sk-proj-...',
    Icons.bolt_rounded,
  ),
  mistral(
    'mistral',
    'Mistral AI',
    'https://api.mistral.ai/v1',
    'https://api.mistral.ai',
    'env:MISTRAL_API_KEY',
    'Mistral API key',
    Icons.air_rounded,
  ),
  openrouter(
    'openrouter',
    'OpenRouter',
    'https://openrouter.ai/api/v1',
    'https://openrouter.ai/api',
    'env:OPENROUTER_API_KEY',
    'sk-or-v1-...',
    Icons.hub_rounded,
  ),
  groq(
    'groq',
    'Groq',
    'https://api.groq.com/openai/v1',
    'https://api.groq.com/openai/v1',
    'env:GROQ_API_KEY',
    'gsk_...',
    Icons.speed_rounded,
  ),
  deepseek(
    'deepseek',
    'DeepSeek',
    'https://api.deepseek.com/v1',
    'https://api.deepseek.com',
    'env:DEEPSEEK_API_KEY',
    'sk-...',
    Icons.explore_rounded,
  ),
  flmServe(
    'flm_serve',
    'ferrisLM Server',
    'http://127.0.0.1:8080/v1',
    'http://127.0.0.1:8080',
    '',
    'Bearer token',
    Icons.dns_rounded,
  ),
  custom(
    'custom',
    'Custom OpenAI-Compatible',
    '',
    '',
    '',
    'Bearer token',
    Icons.link_rounded,
  );

  /// All cloud and peer presets surfaced as one-click chips in `BackendPicker`.
  static const List<CloudProviderPresetOption> backendPickerPresets =
      <CloudProviderPresetOption>[
    CloudProviderPresetOption.openai,
    CloudProviderPresetOption.anthropic,
    CloudProviderPresetOption.google,
    CloudProviderPresetOption.openrouter,
    CloudProviderPresetOption.groq,
    CloudProviderPresetOption.mistral,
    CloudProviderPresetOption.deepseek,
    CloudProviderPresetOption.flmServe,
    CloudProviderPresetOption.custom,
  ];

  final String slug;
  final String label;
  final String defaultEndpointUrl;
  final String backendPickerEndpoint;
  final String defaultApiKeyRef;
  final String keyHint;
  final IconData icon;

  const CloudProviderPresetOption(
    this.slug,
    this.label,
    this.defaultEndpointUrl,
    this.backendPickerEndpoint,
    this.defaultApiKeyRef,
    this.keyHint,
    this.icon,
  );

  /// Canonical wire identifier used in `BackendPicker` chip keys.
  String get backendPickerId =>
      this == CloudProviderPresetOption.google ? 'gemini' : slug;

  /// Canonical `[backends.remote[0]].provider` wire slug understood by `flm-config` (`patchRemoteProvider`).
  String get remoteBackendProviderWire => switch (this) {
        CloudProviderPresetOption.google => 'gemini',
        CloudProviderPresetOption.anthropic => 'anthropic',
        CloudProviderPresetOption.openai => 'openai',
        CloudProviderPresetOption.mistral => 'mistral',
        CloudProviderPresetOption.openrouter => 'openrouter',
        CloudProviderPresetOption.groq => 'groq',
        CloudProviderPresetOption.deepseek => 'deepseek',
        CloudProviderPresetOption.flmServe => 'flm_serve',
        CloudProviderPresetOption.custom => 'custom',
      };

  /// Parses an optional `[backends.remote].provider` wire slug into a [CloudProviderPresetOption].
  static CloudProviderPresetOption? tryFromRemoteProviderWire(String? raw) {
    if (raw == null) {
      return null;
    }
    return switch (raw.trim().toLowerCase()) {
      'gemini' || 'google' => CloudProviderPresetOption.google,
      'anthropic' || 'claude' => CloudProviderPresetOption.anthropic,
      'openai' || 'gpt' => CloudProviderPresetOption.openai,
      'mistral' ||
      'pixtral' ||
      'codestral' =>
        CloudProviderPresetOption.mistral,
      'openrouter' => CloudProviderPresetOption.openrouter,
      'groq' => CloudProviderPresetOption.groq,
      'deepseek' => CloudProviderPresetOption.deepseek,
      'flm_serve' ||
      'flm-serve' ||
      'peer' =>
        CloudProviderPresetOption.flmServe,
      'custom' ||
      'openai_compatible' ||
      'openai-compatible' =>
        CloudProviderPresetOption.custom,
      _ => null,
    };
  }

  static const String _kGoogleHost = 'generativelanguage.googleapis.com';
  static const String _kAnthropicHost = 'api.anthropic.com';
  static const String _kOpenRouterHost = 'openrouter.ai';
  static const String _kOpenAiHost = 'api.openai.com';
  static const String _kMistralHost = 'api.mistral.ai';
  static const String _kGroqHost = 'api.groq.com';
  static const String _kDeepSeekHost = 'api.deepseek.com';
  static const String _kGoogleOauthTokenPrefix = 'AQ.';
  static const String _kGoogleApiKeyPrefix = 'AIza';
  static const String _kAnthropicKeyPrefix = 'sk-ant-';
  static const String _kOpenRouterKeyPrefix = 'sk-or-v1-';
  static const String _kGroqKeyPrefix = 'gsk_';

  static String? _extractCanonicalEndpointHost(String rawUrl) =>
      extractCanonicalRemoteEndpointHost(rawUrl);

  /// Detects a provider preset from an endpoint URL and API key prefix.
  static CloudProviderPresetOption detectFromUrlAndToken({
    required String url,
    required String token,
  }) {
    final String trimmedUrl = url.trim();
    if (trimmedUrl.isNotEmpty) {
      return switch (_extractCanonicalEndpointHost(url)) {
        _kGoogleHost => CloudProviderPresetOption.google,
        _kAnthropicHost => CloudProviderPresetOption.anthropic,
        _kOpenRouterHost => CloudProviderPresetOption.openrouter,
        _kOpenAiHost => CloudProviderPresetOption.openai,
        _kMistralHost => CloudProviderPresetOption.mistral,
        _kGroqHost => CloudProviderPresetOption.groq,
        _kDeepSeekHost => CloudProviderPresetOption.deepseek,
        _ => CloudProviderPresetOption.flmServe,
      };
    }
    final String trimmedToken = token.trim();
    if (trimmedToken.startsWith(_kGoogleOauthTokenPrefix) ||
        trimmedToken.startsWith(_kGoogleApiKeyPrefix)) {
      return CloudProviderPresetOption.google;
    }
    if (trimmedToken.startsWith(_kAnthropicKeyPrefix)) {
      return CloudProviderPresetOption.anthropic;
    }
    if (trimmedToken.startsWith(_kOpenRouterKeyPrefix)) {
      return CloudProviderPresetOption.openrouter;
    }
    if (trimmedToken.startsWith(_kGroqKeyPrefix)) {
      return CloudProviderPresetOption.groq;
    }
    return CloudProviderPresetOption.flmServe;
  }

  /// Formats fallback display name `{host}/{remote_model_id}` when user omits a friendly name,
  /// returning `model` directly without a leading `/` when no host URL is available.
  String fallbackDisplayName(String endpointUrl, String remoteModelId) {
    final String rawUrl =
        endpointUrl.trim().isEmpty ? defaultEndpointUrl : endpointUrl.trim();
    final Uri? parsed = Uri.tryParse(rawUrl);
    final String host =
        (parsed != null && parsed.host.isNotEmpty) ? parsed.host : rawUrl;
    final String model = remoteModelId.trim();
    if (host.isEmpty) {
      return model;
    }
    return model.isEmpty ? host : '$host/$model';
  }
}

/// The 7 active model tier slots mirrored from Rust `ALL_MODEL_TIER_DESCRIPTORS`.
enum ModelTierSlotOption implements ModelTierSlotSlug {
  tiny(
    0,
    'tiny',
    OnboardingSvgGlyph.tierTiny,
    Icons.bolt_rounded,
  ),
  small(
    1,
    'small',
    OnboardingSvgGlyph.tierSmall,
    Icons.short_text_rounded,
  ),
  medium(
    2,
    'medium',
    OnboardingSvgGlyph.tierMedium,
    Icons.code_rounded,
  ),
  large(
    3,
    'large',
    OnboardingSvgGlyph.tierLarge,
    Icons.psychology_outlined,
  ),
  xlarge(
    4,
    'xlarge',
    OnboardingSvgGlyph.tierXLarge,
    Icons.auto_awesome_rounded,
  ),
  smallCloud(
    5,
    'small_cloud',
    OnboardingSvgGlyph.tierCloudSmall,
    Icons.cloud_queue_rounded,
  ),
  largeCloud(
    6,
    'large_cloud',
    OnboardingSvgGlyph.tierCloudLarge,
    Icons.cloud_done_rounded,
  );

  final int _descriptorIndex;
  @override
  final String slug;
  final OnboardingSvgGlyph svgGlyph;
  final IconData fallbackIcon;

  const ModelTierSlotOption(
    this._descriptorIndex,
    this.slug,
    this.svgGlyph,
    this.fallbackIcon,
  );

  /// Canonical metadata shared with the Rust pre-agent auto-router and CLI.
  CanonicalModelTierDescriptor get descriptor =>
      GeneratedModelTiers.all[_descriptorIndex];

  String get label => descriptor.label;
  String get shortTag => descriptor.shortLabel;
  String get rangeLabel => descriptor.rangeLabel;
  String get roleTitle => descriptor.roleTitle;
  String get bestFor => descriptor.bestFor;
  bool get isCloud => descriptor.isCloud;
}

/// Available per-model context window token options derived from [`ModelsBackendConstants.standardContextLengths`].
const List<int> kModelContextWindowOptions =
    ModelsBackendConstants.standardContextLengths;

/// Formats a token count into a self-explanatory context window badge (`4K ctx`, `32K ctx`, `128K ctx`, `1M ctx`).
String formatContextWindowBadge(int tokens) {
  if (tokens >= _kTokensPerMib) {
    return '${(tokens / _kTokensPerMib).round()}M ctx';
  }
  if (tokens >= _kDecimalHundredKThreshold && tokens % _kMetricThousand == 0) {
    return '${tokens ~/ _kMetricThousand}K ctx';
  }
  return '${(tokens / _kTokensPerKib).round()}K ctx';
}

/// Returns true when [modelId] is available on the active [platform].
bool isOsModelAvailableOnPlatform(String modelId, TargetPlatform platform) {
  final String lower = modelId.trim().toLowerCase();
  if (lower.isEmpty) {
    return false;
  }
  if (!lower.startsWith('os/') && !lower.startsWith('os:')) {
    return true;
  }
  if (lower.contains('apple-foundation-models-macos') ||
      lower.contains('macos_foundation_models')) {
    return platform == TargetPlatform.macOS;
  }
  if (lower.contains('apple-foundation-models') ||
      lower.contains('ios_foundation_models')) {
    return platform == TargetPlatform.iOS || platform == TargetPlatform.macOS;
  }
  if (lower.contains('android-gemini-nano') ||
      lower.contains('aicore') ||
      lower.contains('gemini-nano')) {
    return platform == TargetPlatform.android;
  }
  if (lower.contains('web-prompt-api') || lower.contains('window.ai')) {
    return kIsWeb;
  }
  return false;
}

/// Special use-case tags for model filtering (`ModelUseCaseTag`).
enum ModelUseCaseTagOption {
  generalChat('general_chat', 'General Chat'),
  coding('coding', 'Coding'),
  toolUse('tool_use', 'Tool Use'),
  visionUnderstanding('vision_understanding', 'Vision'),
  voiceRecognition('voice_recognition', 'STT / Voice'),
  speechSynthesis('speech_synthesis', 'TTS / Speech'),
  imageGeneration('image_generation', 'Image Gen'),
  embedding('embedding', 'Embedding');

  final String slug;
  final String label;

  const ModelUseCaseTagOption(this.slug, this.label);
}

/// State holding the active tier roster, cloud models, per-model tier tags, per-model context windows, Force CPU flag, and Subagent Tier Matrix.
@immutable
class UnifiedTierCatalogueState {
  final Map<ModelTierSlotOption, String?> activeTierRoster;
  final Map<String, String> cloudCatalogueModels;
  final Map<String, String> cloudModelEndpoints;
  final Map<String, String> cloudModelPresets;
  final Map<String, bool> osSystemModelsEnabled;
  final Map<String, ModelTierSlotOption> modelSizeTierTags;
  final Map<String, int> modelContextLengths;
  final int? configuredDefaultContextLength;
  final bool forceCpuExecution;
  final Map<String, ModelTierSlotOption> subagentTierMatrix;
  final String? lastProbeSummary;

  const UnifiedTierCatalogueState({
    required this.activeTierRoster,
    required this.cloudCatalogueModels,
    this.cloudModelEndpoints = const <String, String>{},
    this.cloudModelPresets = const <String, String>{},
    this.osSystemModelsEnabled = const <String, bool>{
      'os/apple-foundation-models': true,
      'os/apple-foundation-models-macos': true,
      'os/android-gemini-nano': true,
    },
    this.modelSizeTierTags = const <String, ModelTierSlotOption>{},
    this.modelContextLengths = const <String, int>{},
    this.configuredDefaultContextLength,
    this.forceCpuExecution = false,
    required this.subagentTierMatrix,
    this.lastProbeSummary,
  });

  /// Resolves the assigned size/tier tag for [modelId].
  ModelTierSlotOption tierTagFor(String modelId, {bool isCloud = false}) {
    final ModelTierSlotOption? explicit = modelSizeTierTags[modelId];
    if (explicit != null) return explicit;
    for (final MapEntry<ModelTierSlotOption, String?> entry
        in activeTierRoster.entries) {
      if (entry.value == modelId) return entry.key;
    }
    if (modelId.startsWith('os/')) {
      return ModelTierSlotOption.tiny;
    }
    if (isCloud || modelId.startsWith('cloud:')) {
      final String lower = modelId.toLowerCase();
      final bool isSmall = const <String>[
        'flash',
        'haiku',
        'mini',
        'luna',
        'small',
      ].any(lower.contains);
      return isSmall
          ? ModelTierSlotOption.smallCloud
          : ModelTierSlotOption.largeCloud;
    }
    final String lower = modelId.toLowerCase();
    final RegExpMatch? match = RegExp(
      r'(?:^|[^0-9.])([0-9]+(?:\.[0-9]+)?)b(?:[^0-9a-z]|$)',
      caseSensitive: false,
    ).firstMatch(lower);
    if (match != null) {
      final double? val = double.tryParse(match.group(1) ?? '');
      if (val != null) {
        if (val <= 1.8) return ModelTierSlotOption.tiny;
        if (val <= 5.0) return ModelTierSlotOption.small;
        if (val <= 10.0) return ModelTierSlotOption.medium;
        if (val <= 22.0) return ModelTierSlotOption.large;
        return ModelTierSlotOption.xlarge;
      }
    }
    if (lower.contains('tiny') || lower.contains('nano')) {
      return ModelTierSlotOption.tiny;
    }
    if (lower.contains('medium')) {
      return ModelTierSlotOption.medium;
    }
    if (lower.contains('xlarge') || lower.contains('xl')) {
      return ModelTierSlotOption.xlarge;
    }
    if (lower.contains('large')) {
      return ModelTierSlotOption.large;
    }
    return ModelTierSlotOption.small;
  }

  static const int _maxCachedResolvedContextWindows = 256;
  static final Map<String, int?> _resolvedContextWindowCache = <String, int?>{};

  static int? _lookupCachedRustContextWindow(String modelId) {
    if (_resolvedContextWindowCache.containsKey(modelId)) {
      return _resolvedContextWindowCache[modelId];
    }
    final int? resolved = frb_catalogue.resolveModelContextWindowSync(modelId);
    if (_resolvedContextWindowCache.length >=
        _maxCachedResolvedContextWindows) {
      _resolvedContextWindowCache
          .remove(_resolvedContextWindowCache.keys.first);
    }
    _resolvedContextWindowCache[modelId] = resolved;
    return resolved;
  }

  /// Resolves the per-model context window length in tokens for [modelId] from explicit
  /// overrides, the Rust catalogue SSOT (`flm-config` / `flm-ffi`), or configured `ModelsBackendConstants` defaults.
  int contextLengthFor(
    String modelId, {
    int? defaultLocal,
  }) {
    final int? explicit = modelContextLengths[modelId];
    if (explicit != null) return explicit;
    final int? rustResolved = _lookupCachedRustContextWindow(modelId);
    if (rustResolved != null && rustResolved > 0) {
      return rustResolved;
    }
    if (modelId.startsWith('os/') || modelId.startsWith('os:')) {
      return ModelsBackendConstants.osContextTokens;
    }
    if (modelId.startsWith('cloud:')) {
      return AppConstants.fullModelMaxContextLength;
    }
    final String lower = modelId.toLowerCase();
    if (lower.contains('0.5b') || lower.contains('0.6b')) {
      return ModelsBackendConstants.tinyModelContextTokens;
    }
    return defaultLocal ??
        configuredDefaultContextLength ??
        ModelsBackendConstants.defaultLocalContextTokens;
  }

  UnifiedTierCatalogueState copyWith({
    Map<ModelTierSlotOption, String?>? activeTierRoster,
    Map<String, String>? cloudCatalogueModels,
    Map<String, String>? cloudModelEndpoints,
    Map<String, String>? cloudModelPresets,
    Map<String, bool>? osSystemModelsEnabled,
    Map<String, ModelTierSlotOption>? modelSizeTierTags,
    Map<String, int>? modelContextLengths,
    int? configuredDefaultContextLength,
    bool? forceCpuExecution,
    Map<String, ModelTierSlotOption>? subagentTierMatrix,
    String? lastProbeSummary,
  }) {
    return UnifiedTierCatalogueState(
      activeTierRoster: activeTierRoster ?? this.activeTierRoster,
      cloudCatalogueModels: cloudCatalogueModels ?? this.cloudCatalogueModels,
      cloudModelEndpoints: cloudModelEndpoints ?? this.cloudModelEndpoints,
      cloudModelPresets: cloudModelPresets ?? this.cloudModelPresets,
      osSystemModelsEnabled:
          osSystemModelsEnabled ?? this.osSystemModelsEnabled,
      modelSizeTierTags: modelSizeTierTags ?? this.modelSizeTierTags,
      modelContextLengths: modelContextLengths ?? this.modelContextLengths,
      configuredDefaultContextLength:
          configuredDefaultContextLength ?? this.configuredDefaultContextLength,
      forceCpuExecution: forceCpuExecution ?? this.forceCpuExecution,
      subagentTierMatrix: subagentTierMatrix ?? this.subagentTierMatrix,
      lastProbeSummary: lastProbeSummary ?? this.lastProbeSummary,
    );
  }
}

/// Specialist subagent role taxonomy mirrored from `crates/flm-config/prompts/subagent_roles.tmpl.md` (`SubagentRole`).
enum SubagentRoleOption {
  explore(
    'explore',
    'Explore',
    ModelTierSlotOption.tiny,
    <String>['explorer', 'search'],
  ),
  coder(
    'coder',
    'Coder',
    ModelTierSlotOption.small,
    <String>['code', 'developer'],
  ),
  plan(
    'plan',
    'Plan',
    ModelTierSlotOption.large,
    <String>['planner', 'architect'],
  ),
  verifier(
    'verifier',
    'Verifier',
    ModelTierSlotOption.small,
    <String>['verify', 'test', 'tester'],
  ),
  reviewer(
    'reviewer',
    'Reviewer',
    ModelTierSlotOption.large,
    <String>['review', 'auditor'],
  );

  final String slug;
  final String label;
  final ModelTierSlotOption defaultTier;
  final List<String> aliases;

  const SubagentRoleOption(
    this.slug,
    this.label,
    this.defaultTier,
    this.aliases,
  );

  /// Canonical role slugs in declaration order.
  static final List<String> canonicalSlugs = List<String>.unmodifiable(
    values.map((SubagentRoleOption r) => r.slug),
  );

  /// Default role-to-tier routing matrix derived from [SubagentRoleOption.values].
  static final Map<String, ModelTierSlotOption> defaultTierMatrix =
      Map<String, ModelTierSlotOption>.unmodifiable(
    <String, ModelTierSlotOption>{
      for (final SubagentRoleOption role in values) role.slug: role.defaultTier,
    },
  );

  /// Resolves a canonical slug or alias (case-insensitive) to its [SubagentRoleOption].
  static SubagentRoleOption? tryParse(String raw) {
    final String lower = raw.trim().toLowerCase();
    if (lower.isEmpty) return null;
    for (final SubagentRoleOption candidate in values) {
      if (candidate.slug == lower || candidate.aliases.contains(lower)) {
        return candidate;
      }
    }
    return null;
  }
}

/// Canonical specialist subagent role slugs derived from [SubagentRoleOption].
List<String> get kCanonicalSubagentRoles => SubagentRoleOption.canonicalSlugs;

/// Normalizes a subagent role name or standard alias to its canonical slug via [SubagentRoleOption.tryParse].
String? canonicalizeSubagentRole(String role) =>
    SubagentRoleOption.tryParse(role)?.slug;

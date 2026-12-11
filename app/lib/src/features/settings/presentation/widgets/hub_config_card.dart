import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/notifications/notification_coordinator.dart';
import '../../../../core/services/backend_service_provider.dart'
    show syncActiveWebGpuHubCredentials;
import '../../../../core/services/secure_token_storage.dart';
import '../../../../core/utils/safe_async_helpers.dart';
import '../../../../core/widgets/flm_setting_slider.dart';
import '../../../../rust/api/config.dart' as frb_config;
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../data/settings_config_gateway.dart';
import 'settings_card_header.dart';

/// Settings › Models & Hardware card exposing `[hub]` download mirror endpoint,
/// parallel file transfer concurrency (`max_parallel_files`), and HuggingFace token (`L150.F.1`).
class HubConfigCard extends ConsumerStatefulWidget {
  const HubConfigCard({
    super.key,
    this.gateway,
    this.initialConfig,
    this.initialToken,
    this.onChanged,
  });

  final SettingsConfigGateway? gateway;
  final ConfigHubSectionDto? initialConfig;
  final String? initialToken;
  final ValueChanged<ConfigHubSectionDto>? onChanged;

  static const Key cardKey = Key(ToolActionConstants.hubConfigCardKey);
  static const Key presetOfficialKey =
      Key(ToolActionConstants.hubPresetOfficialKey);
  static const Key presetHfMirrorKey =
      Key(ToolActionConstants.hubPresetHfMirrorKey);
  static const Key presetCustomKey =
      Key(ToolActionConstants.hubPresetCustomKey);
  static const Key endpointFieldKey =
      Key(ToolActionConstants.hubEndpointFieldKey);
  static const Key legacyMirrorUrlFieldKey =
      Key(ToolActionConstants.hubLegacyMirrorUrlFieldKey);
  static const Key endpointErrorTextKey =
      Key(ToolActionConstants.hubEndpointErrorTextKey);
  static const Key parallelismSliderKey =
      Key(ToolActionConstants.hubParallelismSliderKey);
  static const Key tokenFieldKey = Key(ToolActionConstants.hubTokenFieldKey);
  static const Key legacyBearerTokenFieldKey =
      Key(ToolActionConstants.hubLegacyBearerTokenFieldKey);
  static const Key tokenObscureButtonKey =
      Key(ToolActionConstants.hubTokenObscureButtonKey);
  static const Key tokenStatusBadgeKey =
      Key(ToolActionConstants.hubTokenStatusBadgeKey);
  static const Key tokenErrorTextKey = Key('hub_config_token_error_text');

  static const String cardTitle = HubConfigCardConstants.cardTitle;
  static const String officialPresetLabel =
      HubConfigCardConstants.officialPresetLabel;
  static const String hfMirrorPresetLabel =
      HubConfigCardConstants.hfMirrorPresetLabel;
  static const String customPresetLabel =
      HubConfigCardConstants.customPresetLabel;
  static const String tokenConfiguredBadge =
      HubConfigCardConstants.tokenConfiguredBadge;
  static const String tokenAnonymousBadge =
      HubConfigCardConstants.tokenAnonymousBadge;

  static const int minParallelFiles = ConfigHubSectionDto.minMaxParallelFiles;
  static const int maxParallelFiles = ConfigHubSectionDto.maxMaxParallelFiles;
  static const int parallelFilesDivisions = maxParallelFiles - minParallelFiles;
  static const Duration persistenceDebounceDuration =
      Duration(milliseconds: 250);

  @override
  ConsumerState<HubConfigCard> createState() => _HubConfigCardState();
}

class _HubConfigCardState extends ConsumerState<HubConfigCard> {
  late ConfigHubSectionDto _config;
  late HubMirrorPreset _selectedPreset;
  late final TextEditingController _endpointController;
  late final TextEditingController _tokenController;
  StreamSubscription<frb_config.ConfigOverviewDto>? _updatesSub;
  Timer? _endpointPersistDebounceTimer;
  Timer? _tokenPersistDebounceTimer;
  String? _endpointError;
  String? _tokenError;
  bool _obscureToken = true;

  SettingsConfigGateway get _effectiveGateway =>
      widget.gateway ?? ref.read(settingsConfigGatewayProvider);

  @override
  void initState() {
    super.initState();
    _config = widget.initialConfig ?? const ConfigHubSectionDto();
    _selectedPreset = _config.preset;
    _endpointController = TextEditingController(
      text: _config.effectiveEndpoint,
    );
    _tokenController = TextEditingController(text: widget.initialToken ?? '');
    _hydrateFromGateway();
  }

  @override
  void didUpdateWidget(covariant HubConfigCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.gateway != oldWidget.gateway) {
      unawaited(cancelSubscriptionSafely(_updatesSub, tag: 'HubConfigCard'));
      _updatesSub = null;
      _hydrateFromGateway();
    } else if (widget.initialConfig != null &&
        widget.initialConfig != oldWidget.initialConfig) {
      _syncFromDto(widget.initialConfig!);
    }
  }

  @override
  void dispose() {
    _endpointPersistDebounceTimer?.cancel();
    _tokenPersistDebounceTimer?.cancel();
    unawaited(cancelSubscriptionSafely(_updatesSub, tag: 'HubConfigCard'));
    _endpointController.dispose();
    _tokenController.dispose();
    super.dispose();
  }

  void _syncFromDto(ConfigHubSectionDto next) {
    setState(() {
      _config = next;
      if (_endpointError == null) {
        if (_selectedPreset != HubMirrorPreset.custom ||
            next.preset == HubMirrorPreset.custom) {
          _selectedPreset = next.preset;
        }
        final String effective = next.effectiveEndpoint;
        if (_endpointController.text != effective) {
          _endpointController.text = effective;
        }
      }
    });
  }

  void _hydrateFromGateway() {
    final SettingsConfigGateway gateway = _effectiveGateway;
    runFutureSafely<frb_config.ConfigOverviewDto>(
      gateway.snapshot,
      tag: 'HubConfigCard',
      onValue: (frb_config.ConfigOverviewDto dto) {
        if (!mounted) {
          return;
        }
        _syncFromDto(dto.hub);
      },
    );

    try {
      _updatesSub = gateway.updates().listen(
        (frb_config.ConfigOverviewDto dto) {
          if (!mounted) {
            return;
          }
          _syncFromDto(dto.hub);
        },
        onError: (Object err, StackTrace st) {
          debugPrint('[HubConfigCard] stream update error: $err\n$st');
        },
      );
    } on Object catch (err) {
      debugPrint('[HubConfigCard] updates subscription skipped: $err');
    }
  }

  Future<void> _persistMirrorToSecureStorage(String? endpoint) async {
    if (!mounted) {
      return;
    }
    try {
      final SecureTokenStorage storage = ref.read(secureTokenStorageProvider);
      final String trimmed = (endpoint ?? '').trim();
      if (trimmed.isEmpty) {
        await storage.deleteHfMirrorUrl();
      } else {
        await storage.writeHfMirrorUrl(trimmed);
      }
      if (!mounted) {
        return;
      }
      syncActiveWebGpuHubCredentials(
        ref,
        endpoint: trimmed,
        updateHfToken: false,
      );
    } on Object catch (err, st) {
      debugPrint(
          '[HubConfigCard] secure storage mirror sync failed: $err\n$st');
      if (mounted) {
        final String message =
            '${HubConfigCardConstants.mirrorStorageErrorPrefix}$err';
        setState(() {
          _endpointError = message;
        });
        NotificationCoordinator.notifyFromSnackBar(
          context,
          SnackBar(content: Text(message)),
          dedupKey: HubConfigCardConstants.mirrorStorageErrorDedupKey,
          severity: NoticeSeverity.error,
        );
      }
    }
  }

  Future<void> _persistTokenToSecureStorage(String token) async {
    if (!mounted) {
      return;
    }
    try {
      final SecureTokenStorage storage = ref.read(secureTokenStorageProvider);
      final String trimmed = token.trim();
      if (trimmed.isEmpty) {
        await storage.deleteHfBearerToken();
      } else {
        await storage.writeHfBearerToken(trimmed);
      }
      if (!mounted) {
        return;
      }
      syncActiveWebGpuHubCredentials(
        ref,
        hfToken: trimmed,
        updateEndpoint: false,
      );
    } on Object catch (err, st) {
      debugPrint('[HubConfigCard] secure storage token sync failed: $err\n$st');
      if (mounted) {
        final String message =
            '${HubConfigCardConstants.tokenStorageErrorPrefix}$err';
        setState(() {
          _tokenError = message;
        });
        NotificationCoordinator.notifyFromSnackBar(
          context,
          SnackBar(content: Text(message)),
          dedupKey: HubConfigCardConstants.tokenStorageErrorDedupKey,
          severity: NoticeSeverity.error,
        );
      }
    }
  }

  Future<void> _applyHubPatch({
    required String? endpoint,
    required int maxParallelFiles,
    String? token,
  }) async {
    final HubSettingsPatch patch = SettingsHubPatch.hubSettings(
      endpoint: endpoint,
      maxParallelFiles: maxParallelFiles,
      token: token,
    );
    try {
      patch.validate();
    } on ArgumentError catch (err) {
      setState(() {
        _endpointError = err.message?.toString() ?? err.toString();
      });
      return;
    }

    final ConfigHubSectionDto optimistic = patch.toDto(base: _config);
    setState(() {
      _config = optimistic;
    });
    widget.onChanged?.call(optimistic);

    try {
      final frb_config.ConfigOverviewDto saved =
          await _effectiveGateway.applyPatch(patch);
      if (!mounted) {
        return;
      }
      setState(() {
        _config = saved.hub;
      });
    } on Object catch (err, st) {
      debugPrint('[HubConfigCard] applyPatch failed: $err\n$st');
      if (!mounted) {
        return;
      }
      setState(() {
        _endpointError = err.toString();
      });
    }
  }

  void _selectPreset(HubMirrorPreset preset) {
    _endpointPersistDebounceTimer?.cancel();
    switch (preset) {
      case HubMirrorPreset.official:
        setState(() {
          _selectedPreset = HubMirrorPreset.official;
          _endpointError = null;
          _endpointController.text = ConfigHubSectionDto.officialEndpoint;
        });
        unawaited(
          _persistMirrorToSecureStorage(ConfigHubSectionDto.officialEndpoint),
        );
        unawaited(
          _applyHubPatch(
            endpoint: ConfigHubSectionDto.officialEndpoint,
            maxParallelFiles: _config.maxParallelFiles,
          ),
        );
      case HubMirrorPreset.hfMirror:
        setState(() {
          _selectedPreset = HubMirrorPreset.hfMirror;
          _endpointError = null;
          _endpointController.text = ConfigHubSectionDto.hfMirrorEndpoint;
        });
        unawaited(
          _persistMirrorToSecureStorage(ConfigHubSectionDto.hfMirrorEndpoint),
        );
        unawaited(
          _applyHubPatch(
            endpoint: ConfigHubSectionDto.hfMirrorEndpoint,
            maxParallelFiles: _config.maxParallelFiles,
          ),
        );
      case HubMirrorPreset.custom:
        setState(() {
          _selectedPreset = HubMirrorPreset.custom;
        });
    }
  }

  void _flushEndpointPersistence({
    required String? mirrorEndpoint,
    required String patchEndpoint,
  }) {
    if (!mounted) {
      return;
    }
    unawaited(_persistMirrorToSecureStorage(mirrorEndpoint));
    unawaited(
      _applyHubPatch(
        endpoint: patchEndpoint,
        maxParallelFiles: _config.maxParallelFiles,
      ),
    );
  }

  void _scheduleEndpointPersistence({
    required String? mirrorEndpoint,
    required String patchEndpoint,
    required bool immediate,
  }) {
    _endpointPersistDebounceTimer?.cancel();
    if (immediate) {
      _flushEndpointPersistence(
        mirrorEndpoint: mirrorEndpoint,
        patchEndpoint: patchEndpoint,
      );
      return;
    }
    _endpointPersistDebounceTimer = Timer(
      HubConfigCard.persistenceDebounceDuration,
      () => _flushEndpointPersistence(
        mirrorEndpoint: mirrorEndpoint,
        patchEndpoint: patchEndpoint,
      ),
    );
  }

  void _handleEndpointChanged(String rawValue, {bool immediate = false}) {
    final String trimmed = rawValue.trim();
    final String? validationError =
        ConfigHubSectionDto.validateEndpointUrl(trimmed);
    if (validationError != null) {
      _endpointPersistDebounceTimer?.cancel();
      setState(() {
        _selectedPreset = HubMirrorPreset.custom;
        _endpointError = validationError;
      });
      return;
    }
    if (trimmed.isEmpty) {
      setState(() {
        _selectedPreset = HubMirrorPreset.official;
        _endpointError = null;
      });
      _scheduleEndpointPersistence(
        mirrorEndpoint: null,
        patchEndpoint: '',
        immediate: immediate,
      );
      return;
    }

    final HubMirrorPreset resolvedPreset =
        trimmed == ConfigHubSectionDto.officialEndpoint
            ? HubMirrorPreset.official
            : trimmed == ConfigHubSectionDto.hfMirrorEndpoint
                ? HubMirrorPreset.hfMirror
                : HubMirrorPreset.custom;
    setState(() {
      _selectedPreset = resolvedPreset;
      _endpointError = null;
    });
    _scheduleEndpointPersistence(
      mirrorEndpoint: trimmed,
      patchEndpoint: trimmed,
      immediate: immediate,
    );
  }

  void _handleParallelismChanged(double rawValue) {
    final int nextParallel = rawValue.round().clamp(
          HubConfigCard.minParallelFiles,
          HubConfigCard.maxParallelFiles,
        );
    if (nextParallel != _config.maxParallelFiles) {
      unawaited(
        _applyHubPatch(
          endpoint: _config.endpoint,
          maxParallelFiles: nextParallel,
        ),
      );
    }
  }

  void _flushTokenPersistence(String trimmedToken) {
    if (!mounted) {
      return;
    }
    unawaited(_persistTokenToSecureStorage(trimmedToken));
    unawaited(
      _applyHubPatch(
        endpoint: _config.endpoint,
        maxParallelFiles: _config.maxParallelFiles,
        token: trimmedToken,
      ),
    );
  }

  void _handleTokenChanged(String rawToken, {bool immediate = false}) {
    final String trimmed = rawToken.trim();
    final bool nextHasToken = trimmed.isNotEmpty;
    if (_tokenError != null || _config.hasToken != nextHasToken) {
      setState(() {
        _tokenError = null;
        _config = _config.copyWith(hasToken: nextHasToken);
      });
    }
    _tokenPersistDebounceTimer?.cancel();
    if (immediate) {
      _flushTokenPersistence(trimmed);
      return;
    }
    _tokenPersistDebounceTimer = Timer(
      HubConfigCard.persistenceDebounceDuration,
      () => _flushTokenPersistence(trimmed),
    );
  }

  ChoiceChip _buildMirrorPresetChip(
    ThemeData theme, {
    required Key key,
    required String label,
    required HubMirrorPreset preset,
  }) {
    final bool selected = _selectedPreset == preset;
    return ChoiceChip(
      key: key,
      label: Text(label),
      selected: selected,
      side: BorderSide.none,
      selectedColor: theme.colorScheme.primaryContainer.withValues(
        alpha: LayoutConstants.selectedChipFillAlpha,
      ),
      onSelected: (_) => _selectPreset(preset),
    );
  }

  Widget _buildMirrorEndpointSection(ThemeData theme) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          HubConfigCardConstants.mirrorPresetHeading,
          style: theme.textTheme.bodyMedium?.copyWith(
            fontWeight: FontWeight.w500,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        Wrap(
          spacing: LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingSmall,
          children: <Widget>[
            _buildMirrorPresetChip(
              theme,
              key: HubConfigCard.presetOfficialKey,
              label: HubConfigCardConstants.officialPresetLabel,
              preset: HubMirrorPreset.official,
            ),
            _buildMirrorPresetChip(
              theme,
              key: HubConfigCard.presetHfMirrorKey,
              label: HubConfigCardConstants.hfMirrorPresetLabel,
              preset: HubMirrorPreset.hfMirror,
            ),
            _buildMirrorPresetChip(
              theme,
              key: HubConfigCard.presetCustomKey,
              label: HubConfigCardConstants.customPresetLabel,
              preset: HubMirrorPreset.custom,
            ),
          ],
        ),
        const SizedBox(height: LayoutConstants.spacingLarge),
        KeyedSubtree(
          key: HubConfigCard.legacyMirrorUrlFieldKey,
          child: TextField(
            key: HubConfigCard.endpointFieldKey,
            controller: _endpointController,
            keyboardType: TextInputType.url,
            style: theme.textTheme.bodyMedium?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            ),
            decoration: const InputDecoration(
              labelText: HubConfigCardConstants.endpointFieldLabel,
              hintText: ConfigHubSectionDto.officialEndpoint,
              isDense: true,
              prefixIcon: Icon(
                Icons.link_rounded,
                size: LayoutConstants.iconSizeSmallMedium,
              ),
            ),
            onChanged: _handleEndpointChanged,
            onSubmitted: (String value) =>
                _handleEndpointChanged(value, immediate: true),
          ),
        ),
        if (_endpointError != null) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingTiny),
          Text(
            _endpointError!,
            key: HubConfigCard.endpointErrorTextKey,
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.error,
              fontWeight: FontWeight.w500,
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildParallelismSection(ThemeData theme, int clampedParallel) {
    return FlmSettingSlider(
      label: HubConfigCardConstants.parallelismHeading,
      caption: HubConfigCardConstants.parallelismSubtitle,
      valueLabel: HubConfigCardConstants.parallelFilesLabel(clampedParallel),
      sliderKey: HubConfigCard.parallelismSliderKey,
      value: clampedParallel.toDouble(),
      min: HubConfigCard.minParallelFiles.toDouble(),
      max: HubConfigCard.maxParallelFiles.toDouble(),
      divisions: HubConfigCard.parallelFilesDivisions,
      useAccentReadout: false,
      readoutMinWidth: 72.0,
      onChanged: _handleParallelismChanged,
    );
  }

  Widget _buildTokenHeaderRow(ThemeData theme, bool hasToken) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: <Widget>[
        Expanded(
          child: Text(
            HubConfigCardConstants.tokenHeading,
            style: theme.textTheme.bodyMedium?.copyWith(
              fontWeight: FontWeight.w500,
            ),
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Container(
          key: HubConfigCard.tokenStatusBadgeKey,
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall,
            vertical: LayoutConstants.hubTokenBadgeVerticalPadding,
          ),
          decoration: BoxDecoration(
            color: hasToken
                ? theme.colorScheme.primaryContainer
                : theme.colorScheme.surfaceContainerHighest,
            borderRadius: BorderRadius.circular(
              LayoutConstants.radiusPill,
            ),
          ),
          child: Text(
            hasToken
                ? HubConfigCardConstants.tokenConfiguredBadge
                : HubConfigCardConstants.tokenAnonymousBadge,
            style: theme.textTheme.labelSmall?.copyWith(
              fontWeight: FontWeight.w600,
              color: hasToken
                  ? theme.colorScheme.onPrimaryContainer
                  : theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildTokenField(ThemeData theme) {
    return KeyedSubtree(
      key: HubConfigCard.legacyBearerTokenFieldKey,
      child: TextField(
        key: HubConfigCard.tokenFieldKey,
        controller: _tokenController,
        obscureText: _obscureToken,
        style: theme.textTheme.bodyMedium?.copyWith(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
        ),
        decoration: InputDecoration(
          labelText: HubConfigCardConstants.tokenFieldLabel,
          hintText: HubConfigCardConstants.tokenFieldHint,
          isDense: true,
          prefixIcon: const Icon(
            Icons.vpn_key_outlined,
            size: LayoutConstants.iconSizeSmallMedium,
          ),
          suffixIcon: IconButton(
            key: HubConfigCard.tokenObscureButtonKey,
            tooltip: _obscureToken
                ? HubConfigCardConstants.showTokenTooltip
                : HubConfigCardConstants.hideTokenTooltip,
            icon: Icon(
              _obscureToken
                  ? Icons.visibility_outlined
                  : Icons.visibility_off_outlined,
              size: LayoutConstants.iconSizeSmallMedium,
            ),
            onPressed: () {
              setState(() {
                _obscureToken = !_obscureToken;
              });
            },
          ),
        ),
        onChanged: _handleTokenChanged,
        onSubmitted: (String value) =>
            _handleTokenChanged(value, immediate: true),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final int clampedParallel = _config.maxParallelFiles.clamp(
      HubConfigCard.minParallelFiles,
      HubConfigCard.maxParallelFiles,
    );
    final bool hasToken =
        _config.hasToken || _tokenController.text.trim().isNotEmpty;

    return Card(
      key: HubConfigCard.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const SettingsCardHeader(
              icon: Icons.cloud_download_outlined,
              svgGlyph: OnboardingSvgGlyph.huggingFaceHub,
              title: HubConfigCardConstants.cardTitle,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              HubConfigCardConstants.cardSubtitle,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            _buildMirrorEndpointSection(theme),
            const Divider(height: LayoutConstants.spacingLarge),
            _buildParallelismSection(theme, clampedParallel),
            const Divider(height: LayoutConstants.spacingLarge),
            _buildTokenHeaderRow(theme, hasToken),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              HubConfigCardConstants.tokenSubtitle,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildTokenField(theme),
            if (_tokenError != null) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingTiny),
              Text(
                _tokenError!,
                key: HubConfigCard.tokenErrorTextKey,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.error,
                  fontWeight: FontWeight.w500,
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

/// Centralized layout strings and constants for [HubConfigCard].
abstract final class HubConfigCardConstants {
  static const String cardTitle = 'Model Hub Mirror & Transfer Parallelism';
  static const String cardSubtitle =
      'Configure the HuggingFace Hub mirror endpoint, concurrent shard download parallelism, and optional access token.';
  static const String mirrorPresetHeading = 'Mirror Endpoint Preset';
  static const String officialPresetLabel = 'Official (huggingface.co)';
  static const String hfMirrorPresetLabel = 'HF-Mirror (hf-mirror.com)';
  static const String customPresetLabel = 'Custom';
  static const String endpointFieldLabel = 'Hub Endpoint URL';
  static const String parallelismHeading = 'Parallel File Transfers';
  static const String parallelismSubtitle =
      'Maximum concurrent shard downloads when pulling model weights from the Hub (1–16 files).';
  static const String tokenHeading = 'Access Token';
  static const String tokenSubtitle =
      'Optional HuggingFace token or secret reference (e.g. env:HF_TOKEN) for gated or private model repositories.';
  static const String tokenFieldLabel = 'HuggingFace Access Token';
  static const String tokenFieldHint = 'hf_...';
  static const String tokenConfiguredBadge = 'Token configured';
  static const String tokenAnonymousBadge = 'Anonymous';
  static const String showTokenTooltip = 'Show token';
  static const String hideTokenTooltip = 'Hide token';
  static const String mirrorStorageErrorPrefix =
      'Failed to save mirror URL to secure storage: ';
  static const String tokenStorageErrorPrefix =
      'Failed to save access token to secure storage: ';
  static const String mirrorStorageErrorDedupKey =
      'hub-config-mirror-storage-error';
  static const String tokenStorageErrorDedupKey =
      'hub-config-token-storage-error';

  static String parallelFilesLabel(int count) => '$count files';
}

import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/utils/safe_async_helpers.dart';
import '../../../../rust/api/config.dart' as frb_config;
import '../../data/settings_config_gateway.dart';
import '../../data/storage_retention_config_dto.dart';
import '../../providers/settings_provider.dart';
import 'settings_card_header.dart';

/// Settings › Developer card exposing `[storage]` and `[session]` conversation retention
/// window, periodic trajectory snapshot cadence, and at-rest encryption status (`L150.F.2`).
class StorageRetentionCard extends ConsumerStatefulWidget {
  const StorageRetentionCard({
    super.key,
    this.gateway,
    this.initialConfig,
    this.onChanged,
  });

  final SettingsConfigGateway? gateway;
  final ConfigStorageSectionDto? initialConfig;
  final ValueChanged<ConfigStorageSectionDto>? onChanged;

  static const Key cardKey = Key(ToolActionConstants.storageRetentionCardKey);
  static const Key encryptionBadgeKey =
      Key(ToolActionConstants.storageRetentionEncryptionBadgeKey);
  static const Key retentionDaysSelectorKey =
      Key(ToolActionConstants.storageRetentionDaysSelectorKey);
  static const Key retention7dKey =
      Key(ToolActionConstants.storageRetention7dKey);
  static const Key retention30dKey =
      Key(ToolActionConstants.storageRetention30dKey);
  static const Key retention90dKey =
      Key(ToolActionConstants.storageRetention90dKey);
  static const Key retentionForeverKey =
      Key(ToolActionConstants.storageRetentionForeverKey);
  static const Key snapshotCadenceSelectorKey =
      Key(ToolActionConstants.storageSnapshotCadenceSelectorKey);
  static const Key snapshot5tKey =
      Key(ToolActionConstants.storageSnapshot5tKey);
  static const Key snapshot10tKey =
      Key(ToolActionConstants.storageSnapshot10tKey);
  static const Key snapshot20tKey =
      Key(ToolActionConstants.storageSnapshot20tKey);
  static const Key errorBannerKey =
      Key(ToolActionConstants.storageRetentionErrorBannerKey);

  static const String headerTitle = 'Snapshot Cadence & Encryption';
  static const String headerTitleCompact = 'Snapshots & Encryption';
  static const String headerSubtitle =
      'Configure automatic turn snapshot cadence and inspect local store encryption.';
  static const String encryptedBadgeLabel = 'AES-GCM Encrypted';
  static const String unencryptedBadgeLabel = 'Unencrypted Store';
  static const String snapshotSectionHeading = 'Periodic Snapshot Cadence';
  static const String snapshotSectionHeadingCompact =
      'Periodic Snapshot Cadence';

  static const String snapshot5tLabel = 'Every 5 turns';
  static const String snapshot10tLabel = 'Every 10 turns';
  static const String snapshot20tLabel = 'Every 20 turns';

  @override
  ConsumerState<StorageRetentionCard> createState() =>
      _StorageRetentionCardState();
}

class _StorageRetentionCardState extends ConsumerState<StorageRetentionCard> {
  static const String _snapshotCadenceProvenanceKey =
      'storage.snapshot_interval_turns';

  static const List<_SnapshotCadenceOption> _snapshotOptions =
      <_SnapshotCadenceOption>[
    _SnapshotCadenceOption(
      chipKey: StorageRetentionCard.snapshot5tKey,
      turns: ConfigStorageSectionDto.snapshotEvery5Turns,
      label: StorageRetentionCard.snapshot5tLabel,
    ),
    _SnapshotCadenceOption(
      chipKey: StorageRetentionCard.snapshot10tKey,
      turns: ConfigStorageSectionDto.snapshotEvery10Turns,
      label: StorageRetentionCard.snapshot10tLabel,
    ),
    _SnapshotCadenceOption(
      chipKey: StorageRetentionCard.snapshot20tKey,
      turns: ConfigStorageSectionDto.snapshotEvery20Turns,
      label: StorageRetentionCard.snapshot20tLabel,
    ),
  ];

  late ConfigStorageSectionDto _config;
  String _rawToml = '';
  bool _hydratedFromGateway = false;
  List<frb_config.ConfigProvenanceItemDto> _provenance =
      const <frb_config.ConfigProvenanceItemDto>[];
  StreamSubscription<frb_config.ConfigOverviewDto>? _updatesSub;
  bool _saving = false;
  String? _errorText;

  SettingsConfigGateway get _effectiveGateway =>
      widget.gateway ?? ref.read(settingsConfigGatewayProvider);

  @override
  void initState() {
    super.initState();
    _config = widget.initialConfig ?? const ConfigStorageSectionDto();
    _hydrateFromGateway();
  }

  @override
  void didUpdateWidget(covariant StorageRetentionCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.gateway != oldWidget.gateway) {
      unawaited(
        cancelSubscriptionSafely(_updatesSub, tag: 'StorageRetentionCard'),
      );
      _updatesSub = null;
      _hydrateFromGateway();
    } else if (widget.initialConfig != null &&
        widget.initialConfig != oldWidget.initialConfig) {
      setState(() {
        _config = widget.initialConfig!;
      });
    }
  }

  @override
  void dispose() {
    unawaited(
      cancelSubscriptionSafely(_updatesSub, tag: 'StorageRetentionCard'),
    );
    super.dispose();
  }

  void _hydrateFromGateway() {
    final SettingsConfigGateway gateway = _effectiveGateway;
    runFutureSafely<frb_config.ConfigOverviewDto>(
      gateway.snapshot,
      tag: 'StorageRetentionCard',
      onValue: (frb_config.ConfigOverviewDto dto) {
        if (!mounted) {
          return;
        }
        setState(() {
          _rawToml = dto.tomlText;
          _config = dto.storageRetention;
          _provenance = dto.provenance;
          _hydratedFromGateway = true;
        });
      },
    );

    try {
      _updatesSub = gateway.updates().listen(
        (frb_config.ConfigOverviewDto dto) {
          if (!mounted) {
            return;
          }
          setState(() {
            _rawToml = dto.tomlText;
            _config = dto.storageRetention;
            _provenance = dto.provenance;
            _hydratedFromGateway = true;
          });
        },
        onError: (Object err, StackTrace st) {
          debugPrint('[StorageRetentionCard] stream update error: $err\n$st');
        },
      );
    } on Object catch (err) {
      debugPrint(
        '[StorageRetentionCard] updates subscription skipped: $err',
      );
    }
  }

  frb_config.ConfigProvenanceItemDto? _provenanceFor(String key) {
    for (final frb_config.ConfigProvenanceItemDto item in _provenance) {
      if (item.key == key) {
        return item;
      }
    }
    return null;
  }

  Future<void> _applyChanges({
    required int? retentionDays,
    required int? snapshotIntervalTurns,
  }) async {
    final String baseToml = _rawToml.isNotEmpty
        ? _rawToml
        : StorageRetentionConfigPatch.defaultBaseToml;
    try {
      final StorageRetentionConfigPatch patch = StorageRetentionConfigPatch(
        retentionDays: retentionDays,
        snapshotIntervalTurns: snapshotIntervalTurns,
        baseToml: baseToml,
      );
      final ConfigStorageSectionDto optimistic =
          ConfigStorageSectionDto.fromToml(patch.toml);
      setState(() {
        _rawToml = patch.toml;
        _config = optimistic;
        _saving = true;
        _errorText = null;
      });
      widget.onChanged?.call(optimistic);

      final frb_config.ConfigOverviewDto saved =
          await _effectiveGateway.apply(patch.toRawTomlPatch(baseToml));
      if (!mounted) {
        return;
      }
      setState(() {
        _rawToml = saved.tomlText;
        _config = saved.storageRetention;
        _provenance = saved.provenance;
        _hydratedFromGateway = true;
        _saving = false;
      });
    } on Object catch (err, st) {
      debugPrint('[StorageRetentionCard] apply failed: $err\n$st');
      if (mounted) {
        setState(() {
          _saving = false;
          _errorText = err.toString();
        });
      }
    }
  }

  Widget _buildHeaderRow(ConfigStorageSectionDto current) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.storageRetentionBreakpoint;
        final String title = isCompact
            ? StorageRetentionCard.headerTitleCompact
            : StorageRetentionCard.headerTitle;

        final Widget? savingSpinner = _saving
            ? const SizedBox(
                width: LayoutConstants.iconSizeSmall,
                height: LayoutConstants.iconSizeSmall,
                child: CircularProgressIndicator(
                  strokeWidth: LayoutConstants.progressIndicatorStrokeWidth,
                ),
              )
            : null;

        if (isCompact) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Row(
                children: <Widget>[
                  Expanded(
                    child: SettingsCardHeader(
                      icon: Icons.inventory_2_outlined,
                      title: title,
                    ),
                  ),
                  if (savingSpinner != null) ...<Widget>[
                    const SizedBox(width: LayoutConstants.spacingSmall),
                    savingSpinner,
                  ],
                ],
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              _EncryptionStatusBadge(isEncrypted: current.isEncrypted),
            ],
          );
        }

        return Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Expanded(
              child: SettingsCardHeader(
                icon: Icons.inventory_2_outlined,
                title: title,
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            _EncryptionStatusBadge(isEncrypted: current.isEncrypted),
            if (savingSpinner != null) ...<Widget>[
              const SizedBox(width: LayoutConstants.spacingSmall),
              savingSpinner,
            ],
          ],
        );
      },
    );
  }

  Widget _buildSectionHeaderRow(
    ThemeData theme, {
    required String fullHeading,
    required String compactHeading,
    required frb_config.ConfigProvenanceItemDto? provenance,
  }) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.storageRetentionBreakpoint;
        final String heading = isCompact ? compactHeading : fullHeading;
        return Row(
          children: <Widget>[
            Expanded(
              child: Text(
                heading,
                style: theme.textTheme.titleSmall,
              ),
            ),
            if (provenance != null) _StorageProvenanceBadge(item: provenance),
          ],
        );
      },
    );
  }

  Widget _buildSnapshotChips(ConfigStorageSectionDto current) {
    return Wrap(
      key: StorageRetentionCard.snapshotCadenceSelectorKey,
      spacing: LayoutConstants.spacingSmall,
      runSpacing: LayoutConstants.spacingSmall,
      children: <Widget>[
        for (final _SnapshotCadenceOption option in _snapshotOptions)
          ChoiceChip(
            key: option.chipKey,
            label: Text(option.label),
            selected: current.snapshotIntervalTurns == option.turns,
            onSelected: _saving
                ? null
                : (bool _) {
                    _applyChanges(
                      retentionDays: current.retentionDays,
                      snapshotIntervalTurns: option.turns,
                    );
                  },
          ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme scheme = theme.colorScheme;
    final String fallbackSettingsToml = ref.watch(
      settingsProvider.select((state) => state.rustConfigToml),
    );
    final ConfigStorageSectionDto current = (!_hydratedFromGateway &&
            widget.initialConfig == null &&
            fallbackSettingsToml.isNotEmpty)
        ? ConfigStorageSectionDto.fromToml(fallbackSettingsToml)
        : _config;

    final frb_config.ConfigProvenanceItemDto? snapshotProv =
        _provenanceFor(_snapshotCadenceProvenanceKey);

    return Card(
      key: StorageRetentionCard.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _buildHeaderRow(current),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              StorageRetentionCard.headerSubtitle,
              style: theme.textTheme.bodySmall?.copyWith(
                color: scheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            _buildSectionHeaderRow(
              theme,
              fullHeading: StorageRetentionCard.snapshotSectionHeading,
              compactHeading:
                  StorageRetentionCard.snapshotSectionHeadingCompact,
              provenance: snapshotProv,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildSnapshotChips(current),
            if (_errorText != null) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              Text(
                _errorText!,
                key: StorageRetentionCard.errorBannerKey,
                style: theme.textTheme.bodySmall?.copyWith(color: scheme.error),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

class _SnapshotCadenceOption {
  const _SnapshotCadenceOption({
    required this.chipKey,
    required this.turns,
    required this.label,
  });

  final Key chipKey;
  final int turns;
  final String label;
}

class _EncryptionStatusBadge extends StatelessWidget {
  const _EncryptionStatusBadge({required this.isEncrypted});

  final bool isEncrypted;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme scheme = theme.colorScheme;
    final Color backgroundColor = isEncrypted
        ? scheme.secondaryContainer
        : scheme.surfaceContainerHighest;
    final Color foregroundColor =
        isEncrypted ? scheme.onSecondaryContainer : scheme.onSurfaceVariant;
    final IconData icon = isEncrypted
        ? Icons.enhanced_encryption_rounded
        : Icons.lock_open_rounded;
    final String label = isEncrypted
        ? StorageRetentionCard.encryptedBadgeLabel
        : StorageRetentionCard.unencryptedBadgeLabel;

    return Container(
      key: StorageRetentionCard.encryptionBadgeKey,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingTiny,
      ),
      decoration: BoxDecoration(
        color: backgroundColor,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            icon,
            size: LayoutConstants.iconSizeSmall,
            color: foregroundColor,
          ),
          const SizedBox(width: LayoutConstants.spacingTiny),
          Text(
            label,
            style: theme.textTheme.labelSmall?.copyWith(
              color: foregroundColor,
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontWeight: FontWeight.w600,
            ),
          ),
        ],
      ),
    );
  }
}

class _StorageProvenanceBadge extends StatelessWidget {
  const _StorageProvenanceBadge({required this.item});

  final frb_config.ConfigProvenanceItemDto item;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme scheme = theme.colorScheme;
    final String tooltip = item.sourceDetail != null
        ? '${item.key} (${item.layer}: ${item.sourceDetail})'
        : '${item.key} (${item.layer})';
    return Tooltip(
      message: tooltip,
      child: Container(
        key: Key(
          '${ToolActionConstants.storageRetentionProvenancePrefix}${item.key}',
        ),
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingSmall,
          vertical: LayoutConstants.spacingMicro,
        ),
        decoration: BoxDecoration(
          color: scheme.surfaceContainerHighest,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        ),
        child: Text(
          item.layer,
          style: theme.textTheme.labelSmall?.copyWith(
            color: scheme.onSurfaceVariant,
          ),
        ),
      ),
    );
  }
}

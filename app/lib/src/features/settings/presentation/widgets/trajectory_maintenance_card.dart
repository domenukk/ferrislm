import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../data/trajectory_maintenance_policy.dart';
import '../../providers/settings_provider.dart';
import 'settings_card_header.dart';

/// Centralized constants and keys for [TrajectoryMaintenanceCard].
abstract final class TrajectoryMaintenanceCardConstants {
  static const String cardKey =
      ToolActionConstants.trajectoryMaintenanceCardKey;
  static const String compressAgeDropdownKey =
      ToolActionConstants.compressAgeDropdownKey;
  static const String retentionAgeDropdownKey =
      ToolActionConstants.retentionAgeDropdownKey;
  static const String preserveBookmarkedSwitchKey =
      ToolActionConstants.preserveBookmarkedSwitchKey;
  static const String compressModeTileKeyPrefix =
      ToolActionConstants.compressModeTileKeyPrefix;
  static const String artifactPolicyTileKeyPrefix =
      ToolActionConstants.artifactPolicyTileKeyPrefix;

  static const String title = 'History & Storage Retention';
  static const String subtitle =
      'Compact older conversations, prune unused artifact versions, and set retention windows.';
  static const String compressionHeading = 'Compression Mode';
  static const String compressAgeLabel = 'Compress inactive conversations';
  static const String artifactPolicyHeading = 'Artifact Cleanup';
  static const String retentionAgeLabel = 'Auto-remove old conversations';
  static const String preserveBookmarksLabel = 'Keep bookmarked conversations';
  static const String preserveBookmarksSubtitle =
      'Bookmarked conversations and active turns are never deleted.';
}

/// Card in Settings › Assistant exposing `[session]` trajectory compression,
/// artifact cleanup, and conversation retention policies.
class TrajectoryMaintenanceCard extends ConsumerWidget {
  const TrajectoryMaintenanceCard({
    super.key,
    this.initialConfig,
    this.onChanged,
  });

  final TrajectoryMaintenanceConfig? initialConfig;
  final ValueChanged<TrajectoryMaintenanceConfig>? onChanged;

  static const Key cardKey = Key(TrajectoryMaintenanceCardConstants.cardKey);

  /// Widget key for a compression mode radio tile.
  static Key compressionModeTileKey(TrajectoryCompressionMode mode) => Key(
      '${TrajectoryMaintenanceCardConstants.compressModeTileKeyPrefix}${mode.wireName}');

  /// Widget key for an artifact cleanup policy radio tile.
  static Key artifactPolicyTileKey(ArtifactCleanupPolicy policy) => Key(
      '${TrajectoryMaintenanceCardConstants.artifactPolicyTileKeyPrefix}${policy.wireName}');

  /// Widget key for the compress-after-days dropdown.
  static const Key compressAgeDropdownKey = Key(
    TrajectoryMaintenanceCardConstants.compressAgeDropdownKey,
  );

  /// Widget key for the retention-days dropdown.
  static const Key retentionAgeDropdownKey = Key(
    TrajectoryMaintenanceCardConstants.retentionAgeDropdownKey,
  );

  /// Widget key for the preserve-bookmarked switch.
  static const Key preserveBookmarkedSwitchKey = Key(
    TrajectoryMaintenanceCardConstants.preserveBookmarkedSwitchKey,
  );

  void _applyConfigUpdate(
    TrajectoryMaintenanceConfig updated,
    ConfigProjectionNotifier notifier, {
    required void Function() fallbackNotifierAction,
  }) {
    if (onChanged != null) {
      onChanged!(updated);
    } else {
      fallbackNotifierAction();
    }
  }

  List<Widget> _buildCompressionModeRadios(
    TrajectoryMaintenanceConfig config,
    ConfigProjectionNotifier notifier,
  ) {
    return <Widget>[
      for (final TrajectoryCompressionMode mode
          in TrajectoryCompressionMode.values)
        RadioListTile<TrajectoryCompressionMode>(
          key: compressionModeTileKey(mode),
          contentPadding: const EdgeInsets.symmetric(
            vertical: LayoutConstants.spacingMicro,
          ),
          visualDensity: VisualDensity.standard,
          value: mode,
          groupValue: config.compressionMode,
          title: Text(mode.displayName),
          subtitle: Text(mode.description),
          onChanged: (TrajectoryCompressionMode? selected) {
            if (selected != null) {
              _applyConfigUpdate(
                config.copyWith(compressionMode: selected),
                notifier,
                fallbackNotifierAction: () =>
                    notifier.setTrajectoryCompressionMode(selected),
              );
            }
          },
        ),
    ];
  }

  Widget _buildCompressAgeRow(
    ThemeData theme,
    TrajectoryMaintenanceConfig config,
    CompressAgeThreshold selectedCompressAge,
    ConfigProjectionNotifier notifier,
  ) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            LayoutConstants.trajectoryMaintenanceCompactBreakpoint;
        final Widget compressDropdown = DropdownButton<CompressAgeThreshold>(
          key: compressAgeDropdownKey,
          isExpanded: isCompact,
          isDense: false,
          itemHeight: kMinInteractiveDimension,
          padding: const EdgeInsets.symmetric(
            vertical: LayoutConstants.spacingMicro,
          ),
          underline: const SizedBox.shrink(),
          value: selectedCompressAge,
          items: <DropdownMenuItem<CompressAgeThreshold>>[
            for (final CompressAgeThreshold item in CompressAgeThreshold.values)
              DropdownMenuItem<CompressAgeThreshold>(
                value: item,
                child: Text(item.label),
              ),
          ],
          onChanged: (CompressAgeThreshold? selected) {
            if (selected != null) {
              _applyConfigUpdate(
                config.copyWith(compressAfterDays: selected.days),
                notifier,
                fallbackNotifierAction: () =>
                    notifier.setCompressAfterDays(selected.days),
              );
            }
          },
        );

        if (isCompact) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              Text(
                TrajectoryMaintenanceCardConstants.compressAgeLabel,
                style: theme.textTheme.bodyMedium?.copyWith(
                  fontWeight: FontWeight.w500,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingExtraSmall),
              compressDropdown,
            ],
          );
        }

        return Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: <Widget>[
            Expanded(
              child: Text(
                TrajectoryMaintenanceCardConstants.compressAgeLabel,
                style: theme.textTheme.bodyMedium,
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            compressDropdown,
          ],
        );
      },
    );
  }

  List<Widget> _buildArtifactPolicyRadios(
    TrajectoryMaintenanceConfig config,
    ConfigProjectionNotifier notifier,
  ) {
    return <Widget>[
      for (final ArtifactCleanupPolicy policy in ArtifactCleanupPolicy.values)
        RadioListTile<ArtifactCleanupPolicy>(
          key: artifactPolicyTileKey(policy),
          dense: true,
          contentPadding: EdgeInsets.zero,
          value: policy,
          groupValue: config.artifactCleanupPolicy,
          title: Text(policy.displayName),
          subtitle: Text(policy.description),
          onChanged: (ArtifactCleanupPolicy? selected) {
            if (selected != null) {
              _applyConfigUpdate(
                config.copyWith(artifactCleanupPolicy: selected),
                notifier,
                fallbackNotifierAction: () =>
                    notifier.setArtifactCleanupPolicy(selected),
              );
            }
          },
        ),
    ];
  }

  Widget _buildRetentionAgeRow(
    ThemeData theme,
    TrajectoryMaintenanceConfig config,
    RetentionAgeThreshold selectedRetentionAge,
    ConfigProjectionNotifier notifier,
  ) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            LayoutConstants.trajectoryMaintenanceCompactBreakpoint;
        final Widget retentionDropdown = DropdownButton<RetentionAgeThreshold>(
          key: retentionAgeDropdownKey,
          isExpanded: isCompact,
          isDense: false,
          itemHeight: kMinInteractiveDimension,
          padding: const EdgeInsets.symmetric(
            vertical: LayoutConstants.spacingMicro,
          ),
          underline: const SizedBox.shrink(),
          value: selectedRetentionAge,
          items: <DropdownMenuItem<RetentionAgeThreshold>>[
            for (final RetentionAgeThreshold item
                in RetentionAgeThreshold.values)
              DropdownMenuItem<RetentionAgeThreshold>(
                value: item,
                child: Text(item.label),
              ),
          ],
          onChanged: (RetentionAgeThreshold? selected) {
            if (selected != null) {
              _applyConfigUpdate(
                config.copyWith(retentionDays: selected.days),
                notifier,
                fallbackNotifierAction: () =>
                    notifier.setConversationRetentionDays(selected.days),
              );
            }
          },
        );

        if (isCompact) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              Text(
                TrajectoryMaintenanceCardConstants.retentionAgeLabel,
                style: theme.textTheme.bodyMedium?.copyWith(
                  fontWeight: FontWeight.w500,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingExtraSmall),
              retentionDropdown,
            ],
          );
        }

        return Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: <Widget>[
            Expanded(
              child: Text(
                TrajectoryMaintenanceCardConstants.retentionAgeLabel,
                style: theme.textTheme.bodyMedium,
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            retentionDropdown,
          ],
        );
      },
    );
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final TrajectoryMaintenanceConfig config = initialConfig ??
        ref.watch(
          settingsProvider.select((state) => state.trajectoryMaintenance),
        );
    final ConfigProjectionNotifier notifier = ref.read(
      settingsProvider.notifier,
    );

    final CompressAgeThreshold selectedCompressAge =
        CompressAgeThreshold.fromDays(config.compressAfterDays);
    final RetentionAgeThreshold selectedRetentionAge =
        RetentionAgeThreshold.fromDays(config.retentionDays);

    return Card(
      key: cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const SettingsCardHeader(
              icon: Icons.compress_outlined,
              title: TrajectoryMaintenanceCardConstants.title,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              TrajectoryMaintenanceCardConstants.subtitle,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            Text(
              TrajectoryMaintenanceCardConstants.compressionHeading,
              style: theme.textTheme.titleSmall,
            ),
            ..._buildCompressionModeRadios(config, notifier),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildCompressAgeRow(
              theme,
              config,
              selectedCompressAge,
              notifier,
            ),
            const Divider(height: LayoutConstants.spacingLarge),
            Text(
              TrajectoryMaintenanceCardConstants.artifactPolicyHeading,
              style: theme.textTheme.titleSmall,
            ),
            ..._buildArtifactPolicyRadios(config, notifier),
            const Divider(height: LayoutConstants.spacingLarge),
            _buildRetentionAgeRow(
              theme,
              config,
              selectedRetentionAge,
              notifier,
            ),
            SwitchListTile(
              key: preserveBookmarkedSwitchKey,
              contentPadding: EdgeInsets.zero,
              dense: true,
              title: const Text(
                TrajectoryMaintenanceCardConstants.preserveBookmarksLabel,
              ),
              subtitle: const Text(
                TrajectoryMaintenanceCardConstants.preserveBookmarksSubtitle,
              ),
              value: config.preserveBookmarkedConversations,
              onChanged: (bool value) {
                _applyConfigUpdate(
                  config.copyWith(preserveBookmarkedConversations: value),
                  notifier,
                  fallbackNotifierAction: () =>
                      notifier.setPreserveBookmarkedConversations(value),
                );
              },
            ),
          ],
        ),
      ),
    );
  }
}

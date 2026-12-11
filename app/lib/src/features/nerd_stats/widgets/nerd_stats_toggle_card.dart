import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/features/nerd_stats/state/nerd_stats_providers.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

/// Toggle card enabling or disabling telemetry.
class NerdStatsToggleCard extends ConsumerWidget {
  /// Creates the telemetry toggle card.
  const NerdStatsToggleCard({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final bool isEnabled = ref.watch(nerdStatsEnabledProvider);
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;

    return Card(
      key: const Key(NerdStatsConstants.toggleCardKey),
      margin: EdgeInsets.zero,
      elevation: 0,
      color: colors.surfaceContainerLow,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.all(
          Radius.circular(LayoutConstants.radiusMedium),
        ),
      ),
      child: SwitchListTile(
        key: const Key(NerdStatsConstants.toggleSwitchKey),
        contentPadding: const EdgeInsetsDirectional.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingTiny,
        ),
        visualDensity: VisualDensity.compact,
        title: Row(
          children: <Widget>[
            Icon(
              Icons.developer_mode,
              size: LayoutConstants.iconSizeSmall,
              color: colors.onSurfaceVariant,
            ),
            const SizedBox(width: LayoutConstants.spacingExtraSmall),
            Expanded(
              child: Text(
                kNerdStatsToggleTitle,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.w700,
                ),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
              ),
            ),
          ],
        ),
        subtitle: Padding(
          padding: const EdgeInsetsDirectional.only(
            top: LayoutConstants.spacingMicro,
          ),
          child: Text(
            kNerdStatsToggleSubtitle,
            style: theme.textTheme.bodySmall?.copyWith(
              color: colors.onSurfaceVariant,
              fontSize: 11.5,
            ),
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
          ),
        ),
        value: isEnabled,
        onChanged: (bool value) {
          ref.read(nerdStatsEnabledProvider.notifier).state = value;
        },
      ),
    );
  }
}

/// Overview card displayed when developer nerd stats telemetry is disabled.
class NerdStatsDisabledOverviewCard extends StatelessWidget {
  /// Creates the disabled overview card.
  const NerdStatsDisabledOverviewCard({super.key});

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;

    return Card(
      key: const Key(NerdStatsConstants.disabledOverviewCardKey),
      margin: EdgeInsets.zero,
      elevation: 0,
      color: colors.surfaceContainerLow,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.all(
          Radius.circular(LayoutConstants.radiusMedium),
        ),
      ),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Row(
              children: <Widget>[
                Icon(
                  Icons.insights_rounded,
                  size: LayoutConstants.iconSizeSmallMedium,
                  color: colors.onSurfaceVariant,
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: Text(
                    kNerdStatsDisabledCardTitle,
                    style: theme.textTheme.titleSmall?.copyWith(
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Text(
              kNerdStatsDisabledCardBody,
              style: theme.textTheme.bodySmall?.copyWith(
                color: colors.onSurfaceVariant,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/android_exit_info.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/nerd_stats_data.dart';
import 'package:flutter/material.dart';

/// Diagnostic card displaying Android Anon-Swap safety status and exit record info.
class AndroidMemoryLimiterCard extends StatelessWidget {
  /// Creates the Android memory limiter card.
  const AndroidMemoryLimiterCard({
    required this.stats,
    super.key,
  });

  /// The telemetry stats data model.
  final NerdStatsData stats;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    final AndroidExitRecord? exitRecord = stats.lastAndroidExitRecord;
    final bool isClamped = stats.isClampedForAnonSwapSafety;
    final double slotPoolMb = stats.slotPoolTargetBytes / (1024.0 * 1024.0);

    return Card(
      key: const Key(NerdStatsConstants.androidMemoryLimiterCardKey),
      color: isClamped ? colors.errorContainer : colors.surfaceContainerHighest,
      child: Padding(
        padding: const EdgeInsetsDirectional.all(16.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Row(
              children: <Widget>[
                Icon(
                  isClamped ? Icons.warning_amber_rounded : Icons.memory,
                  color: isClamped ? colors.onErrorContainer : colors.primary,
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: Text(
                    isClamped
                        ? kLabelAnonSwapSafetyBadge
                        : kSectionAndroidMemoryLimiter,
                    style: theme.textTheme.titleSmall?.copyWith(
                      fontWeight: FontWeight.bold,
                      color: isClamped
                          ? colors.onErrorContainer
                          : colors.onSurface,
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            if (isClamped) ...<Widget>[
              Text(
                kLabelAnonSwapDiagnosticSubtitle,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: colors.onErrorContainer,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
            ],
            if (exitRecord != null)
              Text(
                '$kLabelLastExitReason: ${exitRecord.reason.displayName}${exitRecord.description.trim().isNotEmpty ? " — ${exitRecord.description.trim()}" : ""}',
                style: theme.textTheme.bodyMedium?.copyWith(
                  fontWeight: FontWeight.w600,
                  color: isClamped ? colors.onErrorContainer : colors.onSurface,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            if (isClamped || exitRecord != null)
              Text(
                '${isClamped ? "Clamped KV Context" : "KV Context"}: ${stats.contextBudget} $kUnitTokens • $kLabelSlotPoolTargetMb: ${slotPoolMb.toStringAsFixed(0)} $kUnitMb',
                style: theme.textTheme.bodySmall?.copyWith(
                  color: isClamped
                      ? colors.onErrorContainer
                      : colors.onSurfaceVariant,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            if (stats.lastTrimMemoryLevel > 0)
              Text(
                '$kLabelTrimMemoryLevel: ${stats.lastTrimMemoryLevel}',
                style: theme.textTheme.bodySmall?.copyWith(
                  color: isClamped
                      ? colors.onErrorContainer
                      : colors.onSurfaceVariant,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            if (stats.lastProfilingAnomaly != null &&
                stats.lastProfilingAnomaly!.trim().isNotEmpty)
              Text(
                stats.lastProfilingAnomaly!.trim(),
                style: theme.textTheme.bodySmall?.copyWith(
                  color: isClamped
                      ? colors.onErrorContainer
                      : colors.onSurfaceVariant,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
          ],
        ),
      ),
    );
  }
}

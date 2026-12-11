import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/utils/formatting_utils.dart';
import '../../../core/widgets/segmented_pill_gauge.dart';
import 'widgets/free_space_sheet.dart' show FreeSpaceSheetKeys;

/// Widget displaying overall disk storage budget and consumption gauge for models.
class DiskBudgetWidget extends StatelessWidget {
  static const String _freeSpaceActionLabel = 'Free space';

  final int usedBytes;
  final int totalBudgetBytes;

  /// Free bytes on the model volume; when known the gauge shows `used` vs `used + free`,
  /// i.e. how much more can actually be downloaded.
  final int freeBytes;
  final String title;

  /// Reason the device capacity is unknown; rendered under the gauge when non-null.
  final String? storageStatsError;

  /// Optional callback opening the largest-first model pruning sheet.
  final VoidCallback? onManageStorage;

  const DiskBudgetWidget({
    super.key,
    required this.usedBytes,
    required this.totalBudgetBytes,
    this.freeBytes = 0,
    this.title = StringConstants.diskBudgetLabel,
    this.storageStatsError,
    this.onManageStorage,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool hasFree = freeBytes > 0;
    final int capacity = hasFree ? usedBytes + freeBytes : totalBudgetBytes;
    final double rawRatio = (capacity > 0) ? (usedBytes / capacity) : 0.0;
    final bool isOverBudget = rawRatio > 1.0;
    final String usedStr = FormattingUtils.formatBytes(usedBytes);
    final String totalStr = FormattingUtils.formatBytes(totalBudgetBytes);
    final String pct = (rawRatio * 100).toStringAsFixed(0);
    final String summaryLabel = hasFree
        ? '$usedStr${StringConstants.storageInModelsSuffix} · '
            '${FormattingUtils.formatBytes(freeBytes)}${StringConstants.storageFreeSuffix}'
        : (totalBudgetBytes == 0 && usedBytes > 0)
            ? '$usedStr${ToolActionConstants.installedSuffix}'
            : '$usedStr / $totalStr ($pct%)';

    final Color usedColor = isOverBudget
        ? theme.colorScheme.error
        : ThemeConstants.primarySeedColor;
    final int remainingBytes =
        hasFree ? freeBytes : (capacity > usedBytes ? capacity - usedBytes : 0);

    return Container(
      key: const Key(ToolActionConstants.diskBudgetCardKey),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.60),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          LayoutBuilder(
            builder: (BuildContext context, BoxConstraints constraints) {
              final bool isCompact = constraints.maxWidth < 420.0;
              final TextStyle? titleStyle =
                  theme.textTheme.titleSmall?.copyWith(
                fontWeight: FontWeight.bold,
              );
              final TextStyle? summaryStyle =
                  theme.textTheme.bodySmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
                fontWeight: FontWeight.w600,
                color: isOverBudget ? theme.colorScheme.error : null,
              );

              final Widget? manageAction = onManageStorage == null
                  ? null
                  : TextButton(
                      key: FreeSpaceSheetKeys.diskBudgetAction,
                      style: TextButton.styleFrom(
                        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                        minimumSize: Size.zero,
                        padding: const EdgeInsets.symmetric(
                          horizontal: 6.0,
                          vertical: 2.0,
                        ),
                      ),
                      onPressed: onManageStorage,
                      child: Text(
                        _freeSpaceActionLabel,
                        style: theme.textTheme.labelSmall?.copyWith(
                          color: theme.colorScheme.primary,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    );

              if (isCompact) {
                return Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    Row(
                      mainAxisAlignment: MainAxisAlignment.spaceBetween,
                      children: <Widget>[
                        Flexible(child: Text(title, style: titleStyle)),
                        if (manageAction != null) manageAction,
                      ],
                    ),
                    const SizedBox(height: 2.0),
                    Text(summaryLabel, style: summaryStyle),
                  ],
                );
              }

              return Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: <Widget>[
                  Flexible(
                    child: Text(
                      title,
                      style: titleStyle,
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  Row(
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      Text(summaryLabel, style: summaryStyle),
                      if (manageAction != null) ...<Widget>[
                        const SizedBox(width: 6.0),
                        manageAction,
                      ],
                    ],
                  ),
                ],
              );
            },
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          SegmentedPillGauge(
            totalCapacity: capacity > 0 ? capacity.toDouble() : null,
            showLegend: false,
            segments: <SegmentedPillSegment>[
              SegmentedPillSegment(
                label: 'Models',
                valueLabel: usedStr,
                value: usedBytes > 0 ? usedBytes.toDouble() : 0.0,
                color: usedColor,
              ),
              if (remainingBytes > 0)
                SegmentedPillSegment(
                  label: 'Available',
                  valueLabel: FormattingUtils.formatBytes(remainingBytes),
                  value: remainingBytes.toDouble(),
                  color: theme.colorScheme.surfaceContainerHighest,
                ),
            ],
          ),
          if (storageStatsError case final String error) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingSmall),
            Text(
              error,
              key: const Key(
                ToolActionConstants.diskBudgetStorageStatsErrorKey,
              ),
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.error,
              ),
            ),
          ],
        ],
      ),
    );
  }
}

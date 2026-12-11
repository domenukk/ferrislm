import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/storage_analyzer_workbench_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/utils/formatting_utils.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../models/storage_analyzer_models.dart';

/// Top summary card displaying metric pills, proportional stacked category bar,
/// category filter chips, and bulk cleanup action buttons (`L139.A.4`).
class StorageAnalyzerSummaryCard extends StatelessWidget {
  final int totalBytes;
  final int totalReclaimableBytes;
  final int olderThan30dBytes;
  final Map<StorageAnalyzerCategory, int> bytesByCategory;
  final StorageAnalyzerCategory selectedCategory;
  final ValueChanged<StorageAnalyzerCategory> onSelectCategory;
  final VoidCallback onSmartClean;
  final VoidCallback onGcJjRepos;
  final VoidCallback onCompressFlmz;
  final VoidCallback onDeleteSelected;
  final int selectedCount;

  const StorageAnalyzerSummaryCard({
    super.key,
    required this.totalBytes,
    required this.totalReclaimableBytes,
    required this.olderThan30dBytes,
    required this.bytesByCategory,
    required this.selectedCategory,
    required this.onSelectCategory,
    required this.onSmartClean,
    required this.onGcJjRepos,
    required this.onCompressFlmz,
    required this.onDeleteSelected,
    required this.selectedCount,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final int safeTotal = totalBytes > 0 ? totalBytes : 1;

    return Container(
      margin: const EdgeInsets.fromLTRB(
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingSmall,
        LayoutConstants.spacingMedium,
        4.0,
      ),
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.55),
        borderRadius: BorderRadius.circular(
          StorageAnalyzerWorkbenchConstants.summaryCardRadius,
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          _buildMetricsAndActionsWrap(context, theme),
          const SizedBox(height: 10.0),
          _buildStackedBar(safeTotal),
          const SizedBox(height: 8.0),
          _buildCategoryChips(theme),
        ],
      ),
    );
  }

  Widget _buildMetricsAndActionsWrap(BuildContext context, ThemeData theme) {
    final bool isNarrow =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    return Wrap(
      spacing: 12.0,
      runSpacing: 6.0,
      alignment: WrapAlignment.spaceBetween,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: <Widget>[
        Wrap(
          spacing: 12.0,
          runSpacing: 4.0,
          children: <Widget>[
            StorageAnalyzerMetricPill(
              label: StorageAnalyzerWorkbenchConstants.totalFootprintLabel,
              value: FormattingUtils.formatBytes(totalBytes),
              color: theme.colorScheme.primary,
            ),
            StorageAnalyzerMetricPill(
              label: StorageAnalyzerWorkbenchConstants.fastReclaimableLabel,
              value: FormattingUtils.formatBytes(totalReclaimableBytes),
              color: const Color(
                StorageAnalyzerWorkbenchConstants.fastReclaimableColorValue,
              ),
            ),
            StorageAnalyzerMetricPill(
              label: StorageAnalyzerWorkbenchConstants.olderThan30dLabel,
              value: FormattingUtils.formatBytes(olderThan30dBytes),
              color: const Color(
                StorageAnalyzerWorkbenchConstants.olderThan30dColorValue,
              ),
            ),
          ],
        ),
        _buildActionButtonsWrap(theme, isNarrow: isNarrow),
      ],
    );
  }

  Widget _buildActionButtonsWrap(ThemeData theme, {required bool isNarrow}) {
    final ButtonStyle compactTonalStyle = FilledButton.styleFrom(
      visualDensity: VisualDensity.compact,
      padding: isNarrow
          ? const EdgeInsets.symmetric(horizontal: 8.0, vertical: 4.0)
          : null,
      tapTargetSize: isNarrow ? MaterialTapTargetSize.shrinkWrap : null,
    );
    final ButtonStyle compactSecondaryStyle = TextButton.styleFrom(
      visualDensity: VisualDensity.compact,
      backgroundColor: theme.colorScheme.surfaceContainerHigh,
      foregroundColor: theme.colorScheme.onSurface,
      padding: isNarrow
          ? const EdgeInsets.symmetric(horizontal: 8.0, vertical: 4.0)
          : const EdgeInsets.symmetric(horizontal: 10.0, vertical: 6.0),
      tapTargetSize: isNarrow ? MaterialTapTargetSize.shrinkWrap : null,
    );
    final List<Widget> buttons = <Widget>[
      FilledButton.tonalIcon(
        key: const Key(StorageAnalyzerWorkbenchConstants.smartCleanButtonKey),
        style: compactTonalStyle,
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.reasoningSpark,
          fallbackIcon: Icons.auto_fix_high_rounded,
          size: StorageAnalyzerWorkbenchConstants.buttonIconSize,
          color: theme.colorScheme.onSecondaryContainer,
        ),
        label: Text(
          isNarrow
              ? StorageAnalyzerConstants.smartCleanCompactLabel
              : StorageAnalyzerConstants.smartCleanLabel,
        ),
        onPressed: onSmartClean,
      ),
      TextButton.icon(
        key: const Key(StorageAnalyzerWorkbenchConstants.gcJjReposButtonKey),
        style: compactSecondaryStyle,
        icon: const OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.moeRouter,
          fallbackIcon: Icons.account_tree_rounded,
          size: StorageAnalyzerWorkbenchConstants.buttonIconSize,
        ),
        label: Text(
          isNarrow
              ? StorageAnalyzerConstants.gcJjReposCompactLabel
              : StorageAnalyzerConstants.gcJjReposLabel,
        ),
        onPressed: onGcJjRepos,
      ),
      TextButton.icon(
        key: const Key(
          StorageAnalyzerWorkbenchConstants.compressFlmzButtonKey,
        ),
        style: compactSecondaryStyle,
        icon: const OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.modelsCube,
          fallbackIcon: Icons.compress_rounded,
          size: StorageAnalyzerWorkbenchConstants.buttonIconSize,
        ),
        label: Text(
          isNarrow
              ? StorageAnalyzerConstants.compressTrajectoriesCompactLabel
              : StorageAnalyzerConstants.compressTrajectoriesLabel,
        ),
        onPressed: onCompressFlmz,
      ),
      if (selectedCount > 0)
        FilledButton.icon(
          key: const Key(
            StorageAnalyzerWorkbenchConstants.deleteSelectedButtonKey,
          ),
          style: FilledButton.styleFrom(
            visualDensity: VisualDensity.compact,
            backgroundColor: theme.colorScheme.error,
            foregroundColor: theme.colorScheme.onError,
          ),
          icon: const Icon(
            Icons.delete_sweep_outlined,
            size: StorageAnalyzerWorkbenchConstants.buttonIconSize,
          ),
          label: Text(
            StorageAnalyzerWorkbenchConstants.deleteSelectedLabelWithCount(
              selectedCount,
            ),
          ),
          onPressed: onDeleteSelected,
        ),
    ];
    if (isNarrow) {
      return SingleChildScrollView(
        scrollDirection: Axis.horizontal,
        child: Row(
          children: <Widget>[
            for (int i = 0; i < buttons.length; i++) ...<Widget>[
              if (i > 0) const SizedBox(width: 6.0),
              buttons[i],
            ],
          ],
        ),
      );
    }
    return Wrap(
      spacing: 6.0,
      runSpacing: 4.0,
      children: buttons,
    );
  }

  Widget _buildStackedBar(int safeTotal) {
    return ClipRRect(
      borderRadius: BorderRadius.circular(
        StorageAnalyzerWorkbenchConstants.stackedBarRadius,
      ),
      child: SizedBox(
        key: const Key(StorageAnalyzerWorkbenchConstants.stackedBarKey),
        height: StorageAnalyzerWorkbenchConstants.stackedBarHeight,
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            for (final MapEntry<StorageAnalyzerCategory, int> entry
                in bytesByCategory.entries)
              if (entry.value > 0)
                Expanded(
                  flex: ((entry.value * 1000) ~/ safeTotal).clamp(
                    StorageAnalyzerWorkbenchConstants.minBarFlex,
                    StorageAnalyzerWorkbenchConstants.maxBarFlex,
                  ),
                  child: Container(color: entry.key.accentColor),
                ),
          ],
        ),
      ),
    );
  }

  Widget _buildCategoryChips(ThemeData theme) {
    final List<Widget> chips = <Widget>[
      for (final StorageAnalyzerCategory cat in StorageAnalyzerCategory.values)
        ChoiceChip(
          key: Key(
            StorageAnalyzerWorkbenchConstants.categoryChipKey(cat.id),
          ),
          selected: selectedCategory == cat,
          showCheckmark: false,
          side: BorderSide.none,
          onSelected: (_) => onSelectCategory(cat),
          avatar: OnboardingSvgIcon(
            glyph: cat.svgGlyph,
            fallbackIcon: cat.icon,
            size: StorageAnalyzerWorkbenchConstants.categoryChipIconSize,
            color: selectedCategory == cat
                ? cat.accentColor
                : theme.colorScheme.onSurfaceVariant,
            isHighlighted: selectedCategory == cat,
          ),
          label: Text(
            cat == StorageAnalyzerCategory.all
                ? StorageAnalyzerWorkbenchConstants.categoryAllLabel(
                    FormattingUtils.formatBytes(totalBytes),
                  )
                : StorageAnalyzerWorkbenchConstants.categoryChipLabel(
                    cat.shortLabel,
                    FormattingUtils.formatBytes(bytesByCategory[cat] ?? 0),
                  ),
            style: const TextStyle(
              fontSize: StorageAnalyzerWorkbenchConstants.categoryChipFontSize,
              fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
          visualDensity: VisualDensity.compact,
          materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
        ),
    ];

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            StorageAnalyzerWorkbenchConstants.lowHeightThreshold;
        if (isCompact) {
          return SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            child: Row(
              children: <Widget>[
                for (int i = 0; i < chips.length; i++) ...<Widget>[
                  if (i > 0) const SizedBox(width: LayoutConstants.spacingFine),
                  chips[i],
                ],
              ],
            ),
          );
        }
        return Wrap(
          spacing: LayoutConstants.spacingFine,
          runSpacing: LayoutConstants.spacingFine,
          children: chips,
        );
      },
    );
  }
}

/// Compact metric pill displaying a titled numeric/byte metric.
class StorageAnalyzerMetricPill extends StatelessWidget {
  final String label;
  final String value;
  final Color color;

  const StorageAnalyzerMetricPill({
    super.key,
    required this.label,
    required this.value,
    required this.color,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Text(
          label,
          style: theme.textTheme.labelSmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
        Text(
          value,
          style: theme.textTheme.titleSmall?.copyWith(
            fontWeight: FontWeight.bold,
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            color: color,
          ),
        ),
      ],
    );
  }
}

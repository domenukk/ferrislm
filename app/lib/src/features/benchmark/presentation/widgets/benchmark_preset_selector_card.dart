import 'package:flutter/material.dart';

import '../../../../core/constants/benchmark_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../models/model_benchmark_report.dart';

/// Renders the workload preset selector chips (`quick16TokenProbe`, `standard64TokenDecode`,
/// `longContextPrefillStress`) and configured prompt/decode token budget counts.
class BenchmarkPresetSelectorCard extends StatelessWidget {
  const BenchmarkPresetSelectorCard({
    super.key,
    required this.selectedPreset,
    required this.isRunning,
    required this.promptTokens,
    required this.decodeTokens,
    required this.onSelectPreset,
  });

  final ModelBenchmarkPresetKind selectedPreset;
  final bool isRunning;
  final int promptTokens;
  final int decodeTokens;
  final ValueChanged<ModelBenchmarkPresetKind> onSelectPreset;

  static const double _compactViewportBreakpoint = 480.0;
  static const double _compactChipHorizontalPadding = 4.0;
  static const double _compactChipVerticalPadding = 2.0;
  static const double _compactChipFontSize = 11.0;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < _compactViewportBreakpoint ||
                MediaQuery.sizeOf(context).width < _compactViewportBreakpoint;

        return Card(
          key: BenchmarkConstants.presetCardKey,
          margin: EdgeInsets.zero,
          color: colors.surfaceContainerLow,
          child: Padding(
            padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text(
                  ToolActionConstants.workloadPresetTitle,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.titleSmall?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                ),
                const SizedBox(height: LayoutConstants.spacingSmall),
                Wrap(
                  spacing: isCompact
                      ? LayoutConstants.spacingTiny
                      : LayoutConstants.spacingSmall,
                  runSpacing: isCompact
                      ? LayoutConstants.spacingTiny
                      : LayoutConstants.spacingSmall,
                  children: ModelBenchmarkPresetKind.values.map((preset) {
                    final bool selected = selectedPreset == preset;
                    return ChoiceChip(
                      key: BenchmarkConstants.presetChipKey(preset.name),
                      visualDensity: VisualDensity.compact,
                      materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
                      padding: isCompact
                          ? const EdgeInsets.symmetric(
                              horizontal: _compactChipHorizontalPadding,
                              vertical: _compactChipVerticalPadding,
                            )
                          : null,
                      labelPadding: isCompact
                          ? const EdgeInsets.symmetric(
                              horizontal: _compactChipHorizontalPadding,
                            )
                          : null,
                      label: Text(
                        preset.label,
                        style: isCompact
                            ? theme.textTheme.labelSmall?.copyWith(
                                fontSize: _compactChipFontSize,
                              )
                            : null,
                      ),
                      selected: selected,
                      selectedColor: colors.primaryContainer.withValues(
                        alpha: BenchmarkConstants.selectedPresetFillAlpha,
                      ),
                      side: BorderSide.none,
                      onSelected:
                          isRunning ? null : (_) => onSelectPreset(preset),
                    );
                  }).toList(),
                ),
                const SizedBox(height: LayoutConstants.spacingSmall),
                Row(
                  children: <Widget>[
                    Expanded(
                      child: Text(
                        key: BenchmarkConstants.configuredPromptTokensKey,
                        '${ToolActionConstants.promptTokensPrefix}$promptTokens',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.bodySmall?.copyWith(
                          fontFamily: ThemeConstants.monospaceFontFamily,
                          fontFamilyFallback:
                              ThemeConstants.monospaceFontFallback,
                        ),
                      ),
                    ),
                    Expanded(
                      child: Text(
                        key: BenchmarkConstants.configuredDecodeTokensKey,
                        '${ToolActionConstants.decodeTokensPrefix}$decodeTokens',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.bodySmall?.copyWith(
                          fontFamily: ThemeConstants.monospaceFontFamily,
                          fontFamilyFallback:
                              ThemeConstants.monospaceFontFallback,
                        ),
                      ),
                    ),
                  ],
                ),
              ],
            ),
          ),
        );
      },
    );
  }
}

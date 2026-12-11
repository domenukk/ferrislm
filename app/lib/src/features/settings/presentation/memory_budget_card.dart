import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/widgets/flm_setting_slider.dart';
import '../../../core/widgets/segmented_pill_gauge.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import 'widgets/settings_card_header.dart';

/// Memory presets configuring performance vs background system RAM balance.
enum MemoryCoexistenceMode {
  maxPerformance(
    value: 'max_performance',
    label: 'Dedicated',
    compactLabel: 'Dedicated',
    targetRatio: 0.85,
  ),
  balancedAuto(
    value: 'balanced_auto',
    label: 'Balanced',
    compactLabel: 'Balanced',
    targetRatio: 0.625,
  ),
  coexistFriendly(
    value: 'coexist_friendly',
    label: 'Background',
    compactLabel: 'Background',
    targetRatio: 0.38,
  );

  final String value;
  final String label;
  final String compactLabel;
  final double targetRatio;

  const MemoryCoexistenceMode({
    required this.value,
    required this.label,
    required this.compactLabel,
    required this.targetRatio,
  });

  String responsiveLabel({required bool isCompact}) =>
      isCompact ? compactLabel : label;

  static MemoryCoexistenceMode fromValue(String value) {
    for (final mode in values) {
      if (mode.value == value) return mode;
    }
    return balancedAuto;
  }
}

/// Centralized constants and keys for [MemoryBudgetCard].
abstract final class MemoryBudgetCardConstants {
  static const String cardKey = ToolActionConstants.memoryBudgetCardKey;
  static const String sliderKey = ToolActionConstants.memoryBudgetSliderKey;
  static const String modeSegmentPrefix = 'memory_budget_segment_';

  static const String memoryLimitLabel = 'Memory Limit';
  static const String reservedLegendLabel = 'Limit';
  static const String freeLegendLabel = 'Free Now';
  static const String systemLegendLabel = 'System & Apps';

  static const double compactBreakpoint = 520.0;
}

/// Live Memory & Hardware configuration card (`[memory].mode` + `[memory].max_total_bytes`).
class MemoryBudgetCard extends StatelessWidget {
  static const Key cardKey = Key(MemoryBudgetCardConstants.cardKey);
  static const Key sliderKey = Key(MemoryBudgetCardConstants.sliderKey);

  static Key modeSegmentKey(String mode) =>
      Key('${MemoryBudgetCardConstants.modeSegmentPrefix}$mode');

  const MemoryBudgetCard({
    super.key,
    required this.activeMode,
    required this.totalRamBytes,
    required this.instantAvailableBytes,
    required this.reclaimableCeilingBytes,
    required this.maxTotalCapBytes,
    required this.onModeChanged,
    required this.onMaxRamBytesChanged,
  });

  final String activeMode;
  final int totalRamBytes;
  final int instantAvailableBytes;
  final int reclaimableCeilingBytes;
  final int? maxTotalCapBytes;
  final ValueChanged<String> onModeChanged;
  final ValueChanged<int?> onMaxRamBytesChanged;

  static const int _gib = 1024 * 1024 * 1024;

  double _toGib(int bytes) => bytes / _gib;

  Widget _buildModeSegmentedButton({
    required double totalGib,
    required double ceilingGib,
  }) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool compact =
            constraints.maxWidth < MemoryBudgetCardConstants.compactBreakpoint;
        return SizedBox(
          width: double.infinity,
          child: SegmentedButton<MemoryCoexistenceMode>(
            showSelectedIcon: !compact,
            style: ButtonStyle(
              visualDensity:
                  compact ? VisualDensity.compact : VisualDensity.standard,
            ),
            segments: MemoryCoexistenceMode.values
                .map(
                  (MemoryCoexistenceMode mode) =>
                      ButtonSegment<MemoryCoexistenceMode>(
                    value: mode,
                    label: KeyedSubtree(
                      key: MemoryBudgetCard.modeSegmentKey(mode.value),
                      child: Text(
                        mode.responsiveLabel(isCompact: compact),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                  ),
                )
                .toList(),
            selected: <MemoryCoexistenceMode>{
              MemoryCoexistenceMode.fromValue(activeMode),
            },
            onSelectionChanged: (Set<MemoryCoexistenceMode> selection) {
              if (selection.isNotEmpty) {
                final MemoryCoexistenceMode mode = selection.first;
                onModeChanged(mode.value);
                final double minTargetGib = math.min(1.0, ceilingGib);
                final double preferredFloorGib = math.min(4.0, ceilingGib);
                final double targetGib = (totalGib * mode.targetRatio).clamp(
                  math.max(minTargetGib, preferredFloorGib),
                  math.max(minTargetGib, ceilingGib),
                );
                onMaxRamBytesChanged((targetGib * _gib).round());
              }
            },
          ),
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final totalGib = _toGib(totalRamBytes).clamp(2.0, 256.0);
    final ceilingGib = _toGib(reclaimableCeilingBytes).clamp(1.0, totalGib);
    final instantGib = _toGib(instantAvailableBytes).clamp(0.25, totalGib);
    final double sliderMaxGib = ceilingGib > 1.0 ? ceilingGib : 2.0;
    final double stepGib = sliderMaxGib > 32.0 ? 1.0 : 0.5;
    final double snappedMaxGib =
        (sliderMaxGib / stepGib).floor() * stepGib > 1.0
            ? (sliderMaxGib / stepGib).floor() * stepGib
            : sliderMaxGib;
    final int divisions = ((snappedMaxGib - 1.0) / stepGib).round().clamp(
          1,
          256,
        );
    final currentCapGib = maxTotalCapBytes != null
        ? _toGib(maxTotalCapBytes!).clamp(1.0, snappedMaxGib)
        : snappedMaxGib;
    final double remainingGib = (totalGib - currentCapGib).clamp(0.0, totalGib);
    final double osUsedAfterCapGib =
        (totalGib - instantGib).clamp(0.0, remainingGib);
    final double freeAfterCapGib =
        (remainingGib - osUsedAfterCapGib).clamp(0.0, remainingGib);

    return Card(
      key: MemoryBudgetCard.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const SettingsCardHeader(
              icon: Icons.memory_rounded,
              svgGlyph: OnboardingSvgGlyph.memoryChip,
              title: ToolActionConstants.memoryHardwareTitle,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildModeSegmentedButton(
              totalGib: totalGib,
              ceilingGib: snappedMaxGib,
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            FlmSettingSlider(
              label: MemoryBudgetCardConstants.memoryLimitLabel,
              valueLabel: '${currentCapGib.toStringAsFixed(1)} GB',
              sliderKey: MemoryBudgetCard.sliderKey,
              value: currentCapGib,
              min: 1.0,
              max: snappedMaxGib,
              divisions: divisions,
              readoutMinWidth: 72.0,
              useAccentReadout: false,
              onChanged: (double value) {
                final double snapped =
                    ((value / stepGib).round() * stepGib).clamp(
                  1.0,
                  snappedMaxGib,
                );
                onMaxRamBytesChanged((snapped * _gib).round());
              },
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            SegmentedPillGauge(
              totalCapacity: totalGib,
              segments: <SegmentedPillSegment>[
                SegmentedPillSegment(
                  label: MemoryBudgetCardConstants.reservedLegendLabel,
                  value: currentCapGib,
                  color: ThemeConstants.primarySeedColor,
                ),
                SegmentedPillSegment(
                  label: MemoryBudgetCardConstants.freeLegendLabel,
                  valueLabel: '${freeAfterCapGib.toStringAsFixed(1)} GB',
                  value: freeAfterCapGib,
                  color: ThemeConstants.budgetGreenColor,
                ),
                SegmentedPillSegment(
                  label: MemoryBudgetCardConstants.systemLegendLabel,
                  valueLabel: '${osUsedAfterCapGib.toStringAsFixed(1)} GB',
                  value: osUsedAfterCapGib,
                  color: theme.colorScheme.onSurfaceVariant
                      .withValues(alpha: 0.42),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }
}

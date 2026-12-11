import 'package:flutter/material.dart';

import '../constants/layout_constants.dart';
import '../constants/theme_constants.dart';

/// Shared constants for [FlmSettingSlider].
abstract final class FlmSettingSliderConstants {
  static const double trackHeight = 4.0;
  static const double thumbRadius = 7.5;
  static const double overlayRadius = 15.0;
  static const double defaultReadoutMinWidth = 64.0;
  static const double stepperButtonSize = 32.0;
  static const double stepperReadoutMinWidth = 76.0;
  static const double inlineBadgeMinWidth = 360.0;
  static const double inlineBadgeMinWidthWithSteppers = 460.0;
}

/// Consistent, borderless, non-jittering setting slider shared across Settings,
/// Composer, and Model Studio surfaces.
///
/// Enforces tabular figures with a locked minimum readout width so labels and
/// adjacent controls never shift horizontally while dragging, removes noisy
/// tick-mark dots, and aligns the slider track flush with its header text.
class FlmSettingSlider extends StatelessWidget {
  const FlmSettingSlider({
    super.key,
    required this.label,
    required this.valueLabel,
    required this.value,
    required this.min,
    required this.max,
    required this.onChanged,
    this.divisions,
    this.caption,
    this.sliderKey,
    this.valueKey,
    this.tooltipLabel,
    this.leadingBadge,
    this.trailingAction,
    this.decrementKey,
    this.incrementKey,
    this.decrementTooltip,
    this.incrementTooltip,
    this.onDecrement,
    this.onIncrement,
    this.readoutMinWidth = FlmSettingSliderConstants.defaultReadoutMinWidth,
    this.useAccentReadout = true,
    this.compact = false,
  });

  final String label;
  final String valueLabel;
  final double value;
  final double min;
  final double max;
  final int? divisions;
  final ValueChanged<double>? onChanged;
  final String? caption;
  final Key? sliderKey;
  final Key? valueKey;
  final String? tooltipLabel;
  final Widget? leadingBadge;
  final Widget? trailingAction;
  final Key? decrementKey;
  final Key? incrementKey;
  final String? decrementTooltip;
  final String? incrementTooltip;
  final VoidCallback? onDecrement;
  final VoidCallback? onIncrement;
  final double readoutMinWidth;
  final bool useAccentReadout;
  final bool compact;

  bool get _hasSteppers =>
      decrementKey != null ||
      incrementKey != null ||
      onDecrement != null ||
      onIncrement != null;

  Widget _buildReadoutText(ThemeData theme, {required bool centered}) {
    return ConstrainedBox(
      constraints: BoxConstraints(
        minWidth: _hasSteppers
            ? FlmSettingSliderConstants.stepperReadoutMinWidth
            : readoutMinWidth,
      ),
      child: Text(
        valueLabel,
        key: valueKey,
        textAlign: centered ? TextAlign.center : TextAlign.right,
        maxLines: 1,
        softWrap: false,
        overflow: TextOverflow.ellipsis,
        style:
            (compact ? theme.textTheme.labelMedium : theme.textTheme.bodyMedium)
                ?.copyWith(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
          fontWeight: FontWeight.w600,
          color: useAccentReadout
              ? theme.colorScheme.primary
              : theme.colorScheme.onSurfaceVariant,
        ),
      ),
    );
  }

  Widget _buildTrailingControls(ThemeData theme) {
    if (_hasSteppers) {
      return Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          IconButton(
            key: decrementKey,
            tooltip: decrementTooltip,
            visualDensity: VisualDensity.compact,
            padding: EdgeInsets.zero,
            constraints: const BoxConstraints.tightFor(
              width: FlmSettingSliderConstants.stepperButtonSize,
              height: FlmSettingSliderConstants.stepperButtonSize,
            ),
            icon: const Icon(
              Icons.remove_circle_outline,
              size: LayoutConstants.iconSizeSmallMedium,
            ),
            onPressed: onDecrement,
          ),
          _buildReadoutText(theme, centered: true),
          IconButton(
            key: incrementKey,
            tooltip: incrementTooltip,
            visualDensity: VisualDensity.compact,
            padding: EdgeInsets.zero,
            constraints: const BoxConstraints.tightFor(
              width: FlmSettingSliderConstants.stepperButtonSize,
              height: FlmSettingSliderConstants.stepperButtonSize,
            ),
            icon: const Icon(
              Icons.add_circle_outline,
              size: LayoutConstants.iconSizeSmallMedium,
            ),
            onPressed: onIncrement,
          ),
          if (trailingAction != null) ...<Widget>[
            const SizedBox(width: LayoutConstants.spacingTiny),
            trailingAction!,
          ],
        ],
      );
    }

    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        _buildReadoutText(theme, centered: false),
        if (trailingAction != null) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingTiny),
          trailingAction!,
        ],
      ],
    );
  }

  Widget _buildHeader(ThemeData theme) {
    final Text labelWidget = Text(
      label,
      maxLines: 2,
      overflow: TextOverflow.ellipsis,
      style: theme.textTheme.bodyMedium?.copyWith(
        fontWeight: FontWeight.w600,
      ),
    );
    if (leadingBadge == null) {
      return Row(
        children: <Widget>[
          Expanded(child: labelWidget),
          const SizedBox(width: LayoutConstants.spacingSmall),
          _buildTrailingControls(theme),
        ],
      );
    }

    final double minInlineWidth = _hasSteppers
        ? FlmSettingSliderConstants.inlineBadgeMinWidthWithSteppers
        : FlmSettingSliderConstants.inlineBadgeMinWidth;
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool stackBadge = constraints.maxWidth.isFinite &&
            constraints.maxWidth < minInlineWidth;
        if (!stackBadge) {
          return Row(
            children: <Widget>[
              Expanded(
                child: Row(
                  children: <Widget>[
                    Flexible(child: labelWidget),
                    const SizedBox(width: LayoutConstants.spacingTiny),
                    leadingBadge!,
                  ],
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              _buildTrailingControls(theme),
            ],
          );
        }
        return Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Row(
              children: <Widget>[
                Expanded(child: labelWidget),
                const SizedBox(width: LayoutConstants.spacingSmall),
                _buildTrailingControls(theme),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingMicro),
            leadingBadge!,
          ],
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final double safeMax = max > min ? max : min + 1.0;
    final double clampedValue = value.clamp(min, safeMax);
    final int? safeDivisions =
        (divisions != null && divisions! > 0) ? divisions : null;

    final SliderThemeData sliderTheme = SliderTheme.of(context).copyWith(
      trackHeight: FlmSettingSliderConstants.trackHeight,
      thumbShape: const RoundSliderThumbShape(
        enabledThumbRadius: FlmSettingSliderConstants.thumbRadius,
      ),
      overlayShape: const RoundSliderOverlayShape(
        overlayRadius: FlmSettingSliderConstants.overlayRadius,
      ),
      tickMarkShape: SliderTickMarkShape.noTickMark,
      activeTickMarkColor: Colors.transparent,
      inactiveTickMarkColor: Colors.transparent,
      padding: EdgeInsets.zero,
    );

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        _buildHeader(theme),
        if (caption != null && caption!.isNotEmpty) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingMicro),
          Text(
            caption!,
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ],
        SizedBox(
          height: compact ? 32.0 : 36.0,
          child: SliderTheme(
            data: sliderTheme,
            child: Slider(
              key: sliderKey,
              value: clampedValue,
              min: min,
              max: safeMax,
              divisions: safeDivisions,
              label: tooltipLabel ?? valueLabel,
              onChanged: max > min ? onChanged : null,
            ),
          ),
        ),
      ],
    );
  }
}

import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/onboarding_svg_icons.dart';
import 'package:flutter/material.dart';

/// Inline placeholder rendered in place of a scalar metric value that the
/// backend did not report.
///
/// Never substitutes a fabricated number: the caller passes `null` metrics
/// straight through and this widget makes the gap explicit to the user.
class UnreportedMetric extends StatelessWidget {
  /// Creates an inline "not reported" placeholder.
  const UnreportedMetric({super.key, this.style});

  /// Base text style the placeholder inherits (size/weight); the placeholder
  /// is always rendered italic in the muted `onSurfaceVariant` colour.
  final TextStyle? style;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final TextStyle base =
        style ?? theme.textTheme.bodyMedium ?? const TextStyle();
    return Text(
      StringConstants.metricNotReported,
      maxLines: 1,
      overflow: TextOverflow.ellipsis,
      style: base.copyWith(
        fontStyle: FontStyle.italic,
        fontWeight: FontWeight.normal,
        color: theme.colorScheme.onSurfaceVariant,
      ),
    );
  }
}

/// Renders a backend-reported scalar [value], or the [UnreportedMetric]
/// placeholder when the value is `null`, optionally preceded by [prefix]
/// (e.g. `TTFT: `).
class ReportedMetricText extends StatelessWidget {
  /// Creates a metric line for [value].
  const ReportedMetricText({
    super.key,
    required this.value,
    this.prefix,
    this.style,
    this.maxLines = 1,
  });

  /// Formatted metric value, or `null` when the backend did not report it.
  final String? value;

  /// Optional label rendered before the value or placeholder.
  final String? prefix;

  /// Text style for the prefix and value.
  final TextStyle? style;

  /// Maximum lines to render before ellipsis (defaults to 1).
  final int? maxLines;

  @override
  Widget build(BuildContext context) {
    final String? reported = value;
    final String? label = prefix;
    if (reported != null) {
      return Text(
        label == null ? reported : '$label$reported',
        maxLines: maxLines,
        overflow: TextOverflow.ellipsis,
        style: style,
      );
    }
    if (label == null) {
      return UnreportedMetric(style: style);
    }
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Text(label, maxLines: 1, style: style),
        Flexible(child: UnreportedMetric(style: style)),
      ],
    );
  }
}

/// Block placeholder rendered in place of an entire telemetry section (for
/// example the expert heatmap or per-layer timings) that the backend did not
/// report for this turn.
class UnreportedMetricSection extends StatelessWidget {
  /// Creates a section-level "not reported by this backend" placeholder.
  const UnreportedMetricSection({
    super.key,
    this.icon = Icons.info_outline_rounded,
  });

  /// Leading icon identifying the missing section.
  final IconData icon;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    return Container(
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color: colors.surfaceContainerHighest.withValues(
          alpha: ThemeConstants.tintOpacitySubtle,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        border: Border.all(
          color: colors.outlineVariant.withValues(
            alpha: ThemeConstants.borderOpacityStrong,
          ),
        ),
      ),
      child: Row(
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: icon == Icons.grid_off_rounded
                ? OnboardingSvgGlyph.moeRouter
                : (icon == Icons.equalizer_rounded
                    ? OnboardingSvgGlyph.gpuSilicon
                    : OnboardingSvgGlyph.compass),
            fallbackIcon: icon,
            size: LayoutConstants.iconSizeSmall,
            color: colors.onSurfaceVariant,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              StringConstants.metricNotReportedByBackend,
              style: theme.textTheme.bodySmall?.copyWith(
                fontStyle: FontStyle.italic,
                color: colors.onSurfaceVariant,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

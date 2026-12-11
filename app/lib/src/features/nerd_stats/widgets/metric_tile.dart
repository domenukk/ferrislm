import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:flutter/material.dart';

/// Clean card displaying a single performance or telemetry metric.
class MetricTile extends StatelessWidget {
  /// Creates a metric display tile.
  const MetricTile({
    required this.label,
    required this.value,
    required this.unit,
    super.key,
    this.icon,
    this.secondaryValue,
    this.compact,
  });

  /// Metric title.
  final String label;

  /// Primary metric value string.
  final String value;

  /// Measurement unit.
  final String unit;

  /// Optional icon.
  final IconData? icon;

  /// Optional secondary descriptor (e.g. p95 value).
  final String? secondaryValue;

  /// Optional explicit compact-mode override when parent knows the tile width.
  final bool? compact;

  static const double _compactViewportBreakpoint = 600.0;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    final bool isCompactTile = compact ??
        (MediaQuery.sizeOf(context).width < _compactViewportBreakpoint);

    return Card(
      key: Key('${ToolActionConstants.metricTileKeyPrefix}$label'),
      margin: EdgeInsets.zero,
      elevation: 0,
      color: colors.surfaceContainerLow,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.all(
          Radius.circular(LayoutConstants.radiusMedium),
        ),
      ),
      child: Padding(
        padding: EdgeInsetsDirectional.all(
          isCompactTile
              ? LayoutConstants.spacingSmall
              : LayoutConstants.spacingMedium,
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: <Widget>[
            _buildHeaderRow(theme, colors),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildValueRow(theme, colors, isCompactTile),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              secondaryValue ?? '',
              style: theme.textTheme.bodySmall?.copyWith(
                color: colors.onSurfaceVariant,
                fontSize: 11.0,
                height: 1.2,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildHeaderRow(ThemeData theme, ColorScheme colors) {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: <Widget>[
        Expanded(
          child: Text(
            label,
            style: theme.textTheme.labelMedium?.copyWith(
              color: colors.onSurfaceVariant,
              fontSize: 11.5,
              height: 1.2,
              fontWeight: FontWeight.w600,
            ),
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
          ),
        ),
        if (icon != null) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingTiny),
          Icon(
            icon,
            size: LayoutConstants.iconSizeSmall,
            color: colors.onSurfaceVariant,
          ),
        ],
      ],
    );
  }

  Widget _buildValueRow(
    ThemeData theme,
    ColorScheme colors,
    bool isCompactTile,
  ) {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.baseline,
      textBaseline: TextBaseline.alphabetic,
      children: <Widget>[
        Flexible(
          child: Text(
            value,
            style: theme.textTheme.titleLarge?.copyWith(
              fontWeight: FontWeight.w700,
              fontSize: isCompactTile ? 18.0 : 20.0,
              color: value == kValuePlaceholderDash
                  ? colors.onSurfaceVariant
                  : colors.onSurface,
              fontFeatures: const <FontFeature>[
                FontFeature.tabularFigures(),
              ],
            ),
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
          ),
        ),
        if (unit.isNotEmpty) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingTiny),
          Flexible(
            child: Text(
              unit,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                color: colors.onSurfaceVariant,
                fontWeight: FontWeight.w500,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
            ),
          ),
        ],
      ],
    );
  }
}

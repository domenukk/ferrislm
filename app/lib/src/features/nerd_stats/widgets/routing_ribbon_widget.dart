import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:flutter/material.dart';

import '../../../core/constants/nerd_stats_constants.dart';

/// 24-layer routing ribbon widget with blocked state indicator.
class RoutingRibbonWidget extends StatelessWidget {
  /// Creates a routing ribbon widget.
  const RoutingRibbonWidget({super.key, this.height = 120.0});

  /// Widget container height.
  final double height;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;

    return Card(
      elevation: 0.5,
      color: colors.surfaceContainerLow,
      child: Padding(
        padding: const EdgeInsetsDirectional.all(12.0),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _buildHeader(theme, colors),
            const SizedBox(height: LayoutConstants.spacingFine),
            Text(
              kBlockedReasonL13_5,
              style: theme.textTheme.bodySmall?.copyWith(
                color: colors.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingCompact),
            _buildPlaceholderBody(theme, colors),
          ],
        ),
      ),
    );
  }

  Widget _buildHeader(ThemeData theme, ColorScheme colors) {
    return Text(
      kLabelRoutingRibbon,
      style: theme.textTheme.titleSmall?.copyWith(
        fontWeight: FontWeight.bold,
      ),
      overflow: TextOverflow.ellipsis,
    );
  }

  Widget _buildPlaceholderBody(ThemeData theme, ColorScheme colors) {
    return RepaintBoundary(
      child: Container(
        height: height,
        width: double.infinity,
        decoration: BoxDecoration(
          color: colors.surfaceContainerHighest,
          borderRadius: const BorderRadius.all(Radius.circular(8.0)),
          border: Border.all(color: colors.outlineVariant),
        ),
        child: Center(
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: <Widget>[
              Icon(Icons.route, size: 24, color: colors.outline),
              const SizedBox(height: LayoutConstants.spacingFine),
              Text(
                kLabelRoutingRibbonBands,
                style: theme.textTheme.labelMedium?.copyWith(
                  color: colors.onSurfaceVariant,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingMicro),
              Text(
                kBlockedStatusL13_5,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: colors.error,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

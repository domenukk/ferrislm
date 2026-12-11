import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:flutter/material.dart';

/// Explicit honest rendering of unmeasured or blocked metrics.
///
/// NEVER fakes or renders 0.0 for blocked features; presents a clear badge with blocker reference.
class BlockedMetricCard extends StatelessWidget {
  /// Creates a blocked metric descriptor card.
  const BlockedMetricCard({
    required this.label,
    required this.blockedStatus,
    required this.blockedReason,
    super.key,
    this.icon = Icons.block,
  });

  /// Metric display name.
  final String label;

  /// Blocked status badge text (e.g. "unavailable — see L13").
  final String blockedStatus;

  /// Explanatory rationale detailing why telemetry is blocked.
  final String blockedReason;

  /// Leading icon.
  final IconData icon;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.blockedMetricCardBreakpoint;
        final bool isUltraNarrow = constraints.maxWidth <
            LayoutConstants.blockedMetricUltraNarrowBreakpoint;
        return Card(
          key: Key('${ToolActionConstants.blockedMetricCardKeyPrefix}$label'),
          elevation: 0,
          color: colors.surfaceContainerLowest,
          shape: RoundedRectangleBorder(
            side: BorderSide(
              color: colors.outlineVariant.withValues(
                alpha: ThemeConstants.borderOpacitySubtle,
              ),
            ),
            borderRadius: const BorderRadius.all(
              Radius.circular(LayoutConstants.radiusMedium),
            ),
          ),
          child: Padding(
            padding: const EdgeInsetsDirectional.all(
              LayoutConstants.spacingMedium,
            ),
            child: isCompact
                ? _buildCompactBody(
                    theme,
                    colors,
                    isUltraNarrow: isUltraNarrow,
                  )
                : _buildWideBody(theme, colors),
          ),
        );
      },
    );
  }

  Widget _buildCompactBody(
    ThemeData theme,
    ColorScheme colors, {
    required bool isUltraNarrow,
  }) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Row(
          crossAxisAlignment: CrossAxisAlignment.center,
          children: <Widget>[
            _buildIconBadge(colors),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: Text(
                label,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
            if (!isUltraNarrow) ...<Widget>[
              const SizedBox(width: LayoutConstants.spacingSmall),
              Flexible(child: _buildStatusBadge(theme, colors)),
            ],
          ],
        ),
        if (isUltraNarrow) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          _buildStatusBadge(theme, colors),
        ],
        const SizedBox(height: LayoutConstants.spacingSmall),
        Text(
          blockedReason,
          style: theme.textTheme.bodySmall?.copyWith(
            color: colors.onSurfaceVariant,
          ),
        ),
      ],
    );
  }

  Widget _buildWideBody(ThemeData theme, ColorScheme colors) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.center,
      children: <Widget>[
        _buildIconBadge(colors),
        const SizedBox(width: LayoutConstants.spacingMedium),
        _buildTextContent(theme, colors),
        const SizedBox(width: LayoutConstants.spacingSmall),
        _buildStatusBadge(theme, colors),
      ],
    );
  }

  Widget _buildIconBadge(ColorScheme colors) {
    return Container(
      padding: const EdgeInsetsDirectional.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: colors.errorContainer.withValues(alpha: 0.3),
        shape: BoxShape.circle,
      ),
      child: Icon(
        icon,
        size: LayoutConstants.iconSizeMedium,
        color: colors.error,
      ),
    );
  }

  Widget _buildTextContent(ThemeData theme, ColorScheme colors) {
    return Expanded(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(
            label,
            style: theme.textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.w600,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingMicro),
          Text(
            blockedReason,
            style: theme.textTheme.bodySmall?.copyWith(
              color: colors.onSurfaceVariant,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildStatusBadge(ThemeData theme, ColorScheme colors) {
    return Container(
      key: Key(
        '${ToolActionConstants.blockedMetricStatusBadgeKeyPrefix}$label',
      ),
      padding: const EdgeInsetsDirectional.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingTiny,
      ),
      decoration: BoxDecoration(
        color: colors.errorContainer,
        borderRadius: const BorderRadius.all(
          Radius.circular(LayoutConstants.radiusSmall),
        ),
      ),
      child: Text(
        blockedStatus,
        style: theme.textTheme.labelSmall?.copyWith(
          color: colors.onErrorContainer,
          fontWeight: FontWeight.bold,
        ),
        overflow: TextOverflow.ellipsis,
      ),
    );
  }
}

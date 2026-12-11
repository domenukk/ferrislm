import 'package:flutter/material.dart';

import '../../../core/constants/activity_drawer_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';

/// Visual tone of an [ActivityDrawerRow]'s leading status badge.
enum ActivityRowTone {
  /// In-flight work (accent colour).
  active,

  /// Armed / finished successfully.
  success,

  /// Waiting, queued or paused.
  idle,

  /// Failed or errored.
  error,
}

/// Trailing icon action rendered at the end of an [ActivityDrawerRow].
@immutable
class ActivityDrawerRowAction {
  const ActivityDrawerRowAction({
    required this.icon,
    required this.tooltip,
    required this.onPressed,
    this.key,
  });

  final IconData icon;
  final String tooltip;
  final VoidCallback onPressed;
  final Key? key;
}

/// Compact one-line activity row: tinted leading icon, single-line title,
/// single muted subtitle line, and optional trailing icon actions.
class ActivityDrawerRow extends StatelessWidget {
  const ActivityDrawerRow({
    super.key,
    required this.icon,
    required this.title,
    this.subtitle = '',
    this.tone = ActivityRowTone.active,
    this.actions = const <ActivityDrawerRowAction>[],
  });

  final IconData icon;
  final String title;
  final String subtitle;
  final ActivityRowTone tone;
  final List<ActivityDrawerRowAction> actions;

  static Color toneColor(ActivityRowTone tone, ColorScheme colors) =>
      switch (tone) {
        ActivityRowTone.active => colors.primary,
        ActivityRowTone.success => ThemeConstants.rustSuccess,
        ActivityRowTone.idle => colors.onSurfaceVariant,
        ActivityRowTone.error => colors.error,
      };

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    return DecoratedBox(
      decoration: BoxDecoration(
        color: colors.surfaceContainerHigh.withValues(
          alpha: ActivityDrawerConstants.rowFillAlpha,
        ),
        borderRadius: const BorderRadius.all(
          Radius.circular(LayoutConstants.radiusMedium),
        ),
      ),
      child: Padding(
        padding: EdgeInsets.fromLTRB(
          LayoutConstants.spacingCompact,
          LayoutConstants.spacingSmall,
          actions.isEmpty
              ? LayoutConstants.spacingCompact
              : LayoutConstants.spacingTiny,
          LayoutConstants.spacingSmall,
        ),
        child: Row(
          children: <Widget>[
            _LeadingBadge(icon: icon, color: toneColor(tone, colors)),
            const SizedBox(width: LayoutConstants.spacingCompact),
            Expanded(
              child: _TitleBlock(title: title, subtitle: subtitle),
            ),
            for (final ActivityDrawerRowAction action in actions)
              _RowActionButton(action: action),
          ],
        ),
      ),
    );
  }
}

class _LeadingBadge extends StatelessWidget {
  const _LeadingBadge({required this.icon, required this.color});

  final IconData icon;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Container(
      width: ActivityDrawerConstants.rowLeadingSize,
      height: ActivityDrawerConstants.rowLeadingSize,
      decoration: BoxDecoration(
        color: color.withValues(
          alpha: ActivityDrawerConstants.rowLeadingTintAlpha,
        ),
        shape: BoxShape.circle,
      ),
      child: Icon(
        icon,
        size: ActivityDrawerConstants.rowLeadingIconSize,
        color: color,
      ),
    );
  }
}

class _TitleBlock extends StatelessWidget {
  const _TitleBlock({required this.title, required this.subtitle});

  final String title;
  final String subtitle;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Text(
          title,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: theme.textTheme.bodyMedium?.copyWith(
            fontWeight: FontWeight.w600,
          ),
        ),
        if (subtitle.isNotEmpty) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingMicro),
          Text(
            subtitle,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
              fontFeatures: const <FontFeature>[
                FontFeature.tabularFigures(),
              ],
            ),
          ),
        ],
      ],
    );
  }
}

class _RowActionButton extends StatelessWidget {
  const _RowActionButton({required this.action});

  final ActivityDrawerRowAction action;

  @override
  Widget build(BuildContext context) {
    return IconButton(
      key: action.key,
      tooltip: action.tooltip,
      onPressed: action.onPressed,
      icon: Icon(action.icon, size: ActivityDrawerConstants.rowActionIconSize),
      color: Theme.of(context).colorScheme.onSurfaceVariant,
      padding: EdgeInsets.zero,
      style: IconButton.styleFrom(
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
      ),
      constraints: const BoxConstraints.tightFor(
        width: ActivityDrawerConstants.rowActionSize,
        height: ActivityDrawerConstants.rowActionSize,
      ),
    );
  }
}

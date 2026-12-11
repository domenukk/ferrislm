import 'package:flutter/material.dart';

import '../../../../core/constants/conversation_dialogs_constants.dart';
import '../../../../core/constants/layout_constants.dart';

/// Section header row with an accent-colored icon and bold label.
class ConversationSectionHeader extends StatelessWidget {
  final String title;
  final IconData icon;
  final Key? sectionKey;

  const ConversationSectionHeader({
    super.key,
    required this.title,
    required this.icon,
    this.sectionKey,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Row(
      key: sectionKey,
      children: <Widget>[
        Icon(
          icon,
          size: ConversationDialogsConstants.detailsSectionIconSize,
          color: theme.colorScheme.primary,
        ),
        const SizedBox(width: ConversationDialogsConstants.detailsHeaderGap),
        Expanded(
          child: Text(
            title,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelMedium?.copyWith(
              fontWeight: FontWeight.bold,
              color: theme.colorScheme.primary,
            ),
          ),
        ),
      ],
    );
  }
}

/// Compact metric card displaying a semantic label and bold value.
class ConversationMetricTile extends StatelessWidget {
  final String label;
  final String value;
  final bool highlight;
  final Key? tileKey;

  const ConversationMetricTile({
    super.key,
    required this.label,
    required this.value,
    this.highlight = false,
    this.tileKey,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Container(
      key: tileKey ??
          Key(ConversationDialogsConstants.detailsMetricTileKey(label)),
      padding: const EdgeInsets.symmetric(
        horizontal: ConversationDialogsConstants.detailsMetricHorizontalPadding,
        vertical: ConversationDialogsConstants.detailsMetricVerticalPadding,
      ),
      decoration: BoxDecoration(
        color: highlight
            ? theme.colorScheme.primaryContainer.withValues(
                alpha: ConversationDialogsConstants.alphaSurfaceMedium,
              )
            : theme.colorScheme.surfaceContainerHighest.withValues(
                alpha: ConversationDialogsConstants.alphaSurfaceFaint,
              ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(
            label,
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
              fontSize: ConversationDialogsConstants.detailsFontSizeTiny,
            ),
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
          ),
          const SizedBox(
            height: ConversationDialogsConstants.detailsMetricValueGap,
          ),
          Text(
            value,
            style: theme.textTheme.bodySmall?.copyWith(
              fontWeight: FontWeight.bold,
              fontSize: ConversationDialogsConstants.detailsFontSizeMetricValue,
              color: highlight
                  ? theme.colorScheme.primary
                  : theme.colorScheme.onSurface,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
          ),
        ],
      ),
    );
  }
}

/// Pill widget for metadata tags such as presets, branches, and message counts.
class ConversationPill extends StatelessWidget {
  final IconData icon;
  final String text;
  final Key? pillKey;

  const ConversationPill({
    super.key,
    required this.icon,
    required this.text,
    this.pillKey,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Container(
      key: pillKey ?? Key(ConversationDialogsConstants.detailsPillKey(text)),
      padding: const EdgeInsets.symmetric(
        horizontal: ConversationDialogsConstants.detailsPillHorizontalPadding,
        vertical: ConversationDialogsConstants.detailsPillVerticalPadding,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHigh.withValues(alpha: 0.65),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            icon,
            size: ConversationDialogsConstants.detailsPillIconSize,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(
            width: ConversationDialogsConstants.detailsWrapRunSpacing,
          ),
          Flexible(
            child: Text(
              text,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: ConversationDialogsConstants.detailsFontSizeCaption,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

/// Colored pill displaying lifecycle status of an agent or run.
class ConversationStatusPill extends StatelessWidget {
  final String status;

  const ConversationStatusPill({
    super.key,
    required this.status,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String normalizedStatus = status.toLowerCase();
    final bool isDone =
        normalizedStatus == ConversationDialogsConstants.statusCompleted ||
            normalizedStatus == ConversationDialogsConstants.statusIdle ||
            normalizedStatus == ConversationDialogsConstants.statusSuccess;
    final Color color =
        isDone ? theme.colorScheme.primary : theme.colorScheme.tertiary;

    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: ConversationDialogsConstants.detailsPillHorizontalPadding,
        vertical: ConversationDialogsConstants.detailsPillVerticalPadding,
      ),
      decoration: BoxDecoration(
        color: color.withValues(
          alpha: ConversationDialogsConstants.alphaStatusFill,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Text(
        status,
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        style: TextStyle(
          fontSize: ConversationDialogsConstants.detailsFontSizeTiny,
          fontWeight: FontWeight.bold,
          color: color,
        ),
      ),
    );
  }
}

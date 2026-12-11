import 'package:flutter/material.dart';

import '../../../../core/constants/conversation_rail_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/notifications/modal_gate.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../models/conversation_item.dart';

/// Bottom footer for the [ConversationRail], presenting archive filter toggles and bulk delete actions.
class ConversationRailFooter extends StatelessWidget {
  final bool effectiveCompact;
  final int archivedCount;
  final bool showArchived;
  final ValueChanged<bool> onToggleArchived;
  final VoidCallback onBulkDelete;

  const ConversationRailFooter({
    super.key,
    required this.effectiveCompact,
    required this.archivedCount,
    required this.showArchived,
    required this.onToggleArchived,
    required this.onBulkDelete,
  });

  static Future<void> showConfirmDeleteConversationDialog(
    BuildContext context, {
    String? title,
    required VoidCallback onConfirm,
  }) {
    return ModalGate.show<void>(
      context: context,
      builder: (BuildContext ctx) => AlertDialog(
        key: const Key(ConversationRailConstants.deleteConfirmDialogKey),
        title: const Text(ConversationRailConstants.deleteConversationTitle),
        content: Text(
          ConversationRailConstants.deleteConversationNamedWarning(title ?? ''),
        ),
        actions: <Widget>[
          TextButton(
            onPressed: () => Navigator.of(ctx).pop(),
            child: const Text(StringConstants.cancel),
          ),
          FilledButton(
            key: const Key(ConversationRailConstants.deleteConfirmButtonKey),
            onPressed: () {
              Navigator.of(ctx).pop();
              onConfirm();
            },
            child: const Text(StringConstants.deleteConversation),
          ),
        ],
      ),
    );
  }

  static Future<void> showConfirmBulkDeleteDialog(
    BuildContext context, {
    required VoidCallback onConfirm,
  }) {
    return ModalGate.show<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text(StringConstants.confirmTitle),
        content: const Text(StringConstants.bulkDeleteWarning),
        actions: <Widget>[
          TextButton(
            onPressed: () => Navigator.of(ctx).pop(),
            child: const Text(StringConstants.cancel),
          ),
          FilledButton(
            onPressed: () {
              Navigator.of(ctx).pop();
              onConfirm();
            },
            child: const Text(StringConstants.confirm),
          ),
        ],
      ),
    );
  }

  Widget _buildCompactRow(ThemeData theme) {
    final Color archivedColor = showArchived
        ? ThemeConstants.primarySeedColor
        : theme.colorScheme.onSurfaceVariant;
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceEvenly,
      children: <Widget>[
        if (archivedCount > 0 || showArchived)
          IconButton(
            key: const Key(ConversationRailConstants.toggleArchivedButtonKey),
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.archiveBox,
              fallbackIcon:
                  showArchived ? Icons.inbox_outlined : Icons.archive_outlined,
              size: LayoutConstants.iconSizeSmall,
              color: archivedColor,
              isHighlighted: showArchived,
            ),
            tooltip: showArchived
                ? ConversationOverviewConstants.backToActive
                : '${ConversationOverviewConstants.archivedPrefix}$archivedCount)',
            onPressed: () => onToggleArchived(!showArchived),
          ),
        IconButton(
          key: const Key(ConversationRailConstants.bulkDeleteButtonKey),
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.trashBin,
            fallbackIcon: Icons.delete_sweep_outlined,
            size: LayoutConstants.iconSizeSmall,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          tooltip: StringConstants.bulkDelete,
          onPressed: onBulkDelete,
        ),
      ],
    );
  }

  Widget _buildExpandedRow(ThemeData theme) {
    final Color archivedColor = showArchived
        ? ThemeConstants.primarySeedColor
        : theme.colorScheme.onSurfaceVariant;
    return Row(
      children: <Widget>[
        if (archivedCount > 0 || showArchived)
          Expanded(
            child: TextButton.icon(
              key: const Key(ConversationRailConstants.toggleArchivedButtonKey),
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.archiveBox,
                fallbackIcon: showArchived
                    ? Icons.inbox_outlined
                    : Icons.archive_outlined,
                size: LayoutConstants.iconSizeSmall,
                color: archivedColor,
                isHighlighted: showArchived,
              ),
              label: Text(
                showArchived
                    ? ConversationOverviewConstants.backToActive
                    : '${ConversationOverviewConstants.archivedPrefix}$archivedCount)',
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelMedium?.copyWith(
                  color: archivedColor,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
              onPressed: () => onToggleArchived(!showArchived),
            ),
          ),
        Expanded(
          child: TextButton.icon(
            key: const Key(ConversationRailConstants.bulkDeleteButtonKey),
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.trashBin,
              fallbackIcon: Icons.delete_sweep_outlined,
              size: LayoutConstants.iconSizeSmall,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            label: Text(
              StringConstants.bulkDelete,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelMedium?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            style: TextButton.styleFrom(
              alignment: Alignment.center,
              padding: const EdgeInsets.symmetric(
                vertical: LayoutConstants.spacingSmall,
              ),
            ),
            onPressed: onBulkDelete,
          ),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);

    return Padding(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall,
      ),
      child:
          effectiveCompact ? _buildCompactRow(theme) : _buildExpandedRow(theme),
    );
  }
}

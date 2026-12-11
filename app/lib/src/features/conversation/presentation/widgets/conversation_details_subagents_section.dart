import 'package:flutter/material.dart';

import '../../../../core/constants/conversation_dialogs_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../models/conversation_item.dart';
import 'conversation_details_widgets.dart';

/// Subagents section displaying spawned child agents, models, token counts, and status pills.
class ConversationDetailsSubagentsSection extends StatelessWidget {
  final List<ConversationSubagentDetailModel> subagents;

  const ConversationDetailsSubagentsSection({
    super.key,
    required this.subagents,
  });

  String _resolveSubagentKey(
    ConversationSubagentDetailModel sub,
    int index,
    Set<String> seenKeys,
  ) {
    final String baseKey =
        ConversationDialogsConstants.detailsSubagentTileKey(sub.role);
    if (seenKeys.add(baseKey)) {
      return baseKey;
    }
    final String suffix = sub.runId.isNotEmpty ? sub.runId : '$index';
    final String candidate = '${baseKey}_$suffix';
    if (seenKeys.add(candidate)) {
      return candidate;
    }
    return '${candidate}_$index';
  }

  Widget _buildSubagentTile(
    ThemeData theme,
    ConversationSubagentDetailModel sub,
    String tileKey,
  ) {
    return Container(
      key: Key(tileKey),
      margin: const EdgeInsets.only(
        bottom: ConversationDialogsConstants.detailsHeaderGap,
      ),
      padding: const EdgeInsets.symmetric(
        horizontal:
            ConversationDialogsConstants.detailsSubagentHorizontalPadding,
        vertical: ConversationDialogsConstants.detailsSubagentVerticalPadding,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: ConversationDialogsConstants.alphaSurfaceSubtle,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        border: Border.all(
          color: theme.colorScheme.outlineVariant.withValues(
            alpha: ConversationDialogsConstants.alphaSurfaceMedium,
          ),
        ),
      ),
      child: Row(
        children: <Widget>[
          Icon(
            Icons.account_tree_outlined,
            size: ConversationDialogsConstants.detailsSubagentIconSize,
            color: theme.colorScheme.primary,
          ),
          const SizedBox(
            width: ConversationDialogsConstants.detailsRowSpacing,
          ),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text(
                  sub.role,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.bodySmall?.copyWith(
                    fontWeight: FontWeight.bold,
                  ),
                ),
                if (sub.model.isNotEmpty)
                  Text(
                    sub.model,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                      fontSize:
                          ConversationDialogsConstants.detailsFontSizeCaption,
                    ),
                  ),
              ],
            ),
          ),
          const SizedBox(
            width: ConversationDialogsConstants.detailsRowSpacing,
          ),
          Text(
            ConversationDialogsConstants.formatTokens(
              sub.tokensGenerated,
            ),
            style: theme.textTheme.labelSmall?.copyWith(
              fontWeight: FontWeight.w600,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
          const SizedBox(
            width: ConversationDialogsConstants.detailsRowSpacing,
          ),
          ConversationStatusPill(status: sub.status),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final Set<String> seenKeys = <String>{};
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        ConversationSectionHeader(
          title:
              '${StudioAndAttachmentStrings.subagentsSectionTitle} (${subagents.length})',
          icon: Icons.smart_toy_outlined,
          sectionKey: const Key(
            ConversationDialogsConstants.detailsSubagentsSectionKey,
          ),
        ),
        const SizedBox(height: ConversationDialogsConstants.detailsHeaderGap),
        if (subagents.isEmpty)
          Padding(
            padding: const EdgeInsets.symmetric(
              vertical: ConversationDialogsConstants.detailsWrapRunSpacing,
            ),
            child: Text(
              StudioAndAttachmentStrings.noSubagentsRecorded,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          )
        else ...<Widget>[
          for (int i = 0; i < subagents.length; i++)
            _buildSubagentTile(
              theme,
              subagents[i],
              _resolveSubagentKey(subagents[i], i, seenKeys),
            ),
        ],
      ],
    );
  }
}

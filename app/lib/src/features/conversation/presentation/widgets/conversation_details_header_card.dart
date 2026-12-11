import 'package:flutter/material.dart';

import '../../../../core/constants/conversation_dialogs_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../models/conversation_item.dart';
import 'conversation_details_widgets.dart';

/// Top metadata card displaying conversation title, active preset, branch, and message count.
class ConversationDetailsHeaderCard extends StatelessWidget {
  final ConversationDetailsModel details;

  const ConversationDetailsHeaderCard({
    super.key,
    required this.details,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Container(
      key: const Key(ConversationDialogsConstants.detailsHeaderCardKey),
      padding: const EdgeInsets.all(
        ConversationDialogsConstants.detailsHeaderCardPadding,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: ConversationDialogsConstants.alphaSurfaceMedium,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(
            details.title,
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.bodyMedium?.copyWith(
              fontWeight: FontWeight.bold,
            ),
          ),
          const SizedBox(
            height: ConversationDialogsConstants.detailsHeaderGap,
          ),
          LayoutBuilder(
            builder: (BuildContext context, BoxConstraints constraints) {
              final double maxPillWidth =
                  constraints.maxWidth > 0 ? constraints.maxWidth : 240.0;
              final List<Widget> pills = <Widget>[
                ConstrainedBox(
                  constraints: BoxConstraints(maxWidth: maxPillWidth),
                  child: ConversationPill(
                    icon: Icons.tune_rounded,
                    text: ConversationDialogsConstants.formatPresetPill(
                      details.preset,
                    ),
                  ),
                ),
                ConstrainedBox(
                  constraints: BoxConstraints(maxWidth: maxPillWidth),
                  child: ConversationPill(
                    icon: Icons.call_split_rounded,
                    text: ConversationDialogsConstants.formatBranchPill(
                      details.activeBranch,
                    ),
                  ),
                ),
                ConstrainedBox(
                  constraints: BoxConstraints(maxWidth: maxPillWidth),
                  child: ConversationPill(
                    icon: Icons.chat_bubble_outline_rounded,
                    text: ConversationDialogsConstants.formatMessagesPill(
                      details.messageCount,
                    ),
                  ),
                ),
              ];
              return FittedBox(
                fit: BoxFit.scaleDown,
                alignment: Alignment.centerLeft,
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    for (int i = 0; i < pills.length; i++) ...<Widget>[
                      if (i > 0)
                        const SizedBox(
                          width: ConversationDialogsConstants.detailsHeaderGap,
                        ),
                      pills[i],
                    ],
                  ],
                ),
              );
            },
          ),
        ],
      ),
    );
  }
}

import 'package:flutter/material.dart';

import '../../../../core/constants/conversation_dialogs_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../models/conversation_item.dart';
import 'conversation_details_widgets.dart';

/// Tokens spent accounting section showing Prompt, Completion, and Total tokens.
class ConversationDetailsTokenSection extends StatelessWidget {
  final ConversationDetailsModel details;

  const ConversationDetailsTokenSection({
    super.key,
    required this.details,
  });

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        const ConversationSectionHeader(
          title: StudioAndAttachmentStrings.tokensSpentTitle,
          icon: Icons.data_usage_rounded,
          sectionKey: Key(
            ConversationDialogsConstants.detailsTokensSectionKey,
          ),
        ),
        const SizedBox(height: ConversationDialogsConstants.detailsHeaderGap),
        Row(
          children: <Widget>[
            Expanded(
              child: ConversationMetricTile(
                label: ConversationDialogsConstants.promptMetricLabel,
                value: ConversationDialogsConstants.formatTokens(
                  details.promptTokens,
                ),
              ),
            ),
            const SizedBox(
              width: ConversationDialogsConstants.detailsRowSpacing,
            ),
            Expanded(
              child: ConversationMetricTile(
                label: ConversationDialogsConstants.completionMetricLabel,
                value: ConversationDialogsConstants.formatTokens(
                  details.completionTokens,
                ),
              ),
            ),
            const SizedBox(
              width: ConversationDialogsConstants.detailsRowSpacing,
            ),
            Expanded(
              child: ConversationMetricTile(
                label: ConversationDialogsConstants.totalMetricLabel,
                value: ConversationDialogsConstants.formatTokens(
                  details.totalTokens,
                ),
                highlight: true,
              ),
            ),
          ],
        ),
      ],
    );
  }
}

/// Performance telemetry section showing throughput, TTFT, duration, and tool calls.
class ConversationDetailsPerformanceSection extends StatelessWidget {
  final ConversationDetailsModel details;
  final bool isCompact;

  const ConversationDetailsPerformanceSection({
    super.key,
    required this.details,
    required this.isCompact,
  });

  @override
  Widget build(BuildContext context) {
    final Widget throughputTile = Expanded(
      child: ConversationMetricTile(
        label: ConversationDialogsConstants.throughputMetricLabel,
        value: ConversationDialogsConstants.formatThroughput(
          details.tokensPerSecond,
        ),
      ),
    );
    final Widget ttftTile = Expanded(
      child: ConversationMetricTile(
        label: ConversationDialogsConstants.ttftMetricLabel,
        value: ConversationDialogsConstants.formatLatencyMs(
          details.ttftMs,
        ),
      ),
    );
    final Widget durationTile = Expanded(
      child: ConversationMetricTile(
        label: ConversationDialogsConstants.durationMetricLabel,
        value: ConversationDialogsConstants.formatDurationSeconds(
          details.durationMs,
        ),
      ),
    );
    final Widget toolCallsTile = Expanded(
      child: ConversationMetricTile(
        label: StudioAndAttachmentStrings.toolInvocationsLabel,
        value: '${details.toolCalls}',
      ),
    );
    const Widget gap = SizedBox(
      width: ConversationDialogsConstants.detailsRowSpacing,
    );

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        const ConversationSectionHeader(
          title: StudioAndAttachmentStrings.inferenceAndLatencyTitle,
          icon: Icons.speed_rounded,
          sectionKey: Key(
            ConversationDialogsConstants.detailsPerformanceSectionKey,
          ),
        ),
        const SizedBox(height: ConversationDialogsConstants.detailsHeaderGap),
        if (isCompact) ...<Widget>[
          Row(children: <Widget>[throughputTile, gap, ttftTile]),
          const SizedBox(
            height: ConversationDialogsConstants.detailsRowSpacing,
          ),
          Row(children: <Widget>[durationTile, gap, toolCallsTile]),
        ] else
          Row(
            children: <Widget>[
              throughputTile,
              gap,
              ttftTile,
              gap,
              durationTile,
              gap,
              toolCallsTile,
            ],
          ),
      ],
    );
  }
}

/// Read state and unread turns tracking section.
class ConversationDetailsReadStateSection extends StatelessWidget {
  final ConversationDetailsModel details;

  const ConversationDetailsReadStateSection({
    super.key,
    required this.details,
  });

  @override
  Widget build(BuildContext context) {
    final String? lastReadMsgId = details.lastReadMessageId;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        const ConversationSectionHeader(
          title: StudioAndAttachmentStrings.readStateTrackingTitle,
          icon: Icons.mark_chat_read_outlined,
          sectionKey: Key(
            ConversationDialogsConstants.detailsReadStateSectionKey,
          ),
        ),
        const SizedBox(height: ConversationDialogsConstants.detailsHeaderGap),
        Row(
          children: <Widget>[
            Expanded(
              child: ConversationMetricTile(
                label: StudioAndAttachmentStrings.lastReadMessageLabel,
                value: lastReadMsgId != null && lastReadMsgId.isNotEmpty
                    ? lastReadMsgId
                    : StudioAndAttachmentStrings.noneRecordedLabel,
              ),
            ),
            const SizedBox(
              width: ConversationDialogsConstants.detailsRowSpacing,
            ),
            Expanded(
              child: ConversationMetricTile(
                label: StudioAndAttachmentStrings.unreadTurnsLabel,
                value: '${details.unreadTurnCount}',
                highlight: details.unreadTurnCount > 0,
              ),
            ),
          ],
        ),
      ],
    );
  }
}

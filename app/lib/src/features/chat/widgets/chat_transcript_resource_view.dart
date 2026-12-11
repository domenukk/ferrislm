import 'package:flutter/material.dart';

import 'resource_navigation_controller.dart';

/// Tool invocation group card inside [ChatTranscriptView] (`L94.C.1`).
class ToolInvocationGroupCard extends StatelessWidget {
  final String callId;
  final String toolName;
  final bool isFocused;

  const ToolInvocationGroupCard({
    super.key,
    required this.callId,
    required this.toolName,
    this.isFocused = false,
  });

  @override
  Widget build(BuildContext context) {
    return Card(
      key: Key('tool_invocation_group_card_$callId'),
      child: Padding(
        padding: const EdgeInsets.all(8),
        child: Text(
          isFocused
              ? 'Focused Tool: $toolName ($callId)'
              : 'Tool: $toolName ($callId)',
        ),
      ),
    );
  }
}

/// Chat transcript surface supporting scroll-to-[ToolInvocationGroupCard] on [ResourceLinkKind.toolCall] (`L94.C.1`).
class ChatTranscriptView extends StatelessWidget {
  final ResourceNavigationController controller;
  final List<Widget> pills;
  final List<ToolInvocationGroupCard> toolCards;

  const ChatTranscriptView({
    super.key,
    required this.controller,
    required this.pills,
    required this.toolCards,
  });

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: controller,
      builder: (BuildContext context, _) {
        return Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Wrap(spacing: 8, runSpacing: 6, children: pills),
            const SizedBox(height: 8),
            for (final ToolInvocationGroupCard card in toolCards)
              ToolInvocationGroupCard(
                callId: card.callId,
                toolName: card.toolName,
                isFocused: controller.focusedToolCallId == card.callId,
              ),
          ],
        );
      },
    );
  }
}

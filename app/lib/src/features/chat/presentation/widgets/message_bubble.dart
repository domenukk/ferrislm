import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../composer/providers/composer_provider.dart';
import '../../models/chat_message.dart';
import '../../widgets/resource_pill.dart';
import '../message_bubble.dart';
import 'message_model_badge.dart';

export '../../widgets/resource_pill.dart' show ResourcePill, WireResourceLink;
export '../message_bubble.dart';
export 'message_model_badge.dart' show MessageModelBadge;
export 'swipe_to_reply_wrapper.dart'
    show
        SelectableRegionSwipeGuardExtension,
        SwipeToReplyWrapper,
        SwipeToReplyWrapperState;

/// Helper builder for [MessageBubble] model binding badge and [ResourcePill] strip (`L102.G.1`).
class MessageBubbleHeaderAndResourceStrip extends ConsumerWidget {
  final ChatMessage message;
  final ResourceNavigationController? navigationController;

  const MessageBubbleHeaderAndResourceStrip({
    super.key,
    required this.message,
    this.navigationController,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final binding = message.effectiveModelBinding;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (binding != null) MessageModelBadge(binding: binding),
        if (message.resourceLinks.isNotEmpty)
          Wrap(
            spacing: 6.0,
            runSpacing: 6.0,
            children: <Widget>[
              for (final WireResourceLink link in message.resourceLinks)
                ResourcePill(
                  link: link,
                  navigationController: navigationController,
                  onAttachFileToComposer: (String token) {
                    final composer = ref.read(composerProvider);
                    final String next = composer.text.trim().isEmpty
                        ? '$token '
                        : '${composer.text} $token ';
                    ref.read(composerProvider.notifier).updateText(next);
                  },
                ),
            ],
          ),
      ],
    );
  }
}

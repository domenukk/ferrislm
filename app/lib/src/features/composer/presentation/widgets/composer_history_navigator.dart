import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../chat/providers/chat_provider.dart';
import '../../domain/prompt_history_controller.dart';
import '../../providers/composer_provider.dart';
import '../prompt_history_sheet.dart';

/// Helper coordinating conversation prompt sync, vertical swipe history navigation, and prompt history sheets.
final class ComposerHistoryNavigator {
  const ComposerHistoryNavigator({
    required this.ref,
    required this.controller,
    required this.historyController,
    required this.onLeadingActionsCollapsedChanged,
    required this.onSend,
  });

  final WidgetRef ref;
  final TextEditingController controller;
  final PromptHistoryController historyController;
  final ValueChanged<bool> onLeadingActionsCollapsedChanged;
  final VoidCallback onSend;

  void syncConversationPromptsIfNeeded() {
    if (historyController.entries.isNotEmpty ||
        ref.read(composerProvider).historyEntries.isNotEmpty) {
      return;
    }
    try {
      for (final msg in ref.read(chatProvider).messages) {
        if (msg.isUser && msg.content.trim().isNotEmpty) {
          final text = msg.content.trim();
          historyController.recordSubmission(text);
          ref.read(composerProvider.notifier).recordSubmission(text);
        }
      }
    } catch (err, stack) {
      debugPrint('Failed to sync conversation prompts: $err\n$stack');
    }
  }

  void scrollBacklog(bool up) {
    syncConversationPromptsIfNeeded();
    final notifier = ref.read(composerProvider.notifier);
    final String? rotatedVisible = up
        ? notifier.scrollBacklogUp(controller.text)
        : notifier.scrollBacklogDown(controller.text);
    if (rotatedVisible != null) {
      onLeadingActionsCollapsedChanged(rotatedVisible.isNotEmpty);
      controller.value = TextEditingValue(
        text: rotatedVisible,
        selection: TextSelection.collapsed(offset: rotatedVisible.length),
      );
      return;
    }
    final String? fallbackHistory = up
        ? historyController.navigateUp(
            controller.text,
            isAtFirstLine: true,
          )
        : historyController.navigateDown(
            controller.text,
            isAtLastLine: true,
          );
    if (fallbackHistory != null) {
      final String visible = notifier.replaceDraftFromSnapshot(fallbackHistory);
      onLeadingActionsCollapsedChanged(visible.isNotEmpty);
      controller.value = TextEditingValue(
        text: visible,
        selection: TextSelection.collapsed(offset: visible.length),
      );
    }
  }

  void handleComposerVerticalSwipe(double deltaDy) {
    syncConversationPromptsIfNeeded();
    final composer = ref.read(composerProvider);
    final isBrowsing =
        historyController.cursor < historyController.entries.length ||
            (composer.historyEntries.isNotEmpty &&
                composer.historyCursor < composer.historyEntries.length);
    if (deltaDy < 0) {
      scrollBacklog(true);
    } else if (deltaDy > 0) {
      scrollBacklog(!isBrowsing);
    }
  }

  void openPromptHistory(BuildContext context) {
    syncConversationPromptsIfNeeded();
    PromptHistorySheet.show(
      context,
      controller: historyController,
      onInsertPrompt: (prompt) {
        controller.value = TextEditingValue(
          text: prompt,
          selection: TextSelection.collapsed(offset: prompt.length),
        );
        historyController.onUserEdit(prompt);
        ref.read(composerProvider.notifier).updateText(prompt);
      },
      onSendPrompt: (prompt) {
        controller.value = TextEditingValue(
          text: prompt,
          selection: TextSelection.collapsed(offset: prompt.length),
        );
        historyController.onUserEdit(prompt);
        ref.read(composerProvider.notifier).updateText(prompt);
        onSend();
      },
    );
  }
}

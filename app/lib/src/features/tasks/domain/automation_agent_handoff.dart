import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/router/app_router.dart';
import '../../composer/providers/composer_provider.dart';
import '../../project/domain/attach_file_to_chat.dart';
import '../../project/models/project_workspace.dart';

/// Centralized prompts and handoff helper that routes automation creation
/// straight to the conversational agent in Chat instead of manual cron forms.
abstract final class AutomationAgentHandoff {
  /// Default prompt seeded when creating a brand-new automation from Agents & Tasks.
  static const String genericAutomationPrompt =
      'Help me create a recurring automation. Ask me what it should do and when it should run.';

  /// Builds the composer prompt when automating an existing workspace script.
  static String scriptAutomationPrompt(String relPath) =>
      'Set up an automation for $relPath. Ask me when it should run and what it should handle.';

  /// Attaches [scriptItem] when supplied, seeds a clear automation prompt in the
  /// composer, and switches to the Chat surface so the agent handles script setup
  /// and scheduling end to end.
  static void openInChat({
    required BuildContext context,
    required WidgetRef ref,
    ProjectFileItem? scriptItem,
    String? scriptPath,
  }) {
    if (scriptItem != null) {
      attachWorkspaceFileToChat(
        context: context,
        ref: ref,
        item: scriptItem,
        showSnackBar: false,
      );
    }
    final String resolvedPath = (scriptItem?.path ?? scriptPath ?? '').trim();
    final String prompt = resolvedPath.isNotEmpty
        ? scriptAutomationPrompt(resolvedPath)
        : genericAutomationPrompt;
    ref.read(composerProvider.notifier).updateText(prompt);
    ref.read(routerProvider.notifier).openChat();
  }
}

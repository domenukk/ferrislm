import 'dart:async';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/notifications/notification_coordinator.dart';
import '../../models/chat_state.dart';

/// Helper to format and copy/share the conversation trajectory to the clipboard
/// and system share sheet.
abstract final class ChatTrajectoryShareHelper {
  static Future<void> shareTrajectory(
    BuildContext context,
    ChatState chat,
  ) async {
    final StringBuffer buffer = StringBuffer();
    buffer.writeln('# ${chat.conversationTitle}');
    buffer.writeln();
    for (final msg in chat.messages) {
      final String heading = msg.role.isUser
          ? StudioAndAttachmentStrings.trajectoryShareUserHeading
          : StudioAndAttachmentStrings.trajectoryShareAssistantHeading;
      buffer.writeln(heading);
      if (!msg.reasoning.isEmpty) {
        buffer.writeln(
          '${StudioAndAttachmentStrings.trajectoryShareThinkingHeading}${msg.reasoning.text.trim()}',
        );
        buffer.writeln();
      }
      for (final tool in msg.tools) {
        buffer.writeln(
          '${StudioAndAttachmentStrings.trajectoryShareToolHeading} (${tool.name}):** `${tool.rawArgs}`',
        );
        if (tool.resultPreview != null && tool.resultPreview!.isNotEmpty) {
          buffer.writeln('  Result: `${tool.resultPreview}`');
        }
      }
      if (msg.content.trim().isNotEmpty) {
        buffer.writeln(msg.content.trim());
      }
      buffer.writeln();
    }
    final String payload = buffer.toString().trim();
    await Clipboard.setData(ClipboardData(text: payload));
    if (context.mounted) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: const Text(
              StudioAndAttachmentStrings.sharedTrajectoryConfirmation),
          duration: ThemeConstants.animationFast * 8,
        ),
        dedupKey: 'clipboard.share_trajectory',
      );
    }
    try {
      const MethodChannel channel =
          MethodChannel(StudioAndAttachmentStrings.serviceChannelName);
      await channel.invokeMethod<bool>(
        StudioAndAttachmentStrings.serviceShareTextMethod,
        <String, dynamic>{
          StudioAndAttachmentStrings.serviceShareTextArgText: payload,
          StudioAndAttachmentStrings.serviceShareTextArgTitle:
              chat.conversationTitle,
        },
      );
    } on Object catch (err, st) {
      debugPrint('Native trajectory share fallback to clipboard: $err\n$st');
    }
  }
}

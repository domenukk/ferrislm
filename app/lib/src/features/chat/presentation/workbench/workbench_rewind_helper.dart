import 'package:flutter/material.dart';

import '../../../../core/notifications/modal_gate.dart';
import '../../../composer/presentation/widgets/attachment_dialog_helpers.dart';
import '../../../timeline/rewind_confirm_dialog.dart';
import '../../../timeline/timeline_models.dart';
import '../../models/chat_state.dart';
import 'workbench_drawer_modes.dart';

/// Shows [RewindConfirmDialog] previewing restored files and returns the chosen [RewindMode].
Future<RewindMode?> showWorkbenchRewindDialog(
  BuildContext context,
  ChatState chat,
) {
  final changes = resolveWorkbenchSessionChangeSets(chat);
  final plan = RewindPlan(
    mode: RewindMode.restoreAndContinue,
    filesRestored: changes
        .map(
          (c) => FileChange(
            path: c.filePath,
            changeType: FileChangeType.modified,
          ),
        )
        .toList(growable: false),
    irreversible: const <SideEffectRecord>[],
  );
  bool completed = false;
  return ModalGate.show<RewindMode>(
    context: context,
    builder: (_) => ModalGateDisposeGuard(
      isCompleted: () => completed,
      child: RewindConfirmDialog(
        plan: plan,
        conversationId: chat.conversationId ?? 'default',
        branchId: 'main',
        turnId: chat.messages.isNotEmpty ? chat.messages.last.id : 'turn_1',
      ),
    ),
  ).whenComplete(() {
    completed = true;
  });
}

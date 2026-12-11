import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../swarm/swarm_models.dart';
import '../../../timeline/timeline_models.dart';
import '../../models/chat_state.dart';
import '../../providers/chat_provider.dart';
import '../../providers/runs_provider.dart';
import '../chat_mounted_workbench_section.dart';

const String _kSlashUndo = '/undo';
const String _kSlashRedo = '/redo';
const String _kSlashRewindOnePrefix = '/rewind 1 ';

/// Keyboard shortcuts and navigation coordinator for the mounted workbench drawer,
/// subagent focus hierarchy, and turn undo/redo operations.
class ChatWorkbenchKeyHandler {
  DateTime? _lastEscapeKeyPressAt;
  bool _ctrlXLeaderArmed = false;

  void reset() {
    _lastEscapeKeyPressAt = null;
    _ctrlXLeaderArmed = false;
  }

  KeyEventResult handleKeyEvent({
    required FocusNode node,
    required KeyEvent event,
    required BuildContext context,
    required WidgetRef ref,
    required ChatState chat,
    required RunsState runsState,
    required WorkbenchDrawerMode currentDrawerMode,
    required ValueChanged<WorkbenchDrawerMode> onDrawerModeChanged,
    required VoidCallback onUndoTurn,
    required VoidCallback onRedoTurn,
    required void Function(
            SubagentNavigationDirection direction, List<RunNodeModel> children)
        onNavigateSubagents,
    required Future<void> Function() onOpenRewindConfirm,
  }) {
    if (event is! KeyDownEvent) return KeyEventResult.ignored;
    final bool isCtrl = HardwareKeyboard.instance.isControlPressed;
    final LogicalKeyboardKey key = event.logicalKey;

    if (key == LogicalKeyboardKey.escape) {
      final DateTime now = DateTime.now();
      if (_lastEscapeKeyPressAt != null &&
          now.difference(_lastEscapeKeyPressAt!).inMilliseconds < 400) {
        _lastEscapeKeyPressAt = null;
        onOpenRewindConfirm();
        return KeyEventResult.handled;
      }
      _lastEscapeKeyPressAt = now;
      return KeyEventResult.ignored;
    }

    if (isCtrl && key == LogicalKeyboardKey.keyT) {
      onDrawerModeChanged(
        currentDrawerMode == WorkbenchDrawerMode.todoChecklist
            ? WorkbenchDrawerMode.closed
            : WorkbenchDrawerMode.todoChecklist,
      );
      return KeyEventResult.handled;
    }

    if (isCtrl && key == LogicalKeyboardKey.keyX) {
      _ctrlXLeaderArmed = true;
      return KeyEventResult.handled;
    }

    if (_ctrlXLeaderArmed) {
      _ctrlXLeaderArmed = false;
      final List<RunNodeModel> subagents =
          resolveWorkbenchSubagentNodes(runsState, chat);

      if (key == LogicalKeyboardKey.keyU) {
        onUndoTurn();
        return KeyEventResult.handled;
      }
      if (key == LogicalKeyboardKey.keyR) {
        onRedoTurn();
        return KeyEventResult.handled;
      }
      if (key == LogicalKeyboardKey.arrowDown) {
        onNavigateSubagents(SubagentNavigationDirection.enterChild, subagents);
        return KeyEventResult.handled;
      }
      if (key == LogicalKeyboardKey.arrowLeft) {
        onNavigateSubagents(
            SubagentNavigationDirection.previousSibling, subagents);
        return KeyEventResult.handled;
      }
      if (key == LogicalKeyboardKey.arrowRight) {
        onNavigateSubagents(SubagentNavigationDirection.nextSibling, subagents);
        return KeyEventResult.handled;
      }
      if (key == LogicalKeyboardKey.arrowUp) {
        onNavigateSubagents(
            SubagentNavigationDirection.returnToParent, subagents);
        return KeyEventResult.handled;
      }
      if (key == LogicalKeyboardKey.keyG) {
        onDrawerModeChanged(WorkbenchDrawerMode.timelineHistory);
        return KeyEventResult.handled;
      }
    }

    return KeyEventResult.ignored;
  }

  static void navigateSubagents({
    required SubagentNavigationDirection direction,
    required List<RunNodeModel> children,
    required WorkbenchDrawerMode currentDrawerMode,
    required int currentFocusedIndex,
    required void Function(WorkbenchDrawerMode mode, int focusedIndex) onUpdate,
  }) {
    switch (direction) {
      case SubagentNavigationDirection.enterChild:
        onUpdate(WorkbenchDrawerMode.subagentFocus, 0);
      case SubagentNavigationDirection.previousSibling:
        if (currentDrawerMode == WorkbenchDrawerMode.subagentFocus &&
            children.isNotEmpty) {
          final int nextIdx =
              (currentFocusedIndex - 1 + children.length) % children.length;
          onUpdate(currentDrawerMode, nextIdx);
        }
      case SubagentNavigationDirection.nextSibling:
        if (currentDrawerMode == WorkbenchDrawerMode.subagentFocus &&
            children.isNotEmpty) {
          final int nextIdx = (currentFocusedIndex + 1) % children.length;
          onUpdate(currentDrawerMode, nextIdx);
        }
      case SubagentNavigationDirection.returnToParent:
        onUpdate(WorkbenchDrawerMode.closed, 0);
    }
  }

  static Future<void> triggerUndoTurn(
      WidgetRef ref, String? conversationId) async {
    await ref
        .read(chatProvider.notifier)
        .executeSlashCommandGuarded(_kSlashUndo, targetConvId: conversationId);
  }

  static Future<void> triggerRedoTurn(
      WidgetRef ref, String? conversationId) async {
    await ref
        .read(chatProvider.notifier)
        .executeSlashCommandGuarded(_kSlashRedo, targetConvId: conversationId);
  }

  static Future<void> openRewindConfirmDialog({
    required BuildContext context,
    required WidgetRef ref,
    required ChatState chat,
  }) async {
    final RewindMode? selectedMode =
        await ChatMountedWorkbenchSection.showWorkbenchRewindDialog(
      context,
      chat,
    );
    if (selectedMode != null && context.mounted) {
      await ref.read(chatProvider.notifier).executeSlashCommandGuarded(
            '$_kSlashRewindOnePrefix${selectedMode.slashToken}',
            targetConvId: chat.conversationId,
          );
    }
  }
}

import 'package:flutter/foundation.dart';

/// Result of navigating prompt history or backlog stack.
@immutable
class PromptHistoryNavigationResult {
  final int cursor;
  final String savedDraft;
  final String targetText;

  const PromptHistoryNavigationResult({
    required this.cursor,
    required this.savedDraft,
    required this.targetText,
  });
}

/// Helper managing prompt history navigation (up/down) and prompt backlog stack rotation.
abstract final class ComposerPromptHistory {
  const ComposerPromptHistory._();

  /// Records a submitted prompt into [entries] without consecutive duplicate entries.
  static List<String> recordSubmission({
    required List<String> entries,
    required String submittedText,
  }) {
    final trimmed = submittedText.trim();
    if (trimmed.isEmpty) return entries;
    final updated = List<String>.from(entries);
    if (updated.isEmpty || updated.last != trimmed) {
      updated.add(trimmed);
    }
    return updated;
  }

  /// Traverses prompt history upwards (older), preserving the active draft when leaving the bottom.
  static PromptHistoryNavigationResult? navigateUp({
    required List<String> entries,
    required int cursor,
    required String savedDraft,
    required String currentText,
  }) {
    if (entries.isEmpty || cursor <= 0) {
      return null;
    }
    var draftToSave = savedDraft;
    if (cursor == entries.length) {
      draftToSave = currentText;
    }
    final nextCursor = cursor - 1;
    final target = entries[nextCursor];
    return PromptHistoryNavigationResult(
      cursor: nextCursor,
      savedDraft: draftToSave,
      targetText: target,
    );
  }

  /// Traverses prompt history downwards (newer), restoring [savedDraft] when returning to the bottom.
  static PromptHistoryNavigationResult? navigateDown({
    required List<String> entries,
    required int cursor,
    required String savedDraft,
  }) {
    if (cursor >= entries.length) {
      return null;
    }
    final nextCursor = cursor + 1;
    final String target;
    if (nextCursor == entries.length) {
      target = savedDraft;
    } else {
      target = entries[nextCursor];
    }
    return PromptHistoryNavigationResult(
      cursor: nextCursor,
      savedDraft: savedDraft,
      targetText: target,
    );
  }

  /// Updates backlog when moving an external prompt into the composer input.
  static List<String> movePromptToInput({
    required List<String> backlog,
    required String currentText,
    required String promptText,
  }) {
    final existingTrimmed = currentText.trim();
    final incomingTrimmed = promptText.trim();
    final updated = List<String>.from(backlog);
    if (existingTrimmed.isNotEmpty && existingTrimmed != incomingTrimmed) {
      updated.remove(currentText);
      updated.insert(0, currentText);
    }
    updated.remove(promptText);
    return updated;
  }

  /// Rotates the prompt backlog upwards.
  static ({String nextText, List<String> remainingBacklog})? rotateBacklogUp({
    required List<String> backlog,
    required String currentText,
  }) {
    if (backlog.isEmpty) return null;
    final nextText = backlog.first;
    final remaining = List<String>.from(backlog.sublist(1));
    if (currentText.trim().isNotEmpty && !remaining.contains(currentText)) {
      remaining.add(currentText);
    }
    return (nextText: nextText, remainingBacklog: remaining);
  }

  /// Rotates the prompt backlog downwards.
  static ({String nextText, List<String> remainingBacklog})? rotateBacklogDown({
    required List<String> backlog,
    required String currentText,
  }) {
    if (backlog.isEmpty) return null;
    final nextText = backlog.last;
    final remaining = List<String>.from(backlog.sublist(0, backlog.length - 1));
    final updatedBacklog = <String>[
      if (currentText.trim().isNotEmpty && !remaining.contains(currentText))
        currentText,
      ...remaining,
    ];
    return (nextText: nextText, remainingBacklog: updatedBacklog);
  }
}

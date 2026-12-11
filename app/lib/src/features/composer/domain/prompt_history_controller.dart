import 'package:flutter_riverpod/flutter_riverpod.dart';

/// Pure Dart strongly-typed state machine mirroring the Rust `PromptHistoryState` contract.
///
/// Preserves the exact unsubmitted draft when navigating up into historical entries
/// and restores it verbatim when navigating back down to the bottom of the stack.
class PromptHistoryController {
  final List<String> _entries = <String>[];
  int _cursor = 0;
  String _savedDraft = '';

  PromptHistoryController({List<String>? initialEntries}) {
    if (initialEntries != null) {
      for (final entry in initialEntries) {
        recordSubmission(entry);
      }
    }
  }

  /// Chronological list of submitted non-empty user prompts (consecutive duplicates deduplicated).
  List<String> get entries => List<String>.unmodifiable(_entries);

  /// Current index in `0..=entries.length`. When `cursor == entries.length`, points at the live draft slot.
  int get cursor => _cursor;

  /// Snapshot of unsubmitted draft captured when transitioning from `cursor == entries.length` into history.
  String get savedDraft => _savedDraft;

  /// Navigates up to an older prompt in history if the caret is on the first line.
  ///
  /// When transitioning from `cursor == entries.length` to `< entries.length`,
  /// snapshots [currentText] into [savedDraft].
  String? navigateUp(String currentText, {required bool isAtFirstLine}) {
    if (!isAtFirstLine) {
      return null;
    }
    if (_entries.isEmpty || _cursor == 0) {
      return null;
    }
    if (_cursor == _entries.length) {
      _savedDraft = currentText;
    }
    _cursor -= 1;
    return _entries[_cursor];
  }

  /// Navigates down toward newer prompts or restores the unsubmitted draft if the caret is on the last line.
  ///
  /// When returning to `cursor == entries.length`, restores [savedDraft] verbatim.
  String? navigateDown(String currentText, {required bool isAtLastLine}) {
    if (!isAtLastLine) {
      return null;
    }
    if (_cursor >= _entries.length) {
      return null;
    }
    _cursor += 1;
    if (_cursor == _entries.length) {
      return _savedDraft;
    }
    return _entries[_cursor];
  }

  /// Updates state when the user edits text directly.
  ///
  /// If the user modifies text while browsing historical entries (`cursor < entries.length`),
  /// detaches from history (`cursor = entries.length`) and updates [savedDraft].
  void onUserEdit(String currentText) {
    if (_cursor < _entries.length) {
      _cursor = _entries.length;
    }
    _savedDraft = currentText;
  }

  /// Records a submitted prompt, deduplicating consecutive identical prompts,
  /// resetting `cursor` to `entries.length`, and clearing `savedDraft`.
  void recordSubmission(String submitted) {
    final trimmed = submitted.trim();
    if (trimmed.isNotEmpty) {
      if (_entries.isEmpty || _entries.last != trimmed) {
        _entries.add(trimmed);
      }
    }
    _cursor = _entries.length;
    _savedDraft = '';
  }
}

/// Riverpod provider for the session's [PromptHistoryController].
final promptHistoryControllerProvider = Provider<PromptHistoryController>((
  ref,
) {
  return PromptHistoryController();
});

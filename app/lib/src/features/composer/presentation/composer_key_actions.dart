import 'package:flutter/services.dart';

/// What an `Enter` keystroke should do inside the composer.
enum ComposerEnterAction {
  /// The keystroke is not ours to handle (non-Enter key, or an IME session).
  ignore,

  /// `Shift+Enter` — insert a literal newline into the draft.
  insertNewline,

  /// Bare `Enter` — send the draft, or enqueue it while a turn is streaming.
  submit,
}

/// Logical keys that count as `Enter`; the numpad variant is a distinct key.
/// A `List` (not a `Set`) is required because `LogicalKeyboardKey` overrides
/// `==`, which Dart forbids for constant set elements.
const List<LogicalKeyboardKey> enterKeys = <LogicalKeyboardKey>[
  LogicalKeyboardKey.enter,
  LogicalKeyboardKey.numpadEnter,
];

/// Resolves an `Enter` keystroke inside the composer taking into account IME composition and Shift modifier.
ComposerEnterAction resolveComposerEnterAction({
  required KeyEvent event,
  required bool isComposingRangeValid,
}) {
  if (!enterKeys.contains(event.logicalKey)) {
    return ComposerEnterAction.ignore;
  }
  // Never intercept `Enter` while an IME candidate window is open: the
  // keystroke belongs to the composition session, not to the composer.
  if (isComposingRangeValid) {
    return ComposerEnterAction.ignore;
  }
  if (event is! KeyDownEvent &&
      event is! KeyRepeatEvent &&
      event is! KeyUpEvent) {
    return ComposerEnterAction.ignore;
  }
  return HardwareKeyboard.instance.isShiftPressed
      ? ComposerEnterAction.insertNewline
      : ComposerEnterAction.submit;
}

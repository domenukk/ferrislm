import 'package:flutter/foundation.dart' show immutable;
import 'package:flutter/services.dart';

/// Modal Vim editing state for [FlmRichCodeEditor] (`L150.C.2`).
enum VimEditorMode {
  insert(badgeLabel: 'VIM: INSERT'),
  normal(badgeLabel: 'VIM: NORMAL'),
  visual(badgeLabel: 'VIM: VISUAL');

  const VimEditorMode({required this.badgeLabel});

  final String badgeLabel;
}

/// Outcome of processing a key event through [CodeEditorVimActions.handleVimModalKey] (`L150.C.2`).
@immutable
class VimModalKeyResult {
  const VimModalKeyResult({
    required this.handled,
    required this.mode,
    required this.value,
  });

  final bool handled;
  final VimEditorMode mode;
  final TextEditingValue value;
}

/// Pure deterministic keystroke handlers for modal Vim operations.
abstract final class CodeEditorVimActions {
  /// Processes modal Vim keystrokes (`Escape`, `i`, `a`, `v`, `h`, `j`, `k`, `l`, `0`, `$`)
  /// when [vimModeEnabled] is `true`, or returns `handled: false` when [vimModeEnabled] is `false` (`L150.C.2`).
  static VimModalKeyResult handleVimModalKey({
    required KeyEvent event,
    required bool vimModeEnabled,
    required VimEditorMode currentMode,
    required TextEditingValue value,
  }) {
    if (!_shouldProcessKeyEvent(event: event, vimModeEnabled: vimModeEnabled)) {
      return VimModalKeyResult(
        handled: false,
        mode: vimModeEnabled ? currentMode : VimEditorMode.insert,
        value: value,
      );
    }

    final String text = value.text;
    final int textLen = text.length;
    final int baseOffset = value.selection.isValid
        ? value.selection.baseOffset.clamp(0, textLen)
        : textLen;
    final int extentOffset = value.selection.isValid
        ? value.selection.extentOffset.clamp(0, textLen)
        : textLen;

    final LogicalKeyboardKey key = event.logicalKey;
    final String? ch = event.character;

    if (key == LogicalKeyboardKey.escape) {
      return VimModalKeyResult(
        handled: true,
        mode: VimEditorMode.normal,
        value: value.copyWith(
          selection: TextSelection.collapsed(offset: extentOffset),
        ),
      );
    }

    if (currentMode == VimEditorMode.insert) {
      return VimModalKeyResult(
        handled: false,
        mode: VimEditorMode.insert,
        value: value,
      );
    }

    final int lineStart =
        extentOffset > 0 ? text.lastIndexOf('\n', extentOffset - 1) + 1 : 0;
    final int nextNewline = text.indexOf('\n', extentOffset);
    final int lineEnd = nextNewline < 0 ? textLen : nextNewline;

    final VimModalKeyResult? modeTransition = _handleModeTransitionKey(
      currentMode: currentMode,
      value: value,
      ch: ch,
      key: key,
      extentOffset: extentOffset,
      lineStart: lineStart,
      lineEnd: lineEnd,
    );
    if (modeTransition != null) {
      return modeTransition;
    }

    final int? targetOffset = _computeMotionTargetOffset(
      ch: ch,
      key: key,
      text: text,
      textLen: textLen,
      extentOffset: extentOffset,
      lineStart: lineStart,
      lineEnd: lineEnd,
      nextNewline: nextNewline,
    );

    if (targetOffset != null) {
      final TextSelection nextSelection = currentMode == VimEditorMode.visual
          ? TextSelection(baseOffset: baseOffset, extentOffset: targetOffset)
          : TextSelection.collapsed(offset: targetOffset);
      return VimModalKeyResult(
        handled: true,
        mode: currentMode,
        value: value.copyWith(selection: nextSelection),
      );
    }

    if (ch != null && ch.isNotEmpty) {
      return VimModalKeyResult(
        handled: true,
        mode: currentMode,
        value: value,
      );
    }

    return VimModalKeyResult(
      handled: false,
      mode: currentMode,
      value: value,
    );
  }

  static bool _shouldProcessKeyEvent({
    required KeyEvent event,
    required bool vimModeEnabled,
  }) {
    if (!vimModeEnabled) {
      return false;
    }
    if (event is! KeyDownEvent && event is! KeyRepeatEvent) {
      return false;
    }
    final bool hasModifier = HardwareKeyboard.instance.isControlPressed ||
        HardwareKeyboard.instance.isAltPressed ||
        HardwareKeyboard.instance.isMetaPressed;
    return !hasModifier;
  }

  static VimModalKeyResult? _handleModeTransitionKey({
    required VimEditorMode currentMode,
    required TextEditingValue value,
    required String? ch,
    required LogicalKeyboardKey key,
    required int extentOffset,
    required int lineStart,
    required int lineEnd,
  }) {
    if (currentMode == VimEditorMode.normal &&
        (ch == 'i' || (ch == null && key == LogicalKeyboardKey.keyI))) {
      return VimModalKeyResult(
        handled: true,
        mode: VimEditorMode.insert,
        value: value,
      );
    }

    if (currentMode == VimEditorMode.normal &&
        (ch == 'a' || (ch == null && key == LogicalKeyboardKey.keyA))) {
      final int nextOffset = (extentOffset + 1).clamp(lineStart, lineEnd);
      return VimModalKeyResult(
        handled: true,
        mode: VimEditorMode.insert,
        value: value.copyWith(
          selection: TextSelection.collapsed(offset: nextOffset),
        ),
      );
    }

    if (ch == 'v' || (ch == null && key == LogicalKeyboardKey.keyV)) {
      final VimEditorMode nextMode = currentMode == VimEditorMode.visual
          ? VimEditorMode.normal
          : VimEditorMode.visual;
      return VimModalKeyResult(
        handled: true,
        mode: nextMode,
        value: nextMode == VimEditorMode.normal
            ? value.copyWith(
                selection: TextSelection.collapsed(offset: extentOffset),
              )
            : value,
      );
    }

    return null;
  }

  static int? _computeMotionTargetOffset({
    required String? ch,
    required LogicalKeyboardKey key,
    required String text,
    required int textLen,
    required int extentOffset,
    required int lineStart,
    required int lineEnd,
    required int nextNewline,
  }) {
    if (ch == 'h' || (ch == null && key == LogicalKeyboardKey.keyH)) {
      return (extentOffset - 1).clamp(lineStart, lineEnd);
    }
    if (ch == 'l' || (ch == null && key == LogicalKeyboardKey.keyL)) {
      return (extentOffset + 1).clamp(lineStart, lineEnd);
    }
    if (ch == '0' || (ch == null && key == LogicalKeyboardKey.digit0)) {
      return lineStart;
    }
    if (ch == r'$' || key == LogicalKeyboardKey.dollar) {
      return lineEnd;
    }
    if (ch == 'j' || (ch == null && key == LogicalKeyboardKey.keyJ)) {
      if (nextNewline >= 0) {
        final int col = extentOffset - lineStart;
        final int nextLineStart = nextNewline + 1;
        final int nextLineNewline = text.indexOf('\n', nextLineStart);
        final int nextLineEnd = nextLineNewline < 0 ? textLen : nextLineNewline;
        return (nextLineStart + col).clamp(nextLineStart, nextLineEnd);
      }
      return extentOffset;
    }
    if (ch == 'k' || (ch == null && key == LogicalKeyboardKey.keyK)) {
      if (lineStart > 0) {
        final int col = extentOffset - lineStart;
        final int prevLineEnd = lineStart - 1;
        final int prevLineStart =
            prevLineEnd > 0 ? text.lastIndexOf('\n', prevLineEnd - 1) + 1 : 0;
        return (prevLineStart + col).clamp(prevLineStart, prevLineEnd);
      }
      return extentOffset;
    }
    return null;
  }
}

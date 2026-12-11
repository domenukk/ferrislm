import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/terminal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../models/vt100_models.dart';

/// Maps hardware [KeyEvent]s to structured [Vt100InputPacket]s.
abstract final class TerminalVt100KeyMapper {
  static Vt100InputPacket? mapLogicalKey(
    KeyEvent event,
    LogicalKeyboardKey key,
    Vt100ModifiersSpec mods,
  ) {
    if (key == LogicalKeyboardKey.arrowUp) {
      return Vt100KeyInput(kind: Vt100KeyKind.up, modifiers: mods);
    }
    if (key == LogicalKeyboardKey.arrowDown) {
      return Vt100KeyInput(kind: Vt100KeyKind.down, modifiers: mods);
    }
    if (key == LogicalKeyboardKey.arrowRight) {
      return Vt100KeyInput(kind: Vt100KeyKind.right, modifiers: mods);
    }
    if (key == LogicalKeyboardKey.arrowLeft) {
      return Vt100KeyInput(kind: Vt100KeyKind.left, modifiers: mods);
    }
    if (key == LogicalKeyboardKey.home) {
      return Vt100KeyInput(kind: Vt100KeyKind.home, modifiers: mods);
    }
    if (key == LogicalKeyboardKey.end) {
      return Vt100KeyInput(kind: Vt100KeyKind.end, modifiers: mods);
    }
    if (key == LogicalKeyboardKey.pageUp) {
      return Vt100KeyInput(kind: Vt100KeyKind.pageUp, modifiers: mods);
    }
    if (key == LogicalKeyboardKey.pageDown) {
      return Vt100KeyInput(kind: Vt100KeyKind.pageDown, modifiers: mods);
    }
    if (key == LogicalKeyboardKey.insert) {
      return Vt100KeyInput(kind: Vt100KeyKind.insert, modifiers: mods);
    }
    if (key == LogicalKeyboardKey.delete) {
      return Vt100KeyInput(kind: Vt100KeyKind.delete, modifiers: mods);
    }
    if (key == LogicalKeyboardKey.backspace) {
      return Vt100KeyInput(kind: Vt100KeyKind.backspace, modifiers: mods);
    }
    if (key == LogicalKeyboardKey.tab) {
      return Vt100KeyInput(
        kind: mods.shift ? Vt100KeyKind.backTab : Vt100KeyKind.tab,
        modifiers: mods,
      );
    }
    if (key == LogicalKeyboardKey.enter ||
        key == LogicalKeyboardKey.numpadEnter) {
      return Vt100KeyInput(kind: Vt100KeyKind.enter, modifiers: mods);
    }
    if (key == LogicalKeyboardKey.escape) {
      return Vt100KeyInput(kind: Vt100KeyKind.escape, modifiers: mods);
    }

    final int? fnNum = _functionKeyNumber(key);
    if (fnNum != null) {
      return Vt100KeyInput(
        kind: Vt100KeyKind.functionKey,
        functionNumber: fnNum,
        modifiers: mods,
      );
    }

    if (mods.ctrl) {
      final String label = key.keyLabel;
      if (label.length == 1) {
        return Vt100KeyInput(
          kind: Vt100KeyKind.character,
          character: label.toLowerCase(),
          modifiers: mods,
        );
      }
    }

    final String? ch = event.character;
    if (ch != null && ch.isNotEmpty) {
      return Vt100KeyInput(
        kind: Vt100KeyKind.character,
        character: ch,
        modifiers: Vt100ModifiersSpec(alt: mods.alt),
      );
    }
    return null;
  }

  static int? _functionKeyNumber(LogicalKeyboardKey key) {
    if (key == LogicalKeyboardKey.f1) return 1;
    if (key == LogicalKeyboardKey.f2) return 2;
    if (key == LogicalKeyboardKey.f3) return 3;
    if (key == LogicalKeyboardKey.f4) return 4;
    if (key == LogicalKeyboardKey.f5) return 5;
    if (key == LogicalKeyboardKey.f6) return 6;
    if (key == LogicalKeyboardKey.f7) return 7;
    if (key == LogicalKeyboardKey.f8) return 8;
    if (key == LogicalKeyboardKey.f9) return 9;
    if (key == LogicalKeyboardKey.f10) return 10;
    if (key == LogicalKeyboardKey.f11) return 11;
    if (key == LogicalKeyboardKey.f12) return 12;
    return null;
  }
}

/// Top status ribbon displayed above the `VT100` cell grid when alternate screen, title, scrollback, or exit status is active.
class TerminalVt100StatusStrip extends StatelessWidget {
  final String sessionId;
  final Vt100FrameSnapshot snapshot;
  final VoidCallback onSnapToBottom;

  const TerminalVt100StatusStrip({
    super.key,
    required this.sessionId,
    required this.snapshot,
    required this.onSnapToBottom,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      height: 22,
      color: TerminalConstants.cellBackground,
      padding: const EdgeInsets.symmetric(horizontal: 10),
      child: Row(
        children: <Widget>[
          if (snapshot.alternateScreen)
            Padding(
              padding: const EdgeInsets.only(right: 8),
              child: Text(
                'ALT',
                key: Key('terminal_vt100_alt_screen_badge_$sessionId'),
                style: const TextStyle(
                  color: TerminalConstants.ipythonInPrompt,
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: 10.5,
                  fontWeight: FontWeight.w700,
                  fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
                ),
              ),
            ),
          if (snapshot.title.isNotEmpty)
            Expanded(
              child: Text(
                snapshot.title,
                key: Key('terminal_vt100_title_$sessionId'),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: const TextStyle(
                  color: TerminalConstants.textSecondary,
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: 11,
                ),
              ),
            )
          else
            const Spacer(),
          if (snapshot.scrollbackOffset > 0)
            GestureDetector(
              onTap: onSnapToBottom,
              child: Text(
                '↑ ${snapshot.scrollbackOffset}',
                style: const TextStyle(
                  color: TerminalConstants.shellPrompt,
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: 10.5,
                  fontWeight: FontWeight.w600,
                  fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
                ),
              ),
            ),
          if (!snapshot.processAlive)
            Text(
              'Exited (${snapshot.exitCode ?? 0})',
              key: Key('terminal_vt100_exit_status_$sessionId'),
              style: TextStyle(
                color: (snapshot.exitCode ?? 0) == 0
                    ? TerminalConstants.textMuted
                    : TerminalConstants.stderrRed,
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: 10.5,
                fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
              ),
            ),
        ],
      ),
    );
  }
}

/// Borderless bottom touch extra-keys strip for `TerminalVt100View`.
class TerminalVt100TouchBar extends StatelessWidget {
  final String sessionId;
  final double height;
  final bool hasSelection;
  final VoidCallback onToggleIme;
  final Future<void> Function(Vt100InputPacket) onSendPacket;
  final Future<void> Function() onCopySelection;
  final Future<void> Function() onPasteClipboard;
  final VoidCallback onRequestFocus;

  const TerminalVt100TouchBar({
    super.key,
    required this.sessionId,
    required this.height,
    required this.hasSelection,
    required this.onToggleIme,
    required this.onSendPacket,
    required this.onCopySelection,
    required this.onPasteClipboard,
    required this.onRequestFocus,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      height: height,
      color: TerminalConstants.cellBackground,
      child: SingleChildScrollView(
        scrollDirection: Axis.horizontal,
        padding: const EdgeInsets.symmetric(horizontal: 6),
        child: Row(
          children: <Widget>[
            InkWell(
              key: Key('terminal_vt100_ime_button_$sessionId'),
              borderRadius: BorderRadius.circular(4),
              onTap: onToggleIme,
              child: const Padding(
                padding: EdgeInsets.symmetric(horizontal: 7, vertical: 5),
                child: Icon(
                  Icons.keyboard_alt_outlined,
                  size: 15,
                  color: TerminalConstants.textSecondary,
                ),
              ),
            ),
            _key(
                'esc',
                'Esc',
                () => onSendPacket(
                    const Vt100KeyInput(kind: Vt100KeyKind.escape))),
            _key(
                'tab',
                'Tab',
                () =>
                    onSendPacket(const Vt100KeyInput(kind: Vt100KeyKind.tab))),
            _key(
              'ctrl_c',
              '^C',
              () => onSendPacket(
                const Vt100KeyInput(
                  kind: Vt100KeyKind.character,
                  character: 'c',
                  modifiers: Vt100ModifiersSpec(ctrl: true),
                ),
              ),
            ),
            _key(
              'ctrl_d',
              '^D',
              () => onSendPacket(
                const Vt100KeyInput(
                  kind: Vt100KeyKind.character,
                  character: 'd',
                  modifiers: Vt100ModifiersSpec(ctrl: true),
                ),
              ),
            ),
            _key('up', '↑',
                () => onSendPacket(const Vt100KeyInput(kind: Vt100KeyKind.up))),
            _key(
                'down',
                '↓',
                () =>
                    onSendPacket(const Vt100KeyInput(kind: Vt100KeyKind.down))),
            _key(
                'left',
                '←',
                () =>
                    onSendPacket(const Vt100KeyInput(kind: Vt100KeyKind.left))),
            _key(
                'right',
                '→',
                () => onSendPacket(
                    const Vt100KeyInput(kind: Vt100KeyKind.right))),
            if (hasSelection) _key('copy', 'Copy', onCopySelection),
            _key('paste', 'Paste', onPasteClipboard),
          ],
        ),
      ),
    );
  }

  Widget _key(String suffix, String label, Future<void> Function() action) {
    return InkWell(
      key: Key('terminal_vt100_key_${suffix}_$sessionId'),
      borderRadius: BorderRadius.circular(4),
      onTap: () {
        onRequestFocus();
        unawaited(action());
      },
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 5),
        child: Text(
          label,
          style: const TextStyle(
            color: TerminalConstants.textSecondary,
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontSize: 11.5,
            fontWeight: FontWeight.w600,
          ),
        ),
      ),
    );
  }
}

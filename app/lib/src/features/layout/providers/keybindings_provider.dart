import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

/// Canonical 7 interaction contexts matching `flm_config::KeyContext` (`Track L84.J.4`).
enum KeyContextKind {
  confirmation('confirmation', 'Approvals & Confirmation', 1),
  autocomplete('autocomplete', 'Autocomplete', 2),
  historySearch('history_search', 'History Search', 3),
  diffAndRewind('diff_and_rewind', 'Diff & Rewind', 4),
  modalPicker('modal_picker', 'Pickers & Navigation', 5),
  chat('chat', 'Chat & Composer', 6),
  global('global', 'Global & Workbench', 7);

  final String wireId;
  final String displayCategory;
  final int priorityRank;

  const KeyContextKind(this.wireId, this.displayCategory, this.priorityRank);

  static KeyContextKind? fromWire(String raw) {
    final normalized = raw.trim().toLowerCase();
    for (final value in KeyContextKind.values) {
      if (value.wireId == normalized) {
        return value;
      }
    }
    return switch (normalized) {
      'diffdialog' ||
      'messageselector' ||
      'transcript' =>
        KeyContextKind.diffAndRewind,
      'select' ||
      'modelpicker' ||
      'themepicker' ||
      'settings' ||
      'help' ||
      'tabs' ||
      'plugin' ||
      'attachments' =>
        KeyContextKind.modalPicker,
      'task' => KeyContextKind.chat,
      'footer' => KeyContextKind.global,
      _ => null,
    };
  }
}

/// Canonical strongly-typed keyboard actions matching `flm_config::KeyAction`.
enum KeyActionKind {
  appInterrupt(
    'app_interrupt',
    KeyContextKind.global,
    'Interrupt tool or cancel turn (double-press to exit)',
    <String>['ctrl+c'],
  ),
  appExit(
    'app_exit',
    KeyContextKind.global,
    'Exit session (when input is empty)',
    <String>['ctrl+d'],
  ),
  appCommandPalette(
    'app_command_palette',
    KeyContextKind.global,
    'Open Command Palette',
    <String>['primary+k'],
  ),
  appNewConversation(
    'app_new_conversation',
    KeyContextKind.global,
    'Start new conversation',
    <String>['primary+n'],
  ),
  appSearchConversations(
    'app_search_conversations',
    KeyContextKind.global,
    'Search conversations & transcript',
    <String>['primary+f'],
  ),
  appToggleLeftRail(
    'app_toggle_left_rail',
    KeyContextKind.global,
    'Toggle left conversation drawer',
    <String>['primary+b'],
  ),
  appToggleRightInspector(
    'app_toggle_right_inspector',
    KeyContextKind.global,
    'Toggle right workbench inspector',
    <String>['primary+j'],
  ),
  appToggleStudio(
    'app_toggle_studio',
    KeyContextKind.global,
    'Toggle Studio panel',
    <String>['primary+backslash'],
  ),
  appShortcutsHelp(
    'app_shortcuts_help',
    KeyContextKind.global,
    'Show keyboard shortcuts reference',
    <String>['primary+slash'],
  ),
  appQuickEntry(
    'app_quick_entry',
    KeyContextKind.global,
    'Open floating quick-entry prompt',
    <String>['alt+space'],
  ),
  appWorkbenchTab1(
    'app_workbench_tab_1',
    KeyContextKind.global,
    'Open Studio tab',
    <String>['primary+1'],
  ),
  appWorkbenchTab2(
    'app_workbench_tab_2',
    KeyContextKind.global,
    'Open Files tab',
    <String>['primary+2'],
  ),
  appWorkbenchTab3(
    'app_workbench_tab_3',
    KeyContextKind.global,
    'Open Diff Review tab',
    <String>['primary+3'],
  ),
  appWorkbenchTab4(
    'app_workbench_tab_4',
    KeyContextKind.global,
    'Open Timeline tab',
    <String>['primary+4'],
  ),
  appWorkbenchTab5(
    'app_workbench_tab_5',
    KeyContextKind.global,
    'Open Swarm tab',
    <String>['primary+5'],
  ),
  appWorkbenchTab6(
    'app_workbench_tab_6',
    KeyContextKind.global,
    'Open Telemetry tab',
    <String>['primary+6'],
  ),
  chatSubmit('chat_submit', KeyContextKind.chat, 'Submit prompt', <String>[
    'enter',
  ]),
  chatNewline('chat_newline', KeyContextKind.chat, 'Insert newline', <String>[
    'shift+enter',
    'ctrl+j',
    'alt+enter',
  ]),
  chatRewindPicker(
    'chat_rewind_picker',
    KeyContextKind.chat,
    'Rewind conversation & workspace',
    <String>['escape escape'],
  ),
  chatCycleMode(
    'chat_cycle_mode',
    KeyContextKind.chat,
    'Cycle execution mode (Build / Plan / Fast)',
    <String>['shift+tab'],
  ),
  chatExternalEditor(
    'chat_external_editor',
    KeyContextKind.chat,
    'Open full-screen prompt editor',
    <String>['ctrl+g', 'ctrl+x ctrl+e'],
  ),
  chatStashPush(
    'chat_stash_push',
    KeyContextKind.chat,
    'Stash current prompt draft',
    <String>['ctrl+s'],
  ),
  chatStashPop(
    'chat_stash_pop',
    KeyContextKind.chat,
    'Pop stashed prompt draft',
    <String>['ctrl+u'],
  ),
  confirmYes(
    'confirm_yes',
    KeyContextKind.confirmation,
    'Approve tool execution once',
    <String>['y', 'enter'],
  ),
  confirmNo(
    'confirm_no',
    KeyContextKind.confirmation,
    'Deny tool execution',
    <String>['n', 'escape'],
  ),
  confirmAlways(
    'confirm_always',
    KeyContextKind.confirmation,
    'Approve tool for session',
    <String>['a'],
  );

  final String wireId;
  final KeyContextKind defaultContext;
  final String humanLabel;
  final List<String> defaultChordSpecs;

  const KeyActionKind(
    this.wireId,
    this.defaultContext,
    this.humanLabel,
    this.defaultChordSpecs,
  );

  static KeyActionKind? fromWire(String raw) {
    final normalized = raw.trim().toLowerCase();
    for (final value in KeyActionKind.values) {
      if (value.wireId == normalized) {
        return value;
      }
    }
    return switch (normalized) {
      'app:opencommandpalette' ||
      'app:commandpalette' =>
        KeyActionKind.appCommandPalette,
      'app:newconversation' || 'chat:new' => KeyActionKind.appNewConversation,
      'app:search' ||
      'app:searchconversations' =>
        KeyActionKind.appSearchConversations,
      'chat:externaleditor' => KeyActionKind.chatExternalEditor,
      'chat:cyclemode' => KeyActionKind.chatCycleMode,
      'chat:rewind' => KeyActionKind.chatRewindPicker,
      'confirm:yes' => KeyActionKind.confirmYes,
      'confirm:no' => KeyActionKind.confirmNo,
      'confirm:always' => KeyActionKind.confirmAlways,
      _ => null,
    };
  }
}

/// Resolved binding entry from the Rust `KeybindingsSnapshot`.
@immutable
class ResolvedKeybindingEntry {
  final KeyContextKind context;
  final KeyActionKind action;
  final String label;
  final List<String> chords;

  const ResolvedKeybindingEntry({
    required this.context,
    required this.action,
    required this.label,
    required this.chords,
  });

  /// Formats the primary chord for UI display (e.g. `meta+k` -> `⌘ + K`, `ctrl+k` -> `Ctrl + K`).
  String formattedPrimaryChord({required bool isMacOs}) {
    if (chords.isEmpty) {
      return 'Unbound';
    }
    return formatChordForDisplay(chords.first, isMacOs: isMacOs);
  }

  static String formatChordForDisplay(
    String rawChord, {
    required bool isMacOs,
  }) {
    final steps = rawChord
        .trim()
        .split(RegExp(r'\s+'))
        .where((s) => s.isNotEmpty)
        .map((step) {
      final parts = step.split('+').map((token) {
        return switch (token.trim().toLowerCase()) {
          'primary' || 'mod' => isMacOs ? '⌘' : 'Ctrl',
          'meta' || 'cmd' => '⌘',
          'ctrl' || 'control' => 'Ctrl',
          'alt' || 'opt' => isMacOs ? '⌥' : 'Alt',
          'shift' => 'Shift',
          'slash' => '/',
          'backslash' => r'\',
          'escape' || 'esc' => 'Esc',
          'space' => 'Space',
          'enter' || 'return' => 'Enter',
          'tab' => 'Tab',
          final other => other.toUpperCase(),
        };
      }).toList(growable: false);
      return parts.join(' + ');
    }).toList(growable: false);
    return steps.join(' then ');
  }
}

/// Immutable snapshot of resolved keybindings shared across `KeyboardShortcutsHandler` and `ShortcutsHelpDialog`.
@immutable
class KeybindingsState {
  final bool isMacOs;
  final bool vimMode;
  final List<ResolvedKeybindingEntry> entries;
  final String? pendingChordPrefix;

  const KeybindingsState({
    required this.isMacOs,
    required this.vimMode,
    required this.entries,
    this.pendingChordPrefix,
  });

  factory KeybindingsState.defaults({required bool isMacOs}) {
    final built = <ResolvedKeybindingEntry>[];
    for (final action in KeyActionKind.values) {
      final resolvedChords = action.defaultChordSpecs
          .map((c) => _resolvePrimaryMod(c, isMacOs: isMacOs))
          .toList(growable: false);
      built.add(
        ResolvedKeybindingEntry(
          context: action.defaultContext,
          action: action,
          label: action.humanLabel,
          chords: resolvedChords,
        ),
      );
    }
    return KeybindingsState(isMacOs: isMacOs, vimMode: false, entries: built);
  }

  static String _resolvePrimaryMod(String raw, {required bool isMacOs}) {
    final replacement = isMacOs ? 'meta+' : 'ctrl+';
    return raw.replaceAll('primary+', replacement);
  }

  /// Parses a Rust `KeybindingsSnapshot` JSON payload into [`KeybindingsState`],
  /// salvaging valid entries individually if one or more entries are malformed.
  factory KeybindingsState.fromSnapshotJson(
    String rawJson, {
    required bool isMacOs,
  }) {
    bool vimMode = false;
    List<dynamic> rawEntries = const <dynamic>[];
    try {
      final Object? decoded = jsonDecode(rawJson);
      if (decoded is Map<String, dynamic>) {
        final Object? rawVim = decoded['vim_mode'];
        if (rawVim is bool) {
          vimMode = rawVim;
        } else if (rawVim != null) {
          debugPrint(
            '[KeybindingsState] Malformed vim_mode field (expected bool, got ${rawVim.runtimeType}); defaulting to false',
          );
        }
        final Object? entriesField = decoded['entries'];
        if (entriesField is List<dynamic>) {
          rawEntries = entriesField;
        } else if (entriesField != null) {
          debugPrint(
            '[KeybindingsState] Malformed entries field (expected List, got ${entriesField.runtimeType})',
          );
        }
      } else {
        debugPrint(
          '[KeybindingsState] Expected JSON object for KeybindingsSnapshot, got ${decoded.runtimeType}',
        );
      }
    } catch (err, stackTrace) {
      debugPrint(
        '[KeybindingsState] Outer JSON decode failed, attempting entry-by-entry salvage: $err\n$stackTrace',
      );
      final RegExp objectPattern = RegExp(r'\{[^{}]+\}');
      final List<dynamic> salvagedObjects = <dynamic>[];
      for (final RegExpMatch match in objectPattern.allMatches(rawJson)) {
        try {
          salvagedObjects.add(jsonDecode(match.group(0)!));
        } catch (innerErr, innerSt) {
          debugPrint(
            '[KeybindingsState] Skipping corrupted JSON fragment "${match.group(0)}": $innerErr\n$innerSt',
          );
        }
      }
      rawEntries = salvagedObjects;
    }

    final parsed = <ResolvedKeybindingEntry>[];
    for (int i = 0; i < rawEntries.length; i++) {
      final Object? item = rawEntries[i];
      try {
        if (item is! Map<String, dynamic>) {
          debugPrint(
            '[KeybindingsState] Skipping non-map keybinding entry at index $i: $item',
          );
          continue;
        }
        final Object? rawCtx = item['context'];
        final Object? rawAct = item['action'];
        final Object? rawChords = item['chords'];
        final KeyContextKind? ctx =
            rawCtx is String ? KeyContextKind.fromWire(rawCtx) : null;
        final KeyActionKind? act =
            rawAct is String ? KeyActionKind.fromWire(rawAct) : null;
        final List<String> chords = rawChords is List<dynamic>
            ? rawChords
                .map((e) => e?.toString().trim() ?? '')
                .where((s) => s.isNotEmpty)
                .toList(growable: false)
            : const <String>[];
        if (ctx == null || act == null || chords.isEmpty) {
          debugPrint(
            '[KeybindingsState] Skipping malformed keybinding entry at index $i '
            '(context=$rawCtx, action=$rawAct, chords=$rawChords)',
          );
          continue;
        }
        final Object? rawLabel = item['label'];
        parsed.add(
          ResolvedKeybindingEntry(
            context: ctx,
            action: act,
            label: rawLabel is String && rawLabel.isNotEmpty
                ? rawLabel
                : act.humanLabel,
            chords: chords,
          ),
        );
      } catch (err, stackTrace) {
        debugPrint(
          '[KeybindingsState] Failed to parse keybinding entry at index $i ($item): $err\n$stackTrace',
        );
      }
    }
    return KeybindingsState(
      isMacOs: isMacOs,
      vimMode: vimMode,
      entries: parsed,
    );
  }

  /// Returns entries belonging to `context` that have at least one active chord.
  List<ResolvedKeybindingEntry> entriesForContext(KeyContextKind context) {
    return entries
        .where((e) => e.context == context && e.chords.isNotEmpty)
        .toList(growable: false);
  }

  KeybindingsState copyWith({
    bool? isMacOs,
    bool? vimMode,
    List<ResolvedKeybindingEntry>? entries,
    String? pendingChordPrefix,
    bool clearPendingPrefix = false,
  }) {
    return KeybindingsState(
      isMacOs: isMacOs ?? this.isMacOs,
      vimMode: vimMode ?? this.vimMode,
      entries: entries ?? this.entries,
      pendingChordPrefix: clearPendingPrefix
          ? null
          : (pendingChordPrefix ?? this.pendingChordPrefix),
    );
  }
}

/// Controller managing dynamic keybindings, user overrides, unbindings, and 2-step chord state.
class KeybindingsNotifier extends Notifier<KeybindingsState> {
  @override
  KeybindingsState build() {
    final isMacOs = defaultTargetPlatform == TargetPlatform.macOS;
    return KeybindingsState.defaults(isMacOs: isMacOs);
  }

  /// Replaces or unbinds (`chords = const []` or `["none"]`) an action's chord binding.
  void setActionOverride(KeyActionKind action, List<String> chordSpecs) {
    final isUnbound = chordSpecs.isEmpty ||
        chordSpecs.every((s) => s.trim().toLowerCase() == 'none');
    final resolved = isUnbound
        ? const <String>[]
        : chordSpecs
            .map(
              (c) => KeybindingsState._resolvePrimaryMod(
                c.trim().toLowerCase(),
                isMacOs: state.isMacOs,
              ),
            )
            .toList(growable: false);

    final updated = <ResolvedKeybindingEntry>[];
    var found = false;
    for (final entry in state.entries) {
      if (entry.action == action) {
        found = true;
        if (!isUnbound) {
          updated.add(
            ResolvedKeybindingEntry(
              context: entry.context,
              action: entry.action,
              label: entry.label,
              chords: resolved,
            ),
          );
        }
      } else {
        updated.add(entry);
      }
    }
    if (!found && !isUnbound) {
      updated.add(
        ResolvedKeybindingEntry(
          context: action.defaultContext,
          action: action,
          label: action.humanLabel,
          chords: resolved,
        ),
      );
    }
    state = state.copyWith(entries: updated, clearPendingPrefix: true);
  }

  /// Loads a Rust `KeybindingsSnapshot` JSON directly into state.
  void loadFromRustSnapshotJson(String snapshotJson) {
    state = KeybindingsState.fromSnapshotJson(
      snapshotJson,
      isMacOs: state.isMacOs,
    );
  }

  /// Normalizes a Flutter [`KeyEvent`] + modifier state into a canonical keystroke string
  /// (`"ctrl+k"`, `"meta+n"`, `"alt+space"`, `"ctrl+x"`, etc.) and resolves it against active bindings.
  KeyActionKind? resolveKeystrokeString(
    String keystroke, {
    List<KeyContextKind> activeContexts = const <KeyContextKind>[
      KeyContextKind.chat,
      KeyContextKind.global,
    ],
  }) {
    final normalized = KeybindingsState._resolvePrimaryMod(
      keystroke.trim().toLowerCase(),
      isMacOs: state.isMacOs,
    );

    if (state.pendingChordPrefix != null) {
      final twoStep = '${state.pendingChordPrefix!} $normalized';
      state = state.copyWith(clearPendingPrefix: true);
      for (final ctx in activeContexts) {
        for (final entry in state.entriesForContext(ctx)) {
          if (entry.chords.contains(twoStep)) {
            return entry.action;
          }
        }
      }
    }

    // Check if `normalized` is the prefix of any 2-step chord
    for (final ctx in activeContexts) {
      for (final entry in state.entriesForContext(ctx)) {
        if (entry.chords.any((c) => c.startsWith('$normalized '))) {
          state = state.copyWith(pendingChordPrefix: normalized);
          return null;
        }
      }
    }

    for (final ctx in activeContexts) {
      for (final entry in state.entriesForContext(ctx)) {
        if (entry.chords.contains(normalized)) {
          return entry.action;
        }
      }
    }
    return null;
  }

  /// Converts a Flutter [`KeyDownEvent`] into a normalized keystroke string.
  static String? keyEventToNormalizedStroke(
    KeyDownEvent event, {
    required bool isCtrlPressed,
    required bool isAltPressed,
    required bool isShiftPressed,
    required bool isMetaPressed,
  }) {
    final keyName = _logicalKeyToCanonicalName(event.logicalKey);
    if (keyName == null) {
      return null;
    }
    final parts = <String>[
      if (isCtrlPressed) 'ctrl',
      if (isAltPressed) 'alt',
      if (isShiftPressed) 'shift',
      if (isMetaPressed) 'meta',
      keyName,
    ];
    return parts.join('+');
  }

  static String? _logicalKeyToCanonicalName(LogicalKeyboardKey key) {
    if (key == LogicalKeyboardKey.keyA) return 'a';
    if (key == LogicalKeyboardKey.keyB) return 'b';
    if (key == LogicalKeyboardKey.keyC) return 'c';
    if (key == LogicalKeyboardKey.keyD) return 'd';
    if (key == LogicalKeyboardKey.keyE) return 'e';
    if (key == LogicalKeyboardKey.keyF) return 'f';
    if (key == LogicalKeyboardKey.keyG) return 'g';
    if (key == LogicalKeyboardKey.keyH) return 'h';
    if (key == LogicalKeyboardKey.keyI) return 'i';
    if (key == LogicalKeyboardKey.keyJ) return 'j';
    if (key == LogicalKeyboardKey.keyK) return 'k';
    if (key == LogicalKeyboardKey.keyL) return 'l';
    if (key == LogicalKeyboardKey.keyM) return 'm';
    if (key == LogicalKeyboardKey.keyN) return 'n';
    if (key == LogicalKeyboardKey.keyO) return 'o';
    if (key == LogicalKeyboardKey.keyP) return 'p';
    if (key == LogicalKeyboardKey.keyQ) return 'q';
    if (key == LogicalKeyboardKey.keyR) return 'r';
    if (key == LogicalKeyboardKey.keyS) return 's';
    if (key == LogicalKeyboardKey.keyT) return 't';
    if (key == LogicalKeyboardKey.keyU) return 'u';
    if (key == LogicalKeyboardKey.keyV) return 'v';
    if (key == LogicalKeyboardKey.keyW) return 'w';
    if (key == LogicalKeyboardKey.keyX) return 'x';
    if (key == LogicalKeyboardKey.keyY) return 'y';
    if (key == LogicalKeyboardKey.keyZ) return 'z';
    if (key == LogicalKeyboardKey.digit1) return '1';
    if (key == LogicalKeyboardKey.digit2) return '2';
    if (key == LogicalKeyboardKey.digit3) return '3';
    if (key == LogicalKeyboardKey.digit4) return '4';
    if (key == LogicalKeyboardKey.digit5) return '5';
    if (key == LogicalKeyboardKey.digit6) return '6';
    if (key == LogicalKeyboardKey.slash) return 'slash';
    if (key == LogicalKeyboardKey.backslash) return 'backslash';
    if (key == LogicalKeyboardKey.space) return 'space';
    if (key == LogicalKeyboardKey.enter) return 'enter';
    if (key == LogicalKeyboardKey.escape) return 'escape';
    if (key == LogicalKeyboardKey.tab) return 'tab';
    return null;
  }
}

final keybindingsProvider =
    NotifierProvider<KeybindingsNotifier, KeybindingsState>(
  KeybindingsNotifier.new,
);

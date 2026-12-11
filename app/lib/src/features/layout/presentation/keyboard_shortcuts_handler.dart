import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/router/app_router.dart';
import '../../../core/utils/platform_utils.dart';
import '../../chat/presentation/quick_entry_dialog.dart';
import '../../chat/presentation/search_modal.dart';
import '../../chat/providers/chat_provider.dart';
import '../../command_palette/desktop_command_palette_dialog.dart';
import '../../conversation/providers/conversation_list_provider.dart';
import '../../settings/providers/settings_provider.dart';
import '../../studio/providers/studio_provider.dart';
import '../providers/desktop_layout_provider.dart';
import '../providers/keybindings_provider.dart';
import 'shortcuts_help_dialog.dart';

/// Top-level keyboard event listener delegating keystrokes and 2-step chords
/// (`ctrl+x ctrl+e`, `escape escape`, custom overrides, and `"none"` unbindings)
/// through [`keybindingsProvider`] (`Track L84.J.4`).
class KeyboardShortcutsHandler extends ConsumerStatefulWidget {
  final Widget child;

  const KeyboardShortcutsHandler({super.key, required this.child});

  @override
  ConsumerState<KeyboardShortcutsHandler> createState() =>
      _KeyboardShortcutsHandlerState();
}

class _KeyboardShortcutsHandlerState
    extends ConsumerState<KeyboardShortcutsHandler> {
  late final FocusNode _focusNode;
  KeyEvent? _lastHandledKeyEvent;

  @override
  void initState() {
    super.initState();
    _focusNode = FocusNode(debugLabel: 'KeyboardShortcutsHandlerFocusNode');
    HardwareKeyboard.instance.addHandler(_handleHardwareKeyEvent);
  }

  @override
  void dispose() {
    HardwareKeyboard.instance.removeHandler(_handleHardwareKeyEvent);
    _focusNode.dispose();
    super.dispose();
  }

  bool _handleHardwareKeyEvent(KeyEvent event) {
    if (!mounted) {
      return false;
    }
    final ModalRoute<dynamic>? route = ModalRoute.of(context);
    if (route != null && !route.isCurrent) {
      return false;
    }
    _handleKeyEvent(event);
    return false;
  }

  void _handleKeyEvent(KeyEvent event) {
    if (event is! KeyDownEvent || identical(event, _lastHandledKeyEvent)) {
      return;
    }
    _lastHandledKeyEvent = event;

    final kb = HardwareKeyboard.instance;
    final keybindingsState = ref.read(keybindingsProvider);
    final isPrimary = PlatformUtils.isPrimaryModifierPressed(kb);
    final stroke = KeybindingsNotifier.keyEventToNormalizedStroke(
      event,
      isCtrlPressed:
          kb.isControlPressed || (!keybindingsState.isMacOs && isPrimary),
      isAltPressed: kb.isAltPressed,
      isShiftPressed: kb.isShiftPressed,
      isMetaPressed:
          kb.isMetaPressed || (keybindingsState.isMacOs && isPrimary),
    );
    if (stroke == null) {
      return;
    }

    if ((stroke == 'ctrl+`' || stroke == 'meta+`') &&
        MediaQuery.sizeOf(context).width >= LayoutConstants.desktopBreakpoint) {
      ref.read(desktopLayoutProvider.notifier).toggleShell();
      return;
    }

    final resolvedAction =
        ref.read(keybindingsProvider.notifier).resolveKeystrokeString(stroke);
    if (resolvedAction == null) {
      return;
    }

    _executeResolvedAction(resolvedAction);
  }

  void _executeResolvedAction(KeyActionKind action) {
    switch (action) {
      case KeyActionKind.appQuickEntry:
        QuickEntryDialog.show(context);
      case KeyActionKind.appNewConversation:
        final String preset = ref.read(settingsProvider).activePreset;
        ref
            .read(conversationListProvider.notifier)
            .createConversation(preset)
            .then((id) {
          if (id != null) {
            ref.read(routerProvider.notifier).openConversation(id);
            ref.read(chatProvider.notifier).loadConversation(id);
          }
        });
      case KeyActionKind.appCommandPalette:
        DesktopCommandPaletteDialog.show(context);
      case KeyActionKind.appSearchConversations:
        SearchModal.show(context);
      case KeyActionKind.appToggleLeftRail:
        ref.read(desktopLayoutProvider.notifier).toggleLeft();
      case KeyActionKind.appToggleRightInspector:
        ref.read(desktopLayoutProvider.notifier).toggleRight();
      case KeyActionKind.appShortcutsHelp:
        ShortcutsHelpDialog.show(context);
      case KeyActionKind.appToggleStudio:
        ref.read(studioProvider.notifier).toggleStudio();
        ref.read(desktopLayoutProvider.notifier).toggleRight();
      case KeyActionKind.appWorkbenchTab1:
        ref
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.studio);
      case KeyActionKind.appWorkbenchTab2:
        ref
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.files);
      case KeyActionKind.appWorkbenchTab3:
        ref
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.diffReview);
      case KeyActionKind.appWorkbenchTab4:
        ref
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.timeline);
      case KeyActionKind.appWorkbenchTab5:
        ref
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.swarm);
      case KeyActionKind.appWorkbenchTab6:
        ref
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.telemetry);
      default:
        break;
    }
  }

  @override
  Widget build(BuildContext context) {
    return KeyboardListener(
      focusNode: _focusNode,
      autofocus: true,
      onKeyEvent: _handleKeyEvent,
      child: widget.child,
    );
  }
}

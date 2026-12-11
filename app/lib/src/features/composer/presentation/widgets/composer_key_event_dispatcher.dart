import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../domain/prompt_history_controller.dart';
import '../../models/slash_command.dart';
import '../../providers/composer_provider.dart';
import '../composer_key_actions.dart';
import '../composer_overlay_popups.dart';
import '../slash_command_autocomplete.dart';
import 'composer_clipboard_paster.dart';
import 'composer_history_navigator.dart';

/// Dispatches hardware key events for the composer input field:
/// handles clipboard paste shortcuts, autocomplete trigger popups, history backlog navigation,
/// Shift+Tab agent cycling, Escape dismissal, and Enter/Shift+Enter submission.
class ComposerKeyEventDispatcher {
  final WidgetRef ref;
  final BuildContext context;
  final TextEditingController controller;
  final ComposerClipboardPaster clipboardPaster;
  final ComposerHistoryNavigator historyNavigator;
  final PromptHistoryController historyController;
  final ValueGetter<ComposerActiveTriggerToken?> activeTriggerToken;
  final ValueGetter<List<ComposerMentionCandidate>> effectiveMentionCatalog;
  final ValueGetter<int> getSelectedPopupIndex;
  final ValueChanged<int> setSelectedPopupIndex;
  final ValueChanged<ComposerActiveTriggerToken?> setDismissedPopup;
  final ValueGetter<bool> getInlineShellMode;
  final ValueChanged<bool> setInlineShellMode;
  final VoidCallback cycleAgentProfile;
  final ValueChanged<SlashCommand> onSlashCommandSelect;
  final ValueChanged<SlashCommandOption> onSlashOptionSelect;
  final ValueChanged<ComposerMentionCandidate> onMentionSelect;
  final ValueChanged<bool> setLeadingActionsCollapsed;
  final VoidCallback onSubmitOrQueue;
  final VoidCallback onInsertNewline;

  const ComposerKeyEventDispatcher({
    required this.ref,
    required this.context,
    required this.controller,
    required this.clipboardPaster,
    required this.historyNavigator,
    required this.historyController,
    required this.activeTriggerToken,
    required this.effectiveMentionCatalog,
    required this.getSelectedPopupIndex,
    required this.setSelectedPopupIndex,
    required this.setDismissedPopup,
    required this.getInlineShellMode,
    required this.setInlineShellMode,
    required this.cycleAgentProfile,
    required this.onSlashCommandSelect,
    required this.onSlashOptionSelect,
    required this.onMentionSelect,
    required this.setLeadingActionsCollapsed,
    required this.onSubmitOrQueue,
    required this.onInsertNewline,
  });

  ComposerEnterAction resolveEnterAction(KeyEvent event) =>
      resolveComposerEnterAction(
        event: event,
        isComposingRangeValid: controller.value.isComposingRangeValid,
      );

  KeyEventResult? _handlePopupNavigation(KeyEvent event) {
    final ComposerActiveTriggerToken? trigger = activeTriggerToken();
    final List<SlashCommand> availableCatalog =
        ref.read(composerProvider.notifier).availableCommands;
    final List<SlashCommand> effectiveCatalog = availableCatalog.isNotEmpty
        ? availableCatalog
        : SlashCommand.defaultCommands;
    final List<SlashCommand> slashMatches =
        trigger?.kind == ComposerPopupKind.slashCommand
            ? SlashCommandAutocomplete.filterCommands(
                effectiveCatalog,
                trigger!.query,
              )
            : const <SlashCommand>[];
    final List<SlashCommandOption> slashOptionMatches =
        trigger?.kind == ComposerPopupKind.slashOption &&
                trigger?.parentCommand != null
            ? SlashCommandOptionCatalog.filterOptions(
                trigger!.parentCommand!,
                trigger.query,
              )
            : const <SlashCommandOption>[];
    final List<ComposerMentionCandidate> mentionMatches =
        trigger?.kind == ComposerPopupKind.atMention
            ? ComposerMentionCandidate.filterCandidates(
                effectiveMentionCatalog(),
                trigger!.query,
              )
            : const <ComposerMentionCandidate>[];
    final int popupCount = switch (trigger?.kind) {
      ComposerPopupKind.slashCommand => slashMatches.length,
      ComposerPopupKind.slashOption => slashOptionMatches.length,
      ComposerPopupKind.atMention => mentionMatches.length,
      null => 0,
    };

    final TextSelection selection = controller.selection;
    final bool isCaretCollapsedAtEnd = selection.isValid &&
        selection.isCollapsed &&
        selection.baseOffset == controller.text.length;

    final ComposerKeyNavDecision navDecision = resolveComposerKeyNavigation(
      event: event,
      isPopupOpen: popupCount > 0,
      isInlineShellMode: getInlineShellMode(),
      isQueueStepMode: ref.read(composerProvider).isAddingQueueStep,
      isCaretCollapsedAtEnd: isCaretCollapsedAtEnd,
      isComposerTextEmpty: controller.text.isEmpty,
      isShiftPressed: HardwareKeyboard.instance.isShiftPressed,
      isControlPressed: HardwareKeyboard.instance.isControlPressed,
      isAltPressed: HardwareKeyboard.instance.isAltPressed,
      isMetaPressed: HardwareKeyboard.instance.isMetaPressed,
    );

    switch (navDecision) {
      case ComposerKeyNavDecision.cycleAgentProfile:
        if (event is KeyDownEvent) cycleAgentProfile();
        return KeyEventResult.handled;
      case ComposerKeyNavDecision.moveUp:
        final int curr = getSelectedPopupIndex();
        setSelectedPopupIndex((curr - 1 + popupCount) % popupCount);
        return KeyEventResult.handled;
      case ComposerKeyNavDecision.moveDown:
        final int curr = getSelectedPopupIndex();
        setSelectedPopupIndex((curr + 1) % popupCount);
        return KeyEventResult.handled;
      case ComposerKeyNavDecision.acceptSelection:
        if (event is KeyDownEvent && trigger != null) {
          final int curr = getSelectedPopupIndex();
          final int idx = curr.clamp(0, popupCount - 1);
          switch (trigger.kind) {
            case ComposerPopupKind.slashCommand:
              final SlashCommand selectedCmd = slashMatches[idx];
              final bool isEnterKey =
                  event.logicalKey == LogicalKeyboardKey.enter ||
                      event.logicalKey == LogicalKeyboardKey.numpadEnter;
              if (isEnterKey &&
                  controller.text.trim().toLowerCase() ==
                      selectedCmd.commandLower) {
                setDismissedPopup(trigger);
                setSelectedPopupIndex(0);
                onSubmitOrQueue();
              } else {
                onSlashCommandSelect(selectedCmd);
              }
            case ComposerPopupKind.slashOption:
              final SlashCommandOption selectedOption = slashOptionMatches[idx];
              final bool isEnterKey =
                  event.logicalKey == LogicalKeyboardKey.enter ||
                      event.logicalKey == LogicalKeyboardKey.numpadEnter;
              if (isEnterKey &&
                  trigger.query.isNotEmpty &&
                  trigger.query.trim().toLowerCase() ==
                      selectedOption.value.toLowerCase()) {
                setDismissedPopup(trigger);
                setSelectedPopupIndex(0);
                onSubmitOrQueue();
              } else {
                onSlashOptionSelect(selectedOption);
              }
            case ComposerPopupKind.atMention:
              onMentionSelect(mentionMatches[idx]);
          }
        }
        return KeyEventResult.handled;
      case ComposerKeyNavDecision.dismissPopup:
        if (trigger != null) {
          setDismissedPopup(trigger);
          setSelectedPopupIndex(0);
        }
        return KeyEventResult.handled;
      case ComposerKeyNavDecision.exitInlineShellMode:
        setInlineShellMode(false);
        return KeyEventResult.handled;
      case ComposerKeyNavDecision.exitQueueStepMode:
        ref.read(composerProvider.notifier).cancelQueueStepMode();
        final String nextText = ref.read(composerProvider).displayText;
        if (controller.text != nextText) {
          controller.value = TextEditingValue(
            text: nextText,
            selection: TextSelection.collapsed(offset: nextText.length),
          );
          setLeadingActionsCollapsed(nextText.isNotEmpty);
        }
        return KeyEventResult.handled;
      case ComposerKeyNavDecision.unhandled:
        return null;
    }
  }

  KeyEventResult? _handleHistoryArrowKeys(KeyEvent event) {
    if (event.logicalKey == LogicalKeyboardKey.arrowUp) {
      final String text = controller.text;
      final TextSelection selection = controller.selection;
      final int cursorOffset = selection.isValid
          ? selection.baseOffset.clamp(0, text.length)
          : text.length;
      if (!text.substring(0, cursorOffset).contains('\n')) {
        historyNavigator.syncConversationPromptsIfNeeded();
        final ComposerNotifier notifier = ref.read(composerProvider.notifier);
        final String? backlogVisible = notifier.scrollBacklogUp(text);
        if (backlogVisible != null) {
          setLeadingActionsCollapsed(backlogVisible.isNotEmpty);
          controller.value = TextEditingValue(
            text: backlogVisible,
            selection: TextSelection.collapsed(offset: backlogVisible.length),
          );
          return KeyEventResult.handled;
        }
        final String? recalled =
            historyController.navigateUp(text, isAtFirstLine: true);
        if (recalled != null) {
          final String visible = notifier.replaceDraftFromSnapshot(recalled);
          setLeadingActionsCollapsed(visible.isNotEmpty);
          controller.value = TextEditingValue(
            text: visible,
            selection: TextSelection.collapsed(offset: visible.length),
          );
          return KeyEventResult.handled;
        }
      }
    } else if (event.logicalKey == LogicalKeyboardKey.arrowDown) {
      final String text = controller.text;
      final TextSelection selection = controller.selection;
      final int cursorOffset = selection.isValid
          ? selection.extentOffset.clamp(0, text.length)
          : text.length;
      if (!text.substring(cursorOffset).contains('\n')) {
        historyNavigator.syncConversationPromptsIfNeeded();
        final ComposerNotifier notifier = ref.read(composerProvider.notifier);
        final String? backlogVisible = notifier.scrollBacklogDown(text);
        if (backlogVisible != null) {
          setLeadingActionsCollapsed(backlogVisible.isNotEmpty);
          controller.value = TextEditingValue(
            text: backlogVisible,
            selection: TextSelection.collapsed(offset: backlogVisible.length),
          );
          return KeyEventResult.handled;
        }
        final String? recalled =
            historyController.navigateDown(text, isAtLastLine: true);
        if (recalled != null) {
          final String visible = notifier.replaceDraftFromSnapshot(recalled);
          setLeadingActionsCollapsed(visible.isNotEmpty);
          controller.value = TextEditingValue(
            text: visible,
            selection: TextSelection.collapsed(offset: visible.length),
          );
          return KeyEventResult.handled;
        }
      }
    }
    return null;
  }

  KeyEventResult handleFocusKeyEvent(FocusNode node, KeyEvent event) {
    if (event is KeyDownEvent &&
        event.logicalKey == LogicalKeyboardKey.keyV &&
        (HardwareKeyboard.instance.isControlPressed ||
            HardwareKeyboard.instance.isMetaPressed)) {
      if (clipboardPaster.handleDebugClipboardImage()) {
        return KeyEventResult.handled;
      }
      unawaited(
        clipboardPaster.tryPasteClipboardAsync(node.context ?? context),
      );
      return KeyEventResult.handled;
    }

    if (!controller.value.isComposingRangeValid) {
      final KeyEventResult? popupResult = _handlePopupNavigation(event);
      if (popupResult != null) return popupResult;
    }

    if (!controller.value.isComposingRangeValid &&
        (event is KeyDownEvent || event is KeyRepeatEvent)) {
      final KeyEventResult? historyResult = _handleHistoryArrowKeys(event);
      if (historyResult != null) return historyResult;
    }

    final ComposerEnterAction action = resolveEnterAction(event);
    if (action == ComposerEnterAction.ignore) return KeyEventResult.ignored;
    if (event is! KeyDownEvent) return KeyEventResult.handled;
    switch (action) {
      case ComposerEnterAction.insertNewline:
        onInsertNewline();
      case ComposerEnterAction.submit:
        onSubmitOrQueue();
      case ComposerEnterAction.ignore:
        return KeyEventResult.ignored;
    }
    return KeyEventResult.handled;
  }
}

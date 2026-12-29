import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/composer_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/providers/ferris_mood_provider.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../core/utils/file_ingestion_helper.dart';
import '../../chat/presentation/widgets/chat_app_bar_actions.dart';
import '../../chat/providers/chat_provider.dart';
import '../../chat/providers/runs_provider.dart';
import '../../chat/widgets/attachment_tray.dart';
import '../../ferris_game/providers/ferris_game_provider.dart';
import '../../model/providers/model_manager_provider.dart';
import '../../platform/clipboard_service.dart';
import '../../project/providers/project_provider.dart';
import '../domain/composer_ghost_completion.dart';
import '../domain/composer_inline_tokenizer.dart';
import '../domain/prompt_history_controller.dart';
import '../models/composer_drop_payload.dart';
import '../models/context_budget.dart';
import '../models/slash_command.dart';
import '../models/trajectory_quote_link.dart';
import '../providers/composer_provider.dart';
import '../providers/context_budget_provider.dart';
import 'composer_overlay_popups.dart';
import 'context_budget_bar.dart' show LiveContextBudgetScope;
import 'multimodal_attachment_sheet.dart';
import 'queue_pill_bar.dart';
import 'rich_composer_text_controller.dart';
import 'slash_command_autocomplete.dart';
import 'slash_commands_sheet.dart';
import 'widgets/composer_attachment_tray_section.dart';
import 'widgets/composer_clipboard_paster.dart';
import 'widgets/composer_history_navigator.dart';
import 'widgets/composer_input_capsule.dart';
import 'widgets/composer_key_event_dispatcher.dart';
import 'widgets/composer_status_banners.dart';
import 'widgets/composer_submission_coordinator.dart';
import 'widgets/composer_thinking_and_tts_pills.dart';
import 'widgets/composer_toolbar.dart';
import 'widgets/external_composer_drop_zone.dart';
import 'widgets/model_picker_pill.dart';

export '../../chat/widgets/attachment_tray.dart';
export '../../platform/capability_gap_card.dart';
export '../../platform/long_paste_dialog.dart';
export '../models/composer_drop_payload.dart';
export 'composer_overlay_popups.dart';
export 'prompt_history_sheet.dart';
export 'slash_command_autocomplete.dart';
export 'tts_player_bar.dart';
export 'widgets/composer_attachment_tray_section.dart';
export 'widgets/composer_clipboard_paster.dart';
export 'widgets/composer_history_navigator.dart';
export 'widgets/composer_key_event_dispatcher.dart';
export 'widgets/composer_status_banners.dart';
export 'widgets/composer_submission_coordinator.dart';
export 'widgets/composer_thinking_and_tts_pills.dart';
export 'widgets/external_composer_drop_zone.dart';

/// Keyboard-aware multi-line composer with thinking mode pill, voice dictation, multimodal attachments, and context gauge.
class ChatComposer extends ConsumerStatefulWidget {
  final bool isStreaming;
  final bool isTurnPaused;
  final int? totalContextTokens;
  final ValueChanged<String> onSubmit;
  final void Function(String prompt, List<WireAttachment> attachments)?
      onSubmitWithAttachments;
  final VoidCallback onStop;
  final VoidCallback? onTogglePauseTurn;
  final VoidCallback? onAttachFile;
  final PromptHistoryController? promptHistoryController;
  final bool isDragHovering;
  final List<ComposerMentionCandidate>? mentionCatalog;
  final ComposerAgentProfile initialAgentProfile;
  final ValueChanged<ComposerAgentProfile>? onAgentProfileChanged;
  final ValueChanged<bool>? onInlineShellModeChanged;

  const ChatComposer({
    super.key,
    required this.isStreaming,
    this.isTurnPaused = false,
    this.totalContextTokens,
    required this.onSubmit,
    this.onSubmitWithAttachments,
    required this.onStop,
    this.onTogglePauseTurn,
    this.onAttachFile,
    this.promptHistoryController,
    this.isDragHovering = false,
    this.mentionCatalog,
    this.initialAgentProfile = ComposerAgentProfile.build,
    this.onAgentProfileChanged,
    this.onInlineShellModeChanged,
  });

  @override
  ConsumerState<ChatComposer> createState() => _ChatComposerState();
}

class _ChatComposerState extends ConsumerState<ChatComposer> {
  late final RichComposerTextController _controller;
  late final FocusNode _focusNode;
  late final ComposerClipboardPaster _clipboardPaster;
  late final ComposerHistoryNavigator _historyNavigator;
  late final ComposerSubmissionCoordinator _submissionCoordinator;
  late final ComposerKeyEventDispatcher _keyEventDispatcher;

  static const Duration _programmaticPasteSyncGuardWindow =
      Duration(milliseconds: 350);

  bool _isFocused = false;
  bool _areLeadingActionsCollapsed = false;
  bool _dragHoverActive = false;
  late ComposerAgentProfile _agentProfile = widget.initialAgentProfile;
  bool _inlineShellMode = false;
  int _selectedPopupIndex = 0;
  ComposerPopupKind? _dismissedPopupKind;
  String? _dismissedPopupParentCommand;
  String? _dismissedPopupQuery;
  TextSelection? _pendingSheetSelection;
  ComposerActiveTriggerToken? _pendingSheetTrigger;
  ComposerActiveTriggerToken? _lastObservedTrigger;
  String _lastObservedControllerText = '';
  TextSelection _lastObservedSelection = const TextSelection.collapsed(
    offset: -1,
  );
  DateTime? _programmaticPasteGuardUntil;
  String? _programmaticPastedText;

  List<SlashCommand> _effectiveSlashCommands() {
    final List<SlashCommand> available =
        ref.read(composerProvider.notifier).availableCommands;
    return available.isNotEmpty ? available : SlashCommand.defaultCommands;
  }

  bool get _isDragHovering => _dragHoverActive || widget.isDragHovering;
  List<ComposerMentionCandidate> _buildDynamicMentionCatalog() {
    final List<ComposerMentionCandidate>? injected = widget.mentionCatalog;
    if (injected != null) {
      return injected;
    }
    final List<ComposerMentionCandidate> candidates =
        <ComposerMentionCandidate>[];
    final Set<String> seenHandles = <String>{};

    final projectState = ref.read(projectProvider);
    final loadedFiles = ref.read(projectProvider.notifier).allLoadedFileItems;
    final files =
        loadedFiles.isNotEmpty ? loadedFiles : projectState.currentFiles;
    for (final file in files) {
      if (file.isDirectory) continue;
      final String cleanPath = file.path.trim();
      if (cleanPath.isEmpty) continue;
      final String handle = '@$cleanPath';
      if (seenHandles.add(handle)) {
        candidates.add(
          ComposerMentionCandidate(
            handle: handle,
            title: file.name,
            subtitle: cleanPath,
            category: ComposerMentionCategory.file,
          ),
        );
      }
    }

    final runsState = ref.read(runsProvider);
    for (final run in runsState.runs) {
      if (run.spec.parent == null) continue;
      final bool isActive = run.status.map(
        queued: (_) => true,
        running: (_) => true,
        yielded: (_) => true,
        completed: (_) => false,
        stopped: (_) => false,
        failed: (_) => false,
      );
      if (!isActive) continue;
      final String runId = run.id.field0.trim();
      if (runId.isEmpty) continue;
      final String handle = '@agent:$runId';
      if (seenHandles.add(handle)) {
        candidates.add(
          ComposerMentionCandidate(
            handle: handle,
            title: runId,
            subtitle: run.spec.model.model,
            category: ComposerMentionCategory.subagent,
          ),
        );
      }
    }

    return candidates.isEmpty
        ? ComposerMentionCandidate.defaultCatalog
        : candidates;
  }

  List<ComposerMentionCandidate> get _effectiveMentionCatalog =>
      _buildDynamicMentionCatalog();

  PromptHistoryController get _historyController =>
      widget.promptHistoryController ??
      ref.read(promptHistoryControllerProvider);

  @override
  void initState() {
    super.initState();
    PlatformClipboardService.ensurePasteListenerInstalled();
    _controller = RichComposerTextController();
    _controller.updateKnownSlashCommands(_effectiveSlashCommands());
    _controller.addListener(_handleControllerChanged);
    _focusNode = FocusNode(onKeyEvent: _handleFocusKeyEvent);
    _focusNode.addListener(_handleFocusChange);
    _clipboardPaster = ComposerClipboardPaster(
      ref: ref,
      controller: _controller,
      onTextInserted: (String nextText) {
        if (mounted) {
          _programmaticPastedText = nextText;
          _programmaticPasteGuardUntil =
              DateTime.now().add(_programmaticPasteSyncGuardWindow);
          setState(() => _areLeadingActionsCollapsed = nextText.isNotEmpty);
          WidgetsBinding.instance.addPostFrameCallback((_) {
            if (mounted && !ref.read(ferrisGameProvider).isOverlayOpen) {
              _focusNode.requestFocus();
            }
          });
        }
      },
    );
    _historyNavigator = ComposerHistoryNavigator(
      ref: ref,
      controller: _controller,
      historyController: _historyController,
      onLeadingActionsCollapsedChanged: (bool collapsed) {
        if (mounted) setState(() => _areLeadingActionsCollapsed = collapsed);
      },
      onSend: _handleSend,
    );
    _submissionCoordinator = ComposerSubmissionCoordinator(
      ref: ref,
      controller: _controller,
      historyController: _historyController,
      onSubmit: widget.onSubmit,
      onSubmitWithAttachments: widget.onSubmitWithAttachments,
      getInlineShellMode: () => _inlineShellMode,
      setInlineShellMode: _setInlineShellMode,
      setLeadingActionsCollapsed: (bool collapsed) {
        if (mounted) setState(() => _areLeadingActionsCollapsed = collapsed);
      },
      syncControllerFromComposer: _syncControllerFromComposer,
    );
    _keyEventDispatcher = ComposerKeyEventDispatcher(
      ref: ref,
      context: context,
      controller: _controller,
      clipboardPaster: _clipboardPaster,
      historyNavigator: _historyNavigator,
      historyController: _historyController,
      activeTriggerToken: _activeTriggerToken,
      effectiveMentionCatalog: () => _effectiveMentionCatalog,
      getSelectedPopupIndex: () => _selectedPopupIndex,
      setSelectedPopupIndex: (int idx) =>
          setState(() => _selectedPopupIndex = idx),
      setDismissedPopup: (ComposerActiveTriggerToken? trigger) {
        setState(() {
          _dismissedPopupKind = trigger?.kind;
          _dismissedPopupParentCommand = trigger?.parentCommand;
          _dismissedPopupQuery = trigger?.query;
          _selectedPopupIndex = 0;
        });
      },
      getInlineShellMode: () => _inlineShellMode,
      setInlineShellMode: _setInlineShellMode,
      cycleAgentProfile: _cycleAgentProfile,
      onSlashCommandSelect: _handleSlashCommandSelect,
      onSlashOptionSelect: _handleSlashOptionSelect,
      onMentionSelect: _handleMentionSelect,
      setLeadingActionsCollapsed: (bool collapsed) {
        if (mounted) setState(() => _areLeadingActionsCollapsed = collapsed);
      },
      onSubmitOrQueue: _submitOrQueue,
      onInsertNewline: _submissionCoordinator.insertNewline,
    );
    if (SlashCommand.warmUp() == 0) {
      debugPrint('SlashCommand catalog unexpectedly empty');
    }
  }

  void _handleFocusChange() {
    if (mounted && _isFocused != _focusNode.hasFocus) {
      setState(() => _isFocused = _focusNode.hasFocus);
      if (_focusNode.hasFocus) {
        final activeConvId =
            ref.read(composerProvider.notifier).activeConversationId;
        if (activeConvId != null && activeConvId.isNotEmpty) {
          unawaited(
            ref.read(backendServiceProvider).setForeground(activeConvId),
          );
        }
      }
    }
  }

  void _handleControllerChanged() {
    if (!mounted) return;
    final String currentText = _controller.text;
    final TextSelection currentSelection = _controller.selection;
    final ComposerActiveTriggerToken? nextTrigger = _activeTriggerToken();
    final bool textChanged = currentText != _lastObservedControllerText;
    final bool triggerChanged = nextTrigger != _lastObservedTrigger;
    final bool selectionChanged = currentSelection != _lastObservedSelection;
    final bool hasTriggerContext =
        nextTrigger != null || _lastObservedTrigger != null;
    _lastObservedControllerText = currentText;
    _lastObservedTrigger = nextTrigger;
    _lastObservedSelection = currentSelection;
    if (!textChanged &&
        (triggerChanged || (selectionChanged && hasTriggerContext))) {
      setState(() {
        if (triggerChanged) {
          _selectedPopupIndex = 0;
        }
      });
    }
  }

  @override
  void dispose() {
    _focusNode.removeListener(_handleFocusChange);
    _controller.removeListener(_handleControllerChanged);
    _controller.dispose();
    _focusNode.dispose();
    super.dispose();
  }

  ComposerActiveTriggerToken? _activeTriggerToken() {
    final String currentText = _controller.text;
    final int cursor = _controller.selection.isValid
        ? _controller.selection.baseOffset.clamp(0, currentText.length)
        : currentText.length;
    final ComposerActiveTriggerToken? token =
        SlashCommandAutocomplete.extractActiveTriggerToken(
      text: currentText,
      cursorOffset: cursor,
    );
    if (token != null &&
        _dismissedPopupKind == token.kind &&
        _dismissedPopupParentCommand == token.parentCommand &&
        _dismissedPopupQuery == token.query) {
      return null;
    }
    return token;
  }

  void _cycleAgentProfile() {
    setState(() => _agentProfile = _agentProfile.nextProfile);
    widget.onAgentProfileChanged?.call(_agentProfile);
  }

  void _setInlineShellMode(bool enabled) {
    if (_inlineShellMode == enabled) return;
    setState(() => _inlineShellMode = enabled);
    widget.onInlineShellModeChanged?.call(enabled);
  }

  void _handleMentionSelect(
    ComposerMentionCandidate candidate, {
    ComposerActiveTriggerToken? overrideTrigger,
  }) {
    final ComposerActiveTriggerToken? token =
        overrideTrigger ?? _activeTriggerToken();
    if (token == null) return;
    final ({String text, int cursorOffset}) replaced =
        SlashCommandAutocomplete.replaceTriggerToken(
      text: _controller.text,
      token: token,
      replacement: candidate.handle,
    );
    setState(() {
      _selectedPopupIndex = 0;
      _dismissedPopupKind = null;
      _dismissedPopupParentCommand = null;
      _dismissedPopupQuery = null;
      _areLeadingActionsCollapsed = true;
    });
    _controller.value = TextEditingValue(
      text: replaced.text,
      selection: TextSelection.collapsed(offset: replaced.cursorOffset),
    );
    ref.read(composerProvider.notifier).updateText(replaced.text);
    _focusNode.requestFocus();
  }

  void _handleSlashOptionSelect(
    SlashCommandOption option, {
    ComposerActiveTriggerToken? overrideTrigger,
  }) {
    final ComposerActiveTriggerToken? token =
        overrideTrigger ?? _activeTriggerToken();
    if (token == null || token.kind != ComposerPopupKind.slashOption) return;
    final ({String text, int cursorOffset}) replaced =
        SlashCommandAutocomplete.replaceTriggerToken(
      text: _controller.text,
      token: token,
      replacement: option.value,
    );
    setState(() {
      _selectedPopupIndex = 0;
      _dismissedPopupKind = null;
      _dismissedPopupParentCommand = null;
      _dismissedPopupQuery = null;
      _areLeadingActionsCollapsed = true;
    });
    _lastObservedControllerText = replaced.text;
    _controller.value = TextEditingValue(
      text: replaced.text,
      selection: TextSelection.collapsed(offset: replaced.cursorOffset),
    );
    _lastObservedTrigger = _activeTriggerToken();
    ref.read(composerProvider.notifier).updateText(replaced.text);
    _focusNode.requestFocus();
  }

  void _handleSlashCommandSelect(SlashCommand cmd) {
    final TextSelection effectiveSelection =
        _pendingSheetSelection ?? _controller.selection;
    final ComposerActiveTriggerToken? effectiveTrigger =
        _pendingSheetTrigger ?? _activeTriggerToken();
    _pendingSheetSelection = null;
    _pendingSheetTrigger = null;
    final ({String text, int cursorOffset}) result = insertSlashCommandAtCursor(
      text: _controller.text,
      selection: effectiveSelection,
      command: cmd,
      activeTrigger: effectiveTrigger,
    );
    setState(() {
      _selectedPopupIndex = 0;
      _dismissedPopupKind = null;
      _dismissedPopupParentCommand = null;
      _dismissedPopupQuery = null;
      _areLeadingActionsCollapsed = true;
    });
    _lastObservedControllerText = result.text;
    _controller.value = TextEditingValue(
      text: result.text,
      selection: TextSelection.collapsed(offset: result.cursorOffset),
    );
    _lastObservedTrigger = _activeTriggerToken();
    ref.read(composerProvider.notifier).updateText(result.text);
    _focusNode.requestFocus();
  }

  bool _hasReadyModel({bool watch = false}) =>
      _submissionCoordinator.hasReadyModel(watch: watch);

  void _handleSend() => _submissionCoordinator.handleSend(context);

  void _handleQueue() => _submissionCoordinator.handleQueue();

  void _submitOrQueue() {
    if (widget.isStreaming || ref.read(composerProvider).isAddingQueueStep) {
      _handleQueue();
    } else {
      _handleSend();
    }
    _focusNode.requestFocus();
  }

  void _syncControllerFromComposer({int? cursorOffset}) {
    final String nextText = ref.read(composerProvider).displayText;
    final int targetOffset =
        (cursorOffset ?? nextText.length).clamp(0, nextText.length);
    _areLeadingActionsCollapsed = nextText.isNotEmpty;
    _lastObservedControllerText = nextText;
    _controller.value = TextEditingValue(
      text: nextText,
      selection: TextSelection.collapsed(offset: targetOffset),
    );
    _lastObservedTrigger = _activeTriggerToken();
  }

  KeyEventResult _handleFocusKeyEvent(FocusNode node, KeyEvent event) {
    if (event is KeyDownEvent &&
        event.logicalKey != LogicalKeyboardKey.keyV &&
        event.logicalKey != LogicalKeyboardKey.controlLeft &&
        event.logicalKey != LogicalKeyboardKey.controlRight &&
        event.logicalKey != LogicalKeyboardKey.metaLeft &&
        event.logicalKey != LogicalKeyboardKey.metaRight) {
      _programmaticPasteGuardUntil = null;
      _programmaticPastedText = null;
    }
    return _keyEventDispatcher.handleFocusKeyEvent(node, event);
  }

  void _listenComposerFocusRequests() {
    ref.listen<ComposerState>(composerProvider, (
      ComposerState? previous,
      ComposerState next,
    ) {
      if (previous == null ||
          !identical(next.quoteLinks, previous.quoteLinks)) {
        if (next.quoteLinks.isNotEmpty) {
          WidgetsBinding.instance.addPostFrameCallback((_) {
            if (!mounted) return;
            ref
                .read(composerProvider.notifier)
                .reconcileTrajectoryRefsWithMessages(
                  ref.read(chatProvider).messages.map((m) => m.id).toSet(),
                );
          });
        }
      }
      if (previous != null &&
          (next.isRecordingVoice || previous.isRecordingVoice) &&
          next.displayText != previous.displayText &&
          _controller.text != next.displayText) {
        _syncControllerFromComposer();
      }
      if (previous != null &&
          next.focusRequestVersion != previous.focusRequestVersion) {
        if (ref.read(ferrisGameProvider).isOverlayOpen) {
          return;
        }
        _focusNode.requestFocus();
        WidgetsBinding.instance.addPostFrameCallback((_) {
          if (mounted && !ref.read(ferrisGameProvider).isOverlayOpen) {
            _focusNode.requestFocus();
          }
        });
      }
    });
  }

  void _listenModelReadiness() {
    ref.listen<ModelManagerState>(modelManagerProvider, (
      ModelManagerState? previous,
      ModelManagerState next,
    ) {
      if (previous == null || !(ModalRoute.of(context)?.isCurrent ?? true)) {
        return;
      }
      final bool modelBecameReady =
          (!previous.hasActiveModel && next.hasActiveModel) ||
              next.models.any(
                (m) =>
                    m.isReady &&
                    previous.models.any(
                      (p) => p.id == m.id && (p.isDownloading || p.isRepacking),
                    ),
              );
      if (modelBecameReady) {
        unawaited(
          ref.read(chatProvider.notifier).drainQueuedTurnsIfModelReady(),
        );
      }
    });
  }

  void _handleDropAccept(DragTargetDetails<Object> details) {
    if (_dragHoverActive) setState(() => _dragHoverActive = false);
    final int? cursorOffset =
        _controller.selection.isValid ? _controller.selection.baseOffset : null;
    ComposerDropHandler.applyDropToComposer(
      ref: ref,
      data: details.data,
      cursorOffset: cursorOffset,
      onSyncController: _syncControllerFromComposer,
      onCursorUpdated: (int nextOffset) =>
          _syncControllerFromComposer(cursorOffset: nextOffset),
    );
  }

  void _handleExternalPayloadDrop(ComposerDropPayload payload) {
    if (_dragHoverActive) setState(() => _dragHoverActive = false);
    final int? cursorOffset =
        _controller.selection.isValid ? _controller.selection.baseOffset : null;
    ComposerDropHandler.applyDropToComposer(
      ref: ref,
      data: payload,
      cursorOffset: cursorOffset,
      onSyncController: _syncControllerFromComposer,
      onCursorUpdated: (int nextOffset) =>
          _syncControllerFromComposer(cursorOffset: nextOffset),
    );
  }

  _ResolvedComposerPopupState _resolveActivePopupState() {
    final ComposerActiveTriggerToken? trigger = _activeTriggerToken();
    final List<SlashCommand> slashItems =
        trigger?.kind == ComposerPopupKind.slashCommand
            ? SlashCommandAutocomplete.filterCommands(
                _effectiveSlashCommands(),
                trigger!.query,
              )
            : const <SlashCommand>[];
    final List<SlashCommandOption> slashOptionItems =
        trigger?.kind == ComposerPopupKind.slashOption &&
                trigger?.parentCommand != null
            ? SlashCommandOptionCatalog.filterOptions(
                trigger!.parentCommand!,
                trigger.query,
              )
            : const <SlashCommandOption>[];
    final List<ComposerMentionCandidate> mentionItems =
        trigger?.kind == ComposerPopupKind.atMention
            ? ComposerMentionCandidate.filterCandidates(
                _effectiveMentionCatalog,
                trigger!.query,
              )
            : const <ComposerMentionCandidate>[];
    final int itemCount = switch (trigger?.kind) {
      ComposerPopupKind.slashCommand => slashItems.length,
      ComposerPopupKind.slashOption => slashOptionItems.length,
      ComposerPopupKind.atMention => mentionItems.length,
      null => 0,
    };
    final int clampedIndex =
        itemCount > 0 ? _selectedPopupIndex.clamp(0, itemCount - 1) : 0;
    final String? selectedCandidate = switch (trigger?.kind) {
      ComposerPopupKind.slashCommand when slashItems.isNotEmpty =>
        slashItems[clampedIndex].command,
      ComposerPopupKind.slashOption when slashOptionItems.isNotEmpty =>
        slashOptionItems[clampedIndex].value,
      ComposerPopupKind.atMention when mentionItems.isNotEmpty =>
        mentionItems[clampedIndex].handle,
      _ => null,
    };
    final String? ghostSuffix = ComposerGhostCompletion.computeGhostSuffix(
      text: _controller.text,
      selection: _controller.selection,
      trigger: trigger,
      selectedCandidate: selectedCandidate,
    );
    return _ResolvedComposerPopupState(
      trigger: trigger,
      slashItems: slashItems,
      slashOptionItems: slashOptionItems,
      mentionItems: mentionItems,
      clampedSelectedIndex: clampedIndex,
      ghostSuffix: ghostSuffix,
      hasActiveSuggestion: itemCount > 0,
    );
  }

  VoidCallback? _buildAcceptSuggestionCallback(
    _ResolvedComposerPopupState popup,
  ) {
    final ComposerActiveTriggerToken? trigger = popup.trigger;
    if (!popup.hasActiveSuggestion || trigger == null) return null;
    return switch (trigger.kind) {
      ComposerPopupKind.slashCommand => () {
          final SlashCommand cmd = popup.slashItems[popup.clampedSelectedIndex];
          _pendingSheetTrigger = trigger;
          _pendingSheetSelection = TextSelection.collapsed(
            offset: trigger.tokenEndOffset.clamp(0, _controller.text.length),
          );
          _handleSlashCommandSelect(cmd);
        },
      ComposerPopupKind.slashOption => () {
          final SlashCommandOption option =
              popup.slashOptionItems[popup.clampedSelectedIndex];
          _handleSlashOptionSelect(option, overrideTrigger: trigger);
        },
      ComposerPopupKind.atMention => () {
          final ComposerMentionCandidate candidate =
              popup.mentionItems[popup.clampedSelectedIndex];
          _handleMentionSelect(candidate, overrideTrigger: trigger);
        },
    };
  }

  double? _computeTriggerAnchorOffsetX(
    BuildContext context,
    ThemeData theme,
    ComposerActiveTriggerToken? trigger,
    ComposerState composer,
  ) {
    if (trigger == null ||
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint) {
      return null;
    }
    final double baseOriginX = ComposerInputCapsule.computeWideTextOriginX(
      areLeadingActionsCollapsed: _areLeadingActionsCollapsed,
      isRecordingVoice: composer.isRecordingVoice,
    );
    final String currentText = _controller.text;
    if (currentText.isEmpty ||
        currentText.contains('\n') ||
        trigger.tokenStartOffset <= 0) {
      return baseOriginX;
    }
    final int clampedStart =
        trigger.tokenStartOffset.clamp(0, currentText.length);
    final String prefix = currentText.substring(0, clampedStart);
    final TextStyle? effectiveTextStyle = theme.textTheme.bodyMedium?.copyWith(
      height: ComposerInputCapsule.textLineHeight,
      letterSpacing: currentText.contains('--')
          ? ThemeConstants.inlineCodeLetterSpacing
          : null,
    );
    final TextPainter painter = TextPainter(
      text: TextSpan(text: prefix, style: effectiveTextStyle),
      textDirection: Directionality.of(context),
      textScaler: MediaQuery.textScalerOf(context),
      maxLines: LayoutConstants.composerMinLines,
    );
    try {
      painter.layout();
      return baseOriginX + painter.width;
    } finally {
      painter.dispose();
    }
  }

  Widget _buildOverlayPopupsSection(
    BuildContext context,
    ThemeData theme,
    ComposerState composer,
  ) {
    final popup = _resolveActivePopupState();
    final ComposerActiveTriggerToken? trigger = popup.trigger;
    return ComposerOverlayPopups(
      activePopupKind: trigger?.kind,
      matchedSlashCommands: popup.slashItems,
      matchedSlashOptions: popup.slashOptionItems,
      activeSlashOptionCommand: trigger?.parentCommand,
      matchedMentions: popup.mentionItems,
      selectedIndex: _selectedPopupIndex,
      anchorOffsetX:
          _computeTriggerAnchorOffsetX(context, theme, trigger, composer),
      onSelectSlashCommand: _handleSlashCommandSelect,
      onSelectSlashOption: _handleSlashOptionSelect,
      onSelectMention: _handleMentionSelect,
      onDismiss: () {
        if (trigger != null) {
          setState(() {
            _dismissedPopupKind = trigger.kind;
            _dismissedPopupParentCommand = trigger.parentCommand;
            _dismissedPopupQuery = trigger.query;
            _selectedPopupIndex = 0;
          });
        }
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ComposerState composer =
        ref.watch(composerProvider.select(ComposerStaticUiSlice.new)).state;
    final ContextBudget budget = ref.watch(contextBudgetProvider);
    final List<TrajectoryQuoteLink> quoteLinks = composer.quoteLinks.isNotEmpty
        ? composer.quoteLinks
        : TrajectoryQuoteLink.extractAll(composer.text);

    _listenComposerFocusRequests();
    _listenModelReadiness();
    _controller.updateKnownSlashCommands(_effectiveSlashCommands());

    if (composer.displayText != _controller.text &&
        !_controller.value.composing.isValid) {
      _lastObservedControllerText = composer.displayText;
      _controller.value = TextEditingValue(
        text: composer.displayText,
        selection: TextSelection.collapsed(offset: composer.displayText.length),
      );
      _lastObservedTrigger = _activeTriggerToken();
      _areLeadingActionsCollapsed = composer.displayText.isNotEmpty;
    }

    return ExternalComposerDropZone(
      onHoverChanged: (bool hovering) {
        if (mounted && _dragHoverActive != hovering) {
          setState(() => _dragHoverActive = hovering);
        }
      },
      onPayloadDropped: _handleExternalPayloadDrop,
      child: DragTarget<Object>(
        onWillAcceptWithDetails: (_) {
          if (!_dragHoverActive) setState(() => _dragHoverActive = true);
          return true;
        },
        onLeave: (_) {
          if (_dragHoverActive) setState(() => _dragHoverActive = false);
        },
        onAcceptWithDetails: _handleDropAccept,
        builder: (BuildContext context, _, __) {
          final bool hasHistory = composer.backlogEntries.isNotEmpty ||
              composer.historyEntries.isNotEmpty ||
              _historyController.entries.isNotEmpty;
          return Column(
            key: const Key(ComposerConstants.composerKey),
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              const QueuePillBar(),
              Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.spacingMedium,
                ),
                child: Consumer(
                  builder: (BuildContext _, WidgetRef toolbarRef, __) {
                    final int? explicitContextTokens =
                        widget.totalContextTokens;
                    final bool hasLiveContextTokens =
                        explicitContextTokens != null
                            ? explicitContextTokens > 0
                            : toolbarRef.watch(
                                chatProvider.select((s) => s.totalTokens > 0),
                              );
                    final int toolbarUsedTokens = explicitContextTokens != null
                        ? explicitContextTokens + composer.estimatedTokens
                        : (composer.estimatedTokens > 0
                            ? composer.estimatedTokens
                            : (hasLiveContextTokens ? 1 : 0));
                    return LiveContextBudgetScope(
                      explicitContextTokens: explicitContextTokens,
                      draftTokens: composer.estimatedTokens,
                      child: ComposerToolbar(
                        usedTokens: toolbarUsedTokens,
                        budget: budget,
                        backlogCount: composer.backlogEntries.length,
                        onScrollBacklogUp: hasHistory
                            ? () => _historyNavigator.scrollBacklog(true)
                            : null,
                        onScrollBacklogDown: hasHistory
                            ? () => _historyNavigator.scrollBacklog(false)
                            : null,
                        onOpenPromptHistory: hasHistory
                            ? () => _historyNavigator.openPromptHistory(context)
                            : null,
                        modelPill: const ModelPickerPill(),
                        ttsPill: ComposerThinkingAndTtsPills.buildTtsPill(
                          toolbarRef,
                        ),
                        thinkingPill:
                            ComposerThinkingAndTtsPills.buildThinkingPill(
                          toolbarRef,
                          composer,
                        ),
                        personaPill: const TuneAssistantPill(
                          compact: true,
                          iconOnly: true,
                        ),
                      ),
                    );
                  },
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingTiny),
              if (composer.lineComments.isNotEmpty ||
                  composer.references.isNotEmpty ||
                  quoteLinks.isNotEmpty ||
                  composer.attachments.isNotEmpty ||
                  composer.isRecordingVoice ||
                  _isDragHovering)
                ComposerAttachmentTraySection(
                  composer: composer,
                  quoteLinks: quoteLinks,
                  isDragHovering: _isDragHovering,
                  onSyncController: _syncControllerFromComposer,
                ),
              ComposerStatusBanners(composer: composer),
              Builder(
                builder: (BuildContext popupContext) =>
                    _buildOverlayPopupsSection(popupContext, theme, composer),
              ),
              _buildInputBar(theme, composer),
            ],
          );
        },
      ),
    );
  }

  Widget _buildInputBar(ThemeData theme, ComposerState composer) {
    final popup = _resolveActivePopupState();
    return ComposerInputCapsule(
      controller: _controller,
      focusNode: _focusNode,
      isFocused: _isFocused,
      areLeadingActionsCollapsed: _areLeadingActionsCollapsed,
      isRecordingVoice: composer.isRecordingVoice,
      inlineShellMode: _inlineShellMode,
      isStreaming: widget.isStreaming,
      isTurnPaused: widget.isTurnPaused,
      isAddingQueueStep: composer.isAddingQueueStep,
      isEditingQueueItem: composer.editingQueueItemId != null,
      hasReadyModel: _hasReadyModel(watch: true),
      hasInlineSlashCommand: extractInlineSlashCommand(
            prompt: _controller.text,
            catalog: _effectiveSlashCommands(),
          ) !=
          null,
      hasAttachments: composer.attachments.isNotEmpty,
      canSubmit: composer.canSubmit,
      activeGhostSuffix: popup.ghostSuffix,
      onAcceptGhostSuggestion: _buildAcceptSuggestionCallback(popup),
      onUnfold: () => setState(() => _areLeadingActionsCollapsed = false),
      onFold: () => setState(() => _areLeadingActionsCollapsed = true),
      onAttachFile:
          widget.onAttachFile ?? () => MultimodalAttachmentSheet.show(context),
      onToggleVoice: () async {
        final bool wasRecording = ref.read(composerProvider).isRecordingVoice;
        final bool supportsAudio =
            ref.read(modelManagerProvider).activeModel.supportsAudio;
        await ref.read(composerProvider.notifier).toggleVoiceRecording(
              supportsNativeAudio: supportsAudio,
            );
        if (!mounted) return;
        final ComposerState updatedComposer = ref.read(composerProvider);
        if (_controller.text != updatedComposer.displayText) {
          _syncControllerFromComposer();
        }
        if (wasRecording &&
            updatedComposer.isFromSpeechToText &&
            _controller.text.trim().isNotEmpty) {
          _focusNode.requestFocus();
        }
      },
      onOpenSlashSheet: () {
        _pendingSheetSelection = _controller.selection;
        _pendingSheetTrigger = _activeTriggerToken();
        final List<SlashCommand> commands = _effectiveSlashCommands();
        unawaited(
          SlashCommandsSheet.show(
            context,
            commands: commands,
            onSelect: _handleSlashCommandSelect,
          ).whenComplete(() {
            _pendingSheetSelection = null;
            _pendingSheetTrigger = null;
          }),
        );
      },
      onExitShellMode: () => _setInlineShellMode(false),
      onExitQueueStepMode: () {
        ref.read(composerProvider.notifier).cancelQueueStepMode();
        _syncControllerFromComposer();
      },
      onTextChanged: (String text) {
        final DateTime? guardUntil = _programmaticPasteGuardUntil;
        final String? guardedText = _programmaticPastedText;
        if (text.isEmpty &&
            guardUntil != null &&
            guardedText != null &&
            guardedText.isNotEmpty &&
            DateTime.now().isBefore(guardUntil)) {
          _controller.value = TextEditingValue(
            text: guardedText,
            selection: TextSelection.collapsed(offset: guardedText.length),
          );
          return;
        }
        _programmaticPasteGuardUntil = null;
        _programmaticPastedText = null;
        if (!_inlineShellMode && text == '!') {
          _setInlineShellMode(true);
          _controller.clear();
          ref.read(composerProvider.notifier).updateText('');
          return;
        }
        setState(() {
          _selectedPopupIndex = 0;
          _dismissedPopupKind = null;
          _dismissedPopupParentCommand = null;
          _dismissedPopupQuery = null;
          _areLeadingActionsCollapsed = text.isNotEmpty;
        });
        _historyController.onUserEdit(text);
        ref.read(composerProvider.notifier).updateText(text);
        ref.read(ferrisMoodProvider.notifier).onUserKeystroke(text);
      },
      onPasteRequested: () {
        if (!mounted) return;
        unawaited(_clipboardPaster.tryPasteClipboardAsync(context));
      },
      onContentInserted: (KeyboardInsertedContent content) {
        if (!mounted) return;
        final Uint8List? bytes = content.data;
        if (bytes == null || bytes.isEmpty) {
          return;
        }
        final ({String mimeType, String extension})? sniffed =
            FileIngestionHelper.sniffImageFormat(bytes);
        final String mime = sniffed?.mimeType ??
            (content.mimeType.trim().isEmpty
                ? 'image/png'
                : content.mimeType.trim());
        final String ext = sniffed?.extension ??
            switch (mime.toLowerCase()) {
              'image/jpeg' || 'image/jpg' => 'jpg',
              'image/webp' => 'webp',
              'image/gif' => 'gif',
              'image/bmp' => 'bmp',
              _ => 'png',
            };
        final String filename =
            'keyboard_paste_${DateTime.now().millisecondsSinceEpoch}.$ext';
        unawaited(
          FileIngestionHelper.createFromBytesAsync(
            filename: filename,
            bytes: bytes,
            mimeTypeOverride: mime,
          ).then(
            (att) {
              if (!mounted) return;
              ref.read(composerProvider.notifier).addAttachment(att);
            },
            onError: (Object err, StackTrace st) {
              debugPrint(
                '[ChatComposer] IME rich content ingestion failed: $err\n$st',
              );
              if (!mounted) return;
              ref
                  .read(composerProvider.notifier)
                  .reportAttachmentFailure('Failed to paste image: $err');
            },
          ),
        );
      },
      onSend: _handleSend,
      onQueue: _handleQueue,
      onStop: widget.onStop,
      onTogglePauseTurn: widget.onTogglePauseTurn,
      onSelectPreset: (EnsembleDispatchPreset preset) {
        final String formatted = preset.formatSlashPrompt(_controller.text);
        _controller.value = TextEditingValue(
          text: formatted,
          selection: TextSelection.collapsed(offset: formatted.length),
        );
        ref.read(composerProvider.notifier).updateText(formatted);
        _handleSend();
      },
      onVerticalSwipe: _historyNavigator.handleComposerVerticalSwipe,
    );
  }
}

@immutable
class _ResolvedComposerPopupState {
  final ComposerActiveTriggerToken? trigger;
  final List<SlashCommand> slashItems;
  final List<SlashCommandOption> slashOptionItems;
  final List<ComposerMentionCandidate> mentionItems;
  final int clampedSelectedIndex;
  final String? ghostSuffix;
  final bool hasActiveSuggestion;

  const _ResolvedComposerPopupState({
    required this.trigger,
    required this.slashItems,
    required this.slashOptionItems,
    required this.mentionItems,
    required this.clampedSelectedIndex,
    required this.ghostSuffix,
    required this.hasActiveSuggestion,
  });
}

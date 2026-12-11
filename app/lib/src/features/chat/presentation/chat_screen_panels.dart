import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/nerd_stats_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/router/app_router.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../core/utils/safe_json.dart';
import '../../../rust/api/mirror/models.dart';
import '../../composer/models/attachment_item.dart';
import '../../composer/models/context_budget.dart';
import '../../composer/presentation/chat_composer.dart';
import '../../composer/presentation/context_inspector_sheet.dart';
import '../../composer/providers/composer_provider.dart';
import '../../composer/providers/context_budget_provider.dart';
import '../../ferris_game/providers/ferris_game_provider.dart';
import '../../layout/providers/desktop_layout_provider.dart';
import '../../nerd_stats/state/nerd_stats_providers.dart';
import '../../studio/providers/studio_provider.dart';
import '../providers/chat_provider.dart';
import 'chat_mounted_workbench_section.dart';
import 'message_actions_bar.dart';
import 'message_bubble.dart';
import 'widgets/trajectory_selection_toolbar.dart';

/// Deterministic 5-level back-button priority hierarchy across all screens, drawers, panels, and overlays (`L165.C.1`).
enum BackNavigationPriorityLevel {
  /// Level 1: Dismiss active composer popovers/overlays (slash command palette, `@` mention picker,
  /// attachment preview, inline search bar, or active message selection `_showActions`).
  composerOverlay,

  /// Level 2: Close any open drawer (`ScaffoldState.isDrawerOpen` / `isEndDrawerOpen`).
  scaffoldDrawer,

  /// Level 3: Close open side/bottom panels (Nerd Stats, Context Inspector, Terminal/Files workbench, Swarm inspector).
  sideOrBottomPanel,

  /// Level 4: Pop secondary routes/screens (`Settings`, `Models` / `HubExplorer`, `FerrisGame`, modal dialogs/sheets)
  /// back to the primary Chat view.
  secondaryRouteOrSurface,

  /// Level 5: Allow system app exit only when already at the root Chat screen with no open panels, drawers, or overlays.
  systemAppExit,
}

/// Docked or slide-over side/bottom panel kinds on [ChatScreen] (`L165.C.1`).
enum ChatScreenSidePanel {
  nerdStats,
  contextInspector,
  terminalFilesWorkbench,
  swarmInspector,
}

/// Immutable state tracking [ChatScreen] panels, drawers, inline search, and back-navigation telemetry (`L165.C.1`).
@immutable
class ChatScreenPanelsState {
  final bool isInlineSearchOpen;
  final String inlineSearchQuery;
  final WorkbenchDrawerMode workbenchDrawerMode;
  final bool isContextInspectorOpen;
  final bool isRightInspectorExplicitlyOpened;
  final bool isDrawerOpen;
  final bool isEndDrawerOpen;
  final BackNavigationPriorityLevel? lastHandledPriorityLevel;
  final int handledBackCount;

  const ChatScreenPanelsState({
    this.isInlineSearchOpen = false,
    this.inlineSearchQuery = '',
    this.workbenchDrawerMode = WorkbenchDrawerMode.closed,
    this.isContextInspectorOpen = false,
    this.isRightInspectorExplicitlyOpened = false,
    this.isDrawerOpen = false,
    this.isEndDrawerOpen = false,
    this.lastHandledPriorityLevel,
    this.handledBackCount = 0,
  });

  ChatScreenPanelsState copyWith({
    bool? isInlineSearchOpen,
    String? inlineSearchQuery,
    WorkbenchDrawerMode? workbenchDrawerMode,
    bool? isContextInspectorOpen,
    bool? isRightInspectorExplicitlyOpened,
    bool? isDrawerOpen,
    bool? isEndDrawerOpen,
    BackNavigationPriorityLevel? lastHandledPriorityLevel,
    int? handledBackCount,
  }) {
    return ChatScreenPanelsState(
      isInlineSearchOpen: isInlineSearchOpen ?? this.isInlineSearchOpen,
      inlineSearchQuery: inlineSearchQuery ?? this.inlineSearchQuery,
      workbenchDrawerMode: workbenchDrawerMode ?? this.workbenchDrawerMode,
      isContextInspectorOpen:
          isContextInspectorOpen ?? this.isContextInspectorOpen,
      isRightInspectorExplicitlyOpened: isRightInspectorExplicitlyOpened ??
          this.isRightInspectorExplicitlyOpened,
      isDrawerOpen: isDrawerOpen ?? this.isDrawerOpen,
      isEndDrawerOpen: isEndDrawerOpen ?? this.isEndDrawerOpen,
      lastHandledPriorityLevel:
          lastHandledPriorityLevel ?? this.lastHandledPriorityLevel,
      handledBackCount: handledBackCount ?? this.handledBackCount,
    );
  }

  Map<String, Object?> toPersistentJson() => <String, Object?>{
        'workbenchDrawerMode': workbenchDrawerMode.name,
        'isContextInspectorOpen': isContextInspectorOpen,
        'isRightInspectorExplicitlyOpened': isRightInspectorExplicitlyOpened,
      };
}

/// State notifier coordinating [ChatScreen] overlays, drawers, and side/bottom panels (`L165.C.1`).
class ChatScreenPanelsNotifier extends StateNotifier<ChatScreenPanelsState> {
  final ValueChanged<ChatScreenPanelsState>? _onPersist;

  ChatScreenPanelsNotifier({ValueChanged<ChatScreenPanelsState>? onPersist})
      : _onPersist = onPersist,
        super(const ChatScreenPanelsState());

  void _persist() => _onPersist?.call(state);

  /// Restores persisted panel preferences from [SessionState.workbenchLayout] without re-emitting a write.
  void restoreFromJsonMap(Map<String, Object?> raw) {
    final String? modeName = safeJsonString(raw['workbenchDrawerMode']);
    final WorkbenchDrawerMode? mode = modeName == null
        ? null
        : WorkbenchDrawerMode.values
            .where((WorkbenchDrawerMode m) => m.name == modeName)
            .firstOrNull;
    state = state.copyWith(
      workbenchDrawerMode: mode ?? state.workbenchDrawerMode,
      isContextInspectorOpen: safeJsonBool(
        raw['isContextInspectorOpen'],
        state.isContextInspectorOpen,
      ),
      isRightInspectorExplicitlyOpened: safeJsonBool(
        raw['isRightInspectorExplicitlyOpened'],
        state.isRightInspectorExplicitlyOpened,
      ),
    );
  }

  void setInlineSearchOpen(bool open, {String? query}) {
    state = state.copyWith(
      isInlineSearchOpen: open,
      inlineSearchQuery: open ? (query ?? state.inlineSearchQuery) : '',
    );
  }

  void toggleInlineSearch() {
    final bool next = !state.isInlineSearchOpen;
    state = state.copyWith(
      isInlineSearchOpen: next,
      inlineSearchQuery: next ? state.inlineSearchQuery : '',
    );
  }

  void setInlineSearchQuery(String query) {
    state = state.copyWith(inlineSearchQuery: query);
  }

  void setWorkbenchDrawerMode(WorkbenchDrawerMode mode) {
    state = state.copyWith(workbenchDrawerMode: mode);
    _persist();
  }

  void openContextInspector() {
    state = state.copyWith(isContextInspectorOpen: true);
    _persist();
  }

  void closeContextInspector() {
    state = state.copyWith(isContextInspectorOpen: false);
    _persist();
  }

  void toggleContextInspector() {
    state = state.copyWith(
      isContextInspectorOpen: !state.isContextInspectorOpen,
    );
    _persist();
  }

  void setRightInspectorExplicitlyOpened(bool opened) {
    state = state.copyWith(isRightInspectorExplicitlyOpened: opened);
    _persist();
  }

  void setDrawerOpen(bool isOpen) {
    if (state.isDrawerOpen != isOpen) {
      state = state.copyWith(isDrawerOpen: isOpen);
    }
  }

  void setEndDrawerOpen(bool isOpen) {
    if (state.isEndDrawerOpen != isOpen) {
      state = state.copyWith(isEndDrawerOpen: isOpen);
    }
  }

  void recordHandledBack(BackNavigationPriorityLevel level) {
    state = state.copyWith(
      lastHandledPriorityLevel: level,
      handledBackCount: state.handledBackCount + 1,
    );
  }
}

/// Global provider for [ChatScreen] panels and back-navigation priority state (`L165.C.1`).
final StateNotifierProvider<ChatScreenPanelsNotifier, ChatScreenPanelsState>
    chatScreenPanelsProvider =
    StateNotifierProvider<ChatScreenPanelsNotifier, ChatScreenPanelsState>(
  (Ref ref) => ChatScreenPanelsNotifier(
    onPersist: (ChatScreenPanelsState panels) {
      unawaited(() async {
        try {
          final backend = ref.read(backendServiceProvider);
          final String patchJson = jsonEncode(<String, Object?>{
            'panelsState': panels.toPersistentJson(),
          });
          await ChatSessionLifecycleHelpers.patchSessionState(
            backend,
            (SessionState? existing) => SessionState(
              activeConversationId: existing?.activeConversationId,
              scrollAnchor: existing?.scrollAnchor,
              composerDraft: existing?.composerDraft ?? '',
              backlog: existing?.backlog ?? const <String>[],
              modelOverride: existing?.modelOverride,
              sessionModeOverride: existing?.sessionModeOverride,
              workbenchLayout: DesktopLayoutState.mergeLayoutJsonWithExisting(
                patchJson,
                existing?.workbenchLayout,
              ),
              inFlight: existing?.inFlight,
            ),
          );
        } on Object catch (err) {
          debugPrint('[ChatScreenPanels] persistence skipped: $err');
        }
      }());
    },
  ),
);

/// Docked Context Inspector panel rendered on [ChatScreen] when opened via [chatScreenPanelsProvider]
/// or the [ChatScreen] end drawer (`L165.C.1`, `L174.E.2`).
class ChatContextInspectorPanel extends ConsumerWidget {
  static const Key panelKey = Key('chat_context_inspector_panel');
  static const Key closeButtonKey = Key('chat_context_inspector_close_button');
  static const Key dragHandleKey = Key('chat_context_inspector_drag_handle');
  static const Key unmeasuredStateKey =
      Key('chat_context_inspector_unmeasured_state');

  static const double _panelElevation = 8.0;
  static const double _panelMaxHeight = 360.0;
  static const double _headerBgAlpha = 0.65;
  static const double _handleWidth = 32.0;
  static const double _handleHeight = 3.5;
  static const double _swipeCloseDistancePx = 36.0;
  static const double _swipeCloseVelocityPxPerSec = 300.0;
  static const String _panelTitle = 'Context Inspector';
  static const String _closeTooltip = 'Close Context Inspector';
  static const String _unmeasuredTitle = 'Context window unmeasured';
  static const String _loadingSubtitle =
      'Querying active model capabilities from runtime…';
  static const String _fallbackUnavailableSubtitle =
      'Attach or load a model to inspect measured context token breakdown.';

  final VoidCallback onClose;

  const ChatContextInspectorPanel({
    super.key = panelKey,
    required this.onClose,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final ContextBudget budget = ref.watch(contextBudgetProvider);
    final int chatTokens = ref.watch(
      chatProvider.select((s) => s.totalTokens),
    );
    final int composerTokens = ref.watch(
      composerProvider.select((s) => s.estimatedTokens),
    );

    return Material(
      elevation: _panelElevation,
      color: theme.colorScheme.surfaceContainerLow,
      borderRadius: const BorderRadius.vertical(
        top: Radius.circular(LayoutConstants.radiusMedium),
      ),
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxHeight: _panelMaxHeight),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            _buildHeaderBar(theme),
            Flexible(
              child: SingleChildScrollView(
                padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
                child: switch (budget) {
                  ContextBudgetKnown() => ContextInspectorSheet(
                      budget: budget,
                      dynamicUsedTokens: chatTokens + composerTokens,
                      showTitleHeader: false,
                      onClose: onClose,
                      onTriggerCompaction: (CompactionOnDemandMode mode) =>
                          ref.read(chatProvider.notifier).sendMessage(
                        mode.slashCommand,
                        const <AttachmentItem>[],
                      ),
                    ),
                  ContextBudgetLoading() => _buildUnmeasuredBody(
                      theme,
                      subtitle: _loadingSubtitle,
                    ),
                  ContextBudgetUnavailable(:final reason) =>
                    _buildUnmeasuredBody(
                      theme,
                      subtitle: reason.trim().isNotEmpty
                          ? reason.trim()
                          : _fallbackUnavailableSubtitle,
                    ),
                },
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildHeaderBar(ThemeData theme) {
    double dragDelta = 0.0;
    return GestureDetector(
      key: dragHandleKey,
      behavior: HitTestBehavior.opaque,
      onVerticalDragStart: (_) => dragDelta = 0.0,
      onVerticalDragUpdate: (DragUpdateDetails details) {
        dragDelta += details.primaryDelta ?? 0.0;
      },
      onVerticalDragEnd: (DragEndDetails details) {
        final double velocity = details.primaryVelocity ?? 0.0;
        if (dragDelta >= _swipeCloseDistancePx ||
            velocity >= _swipeCloseVelocityPxPerSec) {
          onClose();
        }
      },
      child: Container(
        padding: const EdgeInsets.fromLTRB(
          LayoutConstants.spacingMedium,
          6.0,
          LayoutConstants.spacingMedium,
          LayoutConstants.spacingTiny,
        ),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerHighest.withValues(
            alpha: _headerBgAlpha,
          ),
          border: Border(
            bottom: BorderSide(
              color: theme.colorScheme.outlineVariant.withValues(
                alpha: ThemeConstants.borderOpacitySubtle,
              ),
            ),
          ),
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Container(
              width: _handleWidth,
              height: _handleHeight,
              margin: const EdgeInsets.only(bottom: 4.0),
              decoration: BoxDecoration(
                color:
                    theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.34),
                borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
              ),
            ),
            Row(
              children: <Widget>[
                Icon(
                  Icons.donut_small_outlined,
                  size: LayoutConstants.iconSizeSmall,
                  color: theme.colorScheme.primary,
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: Text(
                    _panelTitle,
                    style: theme.textTheme.labelLarge?.copyWith(
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ),
                IconButton(
                  key: closeButtonKey,
                  icon: const Icon(
                    Icons.close_rounded,
                    size: LayoutConstants.iconSizeSmall,
                  ),
                  tooltip: _closeTooltip,
                  visualDensity: VisualDensity.compact,
                  onPressed: onClose,
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildUnmeasuredBody(ThemeData theme, {required String subtitle}) {
    return Padding(
      key: unmeasuredStateKey,
      padding: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingLarge,
        horizontal: LayoutConstants.spacingMedium,
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            Icons.donut_large_outlined,
            size: LayoutConstants.iconSizeLarge,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          Text(
            _unmeasuredTitle,
            textAlign: TextAlign.center,
            style: theme.textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.w600,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingTiny),
          Text(
            subtitle,
            textAlign: TextAlign.center,
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ],
      ),
    );
  }
}

/// Evaluator and dispatcher enforcing the 5-level deterministic back-button priority hierarchy (`L165.C.1`).
abstract final class ChatScreenBackPriorityDispatcher {
  static ComposerOverlayPopups? _findActiveComposerPopup(BuildContext context) {
    ComposerOverlayPopups? found;
    void visit(Element element) {
      if (found != null) return;
      final Widget w = element.widget;
      if (w is ComposerOverlayPopups) {
        final bool isSlashActive =
            w.activePopupKind == ComposerPopupKind.slashCommand &&
                w.matchedSlashCommands.isNotEmpty;
        final bool isMentionActive =
            w.activePopupKind == ComposerPopupKind.atMention &&
                w.matchedMentions.isNotEmpty;
        if (isSlashActive || isMentionActive) {
          found = w;
          return;
        }
      }
      element.visitChildElements(visit);
    }

    context.visitChildElements(visit);
    return found;
  }

  static InkWell? _findExpandedAttachmentTrayToggle(BuildContext context) {
    bool isExpanded = false;
    InkWell? toggleButton;
    void visit(Element element) {
      final Widget w = element.widget;
      if (w.key == const Key('attachment_tray_clear_all_button')) {
        isExpanded = true;
      }
      if (w is InkWell && w.key == const Key('attachment_tray_toggle_button')) {
        toggleButton = w;
      }
      element.visitChildElements(visit);
    }

    context.visitChildElements(visit);
    return isExpanded ? toggleButton : null;
  }

  static TapRegion? _findActiveMessageActionsTapRegion(BuildContext context) {
    TapRegion? foundRegion;

    bool subtreeHasActiveMessageActions(Element root) {
      bool active = false;
      void check(Element el) {
        if (active) return;
        final Widget w = el.widget;
        if (w is MessageActionsBar) {
          active = true;
          return;
        }
        if (w is MessageBubbleAssistantHeader && w.showMetadata) {
          active = true;
          return;
        }
        el.visitChildElements(check);
      }

      root.visitChildElements(check);
      return active;
    }

    TapRegion? findTapRegionInBubble(Element bubbleElement) {
      TapRegion? region;
      void search(Element el) {
        if (region != null) return;
        if (el.widget is TapRegion) {
          region = el.widget as TapRegion;
          return;
        }
        el.visitChildElements(search);
      }

      bubbleElement.visitChildElements(search);
      return region;
    }

    void visit(Element element) {
      if (foundRegion != null) return;
      if (element.widget is MessageBubble) {
        if (subtreeHasActiveMessageActions(element)) {
          foundRegion = findTapRegionInBubble(element);
          if (foundRegion != null) return;
        }
      }
      element.visitChildElements(visit);
    }

    context.visitChildElements(visit);
    return foundRegion;
  }

  static SelectableRegionState? _findActiveTextSelection(BuildContext context) {
    SelectableRegionState? region;
    bool hasToolbar = false;
    void visit(Element element) {
      if (element is StatefulElement &&
          element.state is SelectableRegionState) {
        region = element.state as SelectableRegionState;
      }
      if (element.widget is TrajectorySelectionToolbar) {
        hasToolbar = true;
      }
      element.visitChildElements(visit);
    }

    context.visitChildElements(visit);
    return hasToolbar ? region : null;
  }

  static InkWell? _findExpandedNerdStatsToggle(BuildContext context) {
    bool isExpanded = false;
    InkWell? toggle;
    void visit(Element element) {
      final Widget w = element.widget;
      if (w.key == const Key(NerdStatsConstants.hudContextPillKey)) {
        isExpanded = true;
      }
      if (w is InkWell &&
          w.key == const Key(NerdStatsConstants.hudExpandToggleKey)) {
        toggle = w;
      }
      element.visitChildElements(visit);
    }

    context.visitChildElements(visit);
    return isExpanded ? toggle : null;
  }

  /// Returns `true` when [text] can trigger a slash-command or `@`-mention popup.
  static bool mayHaveActiveComposerPopup(String text) =>
      text.contains('/') || text.contains('@');

  /// O(1) pure-state check for Level 1 composer/search overlays without touching the element tree.
  static bool hasPureLevel1OverlayState(
    ComposerState composer, {
    required bool isInlineSearchOpen,
  }) {
    return isInlineSearchOpen ||
        composer.isRecordingVoice ||
        composer.attachments.isNotEmpty ||
        composer.references.isNotEmpty ||
        composer.quoteLinks.isNotEmpty ||
        composer.lineComments.isNotEmpty ||
        composer.isAddingQueueStep ||
        composer.editingQueueItemId != null;
  }

  static bool _hasActiveDescendantLevel1Widget(
    BuildContext context, {
    required bool checkComposerPopup,
  }) {
    bool found = false;
    void visit(Element element) {
      if (found) return;
      final Widget w = element.widget;
      if (w is AppBar || w is Drawer || w is ChatContextInspectorPanel) {
        return;
      }
      if (checkComposerPopup && w is ComposerOverlayPopups) {
        final bool isSlashActive =
            w.activePopupKind == ComposerPopupKind.slashCommand &&
                w.matchedSlashCommands.isNotEmpty;
        final bool isMentionActive =
            w.activePopupKind == ComposerPopupKind.atMention &&
                w.matchedMentions.isNotEmpty;
        if (isSlashActive || isMentionActive) {
          found = true;
          return;
        }
      }
      if (w is MessageActionsBar ||
          (w is MessageBubbleAssistantHeader && w.showMetadata) ||
          w is TrajectorySelectionToolbar) {
        found = true;
        return;
      }
      element.visitChildElements(visit);
    }

    context.visitChildElements(visit);
    return found;
  }

  /// Returns `true` when any Level 1 composer popover, attachment preview, search bar, or message selection is active.
  static bool hasActiveLevel1Overlay(
    BuildContext context,
    WidgetRef ref, {
    required bool isInlineSearchOpen,
  }) {
    final ComposerState composer = ref.read(composerProvider);
    if (hasPureLevel1OverlayState(
      composer,
      isInlineSearchOpen: isInlineSearchOpen,
    )) {
      return true;
    }
    return _hasActiveDescendantLevel1Widget(
      context,
      checkComposerPopup: mayHaveActiveComposerPopup(composer.text),
    );
  }

  /// Dismisses the highest-priority active Level 1 overlay, returning `true` if handled.
  static bool dismissLevel1Overlay(
    BuildContext context,
    WidgetRef ref, {
    required bool isInlineSearchOpen,
    required VoidCallback onCloseInlineSearch,
  }) {
    final ComposerOverlayPopups? popup = _findActiveComposerPopup(context);
    if (popup != null) {
      popup.onDismiss();
      return true;
    }
    final InkWell? expandedTrayToggle =
        _findExpandedAttachmentTrayToggle(context);
    if (expandedTrayToggle != null && expandedTrayToggle.onTap != null) {
      expandedTrayToggle.onTap!();
      return true;
    }
    final ComposerState composer = ref.read(composerProvider);
    final ComposerNotifier composerNotifier =
        ref.read(composerProvider.notifier);
    if (composer.isRecordingVoice) {
      composerNotifier.cancelVoiceRecording();
      return true;
    }
    if (composer.attachments.isNotEmpty ||
        composer.references.isNotEmpty ||
        composer.quoteLinks.isNotEmpty ||
        composer.lineComments.isNotEmpty) {
      for (final item in List.of(composer.attachments)) {
        composerNotifier.removeAttachment(item.id);
      }
      for (final refItem in List.of(composer.references)) {
        composerNotifier.removeReference(refItem.handle);
      }
      for (final quote in List.of(composer.quoteLinks)) {
        composerNotifier.removeTrajectoryQuoteLink(quote);
      }
      for (final comment in List.of(composer.lineComments)) {
        composerNotifier.removeLineComment(comment.id);
      }
      return true;
    }
    if (composer.isAddingQueueStep || composer.editingQueueItemId != null) {
      composerNotifier.cancelQueueStepMode();
      return true;
    }
    if (isInlineSearchOpen) {
      onCloseInlineSearch();
      return true;
    }
    final TapRegion? activeMsgTapRegion =
        _findActiveMessageActionsTapRegion(context);
    if (activeMsgTapRegion != null && activeMsgTapRegion.onTapOutside != null) {
      activeMsgTapRegion.onTapOutside!(const PointerDownEvent());
      return true;
    }
    final SelectableRegionState? selection = _findActiveTextSelection(context);
    if (selection != null) {
      selection.clearSelection();
      selection.hideToolbar();
      return true;
    }
    return false;
  }

  /// Returns `true` when any `Scaffold` drawer (`isDrawerOpen` or `isEndDrawerOpen`) is open (Level 2).
  static bool hasOpenDrawer(
    GlobalKey<ScaffoldState> scaffoldKey,
    ChatScreenPanelsState panelsState,
  ) {
    final ScaffoldState? scaffold = scaffoldKey.currentState;
    return (scaffold?.isDrawerOpen ?? false) ||
        (scaffold?.isEndDrawerOpen ?? false) ||
        panelsState.isDrawerOpen ||
        panelsState.isEndDrawerOpen;
  }

  /// Closes any open `Scaffold` drawer (Level 2), returning `true` if handled.
  static bool closeOpenDrawer(
    GlobalKey<ScaffoldState> scaffoldKey,
    ChatScreenPanelsNotifier panelsNotifier,
    ChatScreenPanelsState panelsState,
  ) {
    final ScaffoldState? scaffold = scaffoldKey.currentState;
    if ((scaffold?.isEndDrawerOpen ?? false) || panelsState.isEndDrawerOpen) {
      scaffold?.closeEndDrawer();
      panelsNotifier.setEndDrawerOpen(false);
      return true;
    }
    if ((scaffold?.isDrawerOpen ?? false) || panelsState.isDrawerOpen) {
      scaffold?.closeDrawer();
      panelsNotifier.setDrawerOpen(false);
      return true;
    }
    return false;
  }

  /// Returns `true` when any Level 3 side or bottom panel is open.
  static bool hasOpenSideOrBottomPanel(
    BuildContext context,
    WidgetRef ref, {
    required WorkbenchDrawerMode workbenchDrawerMode,
    required ChatScreenPanelsState panelsState,
  }) {
    if (panelsState.isContextInspectorOpen) {
      return true;
    }
    final StudioState studio = ref.read(studioProvider);
    if (studio.isOpen && studio.hasActiveArtifact) {
      return true;
    }
    if (workbenchDrawerMode != WorkbenchDrawerMode.closed) {
      return true;
    }
    if (ref.read(nerdStatsEnabledProvider)) {
      return true;
    }
    if (panelsState.isRightInspectorExplicitlyOpened &&
        !ref.read(desktopLayoutProvider).isRightCollapsed) {
      return true;
    }
    return false;
  }

  /// Closes the highest-priority open Level 3 side or bottom panel, returning `true` if handled.
  static bool closeSideOrBottomPanel(
    BuildContext context,
    WidgetRef ref, {
    required WorkbenchDrawerMode workbenchDrawerMode,
    required ChatScreenPanelsState panelsState,
    required ChatScreenPanelsNotifier panelsNotifier,
    required VoidCallback onCloseWorkbenchDrawer,
  }) {
    if (panelsState.isContextInspectorOpen) {
      panelsNotifier.closeContextInspector();
      return true;
    }
    final StudioState studio = ref.read(studioProvider);
    if (studio.isOpen && studio.hasActiveArtifact) {
      ref.read(studioProvider.notifier).closeStudio();
      return true;
    }
    if (workbenchDrawerMode != WorkbenchDrawerMode.closed) {
      onCloseWorkbenchDrawer();
      return true;
    }
    final InkWell? expandedHudToggle = _findExpandedNerdStatsToggle(context);
    if (expandedHudToggle != null && expandedHudToggle.onTap != null) {
      expandedHudToggle.onTap!();
      return true;
    }
    if (ref.read(nerdStatsEnabledProvider)) {
      ref.read(nerdStatsEnabledProvider.notifier).state = false;
      return true;
    }
    if (panelsState.isRightInspectorExplicitlyOpened &&
        !ref.read(desktopLayoutProvider).isRightCollapsed) {
      ref.read(desktopLayoutProvider.notifier).collapseRight();
      panelsNotifier.setRightInspectorExplicitlyOpened(false);
      return true;
    }
    return false;
  }

  /// Returns `true` when a Level 4 secondary surface (`FerrisGame` or secondary route) is active.
  static bool hasSecondaryRouteOrSurface(WidgetRef ref) {
    if (ref.read(ferrisGameProvider).isOverlayOpen) {
      return true;
    }
    return ref.read(routerProvider).canPop;
  }

  /// Resolves the current active [BackNavigationPriorityLevel] (`L165.C.1`).
  static BackNavigationPriorityLevel resolveActivePriorityLevel({
    required BuildContext context,
    required WidgetRef ref,
    required GlobalKey<ScaffoldState> scaffoldKey,
    required bool isInlineSearchOpen,
    required WorkbenchDrawerMode workbenchDrawerMode,
  }) {
    final ChatScreenPanelsState panelsState =
        ref.read(chatScreenPanelsProvider);
    if (hasActiveLevel1Overlay(
      context,
      ref,
      isInlineSearchOpen: isInlineSearchOpen,
    )) {
      return BackNavigationPriorityLevel.composerOverlay;
    }
    if (hasOpenDrawer(scaffoldKey, panelsState)) {
      return BackNavigationPriorityLevel.scaffoldDrawer;
    }
    if (hasOpenSideOrBottomPanel(
      context,
      ref,
      workbenchDrawerMode: workbenchDrawerMode,
      panelsState: panelsState,
    )) {
      return BackNavigationPriorityLevel.sideOrBottomPanel;
    }
    if (hasSecondaryRouteOrSurface(ref)) {
      return BackNavigationPriorityLevel.secondaryRouteOrSurface;
    }
    return BackNavigationPriorityLevel.systemAppExit;
  }

  /// Executes one deterministic back-navigation step across Levels 1..4, or returns `false` at Level 5.
  static bool handleBack({
    required BuildContext context,
    required WidgetRef ref,
    required GlobalKey<ScaffoldState> scaffoldKey,
    required bool isInlineSearchOpen,
    required WorkbenchDrawerMode workbenchDrawerMode,
    required VoidCallback onCloseInlineSearch,
    required VoidCallback onCloseWorkbenchDrawer,
  }) {
    final ChatScreenPanelsNotifier panelsNotifier =
        ref.read(chatScreenPanelsProvider.notifier);
    final ChatScreenPanelsState panelsState =
        ref.read(chatScreenPanelsProvider);

    // Priority (1): Dismiss active composer popovers/overlays, search bar, or active message selection.
    if (dismissLevel1Overlay(
      context,
      ref,
      isInlineSearchOpen: isInlineSearchOpen,
      onCloseInlineSearch: onCloseInlineSearch,
    )) {
      panelsNotifier.recordHandledBack(
        BackNavigationPriorityLevel.composerOverlay,
      );
      return true;
    }

    // Priority (2): Close any open Scaffold drawer (left drawer or end drawer).
    if (closeOpenDrawer(scaffoldKey, panelsNotifier, panelsState)) {
      panelsNotifier.recordHandledBack(
        BackNavigationPriorityLevel.scaffoldDrawer,
      );
      return true;
    }

    // Priority (3): Close open side/bottom panels (Context Inspector, Studio/Files/Terminal, Swarm/Diff workbench, Nerd Stats).
    if (closeSideOrBottomPanel(
      context,
      ref,
      workbenchDrawerMode: workbenchDrawerMode,
      panelsState: panelsState,
      panelsNotifier: panelsNotifier,
      onCloseWorkbenchDrawer: onCloseWorkbenchDrawer,
    )) {
      panelsNotifier.recordHandledBack(
        BackNavigationPriorityLevel.sideOrBottomPanel,
      );
      return true;
    }

    // Priority (4): Close FerrisGame overlay or pop secondary routes back to root Chat.
    if (ref.read(ferrisGameProvider).isOverlayOpen) {
      ref.read(ferrisGameProvider.notifier).pauseAndMinimizeToChat();
      panelsNotifier.recordHandledBack(
        BackNavigationPriorityLevel.secondaryRouteOrSurface,
      );
      return true;
    }
    if (ref.read(routerProvider).canPop) {
      final bool popped = ref.read(routerProvider.notifier).popToChat();
      if (popped) {
        panelsNotifier.recordHandledBack(
          BackNavigationPriorityLevel.secondaryRouteOrSurface,
        );
        return true;
      }
    }

    // Priority (5): Already at root Chat screen with no open panels, drawers, or overlays -> allow app exit.
    return false;
  }
}

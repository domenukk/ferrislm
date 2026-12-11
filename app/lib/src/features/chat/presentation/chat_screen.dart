import 'dart:async' show unawaited;
import 'dart:ui' show AppExitResponse;

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/notifications/top_system_health_banner.dart';
import '../../../core/platform/foldable_posture.dart';
import '../../../core/platform/foldable_split_layout.dart';
import '../../../core/router/app_router.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../core/services/tts_service.dart';
import '../../../core/widgets/ui_search_bar.dart';
import '../../composer/presentation/chat_composer.dart';
import '../../composer/providers/composer_provider.dart';
import '../../conversation/presentation/conversation_rail.dart';
import '../../conversation/providers/conversation_list_provider.dart';
import '../../ferris_game/presentation/ferris_game_portal_overlay.dart';
import '../../ferris_game/providers/ferris_game_provider.dart';
import '../../layout/presentation/adaptive_scaffold.dart';
import '../../layout/providers/desktop_layout_provider.dart';
import '../../model/presentation/widgets/metered_cellular_download_listener.dart';
import '../../nerd_stats/state/nerd_stats_providers.dart';
import '../../nerd_stats/widgets/nerd_stats_hud.dart';
import '../../review/review_models.dart';
import '../../settings/providers/settings_provider.dart';
import '../../studio/presentation/floating_studio_pill.dart';
import '../../studio/providers/studio_provider.dart';
import '../../swarm/swarm_models.dart' show RunNodeModel;
import '../../tool/presentation/composer_action_deck.dart';
import '../models/chat_message.dart';
import '../models/chat_state.dart';
import '../providers/chat_provider.dart';
import '../providers/runs_provider.dart';
import 'chat_mounted_workbench_section.dart';
import 'chat_screen_panels.dart';
import 'message_list_view.dart';
import 'share_intent_intake_coordinator.dart';
import 'widgets/chat_app_bar_actions.dart';
import 'widgets/chat_screen_app_bar_actions.dart' show ChatScreenAppBar;
import 'widgets/chat_screen_scaffold_chrome.dart';
import 'widgets/chat_trajectory_share.dart';
import 'widgets/chat_workbench_shortcuts.dart';
import 'widgets/swarm_card.dart' show ChatRightActivityDrawer;

export 'chat_screen_panels.dart';

const double _kFocusOrderTopBanners = 1.0;
const double _kFocusOrderDecisionDeck = 2.0;
const double _kFocusOrderNerdStatsHud = 3.0;
const double _kFocusOrderComposer = 4.0;
const double _kFocusOrderTrajectory = 5.0;

List<ChatMessage>? _memoFilterSource;
String? _memoFilterQuery;
List<ChatMessage>? _memoFilterResult;

List<ChatMessage> _filterMessagesByQuery(
  List<ChatMessage> messages,
  String rawQuery,
) {
  final String q = rawQuery.trim().toLowerCase();
  if (q.isEmpty) return messages;
  if (identical(messages, _memoFilterSource) &&
      q == _memoFilterQuery &&
      _memoFilterResult != null) {
    return _memoFilterResult!;
  }
  final List<ChatMessage> filtered = messages.where((ChatMessage m) {
    if (m.content.toLowerCase().contains(q)) return true;
    if (m.reasoning.text.toLowerCase().contains(q)) return true;
    if (m.role.name.toLowerCase().contains(q)) return true;
    for (final t in m.tools) {
      if (t.name.toLowerCase().contains(q) ||
          t.rawArgs.toLowerCase().contains(q) ||
          (t.resultPreview ?? '').toLowerCase().contains(q) ||
          t.streamLines.any((l) => l.text.toLowerCase().contains(q))) {
        return true;
      }
    }
    return false;
  }).toList(growable: false);
  _memoFilterSource = messages;
  _memoFilterQuery = q;
  _memoFilterResult = filtered;
  return filtered;
}

@immutable
final class _ChatScreenShellSlice {
  final String? conversationId;
  final bool isStreaming;
  final bool hasMessages;
  final int pendingDecisionCount;
  final String? topErrorBannerMessage;

  const _ChatScreenShellSlice({
    required this.conversationId,
    required this.isStreaming,
    required this.hasMessages,
    required this.pendingDecisionCount,
    required this.topErrorBannerMessage,
  });

  static _ChatScreenShellSlice fromState(ChatState state) {
    final String? rawError = state.errorMessage;
    final bool showTopError = rawError != null &&
        rawError.trim().isNotEmpty &&
        !state.hasTerminalIncompleteMessage;
    return _ChatScreenShellSlice(
      conversationId: state.conversationId,
      isStreaming: state.isStreaming,
      hasMessages: state.messages.isNotEmpty,
      pendingDecisionCount: state.effectiveDecisionQueue.length,
      topErrorBannerMessage: showTopError ? rawError : null,
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is _ChatScreenShellSlice &&
          conversationId == other.conversationId &&
          isStreaming == other.isStreaming &&
          hasMessages == other.hasMessages &&
          pendingDecisionCount == other.pendingDecisionCount &&
          topErrorBannerMessage == other.topErrorBannerMessage;

  @override
  int get hashCode => Object.hash(
        conversationId,
        isStreaming,
        hasMessages,
        pendingDecisionCount,
        topErrorBannerMessage,
      );
}

/// Primary conversational chat interface view with mobile left drawer and responsive actions.
class ChatScreen extends ConsumerStatefulWidget {
  final bool suppressDuplicateSettingsAction;

  const ChatScreen({
    super.key,
    this.suppressDuplicateSettingsAction = false,
  });

  @override
  ConsumerState<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends ConsumerState<ChatScreen> {
  late final ScrollController _scrollController;
  late final TtsReadAloudController _ttsController;
  late final AppLifecycleListener _lifecycleListener;
  final GlobalKey<ScaffoldState> _scaffoldKey = GlobalKey<ScaffoldState>();
  final ChatWorkbenchKeyHandler _keyHandler = ChatWorkbenchKeyHandler();
  final ShareIntentIntakeCoordinator _shareIntake =
      ShareIntentIntakeCoordinator();
  final FerrisChatBridgeCoordinator _ferrisChatBridge =
      FerrisChatBridgeCoordinator();
  bool _isInlineSearchOpen = false;
  String _inlineSearchQuery = '';
  WorkbenchDrawerMode _workbenchDrawerMode = WorkbenchDrawerMode.closed;
  FileChangeSet? _activeReviewedChangeSet;
  int _focusedSubagentIndex = 0;
  int _undoTurnCount = 0;
  int _redoTurnCount = 0;
  bool _hasDescendantBackIntercept = false;
  bool _backSyncScheduled = false;
  LocalHistoryEntry? _level1DrawerGuardEntry;
  bool _isRemovingLevel1GuardProgrammatically = false;

  @override
  void initState() {
    super.initState();
    _scrollController = ScrollController();
    _ttsController = TtsReadAloudController();
    _lifecycleListener = AppLifecycleListener(
      onResume: _pollInboundShareIntents,
      onPause: _flushActiveTrajectoryOnExit,
      onHide: _flushActiveTrajectoryOnExit,
      onExitRequested: () async {
        _flushActiveTrajectoryOnExit();
        return AppExitResponse.exit;
      },
    );
    _scheduleBackPrioritySync();
    WidgetsBinding.instance.addPostFrameCallback(
      (_) => _pollInboundShareIntents(),
    );
  }

  void _pollInboundShareIntents() {
    if (!mounted) return;
    unawaited(_shareIntake.pollAndPresent(context: context, ref: ref));
    unawaited(
      ref.read(chatProvider.notifier).syncResumedConversationOnForeground(),
    );
  }

  void _flushActiveTrajectoryOnExit() {
    final String? convId = ref.read(chatProvider).conversationId;
    if (convId != null) {
      final backend = ref.read(backendServiceProvider);
      unawaited(ChatProviderHelpers.persistActiveConversation(backend, convId));
    }
  }

  void _removeLevel1DrawerGuardProgrammatically() {
    final LocalHistoryEntry? existing = _level1DrawerGuardEntry;
    if (existing == null) return;
    _level1DrawerGuardEntry = null;
    _isRemovingLevel1GuardProgrammatically = true;
    try {
      existing.remove();
    } finally {
      _isRemovingLevel1GuardProgrammatically = false;
    }
  }

  void _syncLevel1DrawerGuard({
    required bool hasLevel1Overlay,
    required bool hasOpenDrawer,
    bool forceMoveToTop = false,
  }) {
    if (!mounted) return;
    if (!hasLevel1Overlay || !hasOpenDrawer) {
      _removeLevel1DrawerGuardProgrammatically();
      return;
    }
    if (_level1DrawerGuardEntry != null && !forceMoveToTop) {
      return;
    }
    _removeLevel1DrawerGuardProgrammatically();
    final ModalRoute<dynamic>? route = ModalRoute.of(context);
    if (route == null) return;
    late final LocalHistoryEntry entry;
    entry = LocalHistoryEntry(
      onRemove: () {
        if (_level1DrawerGuardEntry == entry) {
          _level1DrawerGuardEntry = null;
        }
        if (!_isRemovingLevel1GuardProgrammatically && mounted) {
          _handleChatScreenBack();
        }
      },
    );
    _level1DrawerGuardEntry = entry;
    route.addLocalHistoryEntry(entry);
  }

  void _scheduleBackPrioritySync({bool forceGuardToTop = false}) {
    if (!mounted) return;
    if (_backSyncScheduled && !forceGuardToTop) return;
    _backSyncScheduled = true;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      _backSyncScheduled = false;
      if (!mounted) return;
      final ChatScreenPanelsState panelsState =
          ref.read(chatScreenPanelsProvider);
      final bool effectiveSearchOpen =
          _isInlineSearchOpen || panelsState.isInlineSearchOpen;
      final WorkbenchDrawerMode effectiveWorkbench =
          _workbenchDrawerMode != WorkbenchDrawerMode.closed
              ? _workbenchDrawerMode
              : panelsState.workbenchDrawerMode;
      final bool hasLevel1 =
          ChatScreenBackPriorityDispatcher.hasActiveLevel1Overlay(
        context,
        ref,
        isInlineSearchOpen: effectiveSearchOpen,
      );
      final bool hasDrawer = ChatScreenBackPriorityDispatcher.hasOpenDrawer(
        _scaffoldKey,
        panelsState,
      );
      final bool hasPanel =
          ChatScreenBackPriorityDispatcher.hasOpenSideOrBottomPanel(
        context,
        ref,
        workbenchDrawerMode: effectiveWorkbench,
        panelsState: panelsState,
      );
      final bool hasGame = ref.read(ferrisGameProvider).isOverlayOpen;
      _syncLevel1DrawerGuard(
        hasLevel1Overlay: hasLevel1,
        hasOpenDrawer: hasDrawer,
        forceMoveToTop: forceGuardToTop,
      );
      final bool nextIntercept = hasLevel1 || hasDrawer || hasPanel || hasGame;
      if (_hasDescendantBackIntercept != nextIntercept) {
        setState(() {
          _hasDescendantBackIntercept = nextIntercept;
        });
      }
    });
  }

  void _registerBackPriorityListeners() {
    ref.listen<ComposerState>(
      composerProvider,
      (ComposerState? previous, ComposerState next) {
        final bool prevPure = previous != null &&
            ChatScreenBackPriorityDispatcher.hasPureLevel1OverlayState(
              previous,
              isInlineSearchOpen: false,
            );
        final bool nextPure =
            ChatScreenBackPriorityDispatcher.hasPureLevel1OverlayState(
          next,
          isInlineSearchOpen: false,
        );
        final bool prevPopup = previous != null &&
            ChatScreenBackPriorityDispatcher.mayHaveActiveComposerPopup(
              previous.text,
            );
        final bool nextPopup =
            ChatScreenBackPriorityDispatcher.mayHaveActiveComposerPopup(
          next.text,
        );
        if (prevPure != nextPure || prevPopup || nextPopup) {
          _scheduleBackPrioritySync();
        }
      },
    );
    ref.listen<ChatScreenPanelsState>(
      chatScreenPanelsProvider,
      (ChatScreenPanelsState? prev, ChatScreenPanelsState next) {
        if (prev?.isInlineSearchOpen != next.isInlineSearchOpen ||
            prev?.workbenchDrawerMode != next.workbenchDrawerMode ||
            prev?.isContextInspectorOpen != next.isContextInspectorOpen ||
            prev?.isDrawerOpen != next.isDrawerOpen ||
            prev?.isEndDrawerOpen != next.isEndDrawerOpen ||
            prev?.isRightInspectorExplicitlyOpened !=
                next.isRightInspectorExplicitlyOpened) {
          _scheduleBackPrioritySync();
        }
      },
    );
  }

  bool _handleChatScreenBack() {
    if (_activeReviewedChangeSet != null) {
      setState(() => _activeReviewedChangeSet = null);
      return true;
    }
    final RunsState runsState = ref.read(runsProvider);
    if (runsState.isSwarmCardExpanded) {
      ref.read(runsProvider.notifier).toggleSwarmCard();
      return true;
    }
    final ChatScreenPanelsState panelsState =
        ref.read(chatScreenPanelsProvider);
    final bool effectiveSearchOpen =
        _isInlineSearchOpen || panelsState.isInlineSearchOpen;
    final WorkbenchDrawerMode effectiveWorkbench =
        _workbenchDrawerMode != WorkbenchDrawerMode.closed
            ? _workbenchDrawerMode
            : panelsState.workbenchDrawerMode;
    final bool handled = ChatScreenBackPriorityDispatcher.handleBack(
      context: context,
      ref: ref,
      scaffoldKey: _scaffoldKey,
      isInlineSearchOpen: effectiveSearchOpen,
      workbenchDrawerMode: effectiveWorkbench,
      onCloseInlineSearch: () {
        setState(() {
          _isInlineSearchOpen = false;
          _inlineSearchQuery = '';
        });
        ref
            .read(chatScreenPanelsProvider.notifier)
            .setInlineSearchOpen(false, query: '');
      },
      onCloseWorkbenchDrawer: () {
        setState(() {
          _workbenchDrawerMode = WorkbenchDrawerMode.closed;
        });
        ref
            .read(chatScreenPanelsProvider.notifier)
            .setWorkbenchDrawerMode(WorkbenchDrawerMode.closed);
      },
    );
    _scheduleBackPrioritySync();
    return handled;
  }

  @override
  void dispose() {
    _removeLevel1DrawerGuardProgrammatically();
    _lifecycleListener.dispose();
    _scrollController.dispose();
    _ttsController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    _registerBackPriorityListeners();
    _ferrisChatBridge.bindListeners(ref);
    final _ChatScreenShellSlice shell = ref.watch(
      chatProvider.select(_ChatScreenShellSlice.fromState),
    );
    final ChatScreenPanelsState panelsState =
        ref.watch(chatScreenPanelsProvider);
    final bool nerdStatsEnabled = ref.watch(nerdStatsEnabledProvider);
    final bool isFerrisGameOpen = ref.watch(
      ferrisGameProvider.select((s) => s.isOverlayOpen),
    );
    final bool isSwarmCardExpanded = ref.watch(
      runsProvider.select((RunsState s) => s.isSwarmCardExpanded),
    );
    final ({bool isOpen, bool hasActiveArtifact}) studioSlice = ref.watch(
      studioProvider.select(
        (StudioState s) =>
            (isOpen: s.isOpen, hasActiveArtifact: s.hasActiveArtifact),
      ),
    );
    if (panelsState.isInlineSearchOpen != _isInlineSearchOpen) {
      _isInlineSearchOpen = panelsState.isInlineSearchOpen;
      _inlineSearchQuery = panelsState.inlineSearchQuery;
    }
    if (panelsState.workbenchDrawerMode != _workbenchDrawerMode) {
      _workbenchDrawerMode = panelsState.workbenchDrawerMode;
    }

    final MediaQueryData mediaQuery = MediaQuery.of(context);
    final double screenWidth = mediaQuery.size.width;
    final bool isPhone = screenWidth < LayoutConstants.phoneBreakpoint;
    final bool isPhoneKeyboardOpen =
        isPhone && mediaQuery.viewInsets.bottom > 0;
    final bool isDesktop = screenWidth >= LayoutConstants.desktopBreakpoint;
    final DesktopLayoutState desktopLayout = ref.watch(desktopLayoutProvider);
    final bool isTabletOrPhone = !isDesktop;
    final bool hasShell =
        context.findAncestorWidgetOfExactType<AdaptiveScaffold>() != null;
    final bool isDockedRailVisible = ConversationRailDockedScope.of(context) ||
        (hasShell &&
            isDesktop &&
            !desktopLayout.isLeftCollapsed &&
            !isFerrisGameOpen);
    final bool showLeftUncollapse = !panelsState.isDrawerOpen &&
        !isDockedRailVisible &&
        (isTabletOrPhone || !hasShell || desktopLayout.isLeftCollapsed);
    final String? selectedConversationId = ref.watch(
      routerProvider.select((RouterState r) => r.selectedConversationId),
    );
    final String? activeConversationId =
        selectedConversationId ?? shell.conversationId;
    final bool isTabletRightSidebarOpen = !isPhone &&
        !isDesktop &&
        hasShell &&
        panelsState.isRightInspectorExplicitlyOpened &&
        !desktopLayout.isRightCollapsed;
    final bool showRightUncollapse = isDesktop
        ? desktopLayout.isRightCollapsed
        : (!isPhone && hasShell && !isTabletRightSidebarOpen);

    final Widget contentWidget = _buildContentWidget(
      shell: shell,
      hasActiveArtifact: studioSlice.hasActiveArtifact,
      panelsState: panelsState,
      isPhone: isPhone,
      isPhoneKeyboardOpen: isPhoneKeyboardOpen,
    );

    final Widget scaffoldWidget = _buildScaffoldWidget(
      contentWidget: contentWidget,
      isPhone: isPhone,
      isDesktop: isDesktop,
      isTabletOrPhone: isTabletOrPhone,
      showLeftUncollapse: showLeftUncollapse,
      showRightUncollapse: showRightUncollapse,
      activeConversationId: activeConversationId,
    );

    final Widget mainWidget = FerrisGamePortalOverlay(child: scaffoldWidget);

    final bool effectiveBackEnabled = _hasDescendantBackIntercept ||
        _isInlineSearchOpen ||
        _workbenchDrawerMode != WorkbenchDrawerMode.closed ||
        _activeReviewedChangeSet != null ||
        isSwarmCardExpanded ||
        panelsState.isContextInspectorOpen ||
        panelsState.isDrawerOpen ||
        panelsState.isEndDrawerOpen ||
        (panelsState.isRightInspectorExplicitlyOpened &&
            !desktopLayout.isRightCollapsed) ||
        (!isPhone && studioSlice.isOpen && studioSlice.hasActiveArtifact) ||
        nerdStatsEnabled ||
        isFerrisGameOpen;

    return Stack(
      children: <Widget>[
        Listener(
          behavior: HitTestBehavior.translucent,
          onPointerUp: (_) => _scheduleBackPrioritySync(),
          onPointerCancel: (_) => _scheduleBackPrioritySync(),
          child: mainWidget,
        ),
        AppBackHandler(
          enabled: effectiveBackEnabled,
          onBack: _handleChatScreenBack,
          child: const SizedBox.shrink(),
        ),
      ],
    );
  }

  Widget _buildContentWidget({
    required _ChatScreenShellSlice shell,
    required bool hasActiveArtifact,
    required ChatScreenPanelsState panelsState,
    required bool isPhone,
    required bool isPhoneKeyboardOpen,
  }) {
    final FoldablePosture posture = resolveEffectiveFoldablePosture(
      context,
      ref.watch(foldablePostureProvider).valueOrNull,
    );
    final Widget upperConversationPane = Column(
      children: <Widget>[
        FocusTraversalOrder(
          order: const NumericFocusOrder(_kFocusOrderTopBanners),
          child: _ChatTopBannersAndSearch(
            topErrorBannerMessage: shell.topErrorBannerMessage,
            hasMessages: shell.hasMessages,
            isInlineSearchOpen: _isInlineSearchOpen,
            inlineSearchQuery: _inlineSearchQuery,
            ttsController: _ttsController,
            onQueryChanged: (String v) {
              setState(() => _inlineSearchQuery = v);
              ref
                  .read(chatScreenPanelsProvider.notifier)
                  .setInlineSearchQuery(v);
            },
            onCloseInlineSearch: () {
              setState(() {
                _isInlineSearchOpen = false;
                _inlineSearchQuery = '';
              });
              ref
                  .read(chatScreenPanelsProvider.notifier)
                  .setInlineSearchOpen(false, query: '');
            },
          ),
        ),
        if (!isPhoneKeyboardOpen)
          const FocusTraversalOrder(
            order: NumericFocusOrder(_kFocusOrderNerdStatsHud),
            child: NerdStatsHud(),
          ),
        _ChatWorkbenchSlot(
          drawerMode: _workbenchDrawerMode,
          activeReviewedChangeSet: _activeReviewedChangeSet,
          focusedSubagentIndex: _focusedSubagentIndex,
          undoTurnCount: _undoTurnCount,
          redoTurnCount: _redoTurnCount,
          onUndoTurn: () => _triggerUndoTurn(shell.conversationId),
          onRedoTurn: () => _triggerRedoTurn(shell.conversationId),
          onDrawerModeChanged: (WorkbenchDrawerMode mode) {
            setState(() => _workbenchDrawerMode = mode);
            ref
                .read(chatScreenPanelsProvider.notifier)
                .setWorkbenchDrawerMode(mode);
          },
          onSelectChangeSet: (FileChangeSet? cs) =>
              setState(() => _activeReviewedChangeSet = cs),
          onSelectSubagentIndex: (int idx) =>
              setState(() => _focusedSubagentIndex = idx),
          onCancelSubagentRun: (String runId) =>
              ref.read(runsProvider.notifier).cancelRun(runId),
        ),
        Expanded(
          child: FocusTraversalOrder(
            order: const NumericFocusOrder(_kFocusOrderTrajectory),
            child: _ChatTrajectoryViewport(
              inlineSearchQuery: _isInlineSearchOpen ? _inlineSearchQuery : '',
              scrollController: _scrollController,
              hideFloatingOverlays: isPhoneKeyboardOpen,
            ),
          ),
        ),
      ],
    );
    final Widget lowerComposerDeck = Column(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (shell.pendingDecisionCount > 0)
          const FocusTraversalOrder(
            order: NumericFocusOrder(_kFocusOrderDecisionDeck),
            child: Padding(
              padding: EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingMedium,
                vertical: LayoutConstants.spacingTiny,
              ),
              child: ComposerActionDeck(),
            ),
          ),
        if (isPhone &&
            !isPhoneKeyboardOpen &&
            shell.hasMessages &&
            hasActiveArtifact)
          FloatingStudioPill(
            onTap: () => showMobileStudioArtifactModalSheet(
              context,
              ref,
            ),
          ),
        const _ChatComposerSection(),
      ],
    );

    return Focus(
      autofocus: true,
      onKeyEvent: (FocusNode node, KeyEvent event) => _handleWorkbenchKeyEvent(
        node,
        event,
        ref.read(chatProvider),
        ref.read(runsProvider),
      ),
      child: FocusTraversalGroup(
        policy: OrderedTraversalPolicy(),
        child: Stack(
          children: <Widget>[
            FoldableTabletopSplit(
              posture: posture,
              enabled: !isPhoneKeyboardOpen,
              topChild: upperConversationPane,
              bottomChild: lowerComposerDeck,
            ),
            if (panelsState.isContextInspectorOpen)
              Positioned(
                left: 0.0,
                right: 0.0,
                bottom: 0.0,
                child: ChatContextInspectorPanel(
                  onClose: () => ref
                      .read(chatScreenPanelsProvider.notifier)
                      .closeContextInspector(),
                ),
              ),
          ],
        ),
      ),
    );
  }

  Widget _buildScaffoldWidget({
    required Widget contentWidget,
    required bool isPhone,
    required bool isDesktop,
    required bool isTabletOrPhone,
    required bool showLeftUncollapse,
    required bool showRightUncollapse,
    required String? activeConversationId,
  }) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final double paneWidth = constraints.maxWidth;
        return Scaffold(
          key: _scaffoldKey,
          drawerEdgeDragWidth: 0.0,
          drawer: isTabletOrPhone
              ? const Drawer(
                  width: LayoutConstants.railExpandedWidth,
                  child: SafeArea(
                    child: ConversationRail(
                      showHeaderLogo: false,
                      showCollapseButton: false,
                    ),
                  ),
                )
              : null,
          endDrawer: ChatRightActivityDrawer(
            conversationId: activeConversationId,
          ),
          onDrawerChanged: _handleLeftDrawerChanged,
          onEndDrawerChanged: _handleEndDrawerChanged,
          appBar: ChatScreenAppBar(
            scaffoldKey: _scaffoldKey,
            isPhone: isPhone,
            isDesktop: isDesktop,
            isTabletOrPhone: isTabletOrPhone,
            suppressDuplicateSettingsAction:
                widget.suppressDuplicateSettingsAction,
            showLeftUncollapse: showLeftUncollapse,
            showRightUncollapse: showRightUncollapse,
            isInlineSearchOpen: _isInlineSearchOpen,
            workbenchDrawerMode: _workbenchDrawerMode,
            activeConversationId: activeConversationId,
            paneWidth: paneWidth,
            onToggleInlineSearch: _toggleInlineSearch,
            onToggleDiffReview: () {
              final bool hasAdaptiveShell =
                  context.findAncestorWidgetOfExactType<AdaptiveScaffold>() !=
                      null;
              if (!isPhone && hasAdaptiveShell) {
                final DesktopLayoutState currentLayout =
                    ref.read(desktopLayoutProvider);
                final bool isInspectorVisible = isDesktop
                    ? !currentLayout.isRightCollapsed
                    : (ref
                            .read(chatScreenPanelsProvider)
                            .isRightInspectorExplicitlyOpened &&
                        !currentLayout.isRightCollapsed);
                if (isInspectorVisible &&
                    currentLayout.activeTab == DesktopWorkbenchTab.diffReview) {
                  ref
                      .read(chatScreenPanelsProvider.notifier)
                      .setRightInspectorExplicitlyOpened(false);
                  ref.read(desktopLayoutProvider.notifier).collapseRight();
                } else {
                  ref
                      .read(chatScreenPanelsProvider.notifier)
                      .setRightInspectorExplicitlyOpened(true);
                  ref
                      .read(desktopLayoutProvider.notifier)
                      .selectTab(DesktopWorkbenchTab.diffReview);
                }
                return;
              }
              final WorkbenchDrawerMode next =
                  _workbenchDrawerMode == WorkbenchDrawerMode.diffReview
                      ? WorkbenchDrawerMode.closed
                      : WorkbenchDrawerMode.diffReview;
              setState(() => _workbenchDrawerMode = next);
              ref
                  .read(chatScreenPanelsProvider.notifier)
                  .setWorkbenchDrawerMode(next);
            },
            onOpenRewindConfirm: () =>
                _openRewindConfirmDialog(context, ref.read(chatProvider)),
            onShareTrajectory: () => ChatTrajectoryShareHelper.shareTrajectory(
              context,
              ref.read(chatProvider),
            ),
            onStartNewChat: _startNewChat,
            onConversationAction: (ConversationMenuAction action) {
              if (activeConversationId != null) {
                runChatConversationMenuAction(
                  context: context,
                  ref: ref,
                  scaffoldKey: _scaffoldKey,
                  conversationId: activeConversationId,
                  action: action,
                  onToggleInlineSearch: _toggleInlineSearch,
                );
              }
            },
          ),
          body: MeteredCellularDownloadListener(child: contentWidget),
        );
      },
    );
  }

  void _toggleInlineSearch() {
    final bool next = !_isInlineSearchOpen;
    setState(() {
      _isInlineSearchOpen = next;
      if (!next) {
        _inlineSearchQuery = '';
      }
    });
    ref
        .read(chatScreenPanelsProvider.notifier)
        .setInlineSearchOpen(next, query: next ? null : '');
  }

  void _handleLeftDrawerChanged(bool isOpened) {
    final ChatScreenPanelsNotifier panelsNotifier =
        ref.read(chatScreenPanelsProvider.notifier);
    final bool wasOpen = ref.read(chatScreenPanelsProvider).isDrawerOpen;
    panelsNotifier.setDrawerOpen(isOpened);
    if (!isOpened && wasOpen) {
      panelsNotifier.recordHandledBack(
        BackNavigationPriorityLevel.scaffoldDrawer,
      );
    }
    _scheduleBackPrioritySync(forceGuardToTop: isOpened);
  }

  void _handleEndDrawerChanged(bool isOpened) {
    final ChatScreenPanelsNotifier panelsNotifier =
        ref.read(chatScreenPanelsProvider.notifier);
    final bool wasOpen = ref.read(chatScreenPanelsProvider).isEndDrawerOpen;
    panelsNotifier.setEndDrawerOpen(isOpened);
    if (!isOpened && wasOpen) {
      panelsNotifier.recordHandledBack(
        BackNavigationPriorityLevel.scaffoldDrawer,
      );
    }
    _scheduleBackPrioritySync(forceGuardToTop: isOpened);
  }

  Future<void> _triggerUndoTurn(String? conversationId) async {
    setState(() => _undoTurnCount++);
    await ChatWorkbenchKeyHandler.triggerUndoTurn(ref, conversationId);
  }

  Future<void> _triggerRedoTurn(String? conversationId) async {
    setState(() => _redoTurnCount++);
    await ChatWorkbenchKeyHandler.triggerRedoTurn(ref, conversationId);
  }

  Future<void> _openRewindConfirmDialog(
    BuildContext context,
    ChatState chat,
  ) async {
    await ChatWorkbenchKeyHandler.openRewindConfirmDialog(
      context: context,
      ref: ref,
      chat: chat,
    );
  }

  KeyEventResult _handleWorkbenchKeyEvent(
    FocusNode node,
    KeyEvent event,
    ChatState chat,
    RunsState runsState,
  ) {
    _scheduleBackPrioritySync();
    return _keyHandler.handleKeyEvent(
      node: node,
      event: event,
      context: context,
      ref: ref,
      chat: chat,
      runsState: runsState,
      currentDrawerMode: _workbenchDrawerMode,
      onDrawerModeChanged: (WorkbenchDrawerMode mode) {
        setState(() => _workbenchDrawerMode = mode);
        ref
            .read(chatScreenPanelsProvider.notifier)
            .setWorkbenchDrawerMode(mode);
      },
      onUndoTurn: () => _triggerUndoTurn(chat.conversationId),
      onRedoTurn: () => _triggerRedoTurn(chat.conversationId),
      onNavigateSubagents:
          (SubagentNavigationDirection direction, List<RunNodeModel> children) {
        ChatWorkbenchKeyHandler.navigateSubagents(
          direction: direction,
          children: children,
          currentDrawerMode: _workbenchDrawerMode,
          currentFocusedIndex: _focusedSubagentIndex,
          onUpdate: (WorkbenchDrawerMode mode, int idx) {
            setState(() {
              _workbenchDrawerMode = mode;
              _focusedSubagentIndex = idx;
            });
            ref
                .read(chatScreenPanelsProvider.notifier)
                .setWorkbenchDrawerMode(mode);
          },
        );
      },
      onOpenRewindConfirm: () => _openRewindConfirmDialog(context, chat),
    );
  }

  void _startNewChat() {
    ref.read(composerProvider.notifier).clear();
    final String preset = ref.read(settingsProvider).activePreset;
    ref
        .read(conversationListProvider.notifier)
        .createConversation(preset)
        .then((String? id) {
      if (id != null && mounted) {
        ref
            .read(routerProvider.notifier)
            .openConversation(id, addToHistory: false);
        ref.read(chatProvider.notifier).loadConversation(id);
      }
    });
  }
}

class _ChatTopBannersAndSearch extends ConsumerWidget {
  final String? topErrorBannerMessage;
  final bool hasMessages;
  final bool isInlineSearchOpen;
  final String inlineSearchQuery;
  final TtsReadAloudController ttsController;
  final ValueChanged<String> onQueryChanged;
  final VoidCallback onCloseInlineSearch;

  const _ChatTopBannersAndSearch({
    required this.topErrorBannerMessage,
    required this.hasMessages,
    required this.isInlineSearchOpen,
    required this.inlineSearchQuery,
    required this.ttsController,
    required this.onQueryChanged,
    required this.onCloseInlineSearch,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final TtsResponseMode ttsMode = ref.watch(
      settingsProvider.select((s) => s.ttsResponseMode),
    );
    final TtsState ttsState = ref.watch(ttsProvider);
    final bool hasMatchingActiveTtsMessage = ttsState.activeMessageId == null ||
        ref.watch(
          chatProvider.select(
            (ChatState s) => s.messages
                .any((ChatMessage m) => m.id == ttsState.activeMessageId),
          ),
        );
    final bool shouldShowTtsPlayer = hasMessages &&
        (ttsMode == TtsResponseMode.alwaysEnabled ||
            (ttsState.hasActiveSession && hasMatchingActiveTtsMessage));

    int matchCount = 0;
    int totalCount = 0;
    if (isInlineSearchOpen) {
      final List<ChatMessage> messages = ref.watch(
        chatProvider.select((ChatState s) => s.messages),
      );
      totalCount = messages.length;
      matchCount = _filterMessagesByQuery(messages, inlineSearchQuery).length;
    }

    return Column(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        TopSystemHealthBanner(
          fallbackErrorMessage: topErrorBannerMessage,
          onDismissError: () => ref.read(chatProvider.notifier).clearError(),
        ),
        if (shouldShowTtsPlayer)
          TtsPlayerBar(
            key: const Key('chat_tts_player_bar'),
            controller: ttsController,
          ),
        if (isInlineSearchOpen)
          Padding(
            padding: const EdgeInsets.fromLTRB(
              LayoutConstants.spacingMedium,
              LayoutConstants.spacingSmall,
              LayoutConstants.spacingMedium,
              LayoutConstants.spacingTiny,
            ),
            child: UiSearchBar(
              searchFieldKey: const Key('chat_inline_search_field'),
              clearButtonKey: const Key('chat_inline_search_clear_button'),
              hintText: StringConstants.searchChatInlinePlaceholder,
              query: inlineSearchQuery,
              matchCount: matchCount,
              totalCount: totalCount,
              autofocus: true,
              onQueryChanged: onQueryChanged,
              onClose: onCloseInlineSearch,
            ),
          ),
      ],
    );
  }
}

@immutable
final class _ChatWorkbenchSlice {
  final ChatWorkbenchSliceKey key;
  final ChatState projectedChat;

  const _ChatWorkbenchSlice({required this.key, required this.projectedChat});

  static _ChatWorkbenchSlice fromState(
    ChatState state, {
    required bool includeLatestSnippet,
  }) =>
      _ChatWorkbenchSlice(
        key: computeChatWorkbenchSliceKey(
          state,
          includeLatestSnippet: includeLatestSnippet,
        ),
        projectedChat: state,
      );

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is _ChatWorkbenchSlice && key == other.key;

  @override
  int get hashCode => key.hashCode;
}

class _ChatWorkbenchSlot extends ConsumerWidget {
  final WorkbenchDrawerMode drawerMode;
  final FileChangeSet? activeReviewedChangeSet;
  final int focusedSubagentIndex;
  final int undoTurnCount;
  final int redoTurnCount;
  final VoidCallback onUndoTurn;
  final VoidCallback onRedoTurn;
  final ValueChanged<WorkbenchDrawerMode> onDrawerModeChanged;
  final ValueChanged<FileChangeSet?> onSelectChangeSet;
  final ValueChanged<int> onSelectSubagentIndex;
  final ValueChanged<String> onCancelSubagentRun;

  const _ChatWorkbenchSlot({
    required this.drawerMode,
    required this.activeReviewedChangeSet,
    required this.focusedSubagentIndex,
    required this.undoTurnCount,
    required this.redoTurnCount,
    required this.onUndoTurn,
    required this.onRedoTurn,
    required this.onDrawerModeChanged,
    required this.onSelectChangeSet,
    required this.onSelectSubagentIndex,
    required this.onCancelSubagentRun,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final bool includeLatestSnippet =
        drawerMode == WorkbenchDrawerMode.subagentFocus;
    final _ChatWorkbenchSlice workbenchSlice = ref.watch(
      chatProvider.select(
        (ChatState s) => _ChatWorkbenchSlice.fromState(
          s,
          includeLatestSnippet: includeLatestSnippet,
        ),
      ),
    );
    final RunsState runsState = ref.watch(runsProvider);
    return ChatMountedWorkbenchSection(
      chat: workbenchSlice.projectedChat,
      runsState: runsState,
      drawerMode: drawerMode,
      activeReviewedChangeSet: activeReviewedChangeSet,
      focusedSubagentIndex: focusedSubagentIndex,
      undoTurnCount: undoTurnCount,
      redoTurnCount: redoTurnCount,
      onUndoTurn: onUndoTurn,
      onRedoTurn: onRedoTurn,
      onDrawerModeChanged: onDrawerModeChanged,
      onSelectChangeSet: onSelectChangeSet,
      onSelectSubagentIndex: onSelectSubagentIndex,
      onCancelSubagentRun: onCancelSubagentRun,
      showSummaryBar: false,
    );
  }
}

class _ChatTrajectoryViewport extends ConsumerWidget {
  final String inlineSearchQuery;
  final ScrollController scrollController;
  final bool hideFloatingOverlays;

  const _ChatTrajectoryViewport({
    required this.inlineSearchQuery,
    required this.scrollController,
    required this.hideFloatingOverlays,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final List<ChatMessage> messages = ref.watch(
      chatProvider.select((ChatState s) => s.messages),
    );
    final List<ChatMessage> filtered =
        _filterMessagesByQuery(messages, inlineSearchQuery);
    return MessageListView(
      messages: filtered,
      scrollController: scrollController,
      hideFloatingOverlays: hideFloatingOverlays,
    );
  }
}

class _ChatComposerSection extends ConsumerStatefulWidget {
  const _ChatComposerSection();

  @override
  ConsumerState<_ChatComposerSection> createState() =>
      _ChatComposerSectionState();
}

class _ChatComposerSectionState extends ConsumerState<_ChatComposerSection> {
  @override
  Widget build(BuildContext context) {
    final ({bool isStreaming, bool isTurnPaused}) slice = ref.watch(
      chatProvider.select(
        (ChatState s) => (
          isStreaming: s.isStreaming,
          isTurnPaused: s.isTurnPaused,
        ),
      ),
    );
    final bool effectivePaused = slice.isStreaming &&
        (slice.isTurnPaused ||
            ref.read(chatProvider.notifier).isActiveTurnPaused());
    return FocusTraversalOrder(
      order: const NumericFocusOrder(_kFocusOrderComposer),
      child: FocusTraversalGroup(
        policy: OrderedTraversalPolicy(),
        child: Semantics(
          container: true,
          label: 'Message Composer',
          child: ChatComposer(
            isStreaming: slice.isStreaming,
            isTurnPaused: effectivePaused,
            onSubmit: (String text) {
              final composer = ref.read(composerProvider);
              ref.read(chatProvider.notifier).sendMessage(
                    text,
                    composer.attachments,
                    thinkingMode: composer.thinkingMode,
                    inputWasMicrophone: composer.isFromMicrophone ||
                        composer.isFromSpeechToText,
                    lineComments: composer.lineComments,
                  );
            },
            onStop: () => ref.read(chatProvider.notifier).stopTurn(),
            onTogglePauseTurn: () {
              final notifier = ref.read(chatProvider.notifier);
              if (notifier.isActiveTurnPaused()) {
                notifier.resumeActiveTurn();
              } else {
                notifier.pauseActiveTurn();
              }
              if (mounted) {
                setState(() {});
              }
            },
          ),
        ),
      ),
    );
  }
}

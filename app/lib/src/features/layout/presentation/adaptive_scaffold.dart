import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/theme/app_theme.dart';
import '../../../core/platform/foldable_posture.dart';
import '../../../core/platform/foldable_split_layout.dart';
import '../../../core/router/app_router.dart';
import '../../../core/router/route_paths.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../rust/api/dto.dart';
import '../../chat/models/chat_state.dart';
import '../../chat/presentation/chat_screen_panels.dart';
import '../../chat/providers/chat_provider.dart';
import '../../conversation/presentation/conversation_rail.dart';
import '../../ferris_game/providers/ferris_game_provider.dart';
import '../../studio/presentation/tablet_studio_drawer.dart';
import '../../studio/providers/studio_provider.dart';
import '../../terminal/widgets/terminal_scrollback_body.dart'
    show InlineTasksTerminalRegistry;
import '../models/execution_banner_notice.dart';
import '../providers/desktop_layout_provider.dart';
import '../providers/execution_banner_dismissal_provider.dart';
import 'adaptive_active_route_view.dart';
import 'adaptive_bottom_nav.dart';
import 'adaptive_nav_rail.dart';
import 'desktop_bottom_shell_panel.dart';
import 'desktop_inspector.dart';
import 'desktop_status_bar.dart';
import 'execution_path_banner.dart';
import 'keyboard_shortcuts_handler.dart';
import 'resize_handle.dart';

export 'adaptive_navigation_destinations.dart';

/// Responsive multi-pane layout switching between Phone (1-pane), Tablet (slim 56dp NavRail + full canvas with slide-over Drawer),
/// and Desktop (3-pane with Inspector).
/// Inherited scope exposing whether [AdaptiveScaffold] currently renders a docked
/// left [ConversationRail] beside the main workspace canvas (desktop or book-folded hinge split).
class ConversationRailDockedScope extends InheritedWidget {
  /// Whether the left [ConversationRail] is currently docked alongside the chat canvas.
  final bool isDocked;

  /// Creates a [ConversationRailDockedScope].
  const ConversationRailDockedScope({
    super.key,
    required this.isDocked,
    required super.child,
  });

  /// Returns `true` when an ancestor [AdaptiveScaffold] already displays the left [ConversationRail].
  static bool of(BuildContext context) =>
      context
          .dependOnInheritedWidgetOfExactType<ConversationRailDockedScope>()
          ?.isDocked ??
      false;

  @override
  bool updateShouldNotify(ConversationRailDockedScope oldWidget) =>
      oldWidget.isDocked != isDocked;
}

class AdaptiveScaffold extends ConsumerStatefulWidget {
  const AdaptiveScaffold({super.key});

  @override
  ConsumerState<AdaptiveScaffold> createState() => _AdaptiveScaffoldState();
}

class _AdaptiveScaffoldState extends ConsumerState<AdaptiveScaffold> {
  final GlobalKey<NavigatorState> _contentNavigatorKey =
      GlobalKey<NavigatorState>(debugLabel: 'adaptive_content_navigator');

  void _popNestedRoutesToRoot() {
    final NavigatorState? nested = _contentNavigatorKey.currentState;
    if (nested != null && nested.mounted && nested.canPop()) {
      nested.popUntil((Route<dynamic> r) => r.isFirst);
    }
  }

  void _listenToRouterChanges(BuildContext context) {
    ref.listen<RouterState>(routerProvider, (previous, next) {
      if (previous?.currentRoute != next.currentRoute) {
        ScaffoldMessenger.maybeOf(context)?.clearSnackBars();
        _popNestedRoutesToRoot();
      }
      if (previous?.selectedConversationId != next.selectedConversationId) {
        final nextConvId = next.selectedConversationId;
        if (nextConvId != null && nextConvId.isNotEmpty) {
          final currentChatConvId = ref.read(chatProvider).conversationId;
          if (currentChatConvId != nextConvId) {
            ref.read(chatProvider.notifier).loadConversation(nextConvId);
          }
        }
      }
    });
    ref.listen<ChatState>(chatProvider, (ChatState? previous, ChatState next) {
      if (next.isStreaming || next.messages.isEmpty) {
        return;
      }
      final bool conversationSwitched =
          previous?.conversationId != next.conversationId;
      final bool historyHydrated =
          (previous?.messages.isEmpty ?? true) && next.messages.isNotEmpty;
      if (conversationSwitched || historyHydrated) {
        ChatSessionLifecycleHelpers.registerMessageEnvelopesInto(
          ref.read(studioProvider.notifier),
          next.messages,
        );
      }
    });
  }

  void _handleRootPopInvoked(
    BuildContext context,
    bool didPop,
  ) {
    if (didPop) {
      return;
    }
    final navigator = Navigator.of(context);
    if (navigator.canPop()) {
      navigator.pop();
      return;
    }
    final NavigatorState? nested = _contentNavigatorKey.currentState;
    if (nested != null && nested.mounted && nested.canPop()) {
      nested.pop();
      return;
    }
    final bool handled =
        ref.read(backNavigationCoordinatorProvider).handleBack();
    if (handled) {
      return;
    }
    ref.read(routerProvider.notifier).pop();
  }

  @override
  Widget build(BuildContext context) {
    final routerState = ref.watch(routerProvider);
    final backCoordinator = ref.watch(backNavigationCoordinatorProvider);
    final capsAsync = ref.watch(backendCapsProvider);

    _listenToRouterChanges(context);

    final bool isTopRoute = ModalRoute.of(context)?.isCurrent ?? true;
    final bool nestedCanPop =
        _contentNavigatorKey.currentState?.canPop() ?? false;
    final bool canPopRoot = isTopRoute &&
        !nestedCanPop &&
        !backCoordinator.hasActiveHandler &&
        !routerState.canPop;

    final ThemeData theme = Theme.of(context);
    return AnnotatedRegion<SystemUiOverlayStyle>(
      value: AppTheme.systemOverlayFor(
        colorScheme: theme.colorScheme,
        isDark: theme.brightness == Brightness.dark,
      ),
      child: PopScope(
        canPop: canPopRoot,
        onPopInvokedWithResult: (bool didPop, Object? result) =>
            _handleRootPopInvoked(context, didPop),
        child: KeyboardShortcutsHandler(
          child: FocusTraversalGroup(
            policy: OrderedTraversalPolicy(),
            child: Scaffold(
              body: SafeArea(
                child: FoldableOcclusionGuard(
                  child: Column(
                    children: <Widget>[
                      _orderedRegion(
                        1.0,
                        'Execution Status Notice',
                        capsAsync.when(
                          data: (BackendCaps caps) =>
                              _buildExecutionBanner(ref, caps.executionPath),
                          error: (Object error, StackTrace stackTrace) =>
                              _buildProbeFailureBanner(ref, error),
                          loading: () => const SizedBox.shrink(
                            key: Key('execution_path_banner_probing'),
                          ),
                        ),
                      ),
                      Expanded(
                        child: LayoutBuilder(
                          builder: (context, constraints) {
                            final width = constraints.maxWidth;
                            if (width < LayoutConstants.phoneBreakpoint) {
                              return _buildPhoneLayout(context, routerState);
                            }
                            if (width < LayoutConstants.tabletBreakpoint) {
                              return _buildTabletLayout(
                                context,
                                ref,
                                routerState,
                                constraints,
                              );
                            }
                            return _buildDesktopLayout(
                              context,
                              ref,
                              routerState,
                              constraints,
                            );
                          },
                        ),
                      ),
                    ],
                  ),
                ),
              ),
              bottomNavigationBar: MediaQuery.sizeOf(context).width <
                          LayoutConstants.phoneBreakpoint &&
                      !(ref.watch(
                            ferrisGameProvider.select((s) => s.isOverlayOpen),
                          ) &&
                          routerState.currentRoute == AppRoute.chat) &&
                      !(routerState.currentRoute == AppRoute.chat &&
                          ref.watch(
                            chatScreenPanelsProvider.select(
                              (s) => s.isDrawerOpen || s.isEndDrawerOpen,
                            ),
                          ))
                  ? _orderedRegion(
                      8.0,
                      'Bottom Navigation Bar',
                      AdaptiveBottomNav(routerState: routerState),
                    )
                  : null,
            ),
          ),
        ),
      ),
    );
  }

  Widget _orderedRegion(double order, String semanticLabel, Widget child) {
    return FocusTraversalOrder(
      order: NumericFocusOrder(order),
      child: FocusTraversalGroup(
        policy: OrderedTraversalPolicy(),
        child: Semantics(
          container: true,
          label: semanticLabel,
          child: child,
        ),
      ),
    );
  }

  /// Execution path is surfaced in the status bar and Settings; no top warning banner is shown.
  Widget _buildExecutionBanner(WidgetRef ref, ExecutionPath executionPath) {
    return const SizedBox.shrink();
  }

  /// Banner for a failed capability probe; retrying re-runs the probe.
  Widget _buildProbeFailureBanner(WidgetRef ref, Object error) {
    final ProbeFailureNotice notice = ProbeFailureNotice(error);
    if (!_isBannerVisible(ref, notice)) {
      return const SizedBox.shrink();
    }
    return ExecutionPathBanner.error(
      probeError: error,
      onRetry:
          notice.isRetryable ? () => ref.invalidate(backendCapsProvider) : null,
      onDismiss: () => _dismissBanner(ref, notice),
    );
  }

  bool _isBannerVisible(WidgetRef ref, ExecutionBannerNotice notice) {
    ref.watch(executionBannerDismissalProvider);
    return ref
        .read(executionBannerDismissalProvider.notifier)
        .isVisible(notice);
  }

  void _dismissBanner(WidgetRef ref, ExecutionBannerNotice notice) =>
      ref.read(executionBannerDismissalProvider.notifier).dismiss(notice);

  Widget _buildPhoneLayout(BuildContext context, RouterState routerState) {
    return _orderedRegion(
      5.0,
      'Main Workspace Canvas',
      AdaptiveActiveRouteView(
        route: routerState.currentRoute,
        suppressDuplicateSettingsAction: true,
      ),
    );
  }

  Widget _buildTabletLayout(
    BuildContext context,
    WidgetRef ref,
    RouterState routerState,
    BoxConstraints constraints,
  ) {
    final isChat = routerState.currentRoute == AppRoute.chat;
    final bool isGameOpen = isChat &&
        ref.watch(
          ferrisGameProvider.select((s) => s.isOverlayOpen),
        );
    final bool isStudioOpen = isChat &&
        !isGameOpen &&
        ref.watch(
          studioProvider.select((s) => s.isOpen && s.activeArtifact != null),
        );
    final DesktopLayoutState layout = ref.watch(desktopLayoutProvider);
    final bool isRightInspectorOpen = isChat &&
        !isGameOpen &&
        ref.watch(
          chatScreenPanelsProvider
              .select((s) => s.isRightInspectorExplicitlyOpened),
        ) &&
        !layout.isRightCollapsed;
    final FoldablePosture posture = resolveEffectiveFoldablePosture(
      context,
      ref.watch(foldablePostureProvider).valueOrNull,
    );
    final double navRailSpan = LayoutConstants.railCompactNavWidth +
        LayoutConstants.resizeDividerWidth;
    final double workspaceWidth =
        (constraints.maxWidth - navRailSpan).clamp(0.0, double.infinity);
    final double workspaceGlobalLeft =
        resolveConsumedLeftInset(MediaQuery.of(context)) + navRailSpan;
    final LocalHingeSplit? studioHingeSplit =
        (isStudioOpen && !isRightInspectorOpen)
            ? computeLocalVerticalHingeSplit(
                globalHingeRect: posture.preferredVerticalDivision,
                containerGlobalLeft: workspaceGlobalLeft,
                containerWidth: workspaceWidth,
                minLeadingWidth: LayoutConstants.foldableMinPaneWidth,
                minTrailingWidth: LayoutConstants.foldableMinPaneWidth,
                isActiveFold: posture.isBookFolded,
              )
            : null;
    final LocalHingeSplit? bookChatHingeSplit = isChat &&
            !isStudioOpen &&
            !isRightInspectorOpen &&
            !isGameOpen &&
            posture.isBookFolded
        ? computeLocalVerticalHingeSplit(
            globalHingeRect: posture.activeVerticalDivision,
            containerGlobalLeft: workspaceGlobalLeft,
            containerWidth: workspaceWidth,
            minLeadingWidth: LayoutConstants.foldableMinPaneWidth,
            minTrailingWidth: LayoutConstants.foldableMinPaneWidth,
            isActiveFold: true,
          )
        : null;
    final double maxTabletInspectorWidth = (workspaceWidth * 0.46).clamp(
      LayoutConstants.inspectorPanelMinWidth,
      LayoutConstants.inspectorPanelMaxWidth,
    );
    final double tabletInspectorWidth = layout.rightPanelWidth.clamp(
      LayoutConstants.inspectorPanelMinWidth,
      maxTabletInspectorWidth,
    );

    return Row(
      children: <Widget>[
        _orderedRegion(
          2.0,
          'Primary Navigation Rail',
          AdaptiveNavRail(
            routerState: routerState,
            onBeforeNavigate: _popNestedRoutesToRoot,
          ),
        ),
        const VerticalDivider(width: LayoutConstants.resizeDividerWidth),
        if (bookChatHingeSplit != null) ...<Widget>[
          _orderedRegion(
            3.0,
            'Conversation History Rail',
            ConversationRail(
              width: bookChatHingeSplit.leadingExtent,
              showRightBorder: false,
              showCollapseButton: false,
              isCompact: bookChatHingeSplit.leadingExtent <=
                  LayoutConstants.railTabletWidth + 28.0,
            ),
          ),
          SizedBox(
            key: const Key('foldable_book_chat_hinge_gap'),
            width: bookChatHingeSplit.hingeGap,
            child: const Center(
              child: VerticalDivider(width: 1, thickness: 1),
            ),
          ),
        ],
        Expanded(
          child: ConversationRailDockedScope(
            isDocked: bookChatHingeSplit != null,
            child: _orderedRegion(
              5.0,
              'Main Workspace Canvas',
              AdaptiveActiveRouteView(
                route: routerState.currentRoute,
                embedNestedNavigator: true,
                nestedNavigatorKey: _contentNavigatorKey,
                suppressDuplicateSettingsAction: true,
              ),
            ),
          ),
        ),
        if (studioHingeSplit != null)
          SizedBox(
            key: const Key('foldable_studio_hinge_gap'),
            width: studioHingeSplit.hingeGap,
          ),
        if (isRightInspectorOpen) ...<Widget>[
          const VerticalDivider(width: LayoutConstants.resizeDividerWidth),
          _orderedRegion(
            7.0,
            'Right Workbench Sidebar',
            DesktopInspector(
              width: tabletInspectorWidth,
              maxAllowedWidth: maxTabletInspectorWidth,
            ),
          ),
        ] else if (isChat)
          _orderedRegion(
            7.0,
            'Studio Drawer',
            TabletStudioDrawer(
              widthOverride: studioHingeSplit?.trailingExtent,
            ),
          ),
      ],
    );
  }

  Widget _buildDesktopLayout(
    BuildContext context,
    WidgetRef ref,
    RouterState routerState,
    BoxConstraints constraints,
  ) {
    final isChat = routerState.currentRoute == AppRoute.chat;
    final isGameOpen = isChat &&
        ref.watch(
          ferrisGameProvider.select((s) => s.isOverlayOpen),
        );
    final layout = ref.watch(desktopLayoutProvider);
    final availableWidth =
        constraints.maxWidth - LayoutConstants.railCompactNavWidth;

    final showRightPanel = isChat && !isGameOpen && !layout.isRightCollapsed;
    final showLeftPanel = isChat && !isGameOpen && !layout.isLeftCollapsed;

    final activeRightWidth = showRightPanel ? layout.rightPanelWidth : 0.0;
    final maxLeftAllowed = (availableWidth -
            activeRightWidth -
            LayoutConstants.minDesktopCenterWidth)
        .clamp(LayoutConstants.railMinWidth, LayoutConstants.railMaxWidth);
    final effectiveLeft = layout.leftPanelWidth.clamp(
      LayoutConstants.railCollapseThreshold,
      maxLeftAllowed,
    );

    final activeLeftWidth = showLeftPanel ? effectiveLeft : 0.0;
    final maxRightAllowed = (availableWidth -
            activeLeftWidth -
            LayoutConstants.minDesktopCenterWidth)
        .clamp(
      LayoutConstants.inspectorPanelMinWidth,
      LayoutConstants.inspectorPanelMaxWidth,
    );
    final effectiveRight = layout.rightPanelWidth.clamp(
      LayoutConstants.inspectorCollapseThreshold,
      maxRightAllowed,
    );

    final double bodyHeight =
        (constraints.maxHeight - 28.0).clamp(200.0, double.infinity);
    final double maxShellHeight =
        (bodyHeight * LayoutConstants.shellPanelMaxViewportRatio).clamp(
      LayoutConstants.shellPanelMinHeight,
      LayoutConstants.shellPanelMaxHeight,
    );
    final double effectiveShellHeight = layout.shellHeight.clamp(
      LayoutConstants.shellPanelMinHeight,
      maxShellHeight,
    );

    final Widget mainRouteView = _orderedRegion(
      5.0,
      'Main Workspace Canvas',
      AdaptiveActiveRouteView(
        route: routerState.currentRoute,
        embedNestedNavigator: true,
        nestedNavigatorKey: _contentNavigatorKey,
        suppressDuplicateSettingsAction: true,
      ),
    );

    final Widget topWorkspaceRow = Row(
      children: <Widget>[
        Expanded(
          child: ConversationRailDockedScope(
            isDocked: showLeftPanel,
            child: mainRouteView,
          ),
        ),
        if (showRightPanel)
          ..._buildRightDesktopPane(ref, effectiveRight, maxRightAllowed),
      ],
    );

    final Widget workspaceWithShell = ValueListenableBuilder<bool>(
      valueListenable: InlineTasksTerminalRegistry.isMounted,
      builder: (
        BuildContext context,
        bool inlineTasksTerminalMounted,
        Widget? child,
      ) {
        final bool showBottomShell = !isGameOpen &&
            layout.isShellOpen &&
            !InlineTasksTerminalRegistry.isBottomShellSuppressedForRoute(
              routerState.currentRoute,
              inlineTasksTerminalMounted: inlineTasksTerminalMounted,
            );
        if (!showBottomShell) {
          return child!;
        }
        if (layout.isShellMaximized) {
          return DesktopBottomShellPanel(
            height: effectiveShellHeight,
            maxAllowedHeight: maxShellHeight,
            isMaximized: true,
          );
        }
        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            Expanded(child: child!),
            DesktopBottomShellPanel(
              height: effectiveShellHeight,
              maxAllowedHeight: maxShellHeight,
              isMaximized: false,
            ),
          ],
        );
      },
      child: topWorkspaceRow,
    );

    return Column(
      children: <Widget>[
        Expanded(
          child: Row(
            children: <Widget>[
              _orderedRegion(
                2.0,
                'Primary Navigation Rail',
                AdaptiveNavRail(
                  routerState: routerState,
                  onBeforeNavigate: _popNestedRoutesToRoot,
                ),
              ),
              if (showLeftPanel)
                ..._buildLeftDesktopPane(ref, effectiveLeft, maxLeftAllowed),
              Expanded(child: workspaceWithShell),
            ],
          ),
        ),
        if (!isGameOpen)
          _orderedRegion(
            8.0,
            'Desktop Status Bar',
            const DesktopStatusBar(),
          ),
      ],
    );
  }

  List<Widget> _buildLeftDesktopPane(
    WidgetRef ref,
    double effectiveLeft,
    double maxLeftAllowed,
  ) {
    return <Widget>[
      _orderedRegion(
        3.0,
        'Conversation History Rail',
        ConversationRail(
          width: effectiveLeft,
          showRightBorder: false,
          isCompact: effectiveLeft <= LayoutConstants.railTabletWidth + 28.0,
        ),
      ),
      _orderedRegion(
        4.0,
        StringConstants.resizeConvHistory,
        ResizeHandle(
          semanticLabel: StringConstants.resizeConvHistory,
          onResize: (delta) {
            ref
                .read(desktopLayoutProvider.notifier)
                .resizeLeft(delta, maxLeftAllowed);
          },
          onResizeEnd: () {
            ref.read(desktopLayoutProvider.notifier).endLeftResize();
          },
          onReset: () {
            ref.read(desktopLayoutProvider.notifier).resetLeft();
          },
        ),
      ),
    ];
  }

  List<Widget> _buildRightDesktopPane(
    WidgetRef ref,
    double effectiveRight,
    double maxRightAllowed,
  ) {
    return <Widget>[
      _orderedRegion(
        6.0,
        StringConstants.resizeModelInspector,
        ResizeHandle(
          semanticLabel: StringConstants.resizeModelInspector,
          onResize: (delta) {
            ref
                .read(desktopLayoutProvider.notifier)
                .resizeRight(delta, maxRightAllowed);
          },
          onResizeEnd: () {
            ref.read(desktopLayoutProvider.notifier).endRightResize();
          },
          onReset: () {
            ref.read(desktopLayoutProvider.notifier).resetRight();
          },
        ),
      ),
      _orderedRegion(
        7.0,
        'Inspector and Workbench Pane',
        DesktopInspector(
          width: effectiveRight,
          maxAllowedWidth: maxRightAllowed,
        ),
      ),
    ];
  }
}

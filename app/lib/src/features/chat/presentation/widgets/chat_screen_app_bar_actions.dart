import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/chat_screen_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/router/app_router.dart';
import '../../../../core/utils/platform_utils.dart';
import '../../../composer/presentation/widgets/session_mode_chip.dart';
import '../../../layout/providers/desktop_layout_provider.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../../studio/providers/studio_provider.dart';
import '../../../tasks/presentation/scheduled_task_types.dart'
    show ScheduledScriptTask, ScheduledTaskState_Armed;
import '../../../tasks/providers/scheduled_tasks_provider.dart';
import '../../models/chat_state.dart';
import '../../models/message_role.dart';
import '../../providers/chat_provider.dart';
import '../../providers/runs_provider.dart';
import '../chat_message_bubble.dart';
import '../chat_mounted_workbench_section.dart';
import '../chat_screen_panels.dart';
import '../search_modal.dart';
import 'chat_app_bar_actions.dart';
import 'chat_screen_scaffold_chrome.dart';
import 'swarm_activity_pill.dart';
import 'swarm_card.dart';

/// Builder producing the responsive AppBar action buttons across phone and desktop viewports.
List<Widget> buildChatScreenAppBarActions({
  required BuildContext context,
  required WidgetRef ref,
  required ChatState chat,
  required RunsState runsState,
  required StudioState studio,
  required bool isPhone,
  required bool isDesktop,
  bool suppressDuplicateSettingsAction = false,
  required double paneWidth,
  required String? activeConversationId,
  required bool isInlineSearchOpen,
  required WorkbenchDrawerMode workbenchDrawerMode,
  required bool showLeftUncollapse,
  required bool showRightUncollapse,
  required VoidCallback onToggleInlineSearch,
  required VoidCallback onToggleDiffReview,
  required VoidCallback onOpenRewindConfirm,
  required VoidCallback onShareTrajectory,
  required VoidCallback onStartNewChat,
  required ValueChanged<ConversationMenuAction> onConversationAction,
}) {
  final bool isNarrow =
      isPhone || paneWidth < ChatScreenConstants.narrowPaneBreakpoint;

  if (isNarrow) {
    return _buildNarrowAppBarActions(
      context: context,
      ref: ref,
      chat: chat,
      runsState: runsState,
      studio: studio,
      isPhone: isPhone,
      showRightUncollapse: showRightUncollapse,
      workbenchDrawerMode: workbenchDrawerMode,
      paneWidth: paneWidth,
      activeConversationId: activeConversationId,
      onToggleDiffReview: onToggleDiffReview,
      onStartNewChat: onStartNewChat,
      onConversationAction: onConversationAction,
    );
  }

  return <Widget>[
    ..._buildWideSessionActions(
      context: context,
      ref: ref,
      chat: chat,
      runsState: runsState,
      studio: studio,
      isDesktop: isDesktop,
      showRightUncollapse: showRightUncollapse,
      paneWidth: paneWidth,
      isInlineSearchOpen: isInlineSearchOpen,
      workbenchDrawerMode: workbenchDrawerMode,
      onToggleInlineSearch: onToggleInlineSearch,
      onToggleDiffReview: onToggleDiffReview,
      onOpenRewindConfirm: onOpenRewindConfirm,
    ),
    ..._buildWideNavigationActions(
      context: context,
      ref: ref,
      chat: chat,
      suppressDuplicateSettingsAction: suppressDuplicateSettingsAction,
      activeConversationId: activeConversationId,
      showLeftUncollapse: showLeftUncollapse,
      showRightUncollapse: showRightUncollapse,
      onStartNewChat: onStartNewChat,
      onConversationAction: onConversationAction,
    ),
  ];
}

bool _hasOngoingBackgroundActivity({
  required WidgetRef ref,
  required ChatState chat,
  required RunsState runsState,
}) {
  if (runsState.hasSwarmActivity) {
    return true;
  }
  final bool hasArmedTimers = ref.watch(
    scheduledTasksProvider.select(
      (AsyncValue<List<ScheduledScriptTask>> value) => (value.valueOrNull ??
              const <ScheduledScriptTask>[])
          .any((ScheduledScriptTask t) => t.state is ScheduledTaskState_Armed),
    ),
  );
  if (hasArmedTimers) {
    return true;
  }
  final bool hasRunningBackgroundTool = chat.messages.any(
    (m) => m.tools.any(
      (t) =>
          t.isPendingAsync ||
          (t.lifecycle.isInFlight &&
              ChatScreenConstants.backgroundToolTokens.any(t.name.contains)),
    ),
  );
  if (hasRunningBackgroundTool) {
    return true;
  }
  for (int i = chat.messages.length - 1; i >= 0; i--) {
    final msg = chat.messages[i];
    if (msg.role != MessageRole.system) continue;
    final String lower = msg.content.toLowerCase();
    if (ChatScreenConstants.goalInactiveMarkers.any(lower.contains)) {
      return false;
    }
    if (ChatScreenConstants.goalActiveMarkers.any(lower.contains)) {
      return true;
    }
  }
  return false;
}

List<Widget> _buildWideSessionActions({
  required BuildContext context,
  required WidgetRef ref,
  required ChatState chat,
  required RunsState runsState,
  required StudioState studio,
  required bool isDesktop,
  required bool showRightUncollapse,
  required double paneWidth,
  required bool isInlineSearchOpen,
  required WorkbenchDrawerMode workbenchDrawerMode,
  required VoidCallback onToggleInlineSearch,
  required VoidCallback onToggleDiffReview,
  required VoidCallback onOpenRewindConfirm,
}) {
  const BoxConstraints touchBox = BoxConstraints(
    minWidth: LayoutConstants.minTouchTargetSize,
    minHeight: LayoutConstants.minTouchTargetSize,
  );
  final ColorScheme colorScheme = Theme.of(context).colorScheme;
  final Color restingIconColor = colorScheme.onSurfaceVariant;
  final Color activeIconColor = colorScheme.primary;
  final bool isRightSidebarOpen = !showRightUncollapse &&
      (isDesktop ||
          ref.watch(
            chatScreenPanelsProvider
                .select((s) => s.isRightInspectorExplicitlyOpened),
          ));
  final bool showSwarmPill =
      paneWidth >= ChatScreenConstants.swarmPillMinPaneWidth &&
          runsState.hasMultiAgentOrQueuedSwarm;
  final bool hasBackgroundActivity = _hasOngoingBackgroundActivity(
    ref: ref,
    chat: chat,
    runsState: runsState,
  );
  final int changedFilesCount = resolveWorkbenchSessionChangeSets(chat).length;
  final bool isDiffOpen = workbenchDrawerMode == WorkbenchDrawerMode.diffReview;
  final bool isTimelineOpen =
      workbenchDrawerMode == WorkbenchDrawerMode.timelineHistory;

  return <Widget>[
    if (showSwarmPill)
      const Padding(
        padding: EdgeInsets.symmetric(horizontal: LayoutConstants.spacingTiny),
        child: SwarmActivityPill(),
      ),
    if (studio.hasActiveArtifact && !chat.isEmpty && !isRightSidebarOpen)
      _buildStudioActionButton(
        ref: ref,
        studio: studio,
        isDesktop: isDesktop,
        restingIconColor: restingIconColor,
        activeIconColor: activeIconColor,
        touchBox: touchBox,
      ),
    if (isInlineSearchOpen)
      IconButton(
        key: const Key(ChatScreenConstants.chatInlineSearchToggleButtonKey),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.searchLens,
          fallbackIcon: Icons.manage_search_rounded,
          size: LayoutConstants.iconSizeMedium,
          color: activeIconColor,
          isHighlighted: true,
        ),
        tooltip: StringConstants.searchChatInlineTooltip,
        constraints: touchBox,
        onPressed: onToggleInlineSearch,
      ),
    if (!isRightSidebarOpen && (changedFilesCount > 0 || isDiffOpen))
      IconButton(
        key: const Key(ChatScreenConstants.chatAppbarDiffReviewButtonKey),
        icon: Badge(
          isLabelVisible: changedFilesCount > 0,
          label: Text('$changedFilesCount'),
          child: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.diffCompare,
            fallbackIcon: Icons.difference_outlined,
            size: LayoutConstants.iconSizeMedium,
            color: isDiffOpen ? activeIconColor : restingIconColor,
            isHighlighted: isDiffOpen,
          ),
        ),
        tooltip: ChatScreenConstants.diffReviewDrawerTooltip,
        constraints: touchBox,
        onPressed: onToggleDiffReview,
      ),
    if (!isRightSidebarOpen && chat.messages.isNotEmpty)
      IconButton(
        key: const Key(ChatScreenConstants.chatAppbarTimelineRewindButtonKey),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.timelineRewind,
          fallbackIcon: Icons.history_rounded,
          size: LayoutConstants.iconSizeMedium,
          color: isTimelineOpen ? activeIconColor : restingIconColor,
          isHighlighted: isTimelineOpen,
        ),
        tooltip: ChatScreenConstants.timelineRewindTooltip,
        constraints: touchBox,
        onPressed: onOpenRewindConfirm,
      ),
    if (hasBackgroundActivity && !showSwarmPill)
      IconButton(
        key: const Key(ChatScreenConstants.chatBackgroundTasksButtonKey),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.clockHistory,
          fallbackIcon: Icons.pending_actions_rounded,
          size: LayoutConstants.iconSizeMedium,
          color: restingIconColor,
        ),
        tooltip: StudioAndAttachmentStrings.viewBackgroundTasks,
        constraints: touchBox,
        onPressed: () => SwarmCard.showBackgroundActivitySheet(context),
      ),
  ];
}

Widget _buildStudioActionButton({
  required WidgetRef ref,
  required StudioState studio,
  required bool isDesktop,
  required Color restingIconColor,
  required Color activeIconColor,
  required BoxConstraints touchBox,
}) {
  final bool isStudioOpen = studio.isOpen;
  return IconButton(
    icon: Badge(
      isLabelVisible: studio.artifactCount > 1,
      label: Text('${studio.artifactCount}'),
      child: OnboardingSvgIcon(
        glyph: OnboardingSvgGlyph.splitDisplay,
        fallbackIcon: isStudioOpen
            ? Icons.auto_awesome_motion
            : Icons.auto_awesome_motion_outlined,
        size: LayoutConstants.iconSizeMedium,
        color: isStudioOpen ? activeIconColor : restingIconColor,
        isHighlighted: isStudioOpen,
      ),
    ),
    tooltip: isStudioOpen
        ? StudioAndAttachmentStrings.closeStudio
        : 'Open Studio (${PlatformUtils.formatShortcut('\\')})',
    constraints: touchBox,
    onPressed: () {
      ref.read(studioProvider.notifier).toggleStudio();
      if (isDesktop) {
        ref
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.studio);
      }
    },
  );
}

List<Widget> _buildNarrowAppBarActions({
  required BuildContext context,
  required WidgetRef ref,
  required ChatState chat,
  required RunsState runsState,
  required StudioState studio,
  required bool isPhone,
  required bool showRightUncollapse,
  required WorkbenchDrawerMode workbenchDrawerMode,
  required double paneWidth,
  required String? activeConversationId,
  required VoidCallback onToggleDiffReview,
  required VoidCallback onStartNewChat,
  required ValueChanged<ConversationMenuAction> onConversationAction,
}) {
  const BoxConstraints touchBox = BoxConstraints(
    minWidth: LayoutConstants.minTouchTargetSize,
    minHeight: LayoutConstants.minTouchTargetSize,
  );
  final ColorScheme colorScheme = Theme.of(context).colorScheme;
  final Color restingIconColor = colorScheme.onSurfaceVariant;
  final Color activeIconColor = colorScheme.primary;
  final bool isStudioOpen = !isPhone && studio.isOpen;
  final int changedFilesCount =
      isPhone ? 0 : resolveWorkbenchSessionChangeSets(chat).length;
  final bool isDiffOpen = workbenchDrawerMode == WorkbenchDrawerMode.diffReview;

  return <Widget>[
    if (chat.canContinue && !chat.isStreaming)
      TextButton.icon(
        style: TextButton.styleFrom(foregroundColor: restingIconColor),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.playTriangle,
          fallbackIcon: Icons.play_arrow,
          size: LayoutConstants.iconSizeSmall,
          color: restingIconColor,
        ),
        label: const Text(ChatScreenConstants.continueLabel),
        onPressed: () => ref.read(chatProvider.notifier).continueTurn(),
      ),
    if (!isPhone && showRightUncollapse && changedFilesCount > 0)
      IconButton(
        key: const Key(ChatScreenConstants.chatAppbarDiffReviewButtonKey),
        icon: Badge(
          isLabelVisible: changedFilesCount > 0,
          label: Text('$changedFilesCount'),
          child: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.diffCompare,
            fallbackIcon: Icons.difference_outlined,
            size: LayoutConstants.iconSizeMedium,
            color: isDiffOpen ? activeIconColor : restingIconColor,
            isHighlighted: isDiffOpen,
          ),
        ),
        tooltip: ChatScreenConstants.diffReviewDrawerTooltip,
        constraints: touchBox,
        onPressed: onToggleDiffReview,
      ),
    if (studio.hasActiveArtifact && !chat.isEmpty)
      IconButton(
        icon: Badge(
          isLabelVisible: studio.artifactCount > 1,
          label: Text('${studio.artifactCount}'),
          child: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.splitDisplay,
            fallbackIcon: isStudioOpen
                ? Icons.auto_awesome_motion
                : Icons.auto_awesome_motion_outlined,
            size: LayoutConstants.iconSizeMedium,
            color: isStudioOpen ? activeIconColor : restingIconColor,
            isHighlighted: isStudioOpen,
          ),
        ),
        tooltip: isStudioOpen
            ? StudioAndAttachmentStrings.closeStudio
            : 'Open Studio (${PlatformUtils.formatShortcut('\\')})',
        constraints: touchBox,
        onPressed: () {
          if (isPhone) {
            showMobileStudioArtifactModalSheet(context, ref);
          } else {
            ref.read(studioProvider.notifier).toggleStudio();
          }
        },
      ),
    if (_hasOngoingBackgroundActivity(
      ref: ref,
      chat: chat,
      runsState: runsState,
    ))
      IconButton(
        key: const Key(
          ChatScreenConstants.chatBackgroundTasksButtonCompactKey,
        ),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.clockHistory,
          fallbackIcon: Icons.pending_actions_rounded,
          size: LayoutConstants.iconSizeMedium,
          color: restingIconColor,
        ),
        tooltip: StudioAndAttachmentStrings.viewBackgroundTasks,
        constraints: touchBox,
        onPressed: () {
          final ScaffoldState? scaffold = Scaffold.maybeOf(context);
          if (scaffold != null && scaffold.hasEndDrawer) {
            scaffold.openEndDrawer();
          } else {
            SwarmCard.showBackgroundActivitySheet(context);
          }
        },
      ),
    if (!chat.isEmpty)
      NewChatPill(
        compact: true,
        iconOnly: isPhone ||
            paneWidth < ChatScreenConstants.compactIconOnlyBreakpoint,
        onStartNewChat: onStartNewChat,
      ),
    const SessionModeChip(compact: true),
    if (!isPhone && showRightUncollapse)
      IconButton(
        key: const Key('chat_appbar_toggle_right_sidebar_button'),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.sidebarRight,
          fallbackIcon: Icons.vertical_split_outlined,
          size: LayoutConstants.iconSizeMedium,
          color: restingIconColor,
        ),
        tooltip: StringConstants.openModelInspector,
        constraints: touchBox,
        onPressed: () {
          ref
              .read(chatScreenPanelsProvider.notifier)
              .setRightInspectorExplicitlyOpened(true);
          ref.read(desktopLayoutProvider.notifier).expandRight();
        },
      ),
    ConversationActionsMenu(
      conversationId: activeConversationId,
      onSelected: onConversationAction,
    ),
    const SizedBox(width: LayoutConstants.spacingFine),
  ];
}

List<Widget> _buildWideNavigationActions({
  required BuildContext context,
  required WidgetRef ref,
  required ChatState chat,
  required bool suppressDuplicateSettingsAction,
  required String? activeConversationId,
  required bool showLeftUncollapse,
  required bool showRightUncollapse,
  required VoidCallback onStartNewChat,
  required ValueChanged<ConversationMenuAction> onConversationAction,
}) {
  const BoxConstraints touchBox = BoxConstraints(
    minWidth: LayoutConstants.minTouchTargetSize,
    minHeight: LayoutConstants.minTouchTargetSize,
  );
  final Color restingIconColor = Theme.of(context).colorScheme.onSurfaceVariant;

  return <Widget>[
    const SessionModeChip(compact: true),
    if (!suppressDuplicateSettingsAction)
      IconButton(
        key: const Key(ChatScreenConstants.chatAppbarOpenSettingsButtonKey),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.slidersTune,
          fallbackIcon: Icons.settings_outlined,
          size: LayoutConstants.iconSizeMedium,
          color: restingIconColor,
        ),
        tooltip: StringConstants.settingsTitle,
        constraints: touchBox,
        onPressed: () => ref.read(routerProvider.notifier).openSettings(),
      ),
    IconButton(
      key: const Key(ChatScreenConstants.chatGlobalSearchButtonKey),
      icon: OnboardingSvgIcon(
        glyph: OnboardingSvgGlyph.searchLens,
        fallbackIcon: Icons.search,
        size: LayoutConstants.iconSizeMedium,
        color: restingIconColor,
      ),
      tooltip: StringConstants.searchModalTitle,
      constraints: touchBox,
      onPressed: () => SearchModal.show(context),
    ),
    if (showLeftUncollapse && !chat.isEmpty)
      NewChatPill(
        compact: false,
        onStartNewChat: onStartNewChat,
      ),
    if (showRightUncollapse)
      IconButton(
        key: const Key('chat_appbar_toggle_right_sidebar_button'),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.sidebarRight,
          fallbackIcon: Icons.vertical_split_outlined,
          size: LayoutConstants.iconSizeMedium,
          color: restingIconColor,
        ),
        tooltip: StringConstants.openModelInspector,
        constraints: touchBox,
        onPressed: () {
          ref
              .read(chatScreenPanelsProvider.notifier)
              .setRightInspectorExplicitlyOpened(true);
          ref.read(desktopLayoutProvider.notifier).expandRight();
        },
      ),
    if (chat.canContinue && !chat.isStreaming)
      TextButton.icon(
        style: TextButton.styleFrom(foregroundColor: restingIconColor),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.playTriangle,
          fallbackIcon: Icons.play_arrow,
          size: LayoutConstants.iconSizeSmall,
          color: restingIconColor,
        ),
        label: const Text(ChatScreenConstants.continueLabel),
        onPressed: () => ref.read(chatProvider.notifier).continueTurn(),
      ),
    ConversationActionsMenu(
      conversationId: activeConversationId,
      onSelected: onConversationAction,
    ),
    const SizedBox(width: LayoutConstants.spacingFine),
  ];
}

@immutable
final class _ChatAppBarSlice {
  final ChatAppBarSliceKey key;
  final ChatState projectedChat;

  const _ChatAppBarSlice({required this.key, required this.projectedChat});

  static _ChatAppBarSlice fromState(ChatState state) {
    final ChatAppBarSliceKey key = computeChatAppBarSliceKey(state);
    final ChatState projected =
        state.isStreaming && state.totalTokens != key.totalTokens
            ? state.copyWith(totalTokens: key.totalTokens)
            : state;
    return _ChatAppBarSlice(key: key, projectedChat: projected);
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) || other is _ChatAppBarSlice && key == other.key;

  @override
  int get hashCode => key.hashCode;
}

/// Top AppBar widget for [ChatScreen] selecting only header-relevant slices from [chatProvider].
class ChatScreenAppBar extends ConsumerWidget implements PreferredSizeWidget {
  final GlobalKey<ScaffoldState> scaffoldKey;
  final bool isPhone;
  final bool isDesktop;
  final bool isTabletOrPhone;
  final bool suppressDuplicateSettingsAction;
  final bool showLeftUncollapse;
  final bool showRightUncollapse;
  final bool isInlineSearchOpen;
  final WorkbenchDrawerMode workbenchDrawerMode;
  final String? activeConversationId;
  final double paneWidth;
  final VoidCallback onToggleInlineSearch;
  final VoidCallback onToggleDiffReview;
  final VoidCallback onOpenRewindConfirm;
  final VoidCallback onShareTrajectory;
  final VoidCallback onStartNewChat;
  final ValueChanged<ConversationMenuAction> onConversationAction;

  const ChatScreenAppBar({
    super.key,
    required this.scaffoldKey,
    required this.isPhone,
    required this.isDesktop,
    required this.isTabletOrPhone,
    required this.suppressDuplicateSettingsAction,
    required this.showLeftUncollapse,
    required this.showRightUncollapse,
    required this.isInlineSearchOpen,
    required this.workbenchDrawerMode,
    required this.activeConversationId,
    required this.paneWidth,
    required this.onToggleInlineSearch,
    required this.onToggleDiffReview,
    required this.onOpenRewindConfirm,
    required this.onShareTrajectory,
    required this.onStartNewChat,
    required this.onConversationAction,
  });

  @override
  Size get preferredSize => const Size.fromHeight(kToolbarHeight);

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final _ChatAppBarSlice appBarSlice = ref.watch(
      chatProvider.select(_ChatAppBarSlice.fromState),
    );
    final RunsState runsState = ref.watch(runsProvider);
    final StudioState studio = ref.watch(studioProvider);
    final RouterState routerState = ref.watch(routerProvider);
    return buildChatScreenAppBar(
      context: context,
      ref: ref,
      scaffoldKey: scaffoldKey,
      chat: appBarSlice.projectedChat,
      runsState: runsState,
      studio: studio,
      routerState: routerState,
      isPhone: isPhone,
      isDesktop: isDesktop,
      isTabletOrPhone: isTabletOrPhone,
      suppressDuplicateSettingsAction: suppressDuplicateSettingsAction,
      showLeftUncollapse: showLeftUncollapse,
      showRightUncollapse: showRightUncollapse,
      isInlineSearchOpen: isInlineSearchOpen,
      workbenchDrawerMode: workbenchDrawerMode,
      activeConversationId: activeConversationId,
      paneWidth: paneWidth,
      onToggleInlineSearch: onToggleInlineSearch,
      onToggleDiffReview: onToggleDiffReview,
      onOpenRewindConfirm: onOpenRewindConfirm,
      onShareTrajectory: onShareTrajectory,
      onStartNewChat: onStartNewChat,
      onConversationAction: onConversationAction,
    );
  }
}

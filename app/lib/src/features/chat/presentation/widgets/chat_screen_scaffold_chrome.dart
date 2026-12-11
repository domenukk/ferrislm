import 'dart:async' show unawaited;

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/chat_screen_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/router/app_router.dart';
import '../../../../rust/api/mirror/models.dart' show ExportFormat;
import '../../../composer/providers/composer_provider.dart';
import '../../../conversation/presentation/export_dialog.dart';
import '../../../conversation/presentation/rename_dialog.dart';
import '../../../conversation/presentation/session_handoff_dialog.dart';
import '../../../conversation/presentation/widgets/conversation_rail_footer.dart';
import '../../../conversation/providers/conversation_list_provider.dart';
import '../../../layout/providers/desktop_layout_provider.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../../studio/models/artifact.dart';
import '../../../studio/presentation/adaptive_studio_sheet.dart';
import '../../../studio/providers/studio_provider.dart';
import '../../models/chat_state.dart';
import '../../providers/chat_provider.dart';
import '../../providers/runs_provider.dart';
import '../chat_mounted_workbench_section.dart';
import 'chat_app_bar_actions.dart';
import 'chat_app_bar_title.dart';
import 'chat_screen_app_bar_actions.dart';
import 'chat_trajectory_share.dart';

/// Opens [artifact] in a proper modal bottom sheet on `< 600dp` phone viewports
/// so [ChatScreen] and [ChatComposer] are never crushed by an inline split pane.
Future<void> showMobileStudioArtifactModalSheet(
  BuildContext context,
  WidgetRef ref, {
  ArtifactRecord? artifact,
}) async {
  final StudioState studio = ref.read(studioProvider);
  final ArtifactRecord? target = artifact ?? studio.activeArtifact;
  if (target == null) {
    ref.read(routerProvider.notifier).openStudio();
    return;
  }
  ref.read(studioProvider.notifier).openArtifact(target, snapPoint: 0.92);
  await showModalBottomSheet<void>(
    context: context,
    isScrollControlled: true,
    useSafeArea: true,
    backgroundColor: Colors.transparent,
    barrierColor: Colors.black54,
    builder: (BuildContext sheetContext) => AdaptiveStudioSheet(
      artifact: target,
      onCloseSheet: () => Navigator.of(sheetContext).maybePop(),
      onTriggerRepair: (String prompt) {
        Navigator.of(sheetContext).maybePop();
        final thinking = ref.read(composerProvider).thinkingMode;
        unawaited(
          ref.read(chatProvider.notifier).sendMessage(
                prompt,
                const [],
                thinkingMode: thinking,
              ),
        );
        if (ref.read(routerProvider).isSecondaryRoute) {
          ref.read(routerProvider.notifier).openChat();
        }
      },
    ),
  );
  if (context.mounted) {
    ref.read(studioProvider.notifier).closeStudio();
  }
}

/// Builds the primary [AppBar] for [ChatScreen] with deduplicated navigation chrome.
PreferredSizeWidget buildChatScreenAppBar({
  required BuildContext context,
  required WidgetRef ref,
  required GlobalKey<ScaffoldState> scaffoldKey,
  required ChatState chat,
  required RunsState runsState,
  required StudioState studio,
  required RouterState routerState,
  required bool isPhone,
  required bool isDesktop,
  required bool isTabletOrPhone,
  bool suppressDuplicateSettingsAction = false,
  required bool showLeftUncollapse,
  required bool showRightUncollapse,
  required bool isInlineSearchOpen,
  required WorkbenchDrawerMode workbenchDrawerMode,
  required String? activeConversationId,
  required double paneWidth,
  required VoidCallback onToggleInlineSearch,
  required VoidCallback onToggleDiffReview,
  required VoidCallback onOpenRewindConfirm,
  required VoidCallback onShareTrajectory,
  required VoidCallback onStartNewChat,
  required ValueChanged<ConversationMenuAction> onConversationAction,
}) {
  return AppBar(
    automaticallyImplyLeading: false,
    titleSpacing: isPhone ? ChatScreenConstants.appBarTitleSpacingPhone : null,
    leading: _buildAppBarLeading(
      context: context,
      ref: ref,
      scaffoldKey: scaffoldKey,
      routerState: routerState,
      isPhone: isPhone,
      isTabletOrPhone: isTabletOrPhone,
      showLeftUncollapse: showLeftUncollapse,
    ),
    title: ChatAppBarTitle(
      chat: chat,
      isPhone: isPhone,
      isTabletOrPhone: isTabletOrPhone,
      paneWidth: paneWidth,
      onTapTitle: activeConversationId != null
          ? () => onConversationAction(ConversationMenuAction.rename)
          : null,
    ),
    actions: buildChatScreenAppBarActions(
      context: context,
      ref: ref,
      chat: chat,
      runsState: runsState,
      studio: studio,
      isPhone: isPhone,
      isDesktop: isDesktop,
      suppressDuplicateSettingsAction: suppressDuplicateSettingsAction,
      paneWidth: paneWidth,
      activeConversationId: activeConversationId,
      isInlineSearchOpen: isInlineSearchOpen,
      workbenchDrawerMode: workbenchDrawerMode,
      showLeftUncollapse: showLeftUncollapse,
      showRightUncollapse: showRightUncollapse,
      onToggleInlineSearch: onToggleInlineSearch,
      onToggleDiffReview: onToggleDiffReview,
      onOpenRewindConfirm: onOpenRewindConfirm,
      onShareTrajectory: onShareTrajectory,
      onStartNewChat: onStartNewChat,
      onConversationAction: onConversationAction,
    ),
  );
}

Widget? _buildAppBarLeading({
  required BuildContext context,
  required WidgetRef ref,
  required GlobalKey<ScaffoldState> scaffoldKey,
  required RouterState routerState,
  required bool isPhone,
  required bool isTabletOrPhone,
  required bool showLeftUncollapse,
}) {
  final Color restingIconColor = Theme.of(context).colorScheme.onSurfaceVariant;
  if (showLeftUncollapse) {
    return IconButton(
      icon: OnboardingSvgIcon(
        glyph: OnboardingSvgGlyph.menuBars,
        fallbackIcon: Icons.menu_rounded,
        size: LayoutConstants.iconSizeMedium,
        color: restingIconColor,
      ),
      tooltip: StringConstants.openConvHistory,
      constraints: const BoxConstraints(
        minWidth: LayoutConstants.minTouchTargetSize,
        minHeight: LayoutConstants.minTouchTargetSize,
      ),
      onPressed: () {
        if (isTabletOrPhone) {
          scaffoldKey.currentState?.openDrawer();
        } else {
          ref.read(desktopLayoutProvider.notifier).expandLeft();
        }
      },
    );
  }
  if (isPhone && routerState.canPop) {
    return IconButton(
      key: const Key(ChatScreenConstants.chatBackButtonKey),
      icon: OnboardingSvgIcon(
        glyph: OnboardingSvgGlyph.arrowBack,
        fallbackIcon: Icons.arrow_back_rounded,
        size: LayoutConstants.iconSizeMedium,
        color: restingIconColor,
      ),
      tooltip: ChatScreenConstants.backTooltip,
      constraints: const BoxConstraints(
        minWidth: LayoutConstants.minTouchTargetSize,
        minHeight: LayoutConstants.minTouchTargetSize,
      ),
      onPressed: () => ref.read(routerProvider.notifier).pop(),
    );
  }
  return null;
}

/// Executes a selected [ConversationMenuAction] for [conversationId].
void runChatConversationMenuAction({
  required BuildContext context,
  required WidgetRef ref,
  required GlobalKey<ScaffoldState> scaffoldKey,
  required String conversationId,
  required ConversationMenuAction action,
  required VoidCallback onToggleInlineSearch,
}) {
  final ConversationListNotifier conversations =
      ref.read(conversationListProvider.notifier);
  switch (action) {
    case ConversationMenuAction.shareTrajectory:
      ChatTrajectoryShareHelper.shareTrajectory(
        context,
        ref.read(chatProvider),
      );
    case ConversationMenuAction.backgroundTasks:
      scaffoldKey.currentState?.openEndDrawer();
    case ConversationMenuAction.findInChat:
      onToggleInlineSearch();
    case ConversationMenuAction.rename:
      RenameConversationDialog.show(
        context,
        currentTitle: ref.read(chatProvider).conversationTitle,
        onRename: (String title) => ref
            .read(chatProvider.notifier)
            .renameActiveConversation(conversationId, title),
      );
    case ConversationMenuAction.export:
      ExportDialog.show(
        context,
        loadExport: (ExportFormat format) =>
            conversations.exportConversation(conversationId, format),
      );
    case ConversationMenuAction.exportHandoff:
      SessionHandoffDialog.show(
        context,
        conversationId: conversationId,
        initialMode: SessionHandoffInitialMode.exportSession,
      );
    case ConversationMenuAction.importHandoff:
      SessionHandoffDialog.show(
        context,
        conversationId: conversationId,
        initialMode: SessionHandoffInitialMode.importSession,
      );
    case ConversationMenuAction.delete:
      ConversationRailFooter.showConfirmDeleteConversationDialog(
        context,
        title: ref.read(chatProvider).conversationTitle,
        onConfirm: () {
          conversations.deleteConversation(conversationId);
          ref
              .read(chatProvider.notifier)
              .resetActiveConversation(conversationId);
        },
      );
  }
}

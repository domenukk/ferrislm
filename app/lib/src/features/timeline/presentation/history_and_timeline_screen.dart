import 'dart:async' show unawaited;

import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/timeline_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/platform/foldable_posture.dart';
import '../../../core/platform/foldable_split_layout.dart';
import '../../../core/router/app_router.dart';
import '../../../core/widgets/flm_nav_icon.dart';
import '../../chat/models/chat_message.dart';
import '../../chat/models/message_role.dart';
import '../../chat/providers/chat_provider.dart';
import '../../conversation/models/conversation_item.dart';
import '../../conversation/presentation/conversation_list_item.dart';
import '../../conversation/presentation/conversation_search_bar.dart';
import '../../conversation/presentation/export_dialog.dart';
import '../../conversation/presentation/rename_dialog.dart';
import '../../conversation/presentation/widgets/conversation_rail_footer.dart';
import '../../conversation/providers/conversation_list_provider.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../tool/models/tool_execution.dart';
import '../../tool/models/tool_visualization.dart';
import '../branch_graph_view.dart';
import '../rewind_confirm_dialog.dart';
import '../timeline_models.dart';
import '../timeline_sheet.dart';

/// Strongly-typed enhanced enum for the active sub-view in [HistoryAndTimelineScreen].
enum HistorySubTab {
  conversations(
    label: StringConstants.historyTabThreadsLabel,
    compactLabel: StringConstants.historyTabThreadsCompactLabel,
    subtitle: StringConstants.historyTabThreadsSubtitle,
    icon: Icons.forum_outlined,
  ),
  checkpoints(
    label: StringConstants.historyTabCheckpointsLabel,
    compactLabel: StringConstants.historyTabCheckpointsCompactLabel,
    subtitle: StringConstants.historyTabCheckpointsSubtitle,
    icon: Icons.account_tree_outlined,
  );

  final String label;
  final String compactLabel;
  final String subtitle;
  final IconData icon;
  const HistorySubTab({
    required this.label,
    required this.compactLabel,
    required this.subtitle,
    required this.icon,
  });
}

/// Unified History screen combining searchable Saved Threads and in-process `jj` VCS Turn Checkpoints.
class HistoryAndTimelineScreen extends ConsumerStatefulWidget {
  final HistorySubTab initialTab;
  final VoidCallback? onBackToFiles;

  const HistoryAndTimelineScreen({
    super.key,
    this.initialTab = HistorySubTab.conversations,
    this.onBackToFiles,
  });

  /// Computes restored file paths and irreversible side effects after [node].
  static RewindPlan buildRewindPlanForNode(
    List<ChatMessage> messages,
    TurnTimelineNode node,
  ) {
    if (messages.isEmpty) {
      return const RewindPlan(
        mode: RewindMode.continueOnly,
        filesRestored: <FileChange>[],
        irreversible: <SideEffectRecord>[],
      );
    }
    final int startIndex;
    if (node.turnId == TimelineConstants.rootTurnId) {
      startIndex = 0;
    } else {
      final int? parsed =
          int.tryParse(node.turnId.replaceAll(RegExp(r'[^0-9]'), ''));
      startIndex =
          (parsed != null && parsed > 0) ? parsed.clamp(0, messages.length) : 0;
    }

    final List<FileChange> filesRestored = <FileChange>[];
    final Set<String> seenFilePaths = <String>{};
    final List<SideEffectRecord> irreversible = <SideEffectRecord>[];

    for (int i = startIndex; i < messages.length; i++) {
      final ChatMessage msg = messages[i];
      for (final ToolExecution tool in msg.tools) {
        final ToolVisualization? viz = tool.visualization;
        if (viz is FileDiffVisualization && seenFilePaths.add(viz.path)) {
          final FileChangeType changeType;
          if (viz.beforeContent.isEmpty && viz.afterContent.isNotEmpty) {
            changeType = FileChangeType.added;
          } else if (viz.beforeContent.isNotEmpty && viz.afterContent.isEmpty) {
            changeType = FileChangeType.deleted;
          } else {
            changeType = FileChangeType.modified;
          }
          filesRestored.add(
            FileChange(path: viz.path, changeType: changeType),
          );
        }
        final String lowerName = tool.name.trim().toLowerCase();
        if (viz is ShellCommandVisualization ||
            lowerName == 'shell' ||
            lowerName == 'bash' ||
            lowerName == 'run_command' ||
            lowerName == 'shell_exec') {
          final String desc = viz is ShellCommandVisualization
              ? '${tool.name}: ${viz.command}'
              : '${tool.name} (${tool.rawArgs})';
          irreversible.add(
            SideEffectRecord(
              kind: SideEffectKind.shellExecution,
              description: desc,
            ),
          );
        } else if (lowerName.startsWith('mcp_') ||
            lowerName.contains('mcp') ||
            lowerName.contains('__')) {
          irreversible.add(
            SideEffectRecord(
              kind: SideEffectKind.externalMcpCall,
              description: '${tool.name} (${tool.rawArgs})',
            ),
          );
        }
      }
    }

    return RewindPlan(
      mode: RewindMode.continueOnly,
      filesRestored: filesRestored,
      irreversible: irreversible,
    );
  }

  @override
  ConsumerState<HistoryAndTimelineScreen> createState() =>
      _HistoryAndTimelineScreenState();
}

class _HistoryAndTimelineScreenState
    extends ConsumerState<HistoryAndTimelineScreen> {
  late HistorySubTab _selectedTab = widget.initialTab;

  RewindPlan _buildRewindPlanForNode(TurnTimelineNode node) =>
      HistoryAndTimelineScreen.buildRewindPlanForNode(
        ref.read(chatProvider).messages,
        node,
      );

  static bool _isFileTouchingTool(ToolExecution tool) {
    final ToolVisualization? viz = tool.visualization;
    if (viz is FileDiffVisualization || viz is FileViewVisualization) {
      return true;
    }
    final String lower = tool.name.trim().toLowerCase();
    const Set<String> fileToolNames = <String>{
      'edit_file',
      'replace_file_content',
      'write_file',
      'write_to_file',
      'create_file',
      'apply_patch',
      'patch_file',
      'read_file',
      'view_file',
      'delete_file',
      'remove_file',
      'move_file',
      'rename_file',
      'git_status',
      'git_diff',
    };
    if (fileToolNames.contains(lower)) {
      return true;
    }
    return tool.rawArgs.contains('"path"') ||
        tool.rawArgs.contains('"file_path"');
  }

  static int _countFileTouchingTools(List<ToolExecution> tools) {
    return tools.where(_isFileTouchingTool).length;
  }

  void _openCheckpointInChat(TurnTimelineNode node) {
    ref.read(routerProvider.notifier).openChat();
    NotificationCoordinator.notifyFromSnackBar(
      context,
      SnackBar(
        content: Text(TimelineConstants.openedCheckpointSnackBar(node.turnId)),
        duration: const Duration(seconds: 2),
      ),
    );
  }

  Future<void> _openRewindDialogForNode(TurnTimelineNode node) async {
    final activeChat = ref.read(chatProvider);
    final String activeConvId = activeChat.conversationId ??
        ref.read(routerProvider).selectedConversationId ??
        TimelineConstants.defaultConversationId;
    final RewindPlan plan = _buildRewindPlanForNode(node);
    final RewindMode? selectedMode = await ModalGate.show<RewindMode>(
      context: context,
      builder: (_) => RewindConfirmDialog(
        plan: plan,
        conversationId: activeConvId,
        branchId: node.branchId,
        turnId: node.turnId,
      ),
    );
    if (selectedMode != null && mounted) {
      final int totalTurns = ref.read(chatProvider).messages.length;
      final int stepsBack = TimelineConstants.computeRewindStepsBack(
        turnId: node.turnId,
        totalTurns: totalTurns,
      );
      final outcome =
          await ref.read(chatProvider.notifier).executeSlashCommandGuarded(
                TimelineConstants.formatRewindSlashCommand(
                  stepsBack: stepsBack,
                  slashToken: selectedMode.slashToken,
                ),
                targetConvId: ref.read(chatProvider).conversationId,
              );
      if (mounted && outcome != null) {
        _openCheckpointInChat(node);
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final FoldablePosture posture = resolveEffectiveFoldablePosture(
      context,
      ref.watch(foldablePostureProvider).valueOrNull,
    );
    final MediaQueryData mediaQuery = MediaQuery.of(context);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isPhone = constraints.maxWidth <
                LayoutConstants.phoneBreakpoint ||
            MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
        final bool useFoldableTwoPane = widget.onBackToFiles == null &&
            posture.hasHinge &&
            posture.preferredVerticalDivision != null &&
            constraints.maxWidth >= LayoutConstants.foldableTwoPaneMinWidth;

        return Scaffold(
          key: const Key(TimelineConstants.historyScreenKey),
          appBar: _buildAppBar(context, isPhone),
          body: useFoldableTwoPane
              ? _buildFoldableSplitBody(
                  context,
                  theme,
                  posture: posture,
                  mediaQuery: mediaQuery,
                  containerWidth: constraints.maxWidth,
                )
              : Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: <Widget>[
                    _buildModeHeader(theme, isPhone),
                    const Divider(height: 1.0),
                    Expanded(
                      child: switch (_selectedTab) {
                        HistorySubTab.conversations => _buildConversationsBody(
                            context,
                            theme,
                            ref.watch(conversationListProvider),
                            ref.watch(routerProvider).selectedConversationId,
                            isPhone,
                          ),
                        HistorySubTab.checkpoints => _buildScopedTimelineBody(
                            theme,
                          ),
                      },
                    ),
                  ],
                ),
        );
      },
    );
  }

  Widget _buildScopedTimelineBody(ThemeData theme) {
    return Consumer(
      builder: (BuildContext context, WidgetRef scopedRef, _) {
        final List<ChatMessage> messages = scopedRef.watch(
          chatProvider.select((s) => s.messages),
        );
        return _buildTimelineBody(context, theme, messages);
      },
    );
  }

  Widget _buildFoldableSplitBody(
    BuildContext context,
    ThemeData theme, {
    required FoldablePosture posture,
    required MediaQueryData mediaQuery,
    required double containerWidth,
  }) {
    final double containerGlobalLeft =
        resolveRightAnchoredGlobalLeft(mediaQuery, containerWidth);
    Widget sectionHeader(HistorySubTab tab) {
      return Padding(
        padding: const EdgeInsets.fromLTRB(
          LayoutConstants.spacingMedium,
          LayoutConstants.spacingSmall,
          LayoutConstants.spacingMedium,
          LayoutConstants.spacingSmall,
        ),
        child: Row(
          children: <Widget>[
            Icon(tab.icon, size: 16, color: theme.colorScheme.primary),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: Text(
                tab.label,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.w600,
                ),
                overflow: TextOverflow.ellipsis,
              ),
            ),
          ],
        ),
      );
    }

    return FoldableVerticalSplit(
      leftPaneKey: const Key('history_foldable_threads_left_pane'),
      fallbackLeftWidth: containerWidth * 0.5,
      containerWidth: containerWidth,
      containerGlobalLeft: containerGlobalLeft,
      verticalHingeRect: posture.preferredVerticalDivision,
      isActiveFold: posture.isBookFolded,
      leftChild: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          sectionHeader(HistorySubTab.conversations),
          const Divider(height: 1.0),
          Expanded(
            child: _buildConversationsBody(
              context,
              theme,
              ref.watch(conversationListProvider),
              ref.watch(routerProvider).selectedConversationId,
              false,
            ),
          ),
        ],
      ),
      rightChild: Column(
        key: const Key('history_foldable_checkpoints_right_pane'),
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          sectionHeader(HistorySubTab.checkpoints),
          const Divider(height: 1.0),
          Expanded(
            child: _buildScopedTimelineBody(theme),
          ),
        ],
      ),
    );
  }

  PreferredSizeWidget _buildAppBar(
    BuildContext context,
    bool isPhone,
  ) {
    return AppBar(
      leading: widget.onBackToFiles != null
          ? IconButton(
              key: const Key(TimelineConstants.checkpointsBackToFilesButtonKey),
              tooltip: TimelineConstants.backToFilesTooltip,
              icon: const Icon(Icons.arrow_back_rounded),
              onPressed: widget.onBackToFiles,
            )
          : (isPhone && ref.watch(routerProvider).canPop
              ? IconButton(
                  key: const Key(TimelineConstants.historyBackButtonKey),
                  tooltip: TimelineConstants.backTooltip,
                  icon: const Icon(Icons.arrow_back_rounded),
                  onPressed: () => ref.read(routerProvider.notifier).pop(),
                )
              : null),
      title: Text(
        isPhone
            ? TimelineConstants.historyScreenTitle
            : StringConstants.historyAndTimelineTitle,
      ),
      actions: <Widget>[
        IconButton(
          key: const Key(TimelineConstants.historyOpenTimelineSheetButtonKey),
          tooltip: TimelineConstants.quickTimelineTooltip,
          icon: const Icon(
            Icons.history_toggle_off_rounded,
            size: LayoutConstants.iconSizeSmall,
          ),
          onPressed: () => _showQuickTimelineSheet(
            context,
            ref.read(chatProvider).messages,
          ),
        ),
        if (!(isPhone && widget.onBackToFiles != null))
          TextButton.icon(
            key: const Key(TimelineConstants.historyOpenActiveChatButtonKey),
            icon: const Icon(
              Icons.chat_bubble_outline,
              size: LayoutConstants.iconSizeSmall,
            ),
            label: Text(
              isPhone
                  ? StringConstants.navChatsCompact
                  : StringConstants.historyOpenActiveChatButton,
            ),
            onPressed: () => ref.read(routerProvider.notifier).openChat(),
          ),
        const SizedBox(width: LayoutConstants.spacingSmall),
      ],
    );
  }

  void _showQuickTimelineSheet(
    BuildContext context,
    List<ChatMessage> messages,
  ) {
    final (rootNode, activeTurnId) = _buildTurnTimelineRoot(messages);
    unawaited(
      ModalGate.show<void>(
        context: context,
        builder: (sheetCtx) => Dialog(
          insetPadding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingLarge,
            vertical: LayoutConstants.spacingXLarge,
          ),
          clipBehavior: Clip.antiAlias,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
          ),
          child: SizedBox(
            height: MediaQuery.sizeOf(sheetCtx).height *
                TimelineConstants.sheetHeightFraction,
            child: TimelineSheet(
              rootNode: rootNode,
              currentTurnId: activeTurnId,
              rewindPreviewState: RewindPreviewState(
                plan: _buildRewindPlanForNode(rootNode),
              ),
              rewindPlanBuilder: _buildRewindPlanForNode,
              onNodeTap: (node) {
                if (sheetCtx.mounted && Navigator.of(sheetCtx).canPop()) {
                  Navigator.of(sheetCtx).pop();
                }
                _openCheckpointInChat(node);
              },
              onNodeRewindConfirmed: (
                TurnTimelineNode targetNode,
                RewindPlan confirmedPlan,
              ) {
                if (sheetCtx.mounted && Navigator.of(sheetCtx).canPop()) {
                  Navigator.of(sheetCtx).pop();
                }
                final currentChat = ref.read(chatProvider);
                final int stepsBack = TimelineConstants.computeRewindStepsBack(
                  turnId: targetNode.turnId,
                  totalTurns: currentChat.messages.length,
                );
                unawaited(
                  ref.read(chatProvider.notifier).executeSlashCommandGuarded(
                        TimelineConstants.formatRewindSlashCommand(
                          stepsBack: stepsBack,
                          slashToken: confirmedPlan.mode.slashToken,
                        ),
                        targetConvId: currentChat.conversationId,
                      ),
                );
                ref.read(routerProvider.notifier).openChat();
              },
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildModeHeader(ThemeData theme, bool isPhone) {
    return Container(
      padding: const EdgeInsets.fromLTRB(
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingSmall,
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingSmall,
      ),
      color: theme.colorScheme.surfaceContainerLow,
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(
            maxWidth: TimelineConstants.contentMaxWidth,
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              SegmentedButton<HistorySubTab>(
                key: const Key(TimelineConstants.historySubtabSelectorKey),
                showSelectedIcon: false,
                style: SegmentedButton.styleFrom(
                  selectedBackgroundColor: theme.colorScheme.primaryContainer
                      .withValues(alpha: 0.35),
                  selectedForegroundColor: theme.colorScheme.primary,
                  backgroundColor: theme.colorScheme.surfaceContainer,
                  foregroundColor: theme.colorScheme.onSurfaceVariant,
                  side: BorderSide(
                    color: theme.colorScheme.outlineVariant.withValues(
                      alpha: ThemeConstants.borderOpacitySubtle,
                    ),
                  ),
                ),
                segments: HistorySubTab.values
                    .map(
                      (tab) => ButtonSegment<HistorySubTab>(
                        value: tab,
                        icon: tab == HistorySubTab.conversations
                            ? FlmNavIcon(
                                glyph: FlmNavGlyph.chats,
                                fallbackIcon: tab.icon,
                                isSelected: _selectedTab == tab,
                                size: LayoutConstants.iconSizeSmall,
                              )
                            : OnboardingSvgIcon(
                                glyph: OnboardingSvgGlyph.moeRouter,
                                fallbackIcon: tab.icon,
                                size: LayoutConstants.iconSizeSmall,
                                isHighlighted: _selectedTab == tab,
                              ),
                        label: Text(
                          isPhone ? tab.compactLabel : tab.label,
                          overflow: TextOverflow.ellipsis,
                        ),
                        tooltip: tab.subtitle,
                      ),
                    )
                    .toList(),
                selected: <HistorySubTab>{_selectedTab},
                onSelectionChanged: (Set<HistorySubTab> next) {
                  setState(() {
                    _selectedTab = next.first;
                  });
                },
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildConversationsBody(
    BuildContext context,
    ThemeData theme,
    ConversationListState listState,
    String? activeConvId,
    bool isCompact,
  ) {
    final items = listState.filteredConversations;
    return Center(
      child: ConstrainedBox(
        constraints: const BoxConstraints(
          maxWidth: TimelineConstants.contentMaxWidth,
        ),
        child: Column(
          children: <Widget>[
            _buildThreadsHeaderCard(theme, listState, isCompact),
            Padding(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingMedium,
              ),
              child: ConversationSearchBar(
                searchQuery: listState.searchQuery,
                onChanged: (q) => ref
                    .read(conversationListProvider.notifier)
                    .setSearchQuery(q),
                onClear: () => ref
                    .read(conversationListProvider.notifier)
                    .setSearchQuery(''),
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            const Divider(height: 1.0),
            Expanded(
              child: items.isEmpty
                  ? _buildEmptyConversationsView(theme)
                  : _buildConversationsListView(context, items, activeConvId),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildThreadsHeaderCard(
    ThemeData theme,
    ConversationListState listState,
    bool isCompact,
  ) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingSmall,
      ),
      child: Card(
        key: const Key(TimelineConstants.historyThreadsCardKey),
        elevation: 0,
        color: theme.colorScheme.surfaceContainerLow,
        margin: EdgeInsets.zero,
        child: Padding(
          padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Row(
                children: <Widget>[
                  Icon(
                    Icons.forum_outlined,
                    size: LayoutConstants.iconSizeMedium,
                    color: theme.colorScheme.primary,
                  ),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  Expanded(
                    child: Text(
                      TimelineConstants.threadsCountTitle(
                        listState.conversations.length,
                        isCompact,
                      ),
                      style: theme.textTheme.titleSmall?.copyWith(
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  FilledButton.icon(
                    key: const Key(TimelineConstants.historyNewChatButtonKey),
                    icon: const Icon(
                      Icons.add,
                      size: LayoutConstants.iconSizeSmall,
                    ),
                    label: const Text(StringConstants.newChat),
                    style: FilledButton.styleFrom(
                      visualDensity: VisualDensity.compact,
                      backgroundColor: ThemeConstants.primarySeedColor,
                      foregroundColor: Colors.white,
                      elevation: 0,
                      shape: RoundedRectangleBorder(
                        borderRadius: BorderRadius.circular(
                          LayoutConstants.radiusSmall,
                        ),
                      ),
                    ),
                    onPressed: () {
                      ref.read(routerProvider.notifier).openChat();
                      ref
                          .read(conversationListProvider.notifier)
                          .createConversation(TimelineConstants.defaultPresetId)
                          .then((id) {
                        if (!mounted) return;
                        if (id != null) {
                          ref
                              .read(routerProvider.notifier)
                              .openConversation(id);
                          ref.read(chatProvider.notifier).loadConversation(id);
                        }
                      });
                    },
                  ),
                ],
              ),
              const SizedBox(height: LayoutConstants.spacingTiny),
              Text(
                TimelineConstants.threadsSubtitle,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildEmptyConversationsView(ThemeData theme) {
    return Center(
      child: SingleChildScrollView(
        padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              Icons.chat_bubble_outline,
              size: LayoutConstants.iconSizeLarge,
              color: theme.colorScheme.outlineVariant,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Text(
              StringConstants.noConversations,
              textAlign: TextAlign.center,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
                fontWeight: FontWeight.w500,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildConversationsListView(
    BuildContext context,
    List<ConversationItem> items,
    String? activeConvId,
  ) {
    return ListView.builder(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall,
      ),
      itemCount: items.length,
      itemBuilder: (context, index) {
        final conv = items[index];
        final isSelected = conv.id == activeConvId;

        return ConversationListItem(
          conversation: conv,
          isSelected: isSelected,
          onSelect: () {
            ref.read(routerProvider.notifier).openConversation(conv.id);
            ref.read(chatProvider.notifier).loadConversation(conv.id);
          },
          onTogglePin: () =>
              ref.read(conversationListProvider.notifier).togglePin(conv.id),
          onToggleArchive: () => ref
              .read(conversationListProvider.notifier)
              .toggleArchive(conv.id),
          onToggleRead: () => ref
              .read(conversationListProvider.notifier)
              .toggleConversationRead(conv.id),
          onRename: () => RenameConversationDialog.show(
            context,
            currentTitle: conv.title,
            onRename: (newTitle) => ref
                .read(chatProvider.notifier)
                .renameActiveConversation(conv.id, newTitle),
          ),
          onExport: () => ExportDialog.show(
            context,
            loadExport: (fmt) => ref
                .read(conversationListProvider.notifier)
                .exportConversation(conv.id, fmt),
          ),
          onDelete: () =>
              ConversationRailFooter.showConfirmDeleteConversationDialog(
            context,
            title: conv.title,
            onConfirm: () {
              ref
                  .read(conversationListProvider.notifier)
                  .deleteConversation(conv.id);
              ref.read(chatProvider.notifier).resetActiveConversation(conv.id);
            },
          ),
        );
      },
    );
  }

  (TurnTimelineNode, String) _buildTurnTimelineRoot(
    List<ChatMessage> messages,
  ) {
    TurnTimelineNode? chain;
    for (int i = messages.length - 1; i >= 0; i--) {
      final m = messages[i];
      final rawText = m.content.trim().isNotEmpty
          ? m.content.trim()
          : (m.tools.isNotEmpty
              ? 'Tool Execution: ${m.tools.map((t) => t.name).join(', ')}'
              : (m.reasoning.text.trim().isNotEmpty
                  ? 'Reasoning: ${m.reasoning.text.trim()}'
                  : 'Turn #${i + 1}'));
      final clean = rawText.replaceAll(RegExp(r'[*`#~]'), '').trim();
      int measuredTokens = m.stats == null
          ? 0
          : (m.stats!.totalTokens > 0
              ? m.stats!.totalTokens
              : (m.stats!.promptTokens + m.stats!.completionTokens));
      if (measuredTokens == 0 &&
          m.role == MessageRole.user &&
          i + 1 < messages.length) {
        final nextStats = messages[i + 1].stats;
        if (nextStats != null && nextStats.promptTokens > 0) {
          final prevTotal =
              i > 0 ? (messages[i - 1].stats?.totalTokens ?? 0) : 0;
          measuredTokens = prevTotal > 0 && nextStats.promptTokens > prevTotal
              ? nextStats.promptTokens - prevTotal
              : nextStats.promptTokens;
        }
      }
      final String tokenCostBadge = measuredTokens > 0
          ? '$measuredTokens tok'
          : StringConstants.statUnmeasured;
      final String roleLabel = switch (m.role) {
        MessageRole.user => TimelineConstants.roleUserLabel,
        MessageRole.assistant => TimelineConstants.roleAssistantLabel,
        MessageRole.system => TimelineConstants.roleSystemLabel,
        MessageRole.tool => TimelineConstants.roleToolLabel,
      };
      chain = TurnTimelineNode(
        turnId: 'turn_${i + 1}',
        branchId: TimelineConstants.mainBranchId,
        promptSnippet: '$roleLabel: $clean',
        tokenCostBadge: tokenCostBadge,
        touchedFilesCountBadge: _countFileTouchingTools(m.tools),
        timestamp: m.createdAt,
        childrenBranches: chain == null
            ? const <TurnTimelineNode>[]
            : <TurnTimelineNode>[chain],
      );
    }

    final rootNode = chain ??
        TurnTimelineNode(
          turnId: TimelineConstants.rootTurnId,
          branchId: TimelineConstants.mainBranchId,
          promptSnippet: TimelineConstants.rootCheckpointPrompt,
          tokenCostBadge: TimelineConstants.zeroTokensBadge,
          touchedFilesCountBadge: 0,
          timestamp: DateTime.fromMillisecondsSinceEpoch(0, isUtc: true),
          childrenBranches: const <TurnTimelineNode>[],
        );

    final activeTurnId = messages.isNotEmpty
        ? 'turn_${messages.length}'
        : TimelineConstants.rootTurnId;
    return (rootNode, activeTurnId);
  }

  Widget _buildTimelineBody(
    BuildContext context,
    ThemeData theme,
    List<ChatMessage> messages,
  ) {
    final (rootNode, activeTurnId) = _buildTurnTimelineRoot(messages);

    return Center(
      child: ConstrainedBox(
        constraints: const BoxConstraints(
          maxWidth: TimelineConstants.contentMaxWidth,
        ),
        child: ListView(
          padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
          children: <Widget>[
            Card(
              key: const Key(TimelineConstants.timelineOverviewCardKey),
              elevation: 0,
              color: theme.colorScheme.surfaceContainerLow,
              margin: const EdgeInsets.only(
                bottom: LayoutConstants.spacingMedium,
              ),
              child: Padding(
                padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
                child: Row(
                  children: <Widget>[
                    Icon(
                      Icons.account_tree_outlined,
                      size: LayoutConstants.iconSizeMedium,
                      color: theme.colorScheme.primary,
                    ),
                    const SizedBox(width: LayoutConstants.spacingSmall),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: <Widget>[
                          Text(
                            TimelineConstants.checkpointsCountTitle(
                              messages.isEmpty ? 1 : messages.length,
                            ),
                            style: theme.textTheme.titleSmall?.copyWith(
                              fontWeight: FontWeight.w600,
                            ),
                          ),
                          const SizedBox(height: 2),
                          Text(
                            messages.isEmpty
                                ? TimelineConstants.turnSnapshotsEmptySubtitle
                                : TimelineConstants.turnSnapshotsSubtitle,
                            style: theme.textTheme.bodySmall?.copyWith(
                              color: theme.colorScheme.onSurfaceVariant,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
            ),
            BranchGraphView(
              rootNode: rootNode,
              activeTurnId: activeTurnId,
              onNodeTap: _openCheckpointInChat,
              onNodeLongPress: _openRewindDialogForNode,
            ),
          ],
        ),
      ),
    );
  }
}

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/files_and_scripts_constants.dart';
import '../../../core/constants/forward_and_review_comment_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../../core/platform/foldable_posture.dart';
import '../../../core/platform/foldable_split_layout.dart';
import '../../../core/router/app_router.dart';
import '../../chat/models/chat_message.dart';
import '../../chat/providers/chat_provider.dart';
import '../../composer/models/line_review_comment.dart';
import '../../composer/providers/composer_provider.dart';
import '../../review/diff_view.dart';
import '../../review/recent_changes_view.dart';
import '../../review/review_models.dart';
import '../../tasks/presentation/scheduled_tasks_screen.dart';
import '../../timeline/presentation/history_and_timeline_screen.dart';
import 'project_artifacts_gallery.dart';
import 'workspace_browser.dart';

/// Strongly-typed enhanced enum for the active sub-view in [FilesAndScriptsScreen].
enum FilesWorkspaceSubTab {
  browser(
    label: ComposerAndCardActionConstants.workspaceAndScriptsTab,
    compactLabel: StringConstants.filesTabBrowserCompactLabel,
    icon: Icons.folder_copy_outlined,
  ),
  diffs(
    label: ComposerAndCardActionConstants.agentDiffsAndReviewTab,
    compactLabel: StringConstants.filesTabDiffsCompactLabel,
    icon: Icons.difference_outlined,
  ),
  checkpoints(
    label: StringConstants.historyTabCheckpointsLabel,
    compactLabel: StringConstants.historyTabCheckpointsCompactLabel,
    icon: Icons.account_tree_outlined,
  ),
  artifacts(
    label: FilesAndScriptsConstants.artifactsGalleryTitle,
    compactLabel: ComposerAndCardActionConstants.artifactsTabCompact,
    icon: Icons.auto_awesome_mosaic_outlined,
  );

  final String label;
  final String compactLabel;
  final IconData icon;
  const FilesWorkspaceSubTab({
    required this.label,
    required this.compactLabel,
    required this.icon,
  });
}

/// Top-level Files, Python/Rust Scripts, Artifacts Gallery & Agent Diffs screen accessible across Phone, Tablet & Desktop.
class FilesAndScriptsScreen extends ConsumerStatefulWidget {
  const FilesAndScriptsScreen({super.key});

  @override
  ConsumerState<FilesAndScriptsScreen> createState() =>
      _FilesAndScriptsScreenState();
}

class _FilesAndScriptsScreenState extends ConsumerState<FilesAndScriptsScreen> {
  FilesWorkspaceSubTab _selectedTab = FilesWorkspaceSubTab.browser;
  FileChangeSet? _selectedDiffChange;
  (String?, int, int)? _cachedChangesKey;
  List<ChatMessage>? _cachedZeroRevMessages;
  List<FileChangeSet> _cachedChanges = const <FileChangeSet>[];

  List<FileChangeSet> _watchSessionChanges() {
    final (String?, int, int) toolsKey = ref.watch(
      chatProvider.select(
        (s) => (s.conversationId, s.toolsRevision, s.totalToolsCount),
      ),
    );
    final int toolsCount = toolsKey.$3;
    if (toolsCount == 0) {
      _cachedChangesKey = toolsKey;
      _cachedZeroRevMessages = null;
      _cachedChanges = const <FileChangeSet>[];
      return const <FileChangeSet>[];
    }
    final List<ChatMessage> messages = ref.read(chatProvider).messages;
    if (_cachedChangesKey == toolsKey &&
        (toolsKey.$2 > 0 || identical(messages, _cachedZeroRevMessages))) {
      return _cachedChanges;
    }
    final List<FileChangeSet> extracted = _extractChanges(messages);
    _cachedChangesKey = toolsKey;
    _cachedZeroRevMessages = toolsKey.$2 == 0 ? messages : null;
    _cachedChanges = extracted;
    return extracted;
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final isPhone =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;

    return switch (_selectedTab) {
      FilesWorkspaceSubTab.browser =>
        _buildBrowserScaffold(_watchSessionChanges()),
      FilesWorkspaceSubTab.artifacts => _buildArtifactsScaffold(theme),
      FilesWorkspaceSubTab.checkpoints => _buildCheckpointsScaffold(),
      FilesWorkspaceSubTab.diffs => _buildDiffsScaffold(
          context,
          theme,
          _watchSessionChanges(),
          isPhone: isPhone,
        ),
    };
  }

  Widget _buildBrowserScaffold(List<FileChangeSet> changes) {
    return Scaffold(
      key: const Key(FilesAndScriptsConstants.screenKey),
      body: WorkspaceBrowser(
        diffCount: changes.length,
        onOpenDiffs: () => setState(() {
          _selectedTab = FilesWorkspaceSubTab.diffs;
          _selectedDiffChange = null;
        }),
        onOpenCheckpoints: () => setState(() {
          _selectedTab = FilesWorkspaceSubTab.checkpoints;
          _selectedDiffChange = null;
        }),
        onOpenArtifactsGallery: () => setState(() {
          _selectedTab = FilesWorkspaceSubTab.artifacts;
        }),
      ),
    );
  }

  Widget _buildArtifactsScaffold(ThemeData theme) {
    return AppBackHandler(
      onBack: () {
        setState(() => _selectedTab = FilesWorkspaceSubTab.browser);
        return true;
      },
      child: Scaffold(
        appBar: AppBar(
          key: const Key(FilesAndScriptsConstants.artifactsGalleryAppBarKey),
          toolbarHeight: FilesAndScriptsConstants.appBarHeight,
          leading: IconButton(
            key: const Key(FilesAndScriptsConstants.backToFilesButtonKey),
            icon: const Icon(
              Icons.arrow_back_rounded,
              size: FilesAndScriptsConstants.backIconSize,
            ),
            tooltip: ComposerAndCardActionConstants.backToProjectFilesTooltip,
            onPressed: () =>
                setState(() => _selectedTab = FilesWorkspaceSubTab.browser),
          ),
          title: Text(
            FilesWorkspaceSubTab.artifacts.label,
            style: theme.textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.bold,
            ),
          ),
        ),
        body: const ProjectArtifactsGallery(),
      ),
    );
  }

  Widget _buildCheckpointsScaffold() {
    return AppBackHandler(
      onBack: () {
        setState(() => _selectedTab = FilesWorkspaceSubTab.browser);
        return true;
      },
      child: HistoryAndTimelineScreen(
        initialTab: HistorySubTab.checkpoints,
        onBackToFiles: () =>
            setState(() => _selectedTab = FilesWorkspaceSubTab.browser),
      ),
    );
  }

  Widget _buildDiffsScaffold(
    BuildContext context,
    ThemeData theme,
    List<FileChangeSet> changes, {
    required bool isPhone,
  }) {
    return AppBackHandler(
      onBack: () {
        if (_selectedDiffChange != null) {
          setState(() => _selectedDiffChange = null);
          return true;
        }
        setState(() => _selectedTab = FilesWorkspaceSubTab.browser);
        return true;
      },
      child: Scaffold(
        appBar: PreferredSize(
          preferredSize:
              const Size.fromHeight(FilesAndScriptsConstants.appBarHeight),
          child: AppBar(
            key: const Key(FilesAndScriptsConstants.diffsAppBarKey),
            toolbarHeight: FilesAndScriptsConstants.appBarHeight,
            leading: IconButton(
              key: const Key(FilesAndScriptsConstants.backToFilesButtonKey),
              icon: const Icon(
                Icons.arrow_back_rounded,
                size: FilesAndScriptsConstants.backIconSize,
              ),
              tooltip: ComposerAndCardActionConstants.backToProjectFilesTooltip,
              onPressed: () => setState(() {
                _selectedTab = FilesWorkspaceSubTab.browser;
                _selectedDiffChange = null;
              }),
            ),
            title: Text(
              FilesWorkspaceSubTab.diffs.label,
              style: theme.textTheme.titleSmall?.copyWith(
                fontWeight: FontWeight.bold,
              ),
            ),
            actions: <Widget>[
              if (isPhone)
                IconButton(
                  key: const Key(FilesAndScriptsConstants.openTasksButtonKey),
                  tooltip: ScheduledTasksScreen.title,
                  icon: const Icon(
                    Icons.smart_toy_outlined,
                    size: FilesAndScriptsConstants.actionIconSize,
                  ),
                  onPressed: () =>
                      ref.read(routerProvider.notifier).openTasks(),
                ),
            ],
          ),
        ),
        body: _buildDiffsView(context, theme, changes, isPhone: isPhone),
      ),
    );
  }

  Widget _buildDiffsView(
    BuildContext context,
    ThemeData theme,
    List<FileChangeSet> changes, {
    required bool isPhone,
  }) {
    final FoldablePosture posture = resolveEffectiveFoldablePosture(
      context,
      ref.watch(foldablePostureProvider).valueOrNull,
    );
    final MediaQueryData mediaQuery = MediaQuery.of(context);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool useFoldableTwoPane = changes.isNotEmpty &&
            posture.hasHinge &&
            posture.preferredVerticalDivision != null &&
            constraints.maxWidth >= LayoutConstants.foldableTwoPaneMinWidth;
        if (useFoldableTwoPane) {
          final FileChangeSet selected = _selectedDiffChange ?? changes.first;
          final double containerGlobalLeft = resolveRightAnchoredGlobalLeft(
            mediaQuery,
            constraints.maxWidth,
          );
          return FoldableVerticalSplit(
            leftPaneKey: const Key('files_diffs_list_left_pane'),
            fallbackLeftWidth: LayoutConstants.settingsCategoryPaneCompactWidth,
            containerWidth: constraints.maxWidth,
            containerGlobalLeft: containerGlobalLeft,
            verticalHingeRect: posture.preferredVerticalDivision,
            isActiveFold: posture.isBookFolded,
            leftChild: RecentChangesView(
              changes: changes,
              onReviewDiff: (FileChangeSet change) {
                setState(() => _selectedDiffChange = change);
              },
            ),
            rightChild: Container(
              key: const Key(FilesAndScriptsConstants.diffDetailContainerKey),
              child: _buildDiffDetailWidget(context, selected),
            ),
          );
        }

        if (_selectedDiffChange != null) {
          final FileChangeSet selected = _selectedDiffChange!;
          return Container(
            key: const Key(FilesAndScriptsConstants.diffDetailContainerKey),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: <Widget>[
                Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: LayoutConstants.spacingMedium,
                    vertical: LayoutConstants.spacingSmall,
                  ),
                  child: Align(
                    alignment: Alignment.centerLeft,
                    child: TextButton.icon(
                      key: const Key(
                        FilesAndScriptsConstants.backToChangesButtonKey,
                      ),
                      icon: const Icon(
                        Icons.arrow_back,
                        size: FilesAndScriptsConstants.buttonIconSize,
                      ),
                      label: Text(
                        isPhone
                            ? ComposerAndCardActionConstants
                                .backToChangesCompact
                            : ComposerAndCardActionConstants
                                .backToChangeListAction,
                      ),
                      onPressed: () {
                        setState(() {
                          _selectedDiffChange = null;
                        });
                      },
                    ),
                  ),
                ),
                const Divider(height: FilesAndScriptsConstants.dividerHeight),
                Expanded(child: _buildDiffDetailWidget(context, selected)),
              ],
            ),
          );
        }

        return RecentChangesView(
          changes: changes,
          onReviewDiff: (change) {
            setState(() {
              _selectedDiffChange = change;
            });
          },
        );
      },
    );
  }

  Widget _buildDiffDetailWidget(
    BuildContext context,
    FileChangeSet selected,
  ) {
    return DiffView(
      changeSet: selected,
      onAddComment: (DiffLine line, String commentText) {
        final int lineNumber = line.newLineNumber ?? line.oldLineNumber ?? 1;
        final LineReviewComment comment = LineReviewComment(
          id: 'diff_comment_${DateTime.now().microsecondsSinceEpoch}',
          filePath: selected.filePath,
          lineNumber: lineNumber,
          lineContent: line.text,
          comment: commentText,
          isDiffAddition: line is AddedDiffLine,
          isDiffDeletion: line is RemovedDiffLine,
        );
        ref.read(composerProvider.notifier).addLineComment(comment);
        NotificationCoordinator.notifyFromSnackBar(
          context,
          SnackBar(
            content: Text(
              ForwardAndReviewCommentConstants.commentAddedSnackBar(
                selected.filePath,
                lineNumber,
              ),
            ),
          ),
        );
      },
    );
  }

  /// Diffs produced by tool results in the conversation (one per typed
  /// `file_diff`); an empty list yields the list's explicit empty state.
  List<FileChangeSet> _extractChanges(List<ChatMessage> messages) =>
      FileChangeSet.fromConversation(messages);
}

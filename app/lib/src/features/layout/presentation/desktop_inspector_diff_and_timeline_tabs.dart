part of 'desktop_inspector.dart';

/// Diff review and turn timeline tabs for [DesktopInspector].
extension _DesktopInspectorDiffAndTimelineTabsExt on _DesktopInspectorState {
  Widget _buildDiffReviewHeader(ThemeData theme, List<FileChangeSet> changes) {
    final String? conversationId = ref.read(chatProvider).conversationId;
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall,
      ),
      color: theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.2),
      child: Row(
        children: <Widget>[
          const Icon(Icons.difference_rounded, size: 18.0),
          const SizedBox(width: 8.0),
          Expanded(
            child: Text(
              _selectedDiffChange != null
                  ? _selectedDiffChange!.filePath
                  : CountedNoun.changedFile.countLabel(changes.length),
              style: theme.textTheme.titleSmall?.copyWith(
                fontWeight: FontWeight.bold,
              ),
              overflow: TextOverflow.ellipsis,
            ),
          ),
          IconButton(
            key: const Key('inspector_diff_undo_turn_button'),
            icon: Icon(
              Icons.undo_rounded,
              size: 16.0,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            tooltip: 'Undo last turn',
            visualDensity: VisualDensity.compact,
            constraints: const BoxConstraints.tightFor(
              width: 28.0,
              height: 28.0,
            ),
            padding: EdgeInsets.zero,
            onPressed: () =>
                ChatWorkbenchKeyHandler.triggerUndoTurn(ref, conversationId),
          ),
          IconButton(
            key: const Key('inspector_diff_redo_turn_button'),
            icon: Icon(
              Icons.redo_rounded,
              size: 16.0,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            tooltip: 'Redo turn',
            visualDensity: VisualDensity.compact,
            constraints: const BoxConstraints.tightFor(
              width: 28.0,
              height: 28.0,
            ),
            padding: EdgeInsets.zero,
            onPressed: () =>
                ChatWorkbenchKeyHandler.triggerRedoTurn(ref, conversationId),
          ),
          if (_selectedDiffChange != null)
            TextButton(
              onPressed: () => _setSelectedDiffChange(null),
              child: const Text('All Files'),
            )
          else if (changes.isNotEmpty)
            FilledButton.tonal(
              onPressed: () {
                final thinking = ref.read(composerProvider).thinkingMode;
                ref.read(chatProvider.notifier).sendMessage(
                      '/review',
                      const [],
                      thinkingMode: thinking,
                    );
              },
              child: const Text('/review'),
            ),
        ],
      ),
    );
  }

  Widget _buildDiffReviewBody(
    BuildContext context,
    List<FileChangeSet> changes,
  ) {
    return switch ((_selectedDiffChange, changes.isEmpty)) {
      (final FileChangeSet selected, _) => DiffView(
          changeSet: selected,
          onAddComment: (line, commentText) {
            final lineNumber = line.newLineNumber ?? line.oldLineNumber ?? 1;
            final comment = LineReviewComment(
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
                  'Anchored review comment on ${selected.filePath}:$lineNumber',
                ),
              ),
            );
          },
        ),
      (null, _) => RecentChangesView(
          changes: changes,
          onReviewDiff: (change) {
            _setSelectedDiffChange(change);
          },
        ),
    };
  }

  Future<void> _handleSubmitReviewVerdict(
    ReviewVerdict verdict,
    String summary,
  ) async {
    final String verdictLabel = switch (verdict) {
      ReviewVerdict.approve => 'Approve',
      ReviewVerdict.requestChanges => 'Request changes',
      ReviewVerdict.commentOnly => 'Comment',
    };
    final String text = summary.trim().isEmpty
        ? 'Review Verdict: $verdictLabel'
        : 'Review Verdict ($verdictLabel): ${summary.trim()}';
    final composerState = ref.read(composerProvider);
    final List<LineReviewComment> submittedComments =
        List<LineReviewComment>.of(composerState.lineComments);
    await ref.read(chatProvider.notifier).sendMessage(
          text,
          const [],
          thinkingMode: composerState.thinkingMode,
          lineComments: submittedComments,
        );
    final composerNotifier = ref.read(composerProvider.notifier);
    for (final LineReviewComment comment in submittedComments) {
      composerNotifier.removeLineComment(comment.id);
    }
  }

  Widget _buildDiffReviewTab(
    BuildContext context,
    ThemeData theme,
    List<ChatMessage> messages,
  ) {
    final changes = _extractChangesFromMessages(messages);

    // Nothing to review means nothing to head: a band reading "0 changed
    // files" above "No recent changes" says the same thing twice.
    if (changes.isEmpty && _selectedDiffChange == null) {
      return const _InspectorEmptyState(
        key: Key('inspector_diffs_empty'),
        icon: Icons.difference_outlined,
        title: StringConstants.noRecentChanges,
        body: StringConstants.diffsEmptyBody,
      );
    }

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        _buildDiffReviewHeader(theme, changes),
        const Divider(height: 1.0),
        Expanded(child: _buildDiffReviewBody(context, changes)),
        // Submitting a verdict on zero diffs is a no-op dressed up as the
        // loudest control on the tab. The bar appears once there is something
        // to review.
        if (changes.isNotEmpty)
          ReviewSubmissionBar(
            key: const Key('desktop_inspector_review_submission_bar'),
            onSubmit: _handleSubmitReviewVerdict,
          ),
      ],
    );
  }

  /// Diffs produced by tool results in the conversation (one per typed
  /// `file_diff`); an empty list yields the list's explicit empty state.
  List<FileChangeSet> _extractChangesFromMessages(List<ChatMessage> messages) =>
      FileChangeSet.fromConversation(messages);

  TurnTimelineNode? _buildTimelineChain(List<ChatMessage> messages) {
    TurnTimelineNode? chain;
    for (int i = messages.length - 1; i >= 0; i--) {
      final m = messages[i];
      final rawSnippet = m.content.trim().isEmpty
          ? (m.reasoning.text.isNotEmpty ? m.reasoning.text : 'Turn #${i + 1}')
          : m.content.trim();
      final cleanSnippet = rawSnippet
          .replaceAll(RegExp(r'[*`#~]'), '')
          .replaceAll(RegExp(r'\s+'), ' ')
          .trim();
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
      final String tokenBadge = measuredTokens > 0
          ? '$measuredTokens tok'
          : StringConstants.statUnmeasured;
      final String roleLabel = switch (m.role) {
        MessageRole.user => 'User',
        MessageRole.assistant => 'Assistant',
        MessageRole.system => 'System',
        MessageRole.tool => 'Tool',
      };
      chain = TurnTimelineNode(
        turnId: 'turn_${i + 1}',
        branchId: 'main',
        promptSnippet: '$roleLabel: $cleanSnippet',
        tokenCostBadge: tokenBadge,
        touchedFilesCountBadge: m.tools.length,
        timestamp: m.createdAt,
        childrenBranches: chain == null
            ? const <TurnTimelineNode>[]
            : <TurnTimelineNode>[chain],
      );
    }
    return chain;
  }

  void _handleTimelineNodeTap(BuildContext context, TurnTimelineNode node) {
    final turnNum = int.tryParse(node.turnId.replaceFirst('turn_', '')) ?? 1;
    final refChip = TrajectoryRef.message(
      messageId: node.turnId,
      turnNumber: turnNum,
      roleName: 'Turn',
      content: node.promptSnippet,
    );
    ref.read(composerProvider.notifier).addReference(refChip);
    NotificationCoordinator.notifyFromSnackBar(
      context,
      SnackBar(
        content: Text('Added reference ${refChip.handle} to composer'),
        duration: const Duration(seconds: 2),
      ),
    );
  }

  Future<void> _handleTimelineNodeLongPress(
    BuildContext context,
    TurnTimelineNode node,
  ) async {
    final chat = ref.read(chatProvider);
    final String activeConvId = chat.conversationId ??
        ref.read(routerProvider).selectedConversationId ??
        TimelineConstants.defaultConversationId;
    final RewindPlan plan = HistoryAndTimelineScreen.buildRewindPlanForNode(
      chat.messages,
      node,
    );
    final RewindMode? selectedMode = await RewindConfirmDialog.show(
      context,
      plan: plan,
      conversationId: activeConvId,
      branchId: node.branchId,
      turnId: node.turnId,
    );
    if (selectedMode != null && context.mounted) {
      final latestChat = ref.read(chatProvider);
      final int stepsBack = TimelineConstants.computeRewindStepsBack(
        turnId: node.turnId,
        totalTurns: latestChat.messages.length,
      );
      await ref.read(chatProvider.notifier).executeSlashCommandGuarded(
            TimelineConstants.formatRewindSlashCommand(
              stepsBack: stepsBack,
              slashToken: selectedMode.slashToken,
            ),
            targetConvId: latestChat.conversationId,
          );
    }
  }

  Widget _buildTimelineTab(
    BuildContext context,
    ThemeData theme,
    List<ChatMessage> messages,
  ) {
    final TurnTimelineNode? chain = _buildTimelineChain(messages);

    // A fabricated root turn used to stand in for an empty conversation,
    // which put one node on screen under a header that read "0 turns".
    if (chain == null) {
      return const _InspectorEmptyState(
        key: Key('inspector_timeline_empty'),
        icon: Icons.account_tree_outlined,
        title: StringConstants.timelineEmptyTitle,
        body: StringConstants.timelineEmptyBody,
      );
    }

    final TurnTimelineNode rootNode = chain;
    final String activeTurnId = 'turn_${messages.length}';

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        Container(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingSmall,
          ),
          color:
              theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.2),
          child: Row(
            children: <Widget>[
              const Icon(Icons.account_tree_rounded, size: 18.0),
              const SizedBox(width: 8.0),
              Expanded(
                child: Text(
                  CountedNoun.turn.countLabel(messages.length),
                  style: theme.textTheme.titleSmall?.copyWith(
                    fontWeight: FontWeight.bold,
                  ),
                  overflow: TextOverflow.ellipsis,
                ),
              ),
            ],
          ),
        ),
        const Divider(height: 1.0),
        Expanded(
          child: ListView(
            padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
            children: <Widget>[
              BranchGraphView(
                rootNode: rootNode,
                activeTurnId: activeTurnId,
                onNodeTap: (node) => _handleTimelineNodeTap(context, node),
                onNodeLongPress: (node) =>
                    _handleTimelineNodeLongPress(context, node),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

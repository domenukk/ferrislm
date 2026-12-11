part of 'desktop_inspector.dart';

const int _kDefaultRunTokenBudget = 16384;
const int _kDefaultRunToolCallBudget = 32;

/// Swarm supervision and agent hierarchy tab for [DesktopInspector].
extension _DesktopInspectorSwarmTabExt on _DesktopInspectorState {
  RunNodeModel _buildRunNodeFromSnapshot(
    RunSnapshot snapshot,
    List<RunSnapshot> allRuns,
  ) {
    final childSnapshots = allRuns
        .where((r) => r.spec.parent?.field0 == snapshot.id.field0)
        .toList();
    final childNodes = childSnapshots
        .map<RunNodeModel>((c) => _buildRunNodeFromSnapshot(c, allRuns))
        .toList();

    final runState = snapshot.status.map(
      queued: (_) => RunStateKind.waitingForApproval,
      running: (_) => RunStateKind.running,
      yielded: (_) => RunStateKind.waitingForApproval,
      completed: (_) => RunStateKind.completed,
      stopped: (_) => RunStateKind.cancelled,
      failed: (_) => RunStateKind.failed,
    );

    final runPriority = switch (snapshot.spec.priority) {
      RunPriority.interactive => RunPriorityKind.interactive,
      RunPriority.background => RunPriorityKind.background,
      RunPriority.bulk => RunPriorityKind.bulk,
    };

    final int tokens = snapshot.promptTokens + snapshot.completionTokens;
    final int elapsedMs = (snapshot.updatedAt >= snapshot.createdAt)
        ? ((snapshot.updatedAt - snapshot.createdAt).toInt() * 1000)
        : 0;

    final snippet = snapshot.error ??
        (snapshot.tokPerSec != null && snapshot.tokPerSec! > 0
            ? '${snapshot.tokPerSec!.toStringAsFixed(1)} tok/s · Model: ${snapshot.spec.model.model}'
            : 'Model: ${snapshot.spec.model.model} · Priority: ${runPriority.label}');

    return RunNodeModel(
      runId: snapshot.id.field0,
      parentRunId: snapshot.spec.parent?.field0,
      role: snapshot.spec.parent == null
          ? 'Primary Agent (${snapshot.spec.model.model})'
          : 'Subagent (${snapshot.spec.model.model})',
      state: runState,
      priority: runPriority,
      tokensUsed: tokens,
      tokenBudget: _kDefaultRunTokenBudget,
      toolCallsUsed: childNodes.length,
      toolCallBudget: _kDefaultRunToolCallBudget,
      wallClockMs: elapsedMs,
      latestActivitySnippet: snippet,
      children: childNodes,
    );
  }

  RunNodeModel _buildRootRunFromSnapshots(
    List<RunSnapshot> runs, {
    required bool hasActiveRuns,
  }) {
    final rootSnapshots = runs.where((r) => r.spec.parent == null).toList();
    if (rootSnapshots.length == 1) {
      return _buildRunNodeFromSnapshot(rootSnapshots.first, runs);
    }
    if (rootSnapshots.length > 1) {
      final childRoots =
          rootSnapshots.map((s) => _buildRunNodeFromSnapshot(s, runs)).toList();
      final int totalTokens = childRoots.fold<int>(
        0,
        (sum, node) => sum + node.tokensUsed,
      );
      return RunNodeModel(
        runId: 'swarm_coordinator',
        role: 'Swarm Coordinator',
        state: hasActiveRuns ? RunStateKind.running : RunStateKind.completed,
        priority: RunPriorityKind.interactive,
        tokensUsed: totalTokens,
        toolCallsUsed: childRoots.length,
        wallClockMs: 0,
        latestActivitySnippet:
            'Coordinating ${childRoots.length} root agent runs',
        children: childRoots,
      );
    }
    return _buildRunNodeFromSnapshot(runs.first, runs);
  }

  Future<void> _handleGrantRunBudget(
    BuildContext context,
    String id,
    int additionalTokens,
  ) async {
    try {
      if (RustLib.instance.initialized) {
        await rust_chat.grantRunBudget(
          run: id,
          additionalTokens: BigInt.from(additionalTokens),
        );
      } else {
        await TurnControlAndHandoffFfiBridge.instance.grantRunBudget(
          id,
          additionalTokens,
        );
      }
      if (!context.mounted) return;
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text('Granted +$additionalTokens tokens to agent run $id'),
        ),
      );
    } catch (err, st) {
      debugPrint('[DesktopInspector] grantRunBudget($id) failed: $err\n$st');
      if (!context.mounted) return;
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text('Failed to grant budget to agent run $id: $err'),
        ),
      );
    }
  }

  Future<void> _handleSteerRunWithNote(
    BuildContext context,
    String id,
    String rawNote,
  ) async {
    final String note = rawNote.trim();
    if (note.isEmpty) return;
    final refChip = TrajectoryRef.toolCall(
      toolCallId: id,
      toolName: 'Steer $id',
      summary: note,
    );
    ref.read(composerProvider.notifier).addReference(refChip);
    try {
      if (RustLib.instance.initialized) {
        await rust_chat.steerRun(run: id, note: note);
      } else {
        await TurnControlAndHandoffFfiBridge.instance.steerRun(id, note);
      }
      if (!context.mounted) return;
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(content: Text(SwarmConstants.queuedSteeringNotice(id))),
      );
    } catch (err, st) {
      debugPrint('[DesktopInspector] steerRun($id) failed: $err\n$st');
      if (!context.mounted) return;
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(content: Text(SwarmConstants.failedSteeringNotice(id, err))),
      );
    }
  }

  Future<void> _promptAndSteerRun(BuildContext context, String id) async {
    final String? note = await showSwarmSteerNoteDialog(context, runId: id);
    if (note != null && note.trim().isNotEmpty && context.mounted) {
      await _handleSteerRunWithNote(context, id, note);
    }
  }

  void _handleTakeOverRun(BuildContext context, RunNodeModel node) {
    if (node.state.isActive) {
      ref.read(runsProvider.notifier).cancelRun(node.runId);
    }
    final String handoff = SwarmConstants.formatTakeOverHandoff(
      role: node.role,
      runId: node.runId,
      snippet: node.latestActivitySnippet,
    );
    final String existing = ref.read(composerProvider).text;
    final String nextText =
        existing.trim().isEmpty ? handoff : '${existing.trimRight()}\n$handoff';
    ref.read(composerProvider.notifier).updateText(nextText);
    NotificationCoordinator.notifyFromSnackBar(
      context,
      SnackBar(content: Text(SwarmConstants.tookOverRunNotice(node.role))),
    );
  }

  Widget _buildSwarmTab(BuildContext context, ThemeData theme) {
    final runsState = ref.watch(runsProvider);
    final List<RunSnapshot> runs = runsState.runs;
    final chatState = ref.watch(
      chatProvider.select(
        (s) => (
          convId: s.conversationId,
          toolsRev: s.toolsRevision,
          toolsCount: s.totalToolsCount,
        ),
      ),
    );
    final sessionTodos = chatState.toolsCount > 0
        ? extractSessionTodos(ref.read(chatProvider))
        : const <SessionTodoItem>[];
    final int completedTodos =
        sessionTodos.where((SessionTodoItem t) => t.completed).length;

    // A fabricated "Primary Agent Supervisor" card used to stand in for an
    // empty swarm, contradicting the header's own "0 active".
    if (runs.isEmpty && sessionTodos.isEmpty) {
      return const _InspectorEmptyState(
        key: Key('inspector_agents_empty'),
        icon: Icons.hub_outlined,
        title: StringConstants.agentsEmptyTitle,
        body: StringConstants.agentsEmptyBody,
      );
    }

    if (runs.isEmpty) {
      return ListView(
        padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
        children: <Widget>[
          WorkbenchTodoChecklistDock(
            sessionTodos: sessionTodos,
            completedTodos: completedTodos,
          ),
        ],
      );
    }

    final RunNodeModel rootRun = _buildRootRunFromSnapshots(
      runs,
      hasActiveRuns: runsState.hasActiveRuns,
    );

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        if (sessionTodos.isNotEmpty)
          WorkbenchTodoChecklistDock(
            sessionTodos: sessionTodos,
            completedTodos: completedTodos,
          ),
        Container(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingSmall,
          ),
          color:
              theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.2),
          child: Row(
            children: <Widget>[
              const Icon(Icons.hub_rounded, size: 18.0),
              const SizedBox(width: 8.0),
              Expanded(
                child: Text(
                  CountedNoun.runningAgent.countLabel(runs.length),
                  style: theme.textTheme.titleSmall?.copyWith(
                    fontWeight: FontWeight.bold,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                  overflow: TextOverflow.ellipsis,
                ),
              ),
            ],
          ),
        ),
        const Divider(height: 1.0),
        Expanded(
          child: RunTreeSheet(
            rootRun: rootRun,
            showHeader: false,
            onCancel: (id) {
              ref.read(runsProvider.notifier).cancelRun(id);
              NotificationCoordinator.notifyFromSnackBar(
                context,
                SnackBar(content: Text('Cancelled agent run $id')),
              );
            },
            onGrantBudget: (id, additionalTokens) =>
                _handleGrantRunBudget(context, id, additionalTokens),
            onSteer: (id) => _promptAndSteerRun(context, id),
            onSteerWithNote: (id, note) =>
                _handleSteerRunWithNote(context, id, note),
            onTakeOver: (node) => _handleTakeOverRun(context, node),
          ),
        ),
      ],
    );
  }
}

/// What a workbench tab shows instead of inventing a placeholder row.
///
/// The tab strip already names the surface, so this names the thing that is
/// missing and says what will put one here.
class _InspectorEmptyState extends StatelessWidget {
  const _InspectorEmptyState({
    super.key,
    required this.icon,
    required this.title,
    required this.body,
  });

  /// Outline glyph for the kind of content that is absent.
  final IconData icon;

  /// Names what is missing, not the tab.
  final String title;

  /// Says what will put something here.
  final String body;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              icon,
              size: LayoutConstants.iconSizeXLarge,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Text(title, style: theme.textTheme.titleSmall),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              body,
              textAlign: TextAlign.center,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

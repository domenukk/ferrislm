import 'dart:async';
import 'dart:math' as math;

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/activity_drawer_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/notifications/modal_gate.dart';
import '../../../../rust/api/activity_controls.dart' as activity_api;
import '../../../../rust/api/mirror/models.dart';
import '../../../activity/activity_drawer_view.dart';
import '../../../activity/background_activity_panel.dart';
import '../../../composer/presentation/widgets/attachment_dialog_helpers.dart';
import '../../providers/runs_provider.dart';

/// Swipe-in right-hand drawer displaying conversation-scoped swarm runs alongside ongoing background tasks, subagents, and scheduled timers.
class ChatRightActivityDrawer extends ConsumerStatefulWidget {
  const ChatRightActivityDrawer({
    super.key,
    required this.conversationId,
    this.snapshotLoader,
  });

  final String? conversationId;

  /// Loads one activity snapshot; defaults to the native activity API.
  /// Injectable so widget tests do not need the Rust library.
  final Future<ActivitySnapshotModel> Function()? snapshotLoader;

  @override
  ConsumerState<ChatRightActivityDrawer> createState() =>
      _ChatRightActivityDrawerState();
}

class _ChatRightActivityDrawerState
    extends ConsumerState<ChatRightActivityDrawer> {
  ActivitySnapshotModel _initialSnapshot = const ActivitySnapshotModel();
  late final Stream<ActivitySnapshotModel> _snapshotStream;

  Future<ActivitySnapshotModel> Function() get _loadSnapshot =>
      widget.snapshotLoader ?? SwarmCard._fetchActivitySnapshot;

  @override
  void initState() {
    super.initState();
    unawaited(_loadInitial());
    _snapshotStream = Stream<void>.periodic(
      const Duration(seconds: 1),
    ).asyncMap((_) => _loadSnapshot());
  }

  Future<void> _loadInitial() async {
    final snap = await _loadSnapshot();
    if (mounted) {
      setState(() {
        _initialSnapshot = snap;
      });
    }
  }

  /// Closes the drawer and opens the full activity panel (search + command
  /// runner) from the host scaffold so the sheet outlives the drawer.
  void _openFullView() {
    final ScaffoldState? scaffold = Scaffold.maybeOf(context);
    final BuildContext host = scaffold?.context ?? context;
    if (scaffold?.isEndDrawerOpen ?? false) {
      scaffold!.closeEndDrawer();
    }
    unawaited(SwarmCard.showBackgroundActivitySheet(host));
  }

  @override
  Widget build(BuildContext context) {
    final List<RunSnapshot> runs = ActivityDrawerView.inFlightRuns(
      ref.watch(runsProvider.select((RunsState s) => s.runs)),
      conversationId: widget.conversationId,
    );
    final double width = math.min(
      ActivityDrawerConstants.drawerMaxWidth,
      MediaQuery.sizeOf(context).width *
          ActivityDrawerConstants.drawerMaxScreenFraction,
    );
    return Drawer(
      width: width,
      child: SafeArea(
        child: StreamBuilder<ActivitySnapshotModel>(
          stream: _snapshotStream,
          builder: (
            BuildContext context,
            AsyncSnapshot<ActivitySnapshotModel> snap,
          ) {
            return ActivityDrawerView(
              snapshot: snap.data ?? _initialSnapshot,
              runs: runs,
              onClose: () => Navigator.of(context).maybePop(),
              onCancelHandle: SwarmCard._handleCancelActivityHandle,
              onCancelRun: (String runId) =>
                  ref.read(runsProvider.notifier).cancelRun(runId),
              onCancelAllTasks: SwarmCard._cancelAllTasks,
              onCancelAllSubagents: SwarmCard._cancelAllSubagents,
              onUnregisterAllTimers: SwarmCard._unregisterAllTimers,
              onToggleTimerEnabled: SwarmCard._setTimerEnabled,
              onOpenFullView: _openFullView,
            );
          },
        ),
      ),
    );
  }
}

/// Collapsible Swarm UI card displaying agent run hierarchy, lifecycle statuses, and streaming token metrics.
class SwarmCard extends ConsumerWidget {
  const SwarmCard({
    super.key,
    this.conversationId,
    this.alwaysVisible = false,
  });

  final String? conversationId;
  final bool alwaysVisible;

  static Future<ActivitySnapshotModel> _fetchActivitySnapshot() async {
    try {
      final raw = await activity_api.activitySnapshotJson();
      return ActivitySnapshotModel.fromJsonString(raw);
    } on Object {
      return const ActivitySnapshotModel();
    }
  }

  static const double _expandedRunListMaxHeight = 248.0;
  static const double _narrowCardBreakpoint = 440.0;
  static const double _childIndentNarrow = 12.0;
  static const double _childIndentWide = 20.0;

  /// Opens the live Ongoing Background Tasks & Subagents bottom sheet (`BackgroundActivityPanel`).
  static Future<void> showBackgroundActivitySheet(BuildContext context) async {
    final initial = await _fetchActivitySnapshot();
    if (!context.mounted) {
      return;
    }
    final stream = Stream<void>.periodic(
      const Duration(seconds: 1),
    ).asyncMap((_) => _fetchActivitySnapshot());

    bool completed = false;
    await ModalGate.show<void>(
      context: context,
      builder: (BuildContext sheetContext) {
        return ModalGateDisposeGuard(
          isCompleted: () => completed,
          child: Align(
            alignment: Alignment.bottomCenter,
            child: Material(
              color: Theme.of(sheetContext).colorScheme.surface,
              borderRadius: const BorderRadius.vertical(
                top: Radius.circular(LayoutConstants.radiusLarge),
              ),
              clipBehavior: Clip.antiAlias,
              child: SafeArea(
                top: false,
                child: FractionallySizedBox(
                  heightFactor: LayoutConstants.activitySheetHeightFactor,
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: <Widget>[
                      _buildActivitySheetHeader(sheetContext),
                      const Divider(height: 1.0),
                      Expanded(
                        child: _buildActivityPanel(initial, stream),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );
      },
    ).whenComplete(() {
      completed = true;
    });
  }

  static Widget _buildActivityPanel(
    ActivitySnapshotModel initial,
    Stream<ActivitySnapshotModel> stream,
  ) {
    return BackgroundActivityPanel(
      initialSnapshot: initial,
      snapshotStream: stream,
      expandFullWidth: true,
      onCancelHandle: _handleCancelActivityHandle,
      onCancelAllTasks: _cancelAllTasks,
      onCancelAllSubagents: _cancelAllSubagents,
      onUnregisterAllTimers: _unregisterAllTimers,
      onToggleTimerEnabled: _setTimerEnabled,
    );
  }

  static Future<void> _cancelAllTasks() async {
    try {
      await activity_api.cancelAllTasks();
    } on Object catch (err, st) {
      debugPrint('Failed cancelling all tasks: $err\n$st');
    }
  }

  static Future<void> _cancelAllSubagents() async {
    try {
      await activity_api.cancelAllSubagents();
    } on Object catch (err, st) {
      debugPrint('Failed cancelling all subagents: $err\n$st');
    }
  }

  static Future<void> _unregisterAllTimers() async {
    try {
      await activity_api.unregisterAllScheduledTasks();
    } on Object catch (err, st) {
      debugPrint('Failed unregistering all timers: $err\n$st');
    }
  }

  static Future<void> _setTimerEnabled(String timerId, bool enabled) async {
    try {
      await activity_api.setScheduledTaskEnabled(
        timerId: timerId,
        enabled: enabled,
      );
    } on Object catch (err, st) {
      debugPrint('Failed toggling timer $timerId: $err\n$st');
    }
  }

  static Widget _buildActivitySheetHeader(BuildContext sheetContext) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(
        LayoutConstants.spacingLarge,
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingSmall,
        LayoutConstants.spacingSmall,
      ),
      child: Row(
        children: <Widget>[
          const Icon(
            Icons.pending_actions_rounded,
            size: LayoutConstants.iconSizeMedium,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              StudioAndAttachmentStrings.backgroundTasksSheetTitle,
              style: Theme.of(sheetContext).textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.bold,
                  ),
            ),
          ),
          IconButton(
            icon: const Icon(Icons.close),
            onPressed: () => Navigator.of(sheetContext).pop(),
          ),
        ],
      ),
    );
  }

  static Future<void> _handleCancelActivityHandle(String handleId) async {
    try {
      if (handleId.startsWith(StudioAndAttachmentStrings.taskIdPrefix)) {
        await activity_api.cancelTask(taskId: handleId);
      } else if (handleId
          .startsWith(StudioAndAttachmentStrings.subagentIdPrefix)) {
        await activity_api.cancelSubagent(runId: handleId);
      } else if (handleId
          .startsWith(StudioAndAttachmentStrings.timerIdPrefix)) {
        await activity_api.unregisterScheduledTask(timerId: handleId);
      } else {
        await activity_api.cancelTask(taskId: handleId);
      }
    } on Object catch (err, st) {
      debugPrint('Failed cancelling handle $handleId: $err\n$st');
    }
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final runsState = ref.watch(runsProvider);
    final allRuns = runsState.runs;
    final List<RunSnapshot> runs = conversationId == null
        ? allRuns
        : allRuns
            .where(
              (RunSnapshot r) => r.spec.conversation.field0 == conversationId,
            )
            .toList(growable: false);
    final int activeCount = conversationId == null
        ? runsState.activeRunsCount
        : runs.where((RunSnapshot r) => _isInFlight(r.status)).length;
    final bool hasActiveSwarmRuns = activeCount > 0 &&
        runs.any(
          (RunSnapshot r) =>
              r.spec.parent != null ||
              r.spec.priority != RunPriority.interactive ||
              activeCount > 1,
        );
    final bool isExpanded = alwaysVisible || runsState.isSwarmCardExpanded;
    if (!alwaysVisible &&
        !runsState.isSwarmCardExpanded &&
        !hasActiveSwarmRuns) {
      return const SizedBox.shrink();
    }

    final theme = Theme.of(context);
    final colors = theme.colorScheme;

    return Card(
      elevation: alwaysVisible ? 0.0 : 1.0,
      color: colors.surfaceContainerHigh.withValues(alpha: 0.95),
      margin: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingMicro,
      ),
      shape: RoundedRectangleBorder(
        borderRadius: const BorderRadius.all(
          Radius.circular(LayoutConstants.radiusMedium),
        ),
        side: BorderSide(color: colors.outlineVariant),
      ),
      child: Padding(
        padding: EdgeInsets.symmetric(
          horizontal: LayoutConstants.swarmCompactBarHorizontalPadding,
          vertical: isExpanded
              ? LayoutConstants.spacingSmall
              : LayoutConstants.swarmCompactBarVerticalPadding,
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            _buildHeader(context, ref, runsState, activeCount, theme, colors),
            if (isExpanded) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              const Divider(height: 1.0),
              const SizedBox(height: LayoutConstants.spacingSmall),
              if (runs.isEmpty)
                Padding(
                  padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
                  child: Text(
                    ComposerAndCardActionConstants.noActiveRunsInSupervisor,
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: colors.onSurfaceVariant,
                      fontStyle: FontStyle.italic,
                    ),
                    textAlign: TextAlign.center,
                  ),
                )
              else
                ConstrainedBox(
                  constraints: const BoxConstraints(
                    maxHeight: _expandedRunListMaxHeight,
                  ),
                  child: SingleChildScrollView(
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: runs
                          .map(
                            (run) =>
                                _buildRunRow(context, ref, run, theme, colors),
                          )
                          .toList(growable: false),
                    ),
                  ),
                ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildHeader(
    BuildContext context,
    WidgetRef ref,
    RunsState state,
    int activeCount,
    ThemeData theme,
    ColorScheme colors,
  ) {
    final bool isNarrow = alwaysVisible ||
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    return InkWell(
      onTap: () => ref.read(runsProvider.notifier).toggleSwarmCard(),
      borderRadius: const BorderRadius.all(
        Radius.circular(LayoutConstants.radiusSmall),
      ),
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 2.0),
        child: Row(
          children: <Widget>[
            Icon(
              Icons.alt_route_rounded,
              size: LayoutConstants.iconSizeSmall,
              color: colors.primary,
            ),
            const SizedBox(width: LayoutConstants.spacingTiny),
            Flexible(
              child: Text(
                isNarrow
                    ? ComposerAndCardActionConstants.swarmCompactTitle
                    : ComposerAndCardActionConstants.agentSwarmTitle,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelMedium?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingTiny),
            Container(
              padding: const EdgeInsets.symmetric(
                horizontal: 6.0,
                vertical: 1.0,
              ),
              decoration: BoxDecoration(
                color: colors.secondaryContainer,
                borderRadius: const BorderRadius.all(
                  Radius.circular(LayoutConstants.radiusRound),
                ),
              ),
              child: Text(
                '$activeCount${ComposerAndCardActionConstants.activeRunsSuffix}',
                style: theme.textTheme.labelSmall?.copyWith(
                  color: colors.onSecondaryContainer,
                  fontWeight: FontWeight.w600,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            ),
            const Spacer(),
            if (!alwaysVisible) ...<Widget>[
              TextButton.icon(
                style: TextButton.styleFrom(
                  visualDensity: VisualDensity.compact,
                  padding: const EdgeInsets.symmetric(
                    horizontal: LayoutConstants.spacingSmall,
                    vertical: 0.0,
                  ),
                  minimumSize: const Size(0, 26.0),
                  tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                ),
                onPressed: () => showBackgroundActivitySheet(context),
                icon: const Icon(
                  Icons.pending_actions_rounded,
                  size: LayoutConstants.iconSizeSmall,
                ),
                label: Text(
                  isNarrow
                      ? ComposerAndCardActionConstants.tasksCompactAction
                      : StudioAndAttachmentStrings.viewBackgroundTasks,
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingTiny),
            ],
            Icon(
              state.isSwarmCardExpanded
                  ? Icons.keyboard_arrow_up_rounded
                  : Icons.keyboard_arrow_down_rounded,
              size: LayoutConstants.iconSizeSmall,
              color: colors.onSurfaceVariant,
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildRunRow(
    BuildContext context,
    WidgetRef ref,
    RunSnapshot run,
    ThemeData theme,
    ColorScheme colors,
  ) {
    final isChild = run.spec.parent != null;
    final runIdStr = run.id.field0;
    final shortId = runIdStr.length > 12 ? runIdStr.substring(0, 12) : runIdStr;
    final bool isNarrowCard =
        MediaQuery.sizeOf(context).width < _narrowCardBreakpoint;

    return Padding(
      padding: EdgeInsets.only(
        left: isChild
            ? (isNarrowCard ? _childIndentNarrow : _childIndentWide)
            : 0.0,
        top: 4.0,
        bottom: 4.0,
      ),
      child: Container(
        padding: const EdgeInsets.all(8.0),
        decoration: BoxDecoration(
          color: colors.surfaceContainerLow,
          borderRadius: const BorderRadius.all(
            Radius.circular(LayoutConstants.radiusSmall),
          ),
        ),
        child: Row(
          children: <Widget>[
            if (isChild)
              Padding(
                padding: EdgeInsets.only(right: isNarrowCard ? 4.0 : 6.0),
                child: Icon(
                  Icons.subdirectory_arrow_right_rounded,
                  size: 16.0,
                  color: colors.outline,
                ),
              ),
            Expanded(
              child: _buildRunRowInfoColumn(
                run: run,
                shortId: shortId,
                isNarrowCard: isNarrowCard,
                theme: theme,
                colors: colors,
              ),
            ),
            if (!isNarrowCard) ...<Widget>[
              _buildStatusBadge(run.status, theme, colors),
              const SizedBox(width: LayoutConstants.spacingSmall),
            ] else
              const SizedBox(width: LayoutConstants.spacingTiny),
            if (_isInFlight(run.status))
              IconButton(
                icon: const Icon(Icons.stop_circle_outlined, size: 18.0),
                tooltip: '${StringConstants.stopRunPrefix}$shortId',
                color: colors.error,
                padding: EdgeInsets.zero,
                visualDensity: VisualDensity.compact,
                style: IconButton.styleFrom(
                  tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                ),
                constraints: const BoxConstraints(
                  minWidth: 28.0,
                  minHeight: 28.0,
                ),
                onPressed: () =>
                    ref.read(runsProvider.notifier).cancelRun(runIdStr),
              ),
          ],
        ),
      ),
    );
  }

  Widget _buildRunRowInfoColumn({
    required RunSnapshot run,
    required String shortId,
    required bool isNarrowCard,
    required ThemeData theme,
    required ColorScheme colors,
  }) {
    final String metricsLabel = run.tokPerSec != null && run.tokPerSec! > 0
        ? '${run.completionTokens} tok · ${run.tokPerSec!.toStringAsFixed(1)} tok/s'
        : '${run.completionTokens} tok';
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Row(
          children: <Widget>[
            Flexible(
              child: Text(
                shortId,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelMedium?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingFine),
            _buildPriorityTag(run.spec.priority, theme, colors),
          ],
        ),
        const SizedBox(height: LayoutConstants.spacingMicro),
        if (isNarrowCard)
          Row(
            children: <Widget>[
              Flexible(
                child: Text(
                  metricsLabel,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: colors.onSurfaceVariant,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingFine),
              _buildStatusBadge(run.status, theme, colors),
            ],
          )
        else
          Text(
            metricsLabel,
            style: theme.textTheme.bodySmall?.copyWith(
              color: colors.onSurfaceVariant,
              fontFeatures: const <FontFeature>[
                FontFeature.tabularFigures(),
              ],
            ),
          ),
      ],
    );
  }

  bool _isInFlight(RunStatus status) {
    return status.map(
      queued: (_) => true,
      running: (_) => true,
      yielded: (_) => true,
      completed: (_) => false,
      stopped: (_) => false,
      failed: (_) => false,
    );
  }

  Widget _buildPriorityTag(
    RunPriority priority,
    ThemeData theme,
    ColorScheme colors,
  ) {
    String label = ComposerAndCardActionConstants.priorityInteractive;
    Color bg = colors.primaryContainer;
    Color fg = colors.onPrimaryContainer;

    switch (priority) {
      case RunPriority.interactive:
        label = ComposerAndCardActionConstants.priorityInteractive;
        bg = colors.primaryContainer;
        fg = colors.onPrimaryContainer;
      case RunPriority.background:
        label = ComposerAndCardActionConstants.priorityBackground;
        bg = colors.tertiaryContainer;
        fg = colors.onTertiaryContainer;
      case RunPriority.bulk:
        label = ComposerAndCardActionConstants.priorityBulk;
        bg = colors.surfaceContainerHighest;
        fg = colors.onSurfaceVariant;
    }

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 4.0, vertical: 1.0),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: const BorderRadius.all(Radius.circular(4.0)),
      ),
      child: Text(
        label,
        style: theme.textTheme.labelSmall?.copyWith(
          fontSize: 9.0,
          fontWeight: FontWeight.bold,
          color: fg,
        ),
      ),
    );
  }

  Widget _buildStatusBadge(
    RunStatus status,
    ThemeData theme,
    ColorScheme colors,
  ) {
    String label = ComposerAndCardActionConstants.statusRunning;
    Color bg = colors.surfaceContainerHighest;
    Color fg = colors.onSurfaceVariant;

    status.when(
      queued: (pos) {
        label = '${ComposerAndCardActionConstants.statusQueuedPrefix}$pos';
        bg = Colors.amber.withValues(alpha: 0.15);
        fg = Colors.amber.shade700;
      },
      running: () {
        label = ComposerAndCardActionConstants.statusRunning;
        bg = Colors.green.withValues(alpha: 0.15);
        fg = Colors.green.shade700;
      },
      yielded: (idle) {
        label = ComposerAndCardActionConstants.statusYielded;
        bg = Colors.blue.withValues(alpha: 0.15);
        fg = Colors.blue.shade700;
      },
      completed: () {
        label = ComposerAndCardActionConstants.statusCompleted;
        bg = colors.surfaceContainerHighest;
        fg = colors.onSurfaceVariant;
      },
      stopped: () {
        label = ComposerAndCardActionConstants.statusStopped;
        bg = colors.surfaceContainerHighest;
        fg = colors.onSurfaceVariant;
      },
      failed: (reason) {
        label = ComposerAndCardActionConstants.statusFailed;
        bg = colors.errorContainer;
        fg = colors.onErrorContainer;
      },
    );

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 2.0),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: const BorderRadius.all(
          Radius.circular(LayoutConstants.radiusRound),
        ),
      ),
      child: Text(
        label,
        style: theme.textTheme.labelSmall?.copyWith(
          fontWeight: FontWeight.w600,
          color: fg,
        ),
      ),
    );
  }
}

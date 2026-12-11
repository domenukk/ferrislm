import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/scheduled_tasks_constants.dart';
import '../../../rust/api/mirror/models.dart' show RunSnapshot;
import '../../chat/providers/chat_provider.dart';
import '../../chat/providers/runs_provider.dart';
import '../../model/presentation/cloud_tier_controls.dart';
import '../../model/providers/model_manager_provider.dart';
import '../../terminal/terminal_pane.dart';
import 'widgets/active_agents_overview_header.dart';
import 'widgets/auto_triage_tier_models.dart';
import 'widgets/quick_background_script_runner.dart';

export 'widgets/active_agents_overview_header.dart';
export 'widgets/auto_triage_router_card.dart';
export 'widgets/auto_triage_tier_models.dart';
export 'widgets/quick_background_script_runner.dart';

/// Overview section displaying live active-agent status (when running) and the
/// standalone borderless workspace script quick-runner.
///
/// Model tier routing lives solely in Settings → Models & Backend (SSoT).
class ActiveAgentsOverviewCard extends ConsumerWidget {
  final VoidCallback? onOpenActivity;
  final ValueChanged<TerminalEngineKind>? onOpenTerminal;

  const ActiveAgentsOverviewCard({
    super.key,
    this.onOpenActivity,
    this.onOpenTerminal,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    final bool isChatStreaming = ref.watch(
      chatProvider.select((s) => s.isStreaming),
    );
    final runsState = ref.watch(runsProvider);
    final int totalActive = runsState.activeRunsCount;
    final bool isGenerating = isChatStreaming || totalActive > 0;
    bool isInFlight(RunSnapshot r) => r.status.map(
          queued: (_) => true,
          running: (_) => true,
          yielded: (_) => true,
          completed: (_) => false,
          stopped: (_) => false,
          failed: (_) => false,
        );
    final int leadRunsCount = isGenerating
        ? runsState.runs
            .where((r) => r.spec.parent == null && isInFlight(r))
            .length
        : 0;
    final int totalSubagents = isGenerating
        ? runsState.runs
            .where((r) => r.spec.parent != null && isInFlight(r))
            .length
        : 0;
    final String? configuredRouterModelId = isGenerating
        ? ref.watch(
            unifiedTierCatalogueProvider.select(
              (s) =>
                  s.activeTierRoster[ModelTierSlotOption.tiny] ??
                  s.activeTierRoster[ModelTierSlotOption.small],
            ),
          )
        : null;
    final String activeModelName =
        isGenerating && configuredRouterModelId == null
            ? ref.watch(modelManagerProvider.select((s) => s.activeModel.name))
            : '';
    final String tinyRouterModel = isGenerating
        ? shortDisplayModelId(configuredRouterModelId ?? activeModelName)
        : '';

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (isGenerating) ...<Widget>[
          DecoratedBox(
            decoration: BoxDecoration(
              color: colors.surfaceContainerLow,
              borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
            ),
            child: Padding(
              padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
              child: ActiveAgentsOverviewHeader(
                isGenerating: true,
                swarmDisplayLabel: runsState.swarmSummary.displayLabel,
                leadRunsCount: leadRunsCount,
                totalSubagents: totalSubagents,
                tinyRouterModel: tinyRouterModel,
                onOpenActivity: onOpenActivity,
              ),
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
        ],
        Theme(
          data: theme.copyWith(
            inputDecorationTheme: theme.inputDecorationTheme.copyWith(
              hintStyle: TextStyle(
                color: colors.onSurfaceVariant.withValues(
                  alpha: ScheduledTasksConstants.scriptHintAlpha,
                ),
                fontSize: ScheduledTasksConstants.scriptHintFontSize,
              ),
            ),
          ),
          child: const QuickBackgroundScriptRunner(),
        ),
      ],
    );
  }
}

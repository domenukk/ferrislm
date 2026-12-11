import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/services/backend_service_provider.dart';
import '../../../../core/widgets/flm_nav_icon.dart';
import '../../../../rust/api/mirror/models.dart';
import '../../../nerd_stats/state/nerd_stats_providers.dart';
import '../../providers/runs_provider.dart';

/// Riverpod provider querying the canonical [`SwarmActivitySummary`] from `getSwarmActivitySummary` (`L76.D.3`).
final AutoDisposeFutureProvider<SwarmActivitySummary>
    swarmActivitySummaryProvider =
    FutureProvider.autoDispose<SwarmActivitySummary>(
  (Ref ref) async {
    ref.watch(runsProvider);
    final backend = ref.watch(backendServiceProvider);
    return backend.getSwarmActivitySummary();
  },
);

/// Combined activity pill displaying active agent swarm count and generation throughput (`L28.32`, `L76.D.3`).
class SwarmActivityPill extends ConsumerWidget {
  const SwarmActivityPill({super.key, this.summaryOverride});

  /// Optional explicit [`SwarmActivitySummary`] override for unit tests.
  final SwarmActivitySummary? summaryOverride;

  static const String _statusDotKey = 'swarm_activity_status_dot';
  static const double _statusDotSize = 5.5;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final SwarmActivitySummary fallbackSummary = ref.watch(
      runsProvider.select(
        (RunsState s) => s.summary ?? s.swarmSummary,
      ),
    );
    final bool hasLiveTokPerSec = ref.watch(
      nerdStatsNotifierProvider.select((s) => s.tokensPerSecond > 0.0),
    );
    final summaryAsync = ref.watch(swarmActivitySummaryProvider);
    final theme = Theme.of(context);
    final colors = theme.colorScheme;

    final SwarmActivitySummary? fetched = summaryAsync.valueOrNull;
    final SwarmActivitySummary summary = summaryOverride ??
        (fetched != null && fetched.activeRuns > 0 ? fetched : fallbackSummary);
    final String fullText = summary.displayLabel;
    final bool isBusy = summary.activeRuns > 0 ||
        summary.aggregateTokPerSec > 0.0 ||
        hasLiveTokPerSec;
    final Color accentColor = colors.primary;
    final Color fgColor = isBusy ? accentColor : colors.onSurfaceVariant;

    return Semantics(
      label:
          '${ToolActionConstants.agentSwarmActivitySemanticsPrefix}$fullText',
      button: true,
      child: Material(
        color: Colors.transparent,
        child: InkWell(
          key: const Key(ToolActionConstants.swarmActivityPillKey),
          onTap: () => ref.read(runsProvider.notifier).toggleSwarmCard(),
          borderRadius: const BorderRadius.all(
            Radius.circular(LayoutConstants.radiusRound),
          ),
          child: AnimatedContainer(
            duration: ThemeConstants.animationFast,
            curve: Curves.easeOutCubic,
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.swarmCompactBarHorizontalPadding,
              vertical: LayoutConstants.swarmCompactBarVerticalPadding,
            ),
            decoration: BoxDecoration(
              color: isBusy
                  ? accentColor.withValues(
                      alpha: ThemeConstants.tintOpacitySubtle,
                    )
                  : Colors.transparent,
              borderRadius: const BorderRadius.all(
                Radius.circular(LayoutConstants.radiusRound),
              ),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                if (isBusy) ...<Widget>[
                  Container(
                    key: const Key(_statusDotKey),
                    width: _statusDotSize,
                    height: _statusDotSize,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      color: accentColor,
                    ),
                  ),
                  const SizedBox(width: LayoutConstants.spacingIntermediate),
                ],
                FlmNavIcon(
                  glyph: FlmNavGlyph.agents,
                  fallbackIcon: Icons.hub_rounded,
                  isSelected: isBusy,
                  size: LayoutConstants.iconSizeMini,
                ),
                const SizedBox(width: LayoutConstants.spacingIntermediate),
                AnimatedDefaultTextStyle(
                  duration: ThemeConstants.animationFast,
                  curve: Curves.easeOutCubic,
                  style: (theme.textTheme.labelSmall ?? const TextStyle())
                      .copyWith(
                    fontWeight: FontWeight.w600,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                    color: fgColor,
                  ),
                  child: Text(fullText),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

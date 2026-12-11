import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../providers/composer_routing_override_provider.dart';

const String _kUnassignedModelLabel = 'unassigned';
const String _kTraceTooltipPrefix = 'TurnScheduleTrace: ';
const String _kTraceArrow = ' → ';
const String _kTraceThinkingPrefix = ' (thinking: ';
const String _kTraceThinkingSuffix = ')';

String _resolveTraceStageLabel(String modelId, String? tier) {
  final String trimmedModel = modelId.trim();
  if (trimmedModel.isNotEmpty) {
    return trimmedModel;
  }
  final String? trimmedTier = tier?.trim();
  if (trimmedTier != null && trimmedTier.isNotEmpty) {
    return trimmedTier;
  }
  return _kUnassignedModelLabel;
}

/// Provenance badge displaying the active `TurnScheduleTrace` summary (`L116.D.1`).
class TurnScheduleTraceBadge extends ConsumerWidget {
  const TurnScheduleTraceBadge({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final trace = ref.watch(
      composerRoutingOverrideProvider.select((s) => s.latestTrace),
    );
    if (trace == null) {
      return const SizedBox.shrink();
    }
    final theme = Theme.of(context);
    final String initialLabel = _resolveTraceStageLabel(
      trace.initialModelId,
      trace.initialTier,
    );
    final String finalLabel = _resolveTraceStageLabel(
      trace.finalModelId,
      trace.finalTier,
    );
    return Tooltip(
      message:
          '$_kTraceTooltipPrefix$initialLabel$_kTraceArrow$finalLabel$_kTraceThinkingPrefix${trace.recommendedThinkingMode}$_kTraceThinkingSuffix',
      child: Container(
        key: const Key('composer_turn_schedule_trace_badge'),
        padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 3.0),
        decoration: BoxDecoration(
          color: theme.colorScheme.secondaryContainer.withValues(alpha: 0.45),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              Icons.alt_route_rounded,
              size: 12.0,
              color: theme.colorScheme.onSecondaryContainer,
            ),
            const SizedBox(width: 4.0),
            Text(
              trace.summaryBadge,
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: 10.5,
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                color: theme.colorScheme.onSecondaryContainer,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

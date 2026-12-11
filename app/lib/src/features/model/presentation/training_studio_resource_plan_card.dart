import 'package:flutter/material.dart';

import '../../../core/constants/theme_constants.dart';
import '../../../core/utils/formatting_utils.dart';

/// Pre-flight resource verification plan card for on-device training jobs.
///
/// Visualizes admitted/refused status, estimated host RAM peak, device VRAM peak,
/// scratch disk requirement, and a live CLI preview of the synthesized `flm` command.
class TrainingStudioResourcePlanCard extends StatelessWidget {
  final ({
    int hostPeakBytes,
    int devicePeakBytes,
    int scratchDiskBytes,
    bool admitted,
    String? refusalReason,
    String cliPreview,
  }) plan;

  const TrainingStudioResourcePlanCard({
    super.key,
    required this.plan,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return Container(
      key: const Key('training_studio_resource_plan_card'),
      padding: const EdgeInsets.all(12.0),
      decoration: BoxDecoration(
        color: plan.admitted
            ? theme.colorScheme.surfaceContainerLow
            : theme.colorScheme.errorContainer.withValues(alpha: 0.25),
        borderRadius: BorderRadius.circular(10.0),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            children: <Widget>[
              Icon(
                plan.admitted
                    ? Icons.verified_outlined
                    : Icons.error_outline_rounded,
                size: 18.0,
                color: plan.admitted
                    ? theme.colorScheme.onSurfaceVariant
                    : theme.colorScheme.error,
              ),
              const SizedBox(width: 6.0),
              Expanded(
                child: Text(
                  plan.admitted
                      ? 'Resource Check: Ready'
                      : (plan.refusalReason != null &&
                              plan.refusalReason!.isNotEmpty
                          ? 'Resource Check: Exceeds Host Budget (${plan.refusalReason})'
                          : 'Resource Check: Exceeds Host Budget'),
                  style: theme.textTheme.labelLarge?.copyWith(
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 6.0),
          Wrap(
            spacing: 16.0,
            runSpacing: 4.0,
            children: <Widget>[
              Text(
                'App Memory Peak: ${FormattingUtils.formatBytes(plan.hostPeakBytes)}',
                style: theme.textTheme.bodySmall?.copyWith(
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
              Text(
                'GPU VRAM Peak: ${FormattingUtils.formatBytes(plan.devicePeakBytes)}',
                style: theme.textTheme.bodySmall?.copyWith(
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
              Text(
                'Scratch Disk: ${FormattingUtils.formatBytes(plan.scratchDiskBytes)}',
                style: theme.textTheme.bodySmall?.copyWith(
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            ],
          ),
          const SizedBox(height: 8.0),
          Container(
            width: double.infinity,
            padding: const EdgeInsets.symmetric(
              horizontal: 10.0,
              vertical: 8.0,
            ),
            decoration: BoxDecoration(
              color: theme.colorScheme.surfaceContainerHighest
                  .withValues(alpha: 0.55),
              borderRadius: BorderRadius.circular(6.0),
            ),
            child: SingleChildScrollView(
              scrollDirection: Axis.horizontal,
              child: Text(
                plan.cliPreview,
                key: const Key('training_studio_cli_preview'),
                style: theme.textTheme.labelSmall?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  letterSpacing: ThemeConstants.inlineCodeLetterSpacing,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

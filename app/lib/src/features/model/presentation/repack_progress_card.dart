import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../rust/api/dto.dart';

/// Progress widget displaying the mandatory 4096-byte alignment repacking progress.
class RepackProgressCard extends StatelessWidget {
  final DownloadProgress_Repacking progress;

  const RepackProgressCard({super.key, required this.progress});

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final int done = progress.tensorsDone;
    final int total = progress.tensorsTotal;
    final double ratio = (total > 0) ? (done / total).clamp(0.0, 1.0) : 0.0;
    final String pct = (ratio * 100).toStringAsFixed(0);
    final bool isCompact =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    final String label = isCompact
        ? StringConstants.repackingProgressLabelCompact
        : StringConstants.repackingProgressLabel;

    return Container(
      key: const Key(ComposerAndCardActionConstants.repackProgressCardKey),
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color: theme.colorScheme.tertiaryContainer.withValues(
          alpha: ThemeConstants.repackCardBgAlpha,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: <Widget>[
              Expanded(
                child: Row(
                  children: <Widget>[
                    Icon(
                      Icons.layers_outlined,
                      size: LayoutConstants.iconSizeSmall,
                      color: theme.colorScheme.tertiary,
                    ),
                    const SizedBox(width: LayoutConstants.spacingSmall),
                    Flexible(
                      child: Text(
                        label,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.labelMedium?.copyWith(
                          fontWeight: FontWeight.bold,
                          color: theme.colorScheme.tertiary,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Text(
                '$done / $total ($pct%)',
                style: theme.textTheme.labelSmall?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                  fontWeight: FontWeight.w600,
                ),
              ),
            ],
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          ClipRRect(
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            child: LinearProgressIndicator(
              value: ratio,
              minHeight: LayoutConstants.linearProgressBarHeight,
              color: theme.colorScheme.tertiary,
              backgroundColor: theme.colorScheme.tertiary.withValues(
                alpha: ThemeConstants.repackProgressTrackAlpha,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

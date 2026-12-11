import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/utils/formatting_utils.dart';
import '../../../rust/api/dto.dart';
import 'widgets/onboarding_svg_icons.dart';

/// Progress bar widget showing live download speed, completed bytes, estimated time, and SVG icon controls.
class DownloadProgressCard extends StatelessWidget {
  final DownloadProgress_Downloading progress;
  final String? title;
  final VoidCallback? onPause;
  final VoidCallback? onResume;
  final VoidCallback? onCancel;
  final VoidCallback? onOpenSettings;

  const DownloadProgressCard({
    super.key,
    required this.progress,
    this.title,
    this.onPause,
    this.onResume,
    this.onCancel,
    this.onOpenSettings,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final done = progress.doneBytes.toInt();
    final total = progress.totalBytes.toInt();
    final bool isPaused =
        onResume != null && onPause == null && progress.bytesPerS <= 0;
    final bool isConnecting =
        !isPaused && (total <= 0 || (done == 0 && progress.bytesPerS <= 0));
    final ratio = (total > 0) ? (done / total).clamp(0.0, 1.0) : 0.0;
    final speed = FormattingUtils.formatBytesPerSecond(progress.bytesPerS);
    final doneStr = FormattingUtils.formatBytes(done);
    final totalStr = FormattingUtils.formatBytes(total);
    final etaStr = progress.etaSecs != null
        ? FormattingUtils.formatDurationRemaining(progress.etaSecs!.toInt())
        : '';
    final String statusLabel = total <= 0
        ? (isPaused ? 'Paused' : 'Connecting…')
        : (progress.bytesPerS > 0
            ? '$doneStr / $totalStr · $speed'
            : (isPaused
                ? '$doneStr / $totalStr · Paused'
                : (done == 0
                    ? 'Connecting… · $totalStr'
                    : '$doneStr / $totalStr')));

    return ConstrainedBox(
      constraints: const BoxConstraints(maxWidth: 420.0),
      child: Container(
        key: const Key(ComposerAndCardActionConstants.downloadProgressCardKey),
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerHigh,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            if (title != null && title!.isNotEmpty) ...<Widget>[
              _buildHeaderRow(theme),
              const SizedBox(height: LayoutConstants.spacingTiny),
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: <Widget>[
                  Flexible(
                    child: Text(
                      statusLabel,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.bodySmall?.copyWith(
                        fontWeight: FontWeight.w600,
                        fontFamily: ThemeConstants.monospaceFontFamily,
                        fontFamilyFallback:
                            ThemeConstants.monospaceFontFallback,
                        fontFeatures: const <FontFeature>[
                          FontFeature.tabularFigures(),
                        ],
                      ),
                    ),
                  ),
                  if (etaStr.isNotEmpty) ...<Widget>[
                    const SizedBox(width: LayoutConstants.spacingSmall),
                    Text(
                      etaStr,
                      style: theme.textTheme.labelSmall?.copyWith(
                        color: theme.colorScheme.onSurfaceVariant,
                        fontFeatures: const <FontFeature>[
                          FontFeature.tabularFigures(),
                        ],
                      ),
                    ),
                  ],
                ],
              ),
            ] else ...<Widget>[
              Row(
                children: <Widget>[
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      mainAxisSize: MainAxisSize.min,
                      children: <Widget>[
                        Text(
                          statusLabel,
                          overflow: TextOverflow.ellipsis,
                          style: theme.textTheme.bodySmall?.copyWith(
                            fontWeight: FontWeight.w600,
                            fontFamily: ThemeConstants.monospaceFontFamily,
                            fontFamilyFallback:
                                ThemeConstants.monospaceFontFallback,
                            fontFeatures: const <FontFeature>[
                              FontFeature.tabularFigures(),
                            ],
                          ),
                        ),
                        if (etaStr.isNotEmpty) ...<Widget>[
                          const SizedBox(height: 2.0),
                          Text(
                            etaStr,
                            style: theme.textTheme.labelSmall?.copyWith(
                              color: theme.colorScheme.onSurfaceVariant,
                              fontFeatures: const <FontFeature>[
                                FontFeature.tabularFigures(),
                              ],
                            ),
                          ),
                        ],
                      ],
                    ),
                  ),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  ..._buildActionButtons(theme),
                ],
              ),
            ],
            const SizedBox(height: LayoutConstants.spacingSmall),
            ClipRRect(
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
              child: LinearProgressIndicator(
                value: isConnecting ? null : ratio,
                minHeight: LayoutConstants.linearProgressBarHeight,
                backgroundColor:
                    theme.colorScheme.onSurface.withValues(alpha: 0.12),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildHeaderRow(ThemeData theme) {
    return Row(
      children: <Widget>[
        if (title != null && title!.isNotEmpty)
          Expanded(
            child: Text(
              title!,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.titleSmall?.copyWith(
                fontWeight: FontWeight.bold,
              ),
            ),
          )
        else
          const Spacer(),
        ..._buildActionButtons(theme),
      ],
    );
  }

  List<Widget> _buildActionButtons(ThemeData theme) {
    return <Widget>[
      if (onPause != null)
        IconButton(
          key: const Key(ComposerAndCardActionConstants.downloadPauseButtonKey),
          visualDensity: VisualDensity.compact,
          padding: EdgeInsets.zero,
          constraints: const BoxConstraints(minWidth: 28.0, minHeight: 28.0),
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.pause,
            fallbackIcon: Icons.pause_rounded,
            size: LayoutConstants.iconSizeSmall,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          tooltip: StringConstants.pause,
          onPressed: onPause,
        ),
      if (onResume != null)
        IconButton(
          key:
              const Key(ComposerAndCardActionConstants.downloadResumeButtonKey),
          visualDensity: VisualDensity.compact,
          padding: EdgeInsets.zero,
          constraints: const BoxConstraints(minWidth: 28.0, minHeight: 28.0),
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.resume,
            fallbackIcon: Icons.play_arrow_rounded,
            size: LayoutConstants.iconSizeSmall,
            color: theme.colorScheme.primary,
            isHighlighted: true,
          ),
          tooltip: StringConstants.resumeButton,
          onPressed: onResume,
        ),
      if (onCancel != null)
        IconButton(
          key:
              const Key(ComposerAndCardActionConstants.downloadCancelButtonKey),
          visualDensity: VisualDensity.compact,
          padding: EdgeInsets.zero,
          constraints: const BoxConstraints(minWidth: 28.0, minHeight: 28.0),
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.cancel,
            fallbackIcon: Icons.close_rounded,
            size: LayoutConstants.iconSizeSmall,
            color: theme.colorScheme.error,
          ),
          tooltip: StringConstants.cancel,
          onPressed: onCancel,
        ),
      if (onOpenSettings != null)
        IconButton(
          key: const Key(ToolActionConstants.emptyChatOpenModelsButtonKey),
          visualDensity: VisualDensity.compact,
          padding: EdgeInsets.zero,
          constraints: const BoxConstraints(minWidth: 28.0, minHeight: 28.0),
          icon: Icon(
            Icons.settings_outlined,
            size: LayoutConstants.iconSizeSmall,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          tooltip: ToolActionConstants.manageModelsLabel,
          onPressed: onOpenSettings,
        ),
    ];
  }
}

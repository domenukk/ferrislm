import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/services/known_hub_aliases_generated.dart';
import '../../../../core/utils/formatting_utils.dart';
import 'onboarding_svg_icons.dart';

/// Single official model tile with custom SVG icons, Hugging Face info, and progress feedback.
class OnboardingOfficialModelTile extends StatelessWidget {
  const OnboardingOfficialModelTile({
    required this.alias,
    required this.groupValue,
    required this.onChanged,
    this.tierLabel,
    this.tierGlyph,
    this.isRecommended = false,
    this.isDownloaded = false,
    this.isDownloading = false,
    this.isPaused = false,
    this.downloadProgress = 0.0,
    this.downloadStatusDetail,
    this.onDownloadModel,
    this.onPauseDownload,
    this.onCancelDownload,
    super.key,
  });

  final KnownHubAlias alias;
  final KnownHubAlias groupValue;
  final ValueChanged<KnownHubAlias?> onChanged;
  final String? tierLabel;
  final OnboardingSvgGlyph? tierGlyph;
  final bool isRecommended;
  final bool isDownloaded;
  final bool isDownloading;
  final bool isPaused;
  final double downloadProgress;
  final String? downloadStatusDetail;
  final VoidCallback? onDownloadModel;
  final VoidCallback? onPauseDownload;
  final VoidCallback? onCancelDownload;

  Widget _buildTransferControls(ThemeData theme) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (isDownloading && onPauseDownload != null)
          IconButton(
            key: Key('onboarding_pause_${alias.widgetKeySuffix}'),
            visualDensity: VisualDensity.compact,
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.pause,
              fallbackIcon: Icons.pause_circle_outline_rounded,
              size: LayoutConstants.iconSizeMedium,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            tooltip: '${StringConstants.pause} ${alias.alias}',
            onPressed: onPauseDownload,
          )
        else if (isPaused && onDownloadModel != null)
          IconButton(
            key: Key('onboarding_resume_${alias.widgetKeySuffix}'),
            visualDensity: VisualDensity.compact,
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.resume,
              fallbackIcon: Icons.play_circle_outline_rounded,
              size: LayoutConstants.iconSizeMedium,
              color: theme.colorScheme.primary,
              isHighlighted: true,
            ),
            tooltip: '${StringConstants.resumeButton} ${alias.alias}',
            onPressed: onDownloadModel,
          )
        else if (isDownloading)
          const SizedBox(
            width: 24,
            height: 24,
            child: Padding(
              padding: EdgeInsets.all(2.0),
              child: CircularProgressIndicator(
                strokeWidth: 2.0,
              ),
            ),
          ),
        if ((isDownloading || isPaused) && onCancelDownload != null)
          IconButton(
            key: Key('onboarding_cancel_${alias.widgetKeySuffix}'),
            visualDensity: VisualDensity.compact,
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.cancel,
              fallbackIcon: Icons.cancel_outlined,
              size: LayoutConstants.iconSizeMedium,
              color: theme.colorScheme.error,
            ),
            tooltip: '${StringConstants.cancel} ${alias.alias}',
            onPressed: onCancelDownload,
          ),
      ],
    );
  }

  static String _formatCleanRepoName(String raw) {
    return raw
        .replaceAll(RegExp(r'-MLX-[48]bit$', caseSensitive: false), '')
        .replaceAll(RegExp(r'-preview$', caseSensitive: false), '');
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isActiveOrPausedTransfer = isDownloading || isPaused;
    final String percentageLabel =
        '${(downloadProgress * 100).toStringAsFixed(0)}%';
    final String statusLine =
        downloadStatusDetail != null && downloadStatusDetail!.trim().isNotEmpty
            ? (isPaused
                ? 'Paused ($percentageLabel) · $downloadStatusDetail'
                : 'Downloading $percentageLabel · $downloadStatusDetail')
            : (isPaused
                ? 'Paused ($percentageLabel)'
                : 'Downloading $percentageLabel...');
    final String weightSizeLabel =
        FormattingUtils.formatBytes(alias.weightBytes);
    final bool isSelected = alias == groupValue;

    return Container(
      key: Key('onboarding_official_model_${alias.widgetKeySuffix}'),
      decoration: BoxDecoration(
        color: isSelected && isDownloaded
            ? theme.colorScheme.primaryContainer.withValues(alpha: 0.22)
            : theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.55),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: InkWell(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        onTap: isDownloaded && !isActiveOrPausedTransfer
            ? () => onChanged(alias)
            : null,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 5.5),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Row(
                children: <Widget>[
                  if (tierGlyph != null || tierLabel != null) ...<Widget>[
                    SizedBox(
                      width: 66.0,
                      child: tierLabel != null
                          ? Row(
                              mainAxisSize: MainAxisSize.min,
                              children: <Widget>[
                                OnboardingSvgIcon(
                                  glyph: tierGlyph ??
                                      OnboardingSvgGlyph.modelsCube,
                                  size: 13.5,
                                  color: isSelected && isDownloaded
                                      ? theme.colorScheme.primary
                                      : theme.colorScheme.onSurfaceVariant,
                                  isHighlighted: isSelected && isDownloaded,
                                ),
                                const SizedBox(width: 4.0),
                                Flexible(
                                  child: Text(
                                    tierLabel!,
                                    maxLines: 1,
                                    overflow: TextOverflow.ellipsis,
                                    style: theme.textTheme.labelSmall?.copyWith(
                                      fontWeight: FontWeight.w700,
                                      fontSize: 11.0,
                                    ),
                                  ),
                                ),
                              ],
                            )
                          : const SizedBox.shrink(),
                    ),
                    const SizedBox(width: 5.0),
                  ],
                  Expanded(
                    child: Row(
                      children: <Widget>[
                        Flexible(
                          child: Text(
                            _formatCleanRepoName(alias.repoName),
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: theme.textTheme.bodySmall?.copyWith(
                              fontSize: 12.5,
                              color: theme.colorScheme.onSurface,
                              fontWeight: FontWeight.w600,
                            ),
                          ),
                        ),
                        if (isRecommended && !isDownloaded) ...<Widget>[
                          const SizedBox(width: 4.0),
                          OnboardingSvgIcon(
                            glyph: OnboardingSvgGlyph.recommendedStar,
                            size: 12.0,
                            color: theme.colorScheme.onSurfaceVariant,
                          ),
                        ],
                      ],
                    ),
                  ),
                  if (!isActiveOrPausedTransfer) ...<Widget>[
                    const SizedBox(width: 8.0),
                    Text(
                      weightSizeLabel,
                      maxLines: 1,
                      style: theme.textTheme.labelSmall?.copyWith(
                        fontSize: 11.0,
                        color: theme.colorScheme.onSurfaceVariant
                            .withValues(alpha: 0.85),
                        fontFeatures: const <FontFeature>[
                          FontFeature.tabularFigures(),
                        ],
                      ),
                    ),
                    const SizedBox(width: 8.0),
                  ],
                  if (isActiveOrPausedTransfer)
                    _buildTransferControls(theme)
                  else if (isDownloaded)
                    OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.readyCheck,
                      fallbackIcon: Icons.check_circle_rounded,
                      size: 16.0,
                      color: theme.colorScheme.primary,
                      isHighlighted: true,
                    )
                  else
                    IconButton(
                      key: Key('onboarding_download_${alias.widgetKeySuffix}'),
                      style: IconButton.styleFrom(
                        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                        minimumSize: const Size(26.0, 26.0),
                        padding: EdgeInsets.zero,
                      ),
                      icon: OnboardingSvgIcon(
                        glyph: OnboardingSvgGlyph.download,
                        fallbackIcon: Icons.download_rounded,
                        size: 16.0,
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                      tooltip: 'Download ${alias.alias}',
                      onPressed: onDownloadModel,
                    ),
                ],
              ),
              if (isActiveOrPausedTransfer)
                Padding(
                  padding:
                      const EdgeInsets.only(top: LayoutConstants.spacingTiny),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      LinearProgressIndicator(
                        value: downloadProgress > 0.0 ? downloadProgress : null,
                        minHeight: 3.0,
                      ),
                      const SizedBox(height: LayoutConstants.spacingMicro),
                      Text(
                        statusLine,
                        style: theme.textTheme.labelSmall?.copyWith(
                          color: isPaused
                              ? theme.colorScheme.tertiary
                              : theme.colorScheme.primary,
                          fontFeatures: const <FontFeature>[
                            FontFeature.tabularFigures(),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),
            ],
          ),
        ),
      ),
    );
  }
}

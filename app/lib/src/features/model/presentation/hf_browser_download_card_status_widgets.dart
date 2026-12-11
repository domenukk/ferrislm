part of 'hf_browser_download_card.dart';

/// Shared diagnostic banner displaying a browser WebGPU or storage capability [BrowserModelVerdict].
class BrowserVerdictBanner extends StatelessWidget {
  const BrowserVerdictBanner({
    required this.state,
    this.onAllowBestEffortStorage,
    @visibleForTesting this.debugOriginOverride,
    super.key,
  });

  final HfBrowserDownloadState state;
  final VoidCallback? onAllowBestEffortStorage;
  final Uri? debugOriginOverride;

  /// True when [origin] is plain `http://` on a non-loopback host, where
  /// browsers withhold `navigator.gpu` and `navigator.storage` due to W3C
  /// Secure Context rules rather than a missing hardware GPU adapter.
  @visibleForTesting
  static bool isNonLoopbackPlainHttpOrigin(Uri origin) {
    if (origin.scheme != 'http') {
      return false;
    }
    final String host = origin.host.toLowerCase();
    return host.isNotEmpty &&
        host != 'localhost' &&
        host != '127.0.0.1' &&
        host != '::1' &&
        !host.endsWith('.localhost');
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final BrowserModelVerdict verdict = state.verdict;
    final Uri? effectiveOrigin =
        debugOriginOverride ?? (kIsWeb ? Uri.base : null);
    final bool isInsecureHttpMissingWebGpu = effectiveOrigin != null &&
        verdict.status == BrowserModelVerdictStatus.noWebGpuAdapter &&
        isNonLoopbackPlainHttpOrigin(effectiveOrigin);
    final bool isEffectivelyRunnable = state.isEffectivelyRunnable;
    final bool isSoftNotice = isEffectivelyRunnable ||
        verdict.status == BrowserModelVerdictStatus.persistenceRefused;
    final Color iconColor = isSoftNotice
        ? theme.colorScheme.onSurfaceVariant
        : theme.colorScheme.error;
    final String titleText = state.allowBestEffortStorage &&
            verdict.status == BrowserModelVerdictStatus.persistenceRefused
        ? ToolActionConstants.bestEffortOpfsEnabled
        : (isInsecureHttpMissingWebGpu
            ? 'HTTPS Required for WebGPU'
            : HfBrowserDownloadCard.sanitizeBrowserStorageLabel(
                verdict.status.displayTitle,
              ));
    final String reasonText = isInsecureHttpMissingWebGpu
        ? 'Browsers disable WebGPU and local model storage over plain HTTP. '
            'Open this host via https:// (or http://localhost) to download and run local models.'
        : HfBrowserDownloadCard.sanitizeBrowserStorageLabel(verdict.reason);
    return Container(
      key: const Key(ToolActionConstants.hfBrowserVerdictBannerKey),
      width: double.infinity,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall + 2.0,
      ),
      decoration: BoxDecoration(
        color: isSoftNotice
            ? theme.colorScheme.surfaceContainerHigh.withValues(alpha: 0.55)
            : theme.colorScheme.errorContainer.withValues(alpha: 0.35),
        borderRadius:
            BorderRadius.circular(_HfBrowserDownloadCardState._cardRadius),
      ),
      child: Row(
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.shield,
            size: 18.0,
            color: iconColor,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall + 2.0),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text(
                  titleText,
                  style: theme.textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.w600,
                  ),
                ),
                const SizedBox(height: 2.0),
                Text(
                  reasonText,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ],
            ),
          ),
          if (verdict.status == BrowserModelVerdictStatus.persistenceRefused &&
              !state.allowBestEffortStorage &&
              onAllowBestEffortStorage != null) ...<Widget>[
            const SizedBox(width: LayoutConstants.spacingSmall),
            FilledButton.tonal(
              key: const Key(
                ToolActionConstants.hfAllowBestEffortOpfsButtonKey,
              ),
              onPressed: onAllowBestEffortStorage,
              child: const Text(
                ToolActionConstants.useBestEffortOpfsCacheAction,
              ),
            ),
          ],
        ],
      ),
    );
  }
}

/// Header badge, capability verdict banner, and progress/error status panels for
/// [_HfBrowserDownloadCardState].
extension _HfBrowserDownloadCardStatusExt on _HfBrowserDownloadCardState {
  Widget _buildHeader(
    ThemeData theme,
    HfBrowserDownloadState state,
    bool isDark,
  ) {
    if (!state.isVerifiedInOpfs) {
      return const SizedBox.shrink();
    }
    return Align(
      alignment: Alignment.centerRight,
      child: Container(
        key: const Key(ToolActionConstants.hfOpfsVerifiedBadgeKey),
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingSmall,
          vertical: LayoutConstants.buttonPaddingCompactVertical,
        ),
        decoration: BoxDecoration(
          color: Colors.green.withValues(
            alpha: ThemeConstants.hfVerifiedBadgeBgAlpha,
          ),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.readyCheck,
              fallbackIcon: Icons.verified_rounded,
              size: LayoutConstants.iconSizeMini,
              color: isDark ? Colors.green.shade400 : Colors.green.shade700,
            ),
            const SizedBox(width: LayoutConstants.spacingTiny),
            Text(
              ToolActionConstants.cachedLocallyBadge,
              style: theme.textTheme.labelSmall?.copyWith(
                color: isDark ? Colors.green.shade300 : Colors.green.shade800,
                fontWeight: FontWeight.w700,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildVerdictBanner(HfBrowserDownloadState state) =>
      BrowserVerdictBanner(
        state: state,
        onAllowBestEffortStorage: () => ref
            .read(hfBrowserDownloadProvider.notifier)
            .setAllowBestEffortStorage(true),
      );

  Widget _buildProgressOrErrorStatus(
    BuildContext context,
    ThemeData theme,
    HfBrowserDownloadState state, {
    required bool hasPrunableModels,
  }) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        if (state.isDownloading || state.isVerifiedInOpfs) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingMedium),
          ClipRRect(
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            child: LinearProgressIndicator(
              key: const Key(ToolActionConstants.hfOpfsDownloadProgressBarKey),
              value: state.progressFraction,
              minHeight: LayoutConstants.linearProgressBarHeight,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: <Widget>[
              Text(
                '${state.percentage.toStringAsFixed(0)}%',
                style: const TextStyle(
                  fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
                ),
              ),
              Text(
                '${state.megabytesPerSec.toStringAsFixed(1)} MB/s',
                key: const Key(ToolActionConstants.hfOpfsDownloadSpeedTextKey),
                style: const TextStyle(
                  fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
                ),
              ),
              if (state.etaSecs != null)
                Text(
                  'ETA: ${state.etaSecs}s',
                  key: const Key(ToolActionConstants.hfOpfsDownloadEtaTextKey),
                  style: const TextStyle(
                    fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
                  ),
                ),
            ],
          ),
        ],
        if (state.isFailed && state.errorMessage != null) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingMedium),
          Row(
            children: <Widget>[
              Expanded(
                child: Text(
                  HfBrowserDownloadCard.sanitizeBrowserStorageLabel(
                    state.errorMessage!,
                  ),
                  key:
                      const Key(ToolActionConstants.hfOpfsDownloadErrorTextKey),
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.error,
                  ),
                ),
              ),
              if (hasPrunableModels &&
                  ModelStorageFit.isQuotaErrorMessage(
                      state.errorMessage)) ...<Widget>[
                const SizedBox(width: LayoutConstants.spacingSmall),
                TextButton(
                  key: const Key('hf_error_free_space_button'),
                  onPressed: () => unawaited(FreeSpaceSheet.show(context)),
                  child: const Text('Free space'),
                ),
              ],
            ],
          ),
        ],
      ],
    );
  }
}

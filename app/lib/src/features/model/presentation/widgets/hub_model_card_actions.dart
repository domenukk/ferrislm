part of 'hub_model_card.dart';

/// Strongly-typed snapshot of active download/verification/repack progress for [HubModelCard].
final class HubModelDownloadSnapshot {
  const HubModelDownloadSnapshot({
    required this.determinateValue,
    required this.percentLabel,
    required this.tooltip,
  });

  /// Determinate ring fraction in `(0.0, 1.0]`, or `null` while connecting/indeterminate.
  final double? determinateValue;

  /// Rounded percentage readout (e.g. `'12%'`) when byte/tensor totals are known.
  final String? percentLabel;

  /// Rich tooltip string (`done / total · MB/s` or stage detail).
  final String tooltip;

  static const double _kPercentScale = 100.0;
  static const double _kMinFraction = 0.0;
  static const double _kMaxFraction = 1.0;
  static const int _kMinPercent = 0;
  static const int _kMaxInFlightPercent = 99;
  static const int _kMaxPercent = 100;

  /// Resolves live progress from an active [localItem] (or explicit [localProgress])
  /// with [browserEntry] fallback for WebGPU.
  static HubModelDownloadSnapshot resolve({
    required String repoId,
    ModelItem? localItem,
    DownloadProgress? localProgress,
    required HfRepoDownloadEntry? browserEntry,
  }) {
    final DownloadProgress? effectiveLocalProgress = localItem != null
        ? ((localItem.isDownloading || localItem.isRepacking)
            ? localItem.progress
            : null)
        : localProgress;
    if (effectiveLocalProgress
        case DownloadProgress_Repacking(
          :final int tensorsDone,
          :final int tensorsTotal,
        )) {
      if (tensorsTotal > 0) {
        final bool hasProgress = tensorsDone > 0;
        final double fraction =
            (tensorsDone / tensorsTotal).clamp(_kMinFraction, _kMaxFraction);
        final int maxPct =
            tensorsDone < tensorsTotal ? _kMaxInFlightPercent : _kMaxPercent;
        final int pct =
            (fraction * _kPercentScale).round().clamp(_kMinPercent, maxPct);
        return HubModelDownloadSnapshot(
          determinateValue:
              hasProgress && fraction > _kMinFraction ? fraction : null,
          percentLabel: hasProgress && pct > _kMinPercent ? '$pct%' : null,
          tooltip: 'Optimizing $tensorsDone / $tensorsTotal tensors',
        );
      }
      return HubModelDownloadSnapshot(
        determinateValue: null,
        percentLabel: null,
        tooltip: 'Optimizing $repoId',
      );
    }

    int doneBytes = 0;
    int totalBytes = 0;
    double bytesPerSec = 0.0;
    bool isVerifying = false;

    switch (effectiveLocalProgress) {
      case DownloadProgress_Downloading(
          doneBytes: final BigInt dlDone,
          totalBytes: final BigInt dlTotal,
          :final double bytesPerS,
        ):
        doneBytes = dlDone.toInt();
        totalBytes = dlTotal.toInt();
        bytesPerSec = bytesPerS;
      case DownloadProgress_Verifying(
          bytesDone: final BigInt verifyDone,
          bytesTotal: final BigInt verifyTotal,
        ):
        doneBytes = verifyDone.toInt();
        totalBytes = verifyTotal.toInt();
        isVerifying = true;
      case DownloadProgress_Repacking():
      case DownloadProgress_Ready():
      case DownloadProgress_Failed():
      case null:
        break;
    }

    if (totalBytes <= 0 && browserEntry != null && browserEntry.isDownloading) {
      doneBytes = browserEntry.doneBytes;
      totalBytes = browserEntry.totalBytes;
      bytesPerSec = browserEntry.bytesPerSec;
      isVerifying = false;
    } else if (bytesPerSec <= 0.0 &&
        browserEntry != null &&
        browserEntry.isDownloading &&
        browserEntry.bytesPerSec > 0.0) {
      bytesPerSec = browserEntry.bytesPerSec;
    }

    if (totalBytes > 0) {
      final bool hasProgress = doneBytes > 0;
      final double fraction =
          (doneBytes / totalBytes).clamp(_kMinFraction, _kMaxFraction);
      final int pct = (fraction * _kPercentScale)
          .round()
          .clamp(_kMinPercent, _kMaxInFlightPercent);
      final String doneLabel = FormattingUtils.formatBytes(doneBytes);
      final String totalLabel = FormattingUtils.formatBytes(totalBytes);
      final String speedSegment = bytesPerSec > 0.0
          ? ' · ${FormattingUtils.formatBytesPerSecond(bytesPerSec)}'
          : '';
      final String stagePrefix = isVerifying ? 'Verifying ' : '';
      return HubModelDownloadSnapshot(
        determinateValue:
            hasProgress && fraction > _kMinFraction ? fraction : null,
        percentLabel: hasProgress && pct > _kMinPercent ? '$pct%' : null,
        tooltip: '$stagePrefix$doneLabel / $totalLabel$speedSegment',
      );
    }

    return HubModelDownloadSnapshot(
      determinateValue: null,
      percentLabel: null,
      tooltip: isVerifying ? 'Verifying $repoId' : 'Downloading $repoId',
    );
  }
}

extension _HubModelCardActionsExt on HubModelCard {
  static const double _kActionButtonSize = 28.0;
  static const double _kActionIconSize = 16.0;
  static const double _kProgressRingSize = 18.0;
  static const double _kProgressRingStrokeWidth = 2.2;
  static const double _kPercentReadoutMinWidth = 40.0;
  static const double _kDisabledIconAlpha = 0.35;

  Widget _buildDownloadingControl(ThemeData theme) {
    final DownloadProgress? activeLocalProgress = (localItem != null &&
            (localItem!.isDownloading || localItem!.isRepacking))
        ? localItem!.progress
        : null;
    final HubModelDownloadSnapshot snapshot = HubModelDownloadSnapshot.resolve(
      repoId: item.repoId,
      localItem: localItem,
      localProgress: activeLocalProgress,
      browserEntry: browserDownloadEntry,
    );
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Tooltip(
          message: snapshot.tooltip,
          child: Row(
            key: Key('hub_model_progress_${item.repoId}'),
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              if (snapshot.percentLabel != null) ...<Widget>[
                ConstrainedBox(
                  constraints: const BoxConstraints(
                    minWidth: _kPercentReadoutMinWidth,
                  ),
                  child: Text(
                    snapshot.percentLabel!,
                    key: Key('hub_model_progress_percent_${item.repoId}'),
                    textAlign: TextAlign.end,
                    maxLines: 1,
                    softWrap: false,
                    overflow: TextOverflow.clip,
                    style: theme.textTheme.labelSmall?.copyWith(
                      fontSize: 11.0,
                      fontWeight: FontWeight.w600,
                      color: theme.colorScheme.primary,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
                ),
                const SizedBox(width: 6.0),
              ],
              SizedBox(
                width: _kProgressRingSize,
                height: _kProgressRingSize,
                child: CircularProgressIndicator(
                  key: Key('hub_model_progress_ring_${item.repoId}'),
                  value: snapshot.determinateValue,
                  strokeWidth: _kProgressRingStrokeWidth,
                  semanticsLabel: snapshot.tooltip,
                  semanticsValue: snapshot.percentLabel,
                ),
              ),
            ],
          ),
        ),
        if (onCancelDownload != null) ...<Widget>[
          const SizedBox(width: 2.0),
          IconButton(
            key: Key('hub_model_cancel_${item.repoId}'),
            style: IconButton.styleFrom(
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              minimumSize: const Size(_kActionButtonSize, _kActionButtonSize),
              padding: EdgeInsets.zero,
            ),
            onPressed: onCancelDownload,
            tooltip: HubModelCard.cancelDownloadTooltip,
            icon: Icon(
              Icons.close_rounded,
              size: _kActionIconSize,
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildActionControlImpl(
    ThemeData theme,
    bool isDownloading,
    bool isReady,
  ) {
    if (isPickerMode) {
      return FilledButton.tonal(
        key: Key('hub_model_download_${item.repoId}'),
        style: FilledButton.styleFrom(
          tapTargetSize: MaterialTapTargetSize.shrinkWrap,
          minimumSize: const Size(64.0, _kActionButtonSize),
          padding: const EdgeInsets.symmetric(horizontal: 10.0),
        ),
        onPressed: onActionPressed,
        child: Text(
          isSelectedInPicker ? 'Selected' : 'Select',
          style: const TextStyle(fontSize: 11.5),
        ),
      );
    }
    if (isDownloading) {
      return _buildDownloadingControl(theme);
    }
    if (isReady) {
      return IconButton(
        key: Key('hub_model_download_${item.repoId}'),
        style: IconButton.styleFrom(
          tapTargetSize: MaterialTapTargetSize.shrinkWrap,
          minimumSize: const Size(_kActionButtonSize, _kActionButtonSize),
          padding: EdgeInsets.zero,
        ),
        onPressed: null,
        tooltip: 'Installed',
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.readyCheck,
          fallbackIcon: Icons.check_circle_rounded,
          size: _kActionIconSize,
          color: theme.colorScheme.primary,
          isHighlighted: true,
        ),
      );
    }
    if (!isDownloadAllowed) {
      return IconButton(
        key: Key('hub_model_download_${item.repoId}'),
        style: IconButton.styleFrom(
          tapTargetSize: MaterialTapTargetSize.shrinkWrap,
          minimumSize: const Size(_kActionButtonSize, _kActionButtonSize),
          padding: EdgeInsets.zero,
        ),
        onPressed: null,
        tooltip: HubModelCard.httpsRequiredDownloadTooltip,
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.download,
          fallbackIcon: Icons.download_rounded,
          size: _kActionIconSize,
          color: theme.colorScheme.onSurfaceVariant.withValues(
            alpha: _kDisabledIconAlpha,
          ),
        ),
      );
    }
    if (storageFit != null &&
        storageFit!.isInsufficient &&
        item.compatibilityKind != FlmCompatibilityKindDto.unsupported) {
      return Tooltip(
        message: storageFit!.tooltip,
        child: FilledButton.tonal(
          key: Key('hub_model_download_${item.repoId}'),
          style: FilledButton.styleFrom(
            tapTargetSize: MaterialTapTargetSize.shrinkWrap,
            minimumSize: const Size(0.0, _kActionButtonSize),
            padding: const EdgeInsets.symmetric(horizontal: 10.0),
          ),
          onPressed: storageFit!.canFreeEnoughSpace ? onFreeSpacePressed : null,
          child: Text(
            storageFit!.compactActionLabel,
            style: const TextStyle(
              fontSize: 11.5,
              fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ),
      );
    }
    final bool isUnsupported =
        item.compatibilityKind == FlmCompatibilityKindDto.unsupported;
    final bool isDisabled = isUnsupported || onActionPressed == null;
    return IconButton(
      key: Key('hub_model_download_${item.repoId}'),
      style: IconButton.styleFrom(
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        minimumSize: const Size(_kActionButtonSize, _kActionButtonSize),
        padding: EdgeInsets.zero,
      ),
      onPressed: isDisabled ? null : onActionPressed,
      tooltip: isUnsupported
          ? HubModelCard.unsupportedModelTooltip
          : 'Download ${item.repoId}',
      icon: OnboardingSvgIcon(
        glyph: OnboardingSvgGlyph.download,
        fallbackIcon: Icons.download_rounded,
        size: _kActionIconSize,
        color: isDisabled
            ? theme.colorScheme.onSurfaceVariant.withValues(
                alpha: _kDisabledIconAlpha,
              )
            : theme.colorScheme.onSurfaceVariant,
      ),
    );
  }
}

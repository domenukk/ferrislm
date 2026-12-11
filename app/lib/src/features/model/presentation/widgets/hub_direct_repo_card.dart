import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../models/model_item.dart';
import '../../providers/hf_browser_download_notifier.dart'
    show HfRepoDownloadEntry;
import 'hub_model_card.dart' show HubModelCard, HubModelDownloadSnapshot;

/// Card for direct Hugging Face Hub downloads when the search query matches an `owner/repo` pattern (`L98.D.1`).
class HubDirectRepoDownloadCard extends StatelessWidget {
  const HubDirectRepoDownloadCard({
    required this.repoId,
    required this.onDownload,
    this.onCancelDownload,
    this.localItem,
    this.browserDownloadEntry,
    this.isPickerMode = false,
    this.isDownloadAllowed = true,
    super.key,
  });

  static const Key cardKey = Key('hub_direct_repo_download_card');
  static const Key downloadButtonKey = Key('hub_direct_repo_download_button');
  static const Key cancelButtonKey = Key('hub_direct_repo_cancel_button');
  static const Key progressRingKey = Key('hub_direct_repo_progress_ring');
  static const Key progressPercentKey = Key('hub_direct_repo_progress_percent');
  static const Key readyBadgeKey = Key('hub_direct_repo_ready_indicator');

  static const String _kDotSegment = '.';
  static const String _kParentDotSegment = '..';
  static const String _kSlashSeparator = '/';
  static const String _kColonSeparator = ':';
  static const String _kDefaultSubtitle =
      'Download directly from Hugging Face Hub';
  static const String _kInstalledSubtitle = 'Installed and ready';
  static const String _kInstalledLabel = 'Installed';
  static const String _kSelectLabel = 'Select';
  static const String _kDownloadLabel = 'Download';
  static const double _kPercentReadoutMinWidth = 40.0;
  static const double _kProgressRingSize = 18.0;
  static const double _kProgressRingStrokeWidth = 2.2;
  static const double _kCancelButtonSize = 28.0;
  static const double _kCancelIconSize = 16.0;

  static final RegExp _kRepoIdPattern = RegExp(
    r'^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+(?::[A-Za-z0-9._-]+)?$',
  );

  final String repoId;
  final VoidCallback? onDownload;
  final VoidCallback? onCancelDownload;
  final ModelItem? localItem;
  final HfRepoDownloadEntry? browserDownloadEntry;
  final bool isPickerMode;
  final bool isDownloadAllowed;

  static bool _isInvalidDotSegment(String segment) =>
      segment == _kDotSegment || segment == _kParentDotSegment;

  /// Returns `true` if [query] looks like a canonical Hugging Face repository
  /// identifier (`owner/name` or `owner/name:tag`), rejecting `.` and `..` segments.
  static bool looksLikeRepoId(String query) {
    if (!_kRepoIdPattern.hasMatch(query)) {
      return false;
    }
    final int slashIdx = query.indexOf(_kSlashSeparator);
    final String owner = query.substring(0, slashIdx);
    final String repoAndOptionalTag = query.substring(slashIdx + 1);
    final int colonIdx = repoAndOptionalTag.indexOf(_kColonSeparator);
    final String repo = colonIdx >= 0
        ? repoAndOptionalTag.substring(0, colonIdx)
        : repoAndOptionalTag;
    final String? tag =
        colonIdx >= 0 ? repoAndOptionalTag.substring(colonIdx + 1) : null;
    if (_isInvalidDotSegment(owner) || _isInvalidDotSegment(repo)) {
      return false;
    }
    if (tag != null && _isInvalidDotSegment(tag)) {
      return false;
    }
    return true;
  }

  Widget _buildDownloadingTrailing(
    ThemeData theme,
    HubModelDownloadSnapshot snapshot,
  ) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Tooltip(
          message: snapshot.tooltip,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              if (snapshot.percentLabel != null) ...<Widget>[
                ConstrainedBox(
                  constraints: const BoxConstraints(
                    minWidth: _kPercentReadoutMinWidth,
                  ),
                  child: Text(
                    snapshot.percentLabel!,
                    key: progressPercentKey,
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
                  key: progressRingKey,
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
            key: cancelButtonKey,
            style: IconButton.styleFrom(
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              minimumSize: const Size(_kCancelButtonSize, _kCancelButtonSize),
              padding: EdgeInsets.zero,
            ),
            onPressed: onCancelDownload,
            tooltip: HubModelCard.cancelDownloadTooltip,
            icon: Icon(
              Icons.close_rounded,
              size: _kCancelIconSize,
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ],
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isDownloading = (localItem != null &&
            (localItem!.isDownloading || localItem!.isRepacking)) ||
        (browserDownloadEntry?.isDownloading ?? false);
    final bool isReady = (localItem != null && localItem!.isReady) ||
        (browserDownloadEntry?.isVerified ?? false);
    final bool isBlockedByHttps = !isPickerMode && !isDownloadAllowed;
    final HubModelDownloadSnapshot? downloadSnapshot = isDownloading
        ? HubModelDownloadSnapshot.resolve(
            repoId: repoId,
            localItem: localItem,
            browserEntry: browserDownloadEntry,
          )
        : null;

    final String subtitleText = isDownloading && downloadSnapshot != null
        ? downloadSnapshot.tooltip
        : (isReady ? _kInstalledSubtitle : _kDefaultSubtitle);

    final Widget trailing;
    if (!isPickerMode && isDownloading && downloadSnapshot != null) {
      trailing = _buildDownloadingTrailing(theme, downloadSnapshot);
    } else if (!isPickerMode && isReady) {
      trailing = FilledButton.tonalIcon(
        key: readyBadgeKey,
        onPressed: null,
        icon: Icon(
          Icons.check_circle_rounded,
          size: LayoutConstants.iconSizeSmall,
          color: theme.colorScheme.primary,
        ),
        label: const Text(_kInstalledLabel),
      );
    } else {
      final Widget actionButton = FilledButton.icon(
        key: downloadButtonKey,
        icon: const Icon(
          Icons.download,
          size: LayoutConstants.iconSizeSmall,
        ),
        label: Text(
          isPickerMode ? _kSelectLabel : _kDownloadLabel,
        ),
        onPressed: isBlockedByHttps ? null : onDownload,
      );
      trailing = isBlockedByHttps
          ? Tooltip(
              message: HubModelCard.httpsRequiredDownloadTooltip,
              child: actionButton,
            )
          : actionButton;
    }

    return Card(
      key: cardKey,
      margin: const EdgeInsets.only(bottom: LayoutConstants.spacingSmall),
      child: ListTile(
        dense: true,
        leading: Icon(
          isReady ? Icons.check_circle_outline : Icons.cloud_download_outlined,
          color: theme.colorScheme.primary,
        ),
        title: Text(
          repoId,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: theme.textTheme.titleSmall?.copyWith(
            fontWeight: FontWeight.w600,
          ),
        ),
        subtitle: Text(
          subtitleText,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
        ),
        trailing: trailing,
      ),
    );
  }
}

import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../rust/api/dto.dart';
import '../models/execution_banner_notice.dart';

/// Top notice card shown when inference runs on a degraded path (CPU, mock) or
/// when the backend capability probe failed and the execution path is unknown.
///
/// Raw diagnostics are collapsed behind a "Details" toggle; the card can be
/// retried (probe failures) and dismissed (see `executionBannerDismissalProvider`).
class ExecutionPathBanner extends StatefulWidget {
  static const Key errorKey = Key('execution_path_banner_error');
  static const Key warningKey = Key('execution_path_banner_warning');
  static const Key retryKey = Key('execution_path_banner_retry');
  static const Key dismissKey = Key('execution_path_banner_dismiss');
  static const Key detailsToggleKey = Key('execution_path_banner_details');
  static const Key detailsTextKey = Key('execution_path_banner_details_text');

  final ExecutionBannerNotice? notice;
  final VoidCallback? onRetry;
  final VoidCallback? onDismiss;

  /// Banner for a successfully probed [executionPath]; renders nothing for
  /// healthy paths.
  ExecutionPathBanner({
    super.key,
    required ExecutionPath executionPath,
    this.onDismiss,
  })  : notice = ExecutionBannerNotice.forExecutionPath(executionPath),
        onRetry = null;

  /// Banner for a failed capability probe; the execution path is unknown.
  ExecutionPathBanner.error({
    super.key,
    required Object probeError,
    this.onRetry,
    this.onDismiss,
  }) : notice = ProbeFailureNotice(probeError);

  @override
  State<ExecutionPathBanner> createState() => _ExecutionPathBannerState();
}

class _ExecutionPathBannerState extends State<ExecutionPathBanner> {
  bool _detailsExpanded = false;

  @override
  void didUpdateWidget(covariant ExecutionPathBanner oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.notice != widget.notice) {
      _detailsExpanded = false;
    }
  }

  @override
  Widget build(BuildContext context) {
    final ExecutionBannerNotice? notice = widget.notice;
    if (notice == null) {
      return const SizedBox.shrink();
    }
    final _BannerPalette palette = _BannerPalette.of(
      Theme.of(context).colorScheme,
      notice.severity,
    );
    final String? details = notice.details;

    return Semantics(
      liveRegion: true,
      label: '${notice.headline}. ${notice.summary}',
      child: Padding(
        padding: const EdgeInsets.fromLTRB(
          LayoutConstants.spacingMedium,
          LayoutConstants.spacingSmall,
          LayoutConstants.spacingMedium,
          0,
        ),
        child: Material(
          key: switch (notice.severity) {
            ExecutionBannerSeverity.error => ExecutionPathBanner.errorKey,
            ExecutionBannerSeverity.warning => ExecutionPathBanner.warningKey,
          },
          color: palette.background,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
          child: Padding(
            padding: const EdgeInsets.fromLTRB(
              LayoutConstants.spacingMedium,
              LayoutConstants.spacingSmall,
              LayoutConstants.spacingSmall,
              LayoutConstants.spacingSmall,
            ),
            child: LayoutBuilder(
              builder: (BuildContext context, BoxConstraints constraints) {
                final bool compact =
                    constraints.maxWidth < LayoutConstants.phoneBreakpoint;
                final List<Widget> actions = _buildActions(
                  palette,
                  details,
                  compact: compact,
                );
                return Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    _buildHeaderRow(
                      context,
                      notice,
                      palette,
                      inlineActions: actions,
                      compact: compact,
                    ),
                    if (_detailsExpanded && details != null)
                      _buildDetails(context, details, palette),
                  ],
                );
              },
            ),
          ),
        ),
      ),
    );
  }

  static const double _stackActionsBreakpoint = 460.0;

  Widget _buildHeaderRow(
    BuildContext context,
    ExecutionBannerNotice notice,
    _BannerPalette palette, {
    required List<Widget> inlineActions,
    required bool compact,
  }) {
    final TextTheme textTheme = Theme.of(context).textTheme;
    final Widget titleAndSummary = Expanded(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Text(
            notice.headline,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: textTheme.titleSmall?.copyWith(
              color: palette.foreground,
              fontWeight: FontWeight.w600,
            ),
          ),
          Text(
            notice.summary,
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
            style: textTheme.bodySmall?.copyWith(color: palette.foreground),
          ),
        ],
      ),
    );
    final Widget? dismissButton = widget.onDismiss != null
        ? IconButton(
            key: ExecutionPathBanner.dismissKey,
            tooltip: StringConstants.bannerDismiss,
            onPressed: widget.onDismiss,
            constraints: const BoxConstraints(
              minWidth: LayoutConstants.minTouchTargetSize,
              minHeight: LayoutConstants.minTouchTargetSize,
            ),
            icon: const Icon(Icons.close, size: LayoutConstants.iconSizeSmall),
            color: palette.foreground,
          )
        : null;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool stackActions =
            constraints.maxWidth < _stackActionsBreakpoint &&
                inlineActions.isNotEmpty;
        if (stackActions) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Row(
                crossAxisAlignment: CrossAxisAlignment.center,
                children: <Widget>[
                  Icon(
                    palette.icon,
                    size: compact
                        ? LayoutConstants.iconSizeSmall
                        : LayoutConstants.iconSizeMedium,
                    color: palette.foreground,
                  ),
                  SizedBox(
                    width: compact
                        ? LayoutConstants.spacingSmall
                        : LayoutConstants.spacingMedium,
                  ),
                  titleAndSummary,
                  if (dismissButton != null) ...<Widget>[
                    const SizedBox(width: LayoutConstants.spacingTiny),
                    dismissButton,
                  ],
                ],
              ),
              const SizedBox(height: LayoutConstants.spacingTiny),
              Row(
                mainAxisAlignment: MainAxisAlignment.end,
                children: inlineActions,
              ),
            ],
          );
        }

        return Row(
          crossAxisAlignment: CrossAxisAlignment.center,
          children: <Widget>[
            Icon(
              palette.icon,
              size: compact
                  ? LayoutConstants.iconSizeSmall
                  : LayoutConstants.iconSizeMedium,
              color: palette.foreground,
            ),
            SizedBox(
              width: compact
                  ? LayoutConstants.spacingSmall
                  : LayoutConstants.spacingMedium,
            ),
            titleAndSummary,
            const SizedBox(width: LayoutConstants.spacingTiny),
            ...inlineActions,
            if (dismissButton != null) dismissButton,
          ],
        );
      },
    );
  }

  /// Details toggle and retry rendered inline with compact density on mobile.
  List<Widget> _buildActions(
    _BannerPalette palette,
    String? details, {
    required bool compact,
  }) {
    return <Widget>[
      if (details != null)
        TextButton(
          key: ExecutionPathBanner.detailsToggleKey,
          onPressed: () => setState(() => _detailsExpanded = !_detailsExpanded),
          style: TextButton.styleFrom(
            foregroundColor: palette.foreground,
            visualDensity: compact ? VisualDensity.compact : null,
          ),
          child: Text(
            _detailsExpanded
                ? StringConstants.bannerHideDetails
                : StringConstants.bannerShowDetails,
          ),
        ),
      if (widget.onRetry != null) ...<Widget>[
        if (compact) const SizedBox(width: LayoutConstants.spacingTiny),
        FilledButton.tonalIcon(
          key: ExecutionPathBanner.retryKey,
          onPressed: widget.onRetry,
          style: compact
              ? FilledButton.styleFrom(visualDensity: VisualDensity.compact)
              : null,
          icon: const Icon(Icons.refresh, size: LayoutConstants.iconSizeSmall),
          label: const Text(StringConstants.bannerRetry),
        ),
      ],
    ];
  }

  Widget _buildDetails(
    BuildContext context,
    String details,
    _BannerPalette palette,
  ) {
    return Padding(
      padding: const EdgeInsets.only(top: LayoutConstants.spacingSmall),
      child: Container(
        width: double.infinity,
        padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
        decoration: BoxDecoration(
          color: palette.detailsBackground,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        ),
        child: SelectableText(
          details,
          key: ExecutionPathBanner.detailsTextKey,
          style: Theme.of(context).textTheme.bodySmall?.copyWith(
                color: palette.foreground,
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              ),
        ),
      ),
    );
  }
}

/// Theme-derived colours for one [ExecutionBannerSeverity].
class _BannerPalette {
  /// Opacity of the foreground tint used behind the raw details block.
  static const double _detailsTintAlpha = 0.08;

  final Color background;
  final Color foreground;
  final Color detailsBackground;
  final IconData icon;

  const _BannerPalette._({
    required this.background,
    required this.foreground,
    required this.detailsBackground,
    required this.icon,
  });

  factory _BannerPalette.of(
    ColorScheme scheme,
    ExecutionBannerSeverity severity,
  ) {
    final (
      Color background,
      Color foreground,
      IconData icon,
    ) = switch (severity) {
      ExecutionBannerSeverity.error => (
          scheme.errorContainer,
          scheme.onErrorContainer,
          Icons.error_outline,
        ),
      ExecutionBannerSeverity.warning => (
          scheme.tertiaryContainer,
          scheme.onTertiaryContainer,
          Icons.warning_amber_rounded,
        ),
    };
    return _BannerPalette._(
      background: background,
      foreground: foreground,
      detailsBackground: foreground.withValues(alpha: _detailsTintAlpha),
      icon: icon,
    );
  }
}

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/artifacts_and_console_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../../core/utils/formatting_utils.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../models/tool_visualization.dart';
import 'tool_visualization_strings.dart';

export 'tool_visualization_strings.dart';

/// Compact shell execution card: command, exit code, duration, stdout/stderr (`ShellCommandCard`).
class ShellCommandCard extends StatelessWidget {
  const ShellCommandCard({
    required this.result,
    this.embeddedInToolCard = false,
    super.key,
  });

  final ShellCommandVisualization result;
  final bool embeddedInToolCard;

  static const double _headerBgAlpha = 0.42;
  static const double _embeddedHeaderBgAlpha = 0.28;
  static const double _statusPillAlpha = 0.14;
  static const double _statusBadgeVerticalPad = 2.0;
  static const double _statusBadgeIconSize = 12.0;
  static const double _statusBadgeGap = 4.0;
  static const double _cwdTopSpacing = 2.0;
  static const double _copyButtonMinExtent = 24.0;
  static const int _copySnackBarSeconds = 1;

  Future<void> _copyOutput(BuildContext context, String textToCopy) async {
    await Clipboard.setData(ClipboardData(text: textToCopy));
    if (context.mounted) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        const SnackBar(
          content: Text(StringConstants.copiedToClipboard),
          duration: Duration(seconds: _copySnackBarSeconds),
        ),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool ok = result.succeeded;
    final Color statusColor =
        ok ? ThemeConstants.budgetGreenColor : theme.colorScheme.error;
    final TextStyle? monoStyle = theme.textTheme.bodySmall?.copyWith(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
    );
    final String combinedCopyText = <String>[
      if (result.command.isNotEmpty)
        '${ArtifactsAndConsoleConstants.commandLinePrefix}${result.command}',
      if (result.stdout.isNotEmpty) result.stdout,
      if (result.stderr.isNotEmpty) result.stderr,
    ].join('\n');

    return Container(
      margin: embeddedInToolCard
          ? EdgeInsets.zero
          : const EdgeInsets.symmetric(vertical: LayoutConstants.spacingTiny),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        borderRadius: BorderRadius.circular(
          embeddedInToolCard
              ? LayoutConstants.radiusSmall
              : LayoutConstants.radiusMedium,
        ),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          _buildHeaderSection(
            context,
            theme,
            ok: ok,
            statusColor: statusColor,
            monoStyle: monoStyle,
            combinedCopyText: combinedCopyText,
          ),
          Padding(
            padding: EdgeInsets.all(
              embeddedInToolCard
                  ? LayoutConstants.spacingSmall
                  : LayoutConstants.spacingMedium,
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                if (result.stdout.isNotEmpty || result.stderr.isEmpty)
                  _ShellStreamSection(
                    label: ToolVisualizationStrings.shellStdoutLabel,
                    text: result.stdout,
                    theme: theme,
                    showLabel: result.stderr.isNotEmpty,
                  ),
                if (result.stderr.isNotEmpty) ...<Widget>[
                  if (result.stdout.isNotEmpty)
                    const SizedBox(height: LayoutConstants.spacingSmall),
                  _ShellStreamSection(
                    label: ToolVisualizationStrings.shellStderrLabel,
                    text: result.stderr,
                    theme: theme,
                    labelColor: theme.colorScheme.error,
                    isErrorStream: true,
                    showLabel: true,
                  ),
                ],
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildHeaderSection(
    BuildContext context,
    ThemeData theme, {
    required bool ok,
    required Color statusColor,
    required TextStyle? monoStyle,
    required String combinedCopyText,
  }) {
    final String? cwd = result.cwd;
    return Container(
      padding: EdgeInsets.symmetric(
        horizontal: embeddedInToolCard
            ? LayoutConstants.spacingSmall
            : LayoutConstants.spacingMedium,
        vertical: embeddedInToolCard
            ? LayoutConstants.spacingTiny
            : LayoutConstants.spacingSmall,
      ),
      color: theme.colorScheme.surfaceContainerHighest.withValues(
        alpha: embeddedInToolCard ? _embeddedHeaderBgAlpha : _headerBgAlpha,
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Row(
            crossAxisAlignment: CrossAxisAlignment.center,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.gpuSilicon,
                fallbackIcon: Icons.terminal_rounded,
                size: 13.5,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              const SizedBox(width: LayoutConstants.spacingTiny),
              if (result.command.isNotEmpty) ...<Widget>[
                Text(
                  ArtifactsAndConsoleConstants.commandLinePrefix,
                  style: monoStyle?.copyWith(
                    color: theme.colorScheme.primary,
                    fontWeight: FontWeight.w700,
                  ),
                ),
                Expanded(
                  child: SelectableText(
                    result.command,
                    style: monoStyle?.copyWith(
                      fontWeight: FontWeight.w600,
                      color: theme.colorScheme.onSurface,
                    ),
                  ),
                ),
              ] else
                const Spacer(),
              const SizedBox(width: LayoutConstants.spacingTiny),
              _buildExitCodePill(theme, ok: ok, statusColor: statusColor),
              if (!embeddedInToolCard && result.durationMs > 0) ...<Widget>[
                const SizedBox(width: LayoutConstants.spacingSmall),
                Text(
                  FormattingUtils.formatDuration(
                    Duration(milliseconds: result.durationMs),
                  ),
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                ),
              ],
              if (result.truncated) ...<Widget>[
                const SizedBox(width: LayoutConstants.spacingTiny),
                OutputTruncatedBadge(theme: theme),
              ],
              const SizedBox(width: LayoutConstants.spacingTiny),
              _buildCopyIconButton(context, theme, combinedCopyText),
            ],
          ),
          if (cwd != null && cwd.isNotEmpty) ...<Widget>[
            const SizedBox(height: _cwdTopSpacing),
            Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.localFolder,
                  size: 11.0,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
                const SizedBox(width: 4.0),
                Flexible(
                  child: Text(
                    cwd,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    ),
                  ),
                ),
              ],
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildExitCodePill(
    ThemeData theme, {
    required bool ok,
    required Color statusColor,
  }) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: _statusBadgeVerticalPad,
      ),
      decoration: BoxDecoration(
        color: statusColor.withValues(alpha: _statusPillAlpha),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            ok
                ? Icons.check_circle_outline_rounded
                : Icons.error_outline_rounded,
            size: _statusBadgeIconSize,
            color: statusColor,
          ),
          const SizedBox(width: _statusBadgeGap),
          Text(
            '${result.exitCode}',
            style: theme.textTheme.labelSmall?.copyWith(
              color: statusColor,
              fontWeight: FontWeight.w700,
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildCopyIconButton(
    BuildContext context,
    ThemeData theme,
    String combinedCopyText,
  ) {
    return IconButton(
      icon: Icon(
        Icons.copy_rounded,
        size: LayoutConstants.iconSizeSmall,
        color: theme.colorScheme.onSurfaceVariant,
      ),
      tooltip: StringConstants.copyMessage,
      visualDensity: VisualDensity.compact,
      padding: EdgeInsets.zero,
      constraints: const BoxConstraints(
        minWidth: _copyButtonMinExtent,
        minHeight: _copyButtonMinExtent,
      ),
      onPressed: () => _copyOutput(context, combinedCopyText),
    );
  }
}

class _ShellStreamSection extends StatelessWidget {
  const _ShellStreamSection({
    required this.label,
    required this.text,
    required this.theme,
    this.labelColor,
    this.isErrorStream = false,
    this.showLabel = true,
  });

  static const double _errorContainerAlpha = 0.16;
  static const double _streamLabelBottomGap = 2.0;

  final String label;
  final String text;
  final ThemeData theme;
  final Color? labelColor;
  final bool isErrorStream;
  final bool showLabel;

  @override
  Widget build(BuildContext context) {
    final Widget streamText = ConstrainedBox(
      constraints: const BoxConstraints(
        maxHeight: LayoutConstants.codeCardMaxHeight,
      ),
      child: SingleChildScrollView(
        child: SelectableText(
          text.isEmpty ? ToolVisualizationStrings.shellNoOutput : text,
          style: theme.textTheme.bodySmall?.copyWith(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            color: text.isEmpty
                ? theme.colorScheme.onSurfaceVariant
                : (isErrorStream
                    ? theme.colorScheme.error
                    : theme.colorScheme.onSurface),
          ),
        ),
      ),
    );

    return Container(
      padding: isErrorStream
          ? const EdgeInsets.all(LayoutConstants.spacingSmall)
          : EdgeInsets.zero,
      decoration: isErrorStream
          ? BoxDecoration(
              color: theme.colorScheme.errorContainer.withValues(
                alpha: _errorContainerAlpha,
              ),
              borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
            )
          : null,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          if (showLabel) ...<Widget>[
            Text(
              label,
              style: theme.textTheme.labelSmall?.copyWith(
                color: labelColor ?? theme.colorScheme.onSurfaceVariant,
                fontWeight: FontWeight.w600,
              ),
            ),
            const SizedBox(height: _streamLabelBottomGap),
          ],
          streamText,
        ],
      ),
    );
  }
}

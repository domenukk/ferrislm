import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../rust/api/dto.dart';

/// Banner presenting plain-language device compute/backend capability check results.
///
/// Renders one of three explicit states: the probed [ExecutionPath], a probe
/// failure ([capabilityError]) with an optional retry action, or "probing" while
/// neither is known yet. It never guesses an execution path.
class CapabilityCheckBanner extends StatelessWidget {
  /// Text shown while the capability probe has not completed.
  static const String probingMessage =
      ToolActionConstants.probingComputeCapabilities;

  /// Prefix for the capability probe failure message.
  static const String errorPrefix =
      ToolActionConstants.capabilityProbeFailedPrefix;

  /// Label of the retry action in the error state.
  static const String retryLabel = ToolActionConstants.retryAction;

  final ExecutionPath? executionPath;
  final String? capabilityError;
  final VoidCallback? onRetry;

  const CapabilityCheckBanner({
    super.key,
    this.executionPath,
    this.capabilityError,
    this.onRetry,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final ExecutionPath? path = executionPath;
    final String? error = capabilityError;

    if (path == null && error != null) {
      return _buildErrorState(theme, error);
    }
    if (path == null) {
      return _buildProbingState(theme);
    }

    final isDark = theme.brightness == Brightness.dark;
    final isWarn =
        path == ExecutionPath.cpuReference || path == ExecutionPath.mock;
    final bgColor = isWarn
        ? (isDark
            ? ThemeConstants.yoloAmberDeep.withValues(
                alpha: ThemeConstants.capabilityBgAlphaDark,
              )
            : ThemeConstants.executionBannerColor)
        : ThemeConstants.budgetGreenColor.withValues(
            alpha: isDark
                ? ThemeConstants.capabilityBgAlphaDark
                : ThemeConstants.capabilityBgAlphaLight,
          );
    final fgColor = isWarn
        ? (isDark
            ? ThemeConstants.yoloAmberLight
            : ThemeConstants.executionBannerTextColor)
        : (isDark
            ? ThemeConstants.githubTextGreenDark
            : ThemeConstants.githubTextGreenLight);

    final String message;
    final IconData icon;
    switch (path) {
      case ExecutionPath.gpuVulkan:
        message = StringConstants.capabilityCheckPass;
        icon = Icons.check_circle_outline;
      case ExecutionPath.remote:
        message = StringConstants.capabilityCheckRemote;
        icon = Icons.cloud_done_outlined;
      case ExecutionPath.webGpu:
        message = StringConstants.capabilityCheckWebGpu;
        icon = Icons.bolt_outlined;
      case ExecutionPath.mock:
        message = StringConstants.capabilityCheckMock;
        icon = Icons.science_outlined;
      case ExecutionPath.cpuReference:
        message = StringConstants.capabilityCheckWarn;
        icon = Icons.warning_amber_rounded;
    }

    return _buildContainer(
      theme,
      bgColor: bgColor,
      fgColor: fgColor,
      leading: Icon(icon, size: LayoutConstants.iconSizeMedium, color: fgColor),
      message: message,
    );
  }

  Widget _buildProbingState(ThemeData theme) {
    final Color fgColor = theme.colorScheme.onSurfaceVariant;
    return _buildContainer(
      theme,
      key: const Key(ToolActionConstants.capabilityCheckProbingKey),
      bgColor: theme.colorScheme.surfaceContainerHighest,
      fgColor: fgColor,
      leading: SizedBox(
        width: LayoutConstants.iconSizeMedium,
        height: LayoutConstants.iconSizeMedium,
        child: CircularProgressIndicator(
          strokeWidth: LayoutConstants.progressIndicatorStrokeWidth,
          color: fgColor,
        ),
      ),
      message: probingMessage,
    );
  }

  Widget _buildErrorState(ThemeData theme, String error) {
    final Color fgColor = theme.colorScheme.onErrorContainer;
    return _buildContainer(
      theme,
      key: const Key(ToolActionConstants.capabilityCheckErrorKey),
      bgColor: theme.colorScheme.errorContainer,
      fgColor: fgColor,
      leading: Icon(
        Icons.error_outline,
        size: LayoutConstants.iconSizeMedium,
        color: fgColor,
      ),
      message: '$errorPrefix$error',
      trailing: onRetry == null
          ? null
          : FilledButton.tonal(
              key: const Key(ToolActionConstants.capabilityCheckRetryKey),
              onPressed: onRetry,
              style: FilledButton.styleFrom(
                foregroundColor: fgColor,
                backgroundColor: fgColor.withValues(
                  alpha: ThemeConstants.capabilityBorderAlpha,
                ),
                padding: const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.spacingMedium,
                  vertical: LayoutConstants.spacingTiny,
                ),
                minimumSize: const Size(
                  0,
                  LayoutConstants.compactButtonRowHeight,
                ),
              ),
              child: const Text(
                retryLabel,
                style: TextStyle(fontWeight: FontWeight.bold),
              ),
            ),
    );
  }

  Widget _buildContainer(
    ThemeData theme, {
    Key? key,
    required Color bgColor,
    required Color fgColor,
    required Widget leading,
    required String message,
    Widget? trailing,
  }) {
    return Container(
      key: key,
      width: double.infinity,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingLarge,
        vertical: LayoutConstants.spacingMedium,
      ),
      decoration: BoxDecoration(
        color: bgColor,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        border: Border.all(
          color: fgColor.withValues(
            alpha: ThemeConstants.capabilityBorderAlpha,
          ),
        ),
      ),
      child: Row(
        children: <Widget>[
          leading,
          const SizedBox(width: LayoutConstants.spacingMedium),
          Expanded(
            child: Text(
              message,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: fgColor,
                fontWeight: FontWeight.w500,
              ),
            ),
          ),
          if (trailing != null) ...<Widget>[
            const SizedBox(width: LayoutConstants.spacingSmall),
            trailing,
          ],
        ],
      ),
    );
  }
}

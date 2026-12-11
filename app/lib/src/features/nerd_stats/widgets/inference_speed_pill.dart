import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';

/// Strongly-typed inference telemetry snapshot streamed at 10Hz (`InferenceTelemetryEvent`, `L47.2`).
@immutable
class InferenceTelemetryEvent {
  const InferenceTelemetryEvent({
    required this.prefillTokensPerSec,
    required this.timeToFirstTokenMs,
    required this.decodeTokensPerSec,
    required this.msPerToken,
    required this.vramUsedBytes,
    required this.ramUsedBytes,
    required this.backendLabel,
    this.expertCacheHitRate,
  });

  final double prefillTokensPerSec;
  final double timeToFirstTokenMs;
  final double decodeTokensPerSec;
  final double msPerToken;
  final int vramUsedBytes;
  final int ramUsedBytes;
  final double? expertCacheHitRate;
  final String backendLabel;

  /// Formats the header speed pill string (`⚡ 42.8 tok/s | TTFT 180ms | Cache 96.4% | WebGPU`).
  ///
  /// When [compact] is true, returns concise speed and TTFT (`⚡ 42.8 tok/s | TTFT 180ms`) to
  /// prevent text clipping on mobile viewports.
  String formatHeaderPill({bool compact = false}) {
    final String speed = decodeTokensPerSec > 0
        ? '${StringConstants.speedPillPrefix}${decodeTokensPerSec.toStringAsFixed(1)} ${StringConstants.tokensPerSecUnit}'
        : '${StringConstants.speedPillPrefix}unknown';
    final String ttft = timeToFirstTokenMs > 0
        ? '${StringConstants.speedPillTtftPrefix}${timeToFirstTokenMs.toStringAsFixed(0)}${StringConstants.speedPillMsUnit}'
        : '${StringConstants.speedPillTtftPrefix}unknown';
    if (compact) {
      return '$speed${StringConstants.speedPillSeparator}$ttft';
    }
    final double? hitRate = expertCacheHitRate;
    if (hitRate != null) {
      final String cache = hitRate >= 0
          ? '${StringConstants.speedPillCachePrefix}${(hitRate * LayoutConstants.percentageScale).toStringAsFixed(1)}${StringConstants.speedPillPercentUnit}'
          : '${StringConstants.speedPillCachePrefix}unknown';
      return '$speed${StringConstants.speedPillSeparator}$ttft${StringConstants.speedPillSeparator}$cache${StringConstants.speedPillSeparator}$backendLabel';
    }
    return '$speed${StringConstants.speedPillSeparator}$ttft${StringConstants.speedPillSeparator}$backendLabel';
  }
}

/// Real-time 10Hz Live Speed Pill widget rendering [`InferenceTelemetryEvent`] (`L47.2`).
class InferenceSpeedPill extends StatelessWidget {
  const InferenceSpeedPill({
    required this.telemetry,
    this.onTap,
    this.compact,
    super.key,
  });

  final InferenceTelemetryEvent telemetry;
  final VoidCallback? onTap;
  final bool? compact;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool effectiveCompact = compact ??
        (MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint);

    return InkWell(
      key: const Key(ToolActionConstants.inferenceSpeedPillKey),
      borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingTiny,
        ),
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          color: theme.colorScheme.surfaceContainerHighest.withValues(
            alpha: 0.65,
          ),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.bolt,
              fallbackIcon: Icons.bolt_rounded,
              size: LayoutConstants.iconSizeMiniExtra,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(width: LayoutConstants.badgeActionGap),
            Flexible(
              child: Text(
                telemetry.formatHeaderPill(compact: effectiveCompact),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

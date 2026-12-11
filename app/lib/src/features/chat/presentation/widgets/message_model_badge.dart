import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/utils/formatting_utils.dart';
import '../../../model/domain/checkpoint_format_kind.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../models/message_model_binding.dart';
import '../../models/message_stats.dart';

/// Pill badge rendering the per-message model binding and routing reason (`L100.C.2`).
class MessageModelBadge extends StatelessWidget {
  final MessageModelBinding binding;

  /// The model name gets the larger share of a narrow bubble; the routing
  /// reason ("Auto", "Pinned") is short and truncates first.
  static const int _modelNameFlex = 2;
  static const int _reasonFlex = 1;

  const MessageModelBadge({
    super.key,
    required this.binding,
  });

  static String _normalizeReason(String raw) {
    final trimmed = raw.trim();
    if (trimmed.isEmpty ||
        trimmed == ToolActionConstants.defaultRoutingReason) {
      return ToolActionConstants.autoReasonLabel;
    }
    if (trimmed == ToolActionConstants.userPinnedRoutingReason) {
      return ToolActionConstants.pinnedReasonLabel;
    }
    return trimmed;
  }

  static const double _kXLargeTierMinBillions = 20.0;
  static const double _kLargeTierMinBillions = 10.0;
  static const double _kMediumTierMinBillions = 5.5;
  static const double _kSmallTierMinBillions = 1.5;

  static OnboardingSvgGlyph _glyphForModelId(String rawId) {
    final String trimmed = rawId.trim();
    final String lower = trimmed.toLowerCase();
    final double? billions =
        StructuralModelMetadataParser.extractBillionParameters(trimmed);
    if (lower.startsWith('cloud:') || lower.startsWith('remote:')) {
      if ((billions != null && billions >= _kXLargeTierMinBillions) ||
          lower.contains('large')) {
        return OnboardingSvgGlyph.tierCloudLarge;
      }
      return OnboardingSvgGlyph.tierCloudSmall;
    }
    if (lower.startsWith('os/') || lower.startsWith('os:')) {
      return OnboardingSvgGlyph.gpuSilicon;
    }
    if (billions != null && billions > 0) {
      if (billions >= _kXLargeTierMinBillions) {
        return OnboardingSvgGlyph.tierXLarge;
      }
      if (billions >= _kLargeTierMinBillions) {
        return OnboardingSvgGlyph.tierLarge;
      }
      if (billions >= _kMediumTierMinBillions) {
        return OnboardingSvgGlyph.tierMedium;
      }
      if (billions >= _kSmallTierMinBillions) {
        return OnboardingSvgGlyph.tierSmall;
      }
      return OnboardingSvgGlyph.tierTiny;
    }
    final String? activeMoe =
        StructuralModelMetadataParser.extractActiveMoeParams(
      trimmed,
      const <String>[],
    );
    if (activeMoe != null) {
      final double? activeBillions =
          StructuralModelMetadataParser.extractBillionParameters(
        activeMoe.substring(1),
      );
      if (activeBillions != null && activeBillions >= 3.0) {
        return OnboardingSvgGlyph.tierXLarge;
      }
      return OnboardingSvgGlyph.tierMedium;
    }
    if (lower.contains('tiny')) {
      return OnboardingSvgGlyph.tierTiny;
    }
    return OnboardingSvgGlyph.gpuSilicon;
  }

  static String _displayModelName(String modelId) {
    final String lower = modelId.trim().toLowerCase();
    if (lower.startsWith('os/apple-foundation-models')) {
      return 'Apple Intelligence';
    }
    if (lower.startsWith('os/android-gemini-nano')) {
      return 'Gemini Nano';
    }
    if (lower.startsWith('os/web-prompt-api')) {
      return 'Browser AI';
    }
    return modelId;
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final normalizedReason = _normalizeReason(binding.reason);
    final String displayLabel = _displayModelName(binding.modelId);

    final mutedColor = theme.colorScheme.onSurfaceVariant;
    final subtleColor = theme.colorScheme.onSurfaceVariant;

    return Container(
      key: const Key('message_model_badge'),
      padding: const EdgeInsets.symmetric(horizontal: 2.0, vertical: 1.5),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: _glyphForModelId(binding.modelId),
            fallbackIcon: Icons.memory_rounded,
            size: LayoutConstants.fontSizeCaption,
            color: subtleColor,
          ),
          const SizedBox(width: LayoutConstants.spacingTiny),
          Flexible(
            flex: _modelNameFlex,
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 180.0),
              child: Text(
                displayLabel,
                key: const Key('message_model_badge_name'),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontSize: LayoutConstants.fontSizeCaption,
                  fontWeight: FontWeight.w600,
                  color: mutedColor,
                  letterSpacing: 0.1,
                ),
              ),
            ),
          ),
          if (normalizedReason.isNotEmpty) ...<Widget>[
            const SizedBox(width: LayoutConstants.badgeActionGap),
            Flexible(
              flex: _reasonFlex,
              child: Text(
                '· $normalizedReason',
                key: const Key('message_model_badge_reason'),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontSize: LayoutConstants.fontSizeBadgeAction,
                  fontWeight: FontWeight.w400,
                  color: subtleColor,
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }
}

/// Compact expandable summary chip shown below older assistant messages when
/// the full [MessageActionsBar] is auto-collapsed after subsequent replies.
class CollapsedTurnMetaChip extends StatelessWidget {
  final String messageId;
  final MessageStats? stats;
  final MessageModelBinding? modelBinding;
  final VoidCallback onToggleExpand;
  final VoidCallback? onOpenStats;

  const CollapsedTurnMetaChip({
    super.key,
    required this.messageId,
    required this.stats,
    this.modelBinding,
    required this.onToggleExpand,
    this.onOpenStats,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final muted = theme.colorScheme.onSurfaceVariant;
    final statsVal = stats;
    final int effectiveTokens = statsVal != null
        ? (statsVal.totalTokens > 0
            ? statsVal.totalTokens
            : (statsVal.promptTokens + statsVal.completionTokens))
        : 0;
    final String? statsSummary = statsVal != null
        ? '${statsVal.tokensPerSecond.toStringAsFixed(1)} tok/s · '
            '${FormattingUtils.formatDuration(statsVal.totalDuration)} · '
            '$effectiveTokens ${ToolActionConstants.tokenUnit}'
        : null;

    return Padding(
      padding: const EdgeInsets.only(top: LayoutConstants.spacingMicro),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Flexible(child: _buildStatsPill(theme, muted, statsSummary)),
          if (statsVal != null && onOpenStats != null) ...<Widget>[
            const SizedBox(width: LayoutConstants.spacingTiny),
            _buildStatsActionIcon(muted),
          ],
        ],
      ),
    );
  }

  Widget _buildStatsPill(ThemeData theme, Color muted, String? statsSummary) {
    return Material(
      color: Colors.transparent,
      child: InkWell(
        key: Key('collapsed_turn_meta_$messageId'),
        onTap: onToggleExpand,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        child: Padding(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingTiny,
            vertical: LayoutConstants.spacingMicro,
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.tierTiny,
                fallbackIcon: Icons.bolt_rounded,
                size: LayoutConstants.fontSizeMonospaceSmall,
                color: muted,
              ),
              const SizedBox(width: LayoutConstants.badgeActionGap),
              if (statsSummary != null) ...<Widget>[
                Flexible(
                  child: Text(
                    statsSummary,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelSmall?.copyWith(
                      fontSize: LayoutConstants.fontSizeBadgeAction,
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                      color: muted,
                    ),
                  ),
                ),
                const SizedBox(width: LayoutConstants.spacingFine),
              ],
              Text(
                statsSummary != null
                    ? '${ToolActionConstants.dotSeparatorWithSpaces}${ToolActionConstants.actionsLabel}'
                    : ToolActionConstants.actionsLabel,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontSize: LayoutConstants.fontSizeBadgeAction,
                  fontWeight: FontWeight.w500,
                  color: muted,
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingMicro),
              Icon(
                Icons.expand_more_rounded,
                size: LayoutConstants.fontSizeBodySmall,
                color: muted,
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildStatsActionIcon(Color muted) {
    return Semantics(
      button: true,
      label: ToolActionConstants.turnStatisticsLabel,
      excludeSemantics: true,
      onTap: onOpenStats,
      child: Tooltip(
        message: ToolActionConstants.turnStatisticsLabel,
        child: InkWell(
          key: Key('collapsed_turn_stats_$messageId'),
          onTap: onOpenStats,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          child: Padding(
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingFine,
              vertical: LayoutConstants.badgeActionGap,
            ),
            child: Icon(
              Icons.insights_rounded,
              size: LayoutConstants.iconSizeMini,
              color: muted,
            ),
          ),
        ),
      ),
    );
  }
}

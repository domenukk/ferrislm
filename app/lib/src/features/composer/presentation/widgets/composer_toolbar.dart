import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../models/context_budget.dart';
import '../../models/thinking_mode.dart';
import '../context_budget_bar.dart';

/// Single-row toolbar layout for the composer:
/// - Unified Model & Tier Picker pill (`Auto`, `Light`, `Standard`, `Large`, `Remote Fast`, `Remote High`, + `Model Setup…`)
/// - Thinking Mode pill
/// - Compact Context Budget indicator on the right.
class ComposerToolbar extends StatelessWidget {
  final int usedTokens;
  final ContextBudget budget;
  final int backlogCount;
  final VoidCallback? onScrollBacklogUp;
  final VoidCallback? onScrollBacklogDown;
  final VoidCallback? onOpenPromptHistory;
  final Widget modelPill;
  final Widget? ttsPill;
  final Widget thinkingPill;
  final Widget? personaPill;

  const ComposerToolbar({
    super.key,
    required this.usedTokens,
    required this.budget,
    required this.backlogCount,
    this.onScrollBacklogUp,
    this.onScrollBacklogDown,
    this.onOpenPromptHistory,
    required this.modelPill,
    this.ttsPill,
    required this.thinkingPill,
    this.personaPill,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return LayoutBuilder(
      builder: (context, constraints) {
        final isCompactPhone =
            constraints.maxWidth < LayoutConstants.bannerStackBreakpoint;
        final isPhoneViewport = MediaQuery.sizeOf(context).width <
                LayoutConstants.phoneBreakpoint ||
            isCompactPhone;
        final pillGap = isPhoneViewport
            ? LayoutConstants.spacingTiny
            : LayoutConstants.spacingSmall;
        final bool hasHistoryPill =
            backlogCount > 0 && onOpenPromptHistory != null;
        final bool showContextBudget = usedTokens > 0;

        final double basePillHeight = isPhoneViewport
            ? LayoutConstants.toolbarPillCompactHeight
            : LayoutConstants.toolbarPillHeight;
        final double scaledPillHeight = MediaQuery.textScalerOf(context)
            .scale(basePillHeight)
            .clamp(basePillHeight, basePillHeight * 1.4);

        // Minimum (not fixed) height: keeps the 1.0x strip metrics while
        // letting pills grow with large accessibility text scales instead of
        // clipping their labels vertically.
        final pills = ConstrainedBox(
          constraints: BoxConstraints(
            minHeight: scaledPillHeight,
          ),
          child: SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                modelPill,
                SizedBox(width: pillGap),
                thinkingPill,
                if (personaPill != null) ...<Widget>[
                  SizedBox(width: pillGap),
                  personaPill!,
                ],
                if (ttsPill != null) ...<Widget>[
                  SizedBox(width: pillGap),
                  ttsPill!,
                ],
                if (hasHistoryPill) ...<Widget>[
                  SizedBox(width: pillGap),
                  _PromptHistoryToolbarPill(
                    theme: theme,
                    compact: isPhoneViewport,
                    onOpenHistory: onOpenPromptHistory,
                  ),
                ],
              ],
            ),
          ),
        );

        return Row(
          crossAxisAlignment: CrossAxisAlignment.center,
          children: <Widget>[
            Expanded(child: pills),
            if (showContextBudget) ...<Widget>[
              SizedBox(width: pillGap),
              ContextBudgetBar(
                compact: true,
                usedTokens: usedTokens,
                budget: budget,
                backlogCount: 0,
                onScrollBacklogUp: onScrollBacklogUp,
                onScrollBacklogDown: onScrollBacklogDown,
              ),
            ],
          ],
        );
      },
    );
  }
}

class _PromptHistoryToolbarPill extends StatelessWidget {
  final ThemeData theme;
  final bool compact;
  final VoidCallback? onOpenHistory;

  const _PromptHistoryToolbarPill({
    required this.theme,
    this.compact = false,
    this.onOpenHistory,
  });

  @override
  Widget build(BuildContext context) {
    final Color color = theme.colorScheme.onSurfaceVariant;
    return SizedBox(
      key: const Key(
        ComposerAndCardActionConstants.composerPromptHistoryPillKey,
      ),
      height: LayoutConstants.toolbarPillCompactHeight,
      child: Tooltip(
        message: ComposerAndCardActionConstants.browsePromptHistoryTooltip,
        child: InkWell(
          key: const Key(
            ComposerAndCardActionConstants.composerPromptHistoryButtonKey,
          ),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          onTap: onOpenHistory,
          child: Padding(
            padding: EdgeInsets.symmetric(
              horizontal: compact
                  ? LayoutConstants.spacingTiny
                  : LayoutConstants.spacingIntermediate,
              vertical: LayoutConstants.badgeActionGap,
            ),
            child: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.clockHistory,
              fallbackIcon: Icons.history_rounded,
              size: LayoutConstants.iconSizeMiniStandard,
              color: color,
            ),
          ),
        ),
      ),
    );
  }
}

class ComposerTtsSpeakingPill extends StatelessWidget {
  final VoidCallback onStop;

  const ComposerTtsSpeakingPill({
    super.key,
    required this.onStop,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Semantics(
      button: true,
      label: ComposerAndCardActionConstants.stopReadingAloudTooltip,
      child: InkWell(
        key: const ValueKey<String>(
          ComposerAndCardActionConstants.composerTtsSpeakingStopKey,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        onTap: onStop,
        child: Tooltip(
          message: ComposerAndCardActionConstants.stopReadingAloudTooltip,
          child: Container(
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingSmall,
              vertical: LayoutConstants.badgeActionGap,
            ),
            decoration: BoxDecoration(
              color: ThemeConstants.primarySeedColor.withValues(
                alpha: ThemeConstants.ttsSpeakingBgAlpha,
              ),
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                const OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.stopSquare,
                  fallbackIcon: Icons.stop_circle_outlined,
                  size: LayoutConstants.iconSizeMiniStandard,
                  color: ThemeConstants.primarySeedColor,
                  isHighlighted: true,
                ),
                const SizedBox(width: LayoutConstants.spacingTiny),
                Text(
                  ComposerAndCardActionConstants.speakingLabel,
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontSize: LayoutConstants.fontSizeMonospaceSmall,
                    fontWeight: FontWeight.w600,
                    color: ThemeConstants.primarySeedColor,
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class ComposerThinkingModePill extends StatelessWidget {
  final ThinkingMode mode;
  final ValueChanged<ThinkingMode> onSelected;

  const ComposerThinkingModePill({
    super.key,
    required this.mode,
    required this.onSelected,
  });

  static const double _compactOverrideHorizontalPad = 6.5;
  static const double _verticalPad = 3.5;
  static const double _menuItemVerticalPad = 6.0;
  static const double _menuItemHeight = 56.0;

  PopupMenuItem<ThinkingMode> _buildPopupItem(
    ThemeData theme,
    ThinkingMode m,
  ) {
    final isSelected = m == mode;
    final Color primary = theme.colorScheme.primary;
    return PopupMenuItem<ThinkingMode>(
      value: m,
      height: _menuItemHeight,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingLarge,
        vertical: _menuItemVerticalPad,
      ),
      child: Row(
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.reasoningSpark,
            fallbackIcon: m.icon,
            size: LayoutConstants.iconSizeSmall,
            color: isSelected ? primary : theme.colorScheme.onSurfaceVariant,
            isHighlighted: isSelected,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Text(
                  m.displayName,
                  style: theme.textTheme.bodyMedium?.copyWith(
                    fontWeight:
                        isSelected ? FontWeight.bold : FontWeight.normal,
                  ),
                ),
                const SizedBox(height: LayoutConstants.spacingMicro),
                Text(
                  m.tooltip,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                    fontSize: LayoutConstants.fontSizeMonospaceSmall,
                  ),
                ),
              ],
            ),
          ),
          if (isSelected)
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.readyCheck,
              fallbackIcon: Icons.check,
              size: LayoutConstants.iconSizeSmall,
              color: primary,
              isHighlighted: true,
            ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final isExplicitOverride = mode != ThinkingMode.auto;
    return Semantics(
      button: true,
      label:
          '${ComposerAndCardActionConstants.thinkingModeSemanticsPrefix}${mode.displayName}',
      child: PopupMenuButton<ThinkingMode>(
        useRootNavigator: true,
        tooltip: mode.tooltip,
        onSelected: onSelected,
        itemBuilder: (context) => ThinkingMode.values
            .map((ThinkingMode m) => _buildPopupItem(theme, m))
            .toList(),
        child: Container(
          key: const Key(
              ComposerAndCardActionConstants.composerThinkingModePillKey),
          padding: EdgeInsets.symmetric(
            horizontal: isExplicitOverride
                ? (MediaQuery.sizeOf(context).width <
                        LayoutConstants.phoneBreakpoint
                    ? _compactOverrideHorizontalPad
                    : LayoutConstants.spacingSmall)
                : LayoutConstants.spacingIntermediate,
            vertical: _verticalPad,
          ),
          decoration: BoxDecoration(
            color: isExplicitOverride
                ? theme.colorScheme.primary.withValues(
                    alpha: ThemeConstants.thinkingPillOverrideBgAlpha,
                  )
                : Colors.transparent,
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.reasoningSpark,
                fallbackIcon: mode.icon,
                size: LayoutConstants.iconSizeMiniStandard,
                color: isExplicitOverride
                    ? theme.colorScheme.primary
                    : theme.colorScheme.onSurfaceVariant,
                isHighlighted: isExplicitOverride,
              ),
              if (isExplicitOverride) ...<Widget>[
                const SizedBox(width: LayoutConstants.spacingTiny),
                Text(
                  mode.shortLabel,
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontSize: LayoutConstants.fontSizeMonospaceSmall,
                    fontWeight: FontWeight.w600,
                    color: theme.colorScheme.primary,
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

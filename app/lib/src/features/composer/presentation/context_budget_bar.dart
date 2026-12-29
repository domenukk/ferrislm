import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/app_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../chat/providers/chat_provider.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../models/attachment_item.dart';
import '../models/context_budget.dart';
import 'context_inspector_sheet.dart';

/// Scopes [ContextBudgetBar] inside [ChatComposer] to observe live quantized
/// [chatProvider] token ratios directly so [ComposerToolbar] avoids per-token rebuilds.
class LiveContextBudgetScope extends InheritedWidget {
  final int? explicitContextTokens;
  final int draftTokens;

  const LiveContextBudgetScope({
    super.key,
    required this.explicitContextTokens,
    required this.draftTokens,
    required super.child,
  });

  static LiveContextBudgetScope? maybeOf(BuildContext context) =>
      context.dependOnInheritedWidgetOfExactType<LiveContextBudgetScope>();

  @override
  bool updateShouldNotify(LiveContextBudgetScope oldWidget) =>
      explicitContextTokens != oldWidget.explicitContextTokens ||
      draftTokens != oldWidget.draftTokens;
}

@immutable
final class _QuantizedLiveBudgetSlice {
  static const int _kPermilleScale = 1000;
  static const int _kStreamingIdleSentinel = -1;

  final int permille;
  final bool hasUsedTokens;
  final bool isStreaming;
  final int settledIdleTokens;

  const _QuantizedLiveBudgetSlice({
    required this.permille,
    required this.hasUsedTokens,
    required this.isStreaming,
    required this.settledIdleTokens,
  });

  factory _QuantizedLiveBudgetSlice.fromLiveState({
    required int chatTokens,
    required int draftTokens,
    required bool isStreaming,
    required ContextBudget budget,
  }) {
    final int usedTokens = chatTokens + draftTokens;
    final int effectiveUsed = usedTokens > 0
        ? usedTokens + budget.baselineTokens
        : budget.baselineTokens;
    final double ratio = switch (budget) {
      ContextBudgetKnown(:final maxTokens) =>
        maxTokens > 0 ? (effectiveUsed / maxTokens).clamp(0.0, 1.0) : 0.0,
      ContextBudgetLoading() || ContextBudgetUnavailable() => 0.0,
    };
    return _QuantizedLiveBudgetSlice(
      permille: (ratio * _kPermilleScale).round(),
      hasUsedTokens: effectiveUsed > 0,
      isStreaming: isStreaming,
      settledIdleTokens: isStreaming ? _kStreamingIdleSentinel : usedTokens,
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is _QuantizedLiveBudgetSlice &&
          permille == other.permille &&
          hasUsedTokens == other.hasUsedTokens &&
          isStreaming == other.isStreaming &&
          settledIdleTokens == other.settledIdleTokens;

  @override
  int get hashCode => Object.hash(
        permille,
        hasUsedTokens,
        isStreaming,
        settledIdleTokens,
      );
}

/// Context budget progress bar showing real-time token usage with dynamic color shifts,
/// keyboard focus traversal, and vertical pull-up / pull-down gesture support to scroll through the prompt backlog.
///
/// The limit is the sealed [ContextBudget]; while it is loading or unavailable the bar shows
/// the placeholder glyph and an indeterminate/empty ratio rather than an invented limit.
class ContextBudgetBar extends StatefulWidget {
  final int usedTokens;
  final ContextBudget budget;
  final int backlogCount;
  final VoidCallback? onScrollBacklogUp;
  final VoidCallback? onScrollBacklogDown;
  final bool compact;
  final bool isStreaming;

  const ContextBudgetBar({
    super.key,
    required this.usedTokens,
    required this.budget,
    this.backlogCount = 0,
    this.onScrollBacklogUp,
    this.onScrollBacklogDown,
    this.compact = false,
    this.isStreaming = false,
  });

  @override
  State<ContextBudgetBar> createState() => _ContextBudgetBarState();
}

class _ContextBudgetBarState extends State<ContextBudgetBar> {
  static const double _dragStepThreshold = 12.0;
  static const double _kFlingVelocityThreshold = 40.0;
  static const double _kMicroDragThreshold = 2.0;
  static const double _kScrollSignalThreshold = 2.0;
  static const double _kMinNonZeroVisualRatio = 0.04;
  static const double _kCompactPctLabelMinWidth = 28.0;
  static const double _kFullPctLabelMinWidth = 32.0;
  static const double _kFullBarTrackAlpha = 0.15;
  static const double _kLabelLetterSpacing = 0.2;
  double _dragAccumulator = 0.0;
  bool _stepTriggeredInGesture = false;
  bool _isFocused = false;

  int _resolveCurrentUsedTokens() {
    final LiveContextBudgetScope? scope =
        LiveContextBudgetScope.maybeOf(context);
    if (scope == null) {
      return widget.usedTokens;
    }
    final int? explicitTokens = scope.explicitContextTokens;
    if (explicitTokens != null) {
      return explicitTokens + scope.draftTokens;
    }
    final int liveTokens = ProviderScope.containerOf(
      context,
      listen: false,
    ).read(chatProvider).totalTokens;
    return liveTokens + scope.draftTokens;
  }

  void _openInspectorIfKnown() {
    final budget = widget.budget;
    if (budget is ContextBudgetKnown) {
      final int dynamicUsedTokens = _resolveCurrentUsedTokens();
      ContextInspectorSheet.show(
        context,
        budget: budget,
        dynamicUsedTokens: dynamicUsedTokens,
        onTriggerCompaction: (CompactionOnDemandMode mode) {
          ProviderScope.containerOf(context, listen: false)
              .read(chatProvider.notifier)
              .sendMessage(
            mode.slashCommand,
            const <AttachmentItem>[],
          );
        },
      );
    }
  }

  void _handleVerticalDragStart(DragStartDetails details) {
    _dragAccumulator = 0.0;
    _stepTriggeredInGesture = false;
  }

  void _handleVerticalDragUpdate(DragUpdateDetails details) {
    _dragAccumulator += details.delta.dy;
    while (_dragAccumulator <= -_dragStepThreshold) {
      _dragAccumulator += _dragStepThreshold;
      _stepTriggeredInGesture = true;
      widget.onScrollBacklogUp?.call();
    }
    while (_dragAccumulator >= _dragStepThreshold) {
      _dragAccumulator -= _dragStepThreshold;
      _stepTriggeredInGesture = true;
      widget.onScrollBacklogDown?.call();
    }
  }

  void _handleVerticalDragEnd(DragEndDetails details) {
    if (!_stepTriggeredInGesture) {
      final velocity = details.primaryVelocity ?? 0.0;
      if (velocity < -_kFlingVelocityThreshold ||
          _dragAccumulator < -_kMicroDragThreshold) {
        widget.onScrollBacklogUp?.call();
      } else if (velocity > _kFlingVelocityThreshold ||
          _dragAccumulator > _kMicroDragThreshold) {
        widget.onScrollBacklogDown?.call();
      }
    }
    _dragAccumulator = 0.0;
    _stepTriggeredInGesture = false;
  }

  ({
    int effectiveUsedTokens,
    double ratio,
    bool isElevatedUsage,
    Color color,
    String limitLabel,
    String pctLabel,
    String tooltipDetail,
  }) _computeBudgetLabels(int usedTokens, Brightness brightness) {
    final ContextBudget budget = widget.budget;
    final int effectiveUsedTokens = usedTokens > 0
        ? usedTokens + budget.baselineTokens
        : budget.baselineTokens;
    final double ratio = switch (budget) {
      ContextBudgetKnown(:final maxTokens) =>
        maxTokens > 0 ? (effectiveUsedTokens / maxTokens).clamp(0.0, 1.0) : 0.0,
      ContextBudgetLoading() || ContextBudgetUnavailable() => 0.0,
    };
    final bool isElevatedUsage =
        ratio >= AppConstants.budgetAmberThresholdRatio;
    final Color color = _getColorForRatio(ratio, brightness);
    final String limitLabel = switch (budget) {
      ContextBudgetKnown(:final maxTokens) => '$maxTokens',
      ContextBudgetLoading() ||
      ContextBudgetUnavailable() =>
        ContextBudget.unknownLimitGlyph,
    };
    final double pct = ratio * 100.0;
    final String pctLabel = switch (budget) {
      ContextBudgetKnown() when effectiveUsedTokens <= 0 => '0%',
      ContextBudgetKnown() when pct < 0.1 => '<0.1%',
      ContextBudgetKnown() when pct < 1.0 => '${pct.toStringAsFixed(1)}%',
      ContextBudgetKnown() => '${pct.toStringAsFixed(0)}%',
      ContextBudgetLoading() => ContextBudget.loadingLabel,
      ContextBudgetUnavailable() => ContextBudget.unavailableLabel,
    };
    final String tooltipDetail = switch (budget) {
      ContextBudgetKnown(:final baseline) =>
        ' (Base overhead: ${baseline.totalBaselineTokens} tok) — Tap to inspect & compress',
      ContextBudgetLoading() =>
        ' — context window ${ContextBudget.loadingStatusText}',
      ContextBudgetUnavailable(:final reason) =>
        ' — context window ${ContextBudget.unavailableLabel}: $reason',
    };
    return (
      effectiveUsedTokens: effectiveUsedTokens,
      ratio: ratio,
      isElevatedUsage: isElevatedUsage,
      color: color,
      limitLabel: limitLabel,
      pctLabel: pctLabel,
      tooltipDetail: tooltipDetail,
    );
  }

  @override
  Widget build(BuildContext context) {
    final LiveContextBudgetScope? liveScope =
        LiveContextBudgetScope.maybeOf(context);
    if (liveScope == null) {
      return RepaintBoundary(
        child: _buildBudgetBarBody(
          context,
          usedTokens: widget.usedTokens,
          isStreaming: widget.isStreaming,
        ),
      );
    }
    return RepaintBoundary(
      child: Consumer(
        builder: (BuildContext consumerContext, WidgetRef ref, _) {
          final int? explicitTokens = liveScope.explicitContextTokens;
          if (explicitTokens != null) {
            final bool liveStreaming = ref.watch(
              chatProvider.select((s) => s.isStreaming),
            );
            return _buildBudgetBarBody(
              consumerContext,
              usedTokens: explicitTokens + liveScope.draftTokens,
              isStreaming: liveStreaming,
            );
          }
          final _QuantizedLiveBudgetSlice slice = ref.watch(
            chatProvider.select(
              (s) => _QuantizedLiveBudgetSlice.fromLiveState(
                chatTokens: s.totalTokens,
                draftTokens: liveScope.draftTokens,
                isStreaming: s.isStreaming,
                budget: widget.budget,
              ),
            ),
          );
          final int liveChatTokens = ref.read(chatProvider).totalTokens;
          return _buildBudgetBarBody(
            consumerContext,
            usedTokens: liveChatTokens + liveScope.draftTokens,
            isStreaming: slice.isStreaming,
          );
        },
      ),
    );
  }

  Widget _buildBudgetBarBody(
    BuildContext context, {
    required int usedTokens,
    required bool isStreaming,
  }) {
    final theme = Theme.of(context);
    final m = _computeBudgetLabels(usedTokens, theme.brightness);

    return FocusableActionDetector(
      mouseCursor: SystemMouseCursors.click,
      onShowFocusHighlight: (focused) => setState(() => _isFocused = focused),
      shortcuts: const <ShortcutActivator, Intent>{
        SingleActivator(LogicalKeyboardKey.enter): ActivateIntent(),
        SingleActivator(LogicalKeyboardKey.space): ActivateIntent(),
        SingleActivator(LogicalKeyboardKey.arrowUp):
            ScrollIntent(direction: AxisDirection.up),
        SingleActivator(LogicalKeyboardKey.arrowDown):
            ScrollIntent(direction: AxisDirection.down),
      },
      actions: <Type, Action<Intent>>{
        ActivateIntent: CallbackAction<ActivateIntent>(
          onInvoke: (_) {
            _openInspectorIfKnown();
            return null;
          },
        ),
        ScrollIntent: CallbackAction<ScrollIntent>(
          onInvoke: (ScrollIntent intent) {
            if (intent.direction == AxisDirection.up) {
              widget.onScrollBacklogUp?.call();
            } else if (intent.direction == AxisDirection.down) {
              widget.onScrollBacklogDown?.call();
            }
            return null;
          },
        ),
      },
      child: Semantics(
        button: true,
        focusable: true,
        focused: _isFocused,
        label:
            '${StringConstants.contextBudgetTooltip}: ${m.effectiveUsedTokens} of ${m.limitLabel} tokens (${m.pctLabel})',
        onTap: _openInspectorIfKnown,
        child: Listener(
          onPointerSignal: (PointerSignalEvent event) {
            if (event is PointerScrollEvent) {
              if (event.scrollDelta.dy < -_kScrollSignalThreshold) {
                widget.onScrollBacklogUp?.call();
              } else if (event.scrollDelta.dy > _kScrollSignalThreshold) {
                widget.onScrollBacklogDown?.call();
              }
            }
          },
          child: GestureDetector(
            key: const Key('context_budget_bar_gesture'),
            behavior: HitTestBehavior.opaque,
            onTap: _openInspectorIfKnown,
            onVerticalDragStart: _handleVerticalDragStart,
            onVerticalDragUpdate: _handleVerticalDragUpdate,
            onVerticalDragEnd: _handleVerticalDragEnd,
            child: Tooltip(
              message:
                  '${StringConstants.contextBudgetTooltip}: ${m.effectiveUsedTokens} / ${m.limitLabel} (${m.pctLabel})${m.tooltipDetail} — Pull up/down to scroll backlog',
              child: DecoratedBox(
                decoration: BoxDecoration(
                  borderRadius:
                      BorderRadius.circular(LayoutConstants.radiusPill),
                  border: _isFocused
                      ? Border.all(
                          color: theme.colorScheme.primary,
                          width: LayoutConstants.reasoningSpinnerStrokeWidth,
                        )
                      : null,
                ),
                child: widget.compact
                    ? _buildCompactPill(
                        theme: theme,
                        ratio: m.ratio,
                        color: m.color,
                        isElevatedUsage: m.isElevatedUsage,
                        effectiveUsedTokens: m.effectiveUsedTokens,
                        limitLabel: m.limitLabel,
                        pctLabel: m.pctLabel,
                        isStreaming: isStreaming,
                      )
                    : _buildFullBar(
                        theme: theme,
                        ratio: m.ratio,
                        color: m.color,
                        effectiveUsedTokens: m.effectiveUsedTokens,
                        limitLabel: m.limitLabel,
                        pctLabel: m.pctLabel,
                        isStreaming: isStreaming,
                      ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildCompactPill({
    required ThemeData theme,
    required double ratio,
    required Color color,
    required bool isElevatedUsage,
    required int effectiveUsedTokens,
    required String limitLabel,
    required String pctLabel,
    required bool isStreaming,
  }) {
    final Color neutralFg = theme.colorScheme.onSurfaceVariant;
    final Color activeFg = isElevatedUsage ? color : neutralFg;
    final bool showPillChrome = isElevatedUsage || widget.backlogCount > 0;
    final bool isKnownBudget = widget.budget is ContextBudgetKnown;
    final bool showDetailedTokens = isElevatedUsage &&
        isKnownBudget &&
        MediaQuery.sizeOf(context).width >= LayoutConstants.phoneBreakpoint;
    final double displayRatio =
        effectiveUsedTokens > 0 && ratio < _kMinNonZeroVisualRatio
            ? _kMinNonZeroVisualRatio
            : ratio;
    final Color ringTrackColor =
        activeFg.withValues(alpha: ThemeConstants.budgetRingTrackAlpha);

    return Container(
      padding: EdgeInsets.symmetric(
        horizontal: showPillChrome
            ? LayoutConstants.spacingSmall
            : LayoutConstants.spacingTiny,
        vertical: LayoutConstants.badgeActionGap,
      ),
      decoration: showPillChrome
          ? BoxDecoration(
              color: isElevatedUsage
                  ? color.withValues(
                      alpha: ThemeConstants.budgetElevatedBgAlpha)
                  : theme.colorScheme.surfaceContainerHighest.withValues(
                      alpha: ThemeConstants.thinkingPillDefaultBgAlpha),
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            )
          : null,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          if (widget.backlogCount > 0) ...<Widget>[
            _buildBacklogBadge(theme, compact: true),
            const SizedBox(width: LayoutConstants.spacingTiny),
          ],
          if (isKnownBudget) ...<Widget>[
            SizedBox(
              width: LayoutConstants.iconSizeMiniStandard,
              height: LayoutConstants.iconSizeMiniStandard,
              child: isStreaming
                  ? CircularProgressIndicator(
                      value: displayRatio,
                      strokeWidth: LayoutConstants.reasoningSpinnerStrokeWidth,
                      backgroundColor: ringTrackColor,
                      valueColor: AlwaysStoppedAnimation<Color>(activeFg),
                    )
                  : TweenAnimationBuilder<double>(
                      duration: ThemeConstants.animationFast,
                      curve: Curves.easeOut,
                      tween: Tween<double>(begin: 0.0, end: displayRatio),
                      builder: (context, animatedRatio, _) {
                        return CircularProgressIndicator(
                          value: animatedRatio,
                          strokeWidth:
                              LayoutConstants.reasoningSpinnerStrokeWidth,
                          backgroundColor: ringTrackColor,
                          valueColor: AlwaysStoppedAnimation<Color>(activeFg),
                        );
                      },
                    ),
            ),
            const SizedBox(width: LayoutConstants.spacingTiny),
          ],
          if (showDetailedTokens) ...<Widget>[
            Text(
              '$effectiveUsedTokens / $limitLabel',
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: LayoutConstants.fontSizeCaption,
                color: activeFg,
                fontWeight: FontWeight.w600,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingTiny),
          ],
          ConstrainedBox(
            constraints: BoxConstraints(
              minWidth: isKnownBudget ? _kCompactPctLabelMinWidth : 0.0,
            ),
            child: Text(
              pctLabel,
              key: const Key('context_budget_pct_label'),
              textAlign: TextAlign.end,
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: LayoutConstants.fontSizeCaption,
                color: activeFg,
                fontWeight: isElevatedUsage ? FontWeight.w700 : FontWeight.w600,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildBacklogBadge(ThemeData theme, {bool compact = false}) {
    final Color fg = theme.colorScheme.onSurfaceVariant;
    final String backlogLabel = 'Backlog (${widget.backlogCount})';
    return Semantics(
      label: backlogLabel,
      excludeSemantics: true,
      child: Container(
        key: const Key('context_budget_backlog_badge'),
        padding: EdgeInsets.symmetric(
          horizontal: compact
              ? LayoutConstants.spacingTiny
              : LayoutConstants.spacingIntermediate,
          vertical: LayoutConstants.resizeDividerWidth,
        ),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerHighest
              .withValues(alpha: ThemeConstants.pillInactiveAlpha),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.chevronUp,
              fallbackIcon: Icons.unfold_more,
              size: LayoutConstants.iconSizeTiny,
              color: fg,
            ),
            const SizedBox(width: LayoutConstants.spacingMicro),
            Text(
              compact ? '${widget.backlogCount}' : backlogLabel,
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: LayoutConstants.fontSizeMicro,
                fontWeight: FontWeight.w600,
                color: fg,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildFullBar({
    required ThemeData theme,
    required double ratio,
    required Color color,
    required int effectiveUsedTokens,
    required String limitLabel,
    required String pctLabel,
    required bool isStreaming,
  }) {
    final bool isKnownBudget = widget.budget is ContextBudgetKnown;
    final double displayRatio =
        effectiveUsedTokens > 0 && ratio < _kMinNonZeroVisualRatio
            ? _kMinNonZeroVisualRatio
            : ratio;
    final Color trackColor = color.withValues(alpha: _kFullBarTrackAlpha);
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.bannerStackBreakpoint;
        final String labelSuffix = isCompact
            ? ToolActionConstants.tokenUnit
            : StringConstants.tokensUsedLabel;
        return Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: <Widget>[
                Expanded(
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      Flexible(
                        child: Text(
                          '$effectiveUsedTokens / $limitLabel $labelSuffix',
                          overflow: TextOverflow.ellipsis,
                          style: theme.textTheme.labelSmall?.copyWith(
                            color: color,
                            fontWeight: FontWeight.w600,
                            letterSpacing: _kLabelLetterSpacing,
                            fontFeatures: const <FontFeature>[
                              FontFeature.tabularFigures(),
                            ],
                          ),
                        ),
                      ),
                      if (widget.backlogCount > 0) ...<Widget>[
                        const SizedBox(width: LayoutConstants.spacingTiny),
                        _buildBacklogBadge(theme),
                      ],
                    ],
                  ),
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                ConstrainedBox(
                  constraints: BoxConstraints(
                    minWidth: isKnownBudget ? _kFullPctLabelMinWidth : 0.0,
                  ),
                  child: Text(
                    pctLabel,
                    key: const Key('context_budget_pct_label'),
                    textAlign: TextAlign.end,
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: color,
                      fontWeight: FontWeight.w700,
                      letterSpacing: _kLabelLetterSpacing,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            ClipRRect(
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
              child: isStreaming
                  ? LinearProgressIndicator(
                      value: displayRatio,
                      minHeight: LayoutConstants.contextBudgetBarHeight,
                      backgroundColor: trackColor,
                      valueColor: AlwaysStoppedAnimation<Color>(color),
                    )
                  : TweenAnimationBuilder<double>(
                      duration: ThemeConstants.animationFast,
                      curve: Curves.easeOut,
                      tween: Tween<double>(begin: 0.0, end: displayRatio),
                      builder: (context, animatedRatio, _) {
                        return LinearProgressIndicator(
                          value: animatedRatio,
                          minHeight: LayoutConstants.contextBudgetBarHeight,
                          backgroundColor: trackColor,
                          valueColor: AlwaysStoppedAnimation<Color>(color),
                        );
                      },
                    ),
            ),
          ],
        );
      },
    );
  }

  Color _getColorForRatio(double ratio, Brightness brightness) {
    final bool isDark = brightness == Brightness.dark;
    if (ratio >= AppConstants.budgetRedThresholdRatio) {
      return isDark ? const Color(0xFFF87171) : const Color(0xFFB91C1C);
    }
    if (ratio >= AppConstants.budgetAmberThresholdRatio) {
      return isDark ? const Color(0xFFFBBF24) : const Color(0xFF92400E);
    }
    return isDark ? const Color(0xFF34D399) : const Color(0xFF166534);
  }
}

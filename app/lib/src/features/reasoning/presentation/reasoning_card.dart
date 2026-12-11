import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/mcp_and_reasoning_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/markdown/flm_markdown_view.dart';
import '../../../core/utils/formatting_utils.dart';
import '../../../core/widgets/animated_ferris_mascot.dart';
import '../models/reasoning_state.dart';

/// Card widget presenting `<think>` reasoning traces with live timer and token metrics.
///
/// The full trace streams expanded by default; a folded card shows a real-time
/// single-line thought preview while generating.
class ReasoningCard extends StatefulWidget {
  final ReasoningState reasoning;
  final VoidCallback? onToggle;
  final VoidCallback? onReference;

  const ReasoningCard({
    super.key,
    required this.reasoning,
    this.onToggle,
    this.onReference,
  });

  @override
  State<ReasoningCard> createState() => _ReasoningCardState();
}

class _ReasoningCardState extends State<ReasoningCard> {
  static final RegExp _leadingHeadingPattern = RegExp(r'^#+\s*');
  static final RegExp _leadingStarBulletPattern = RegExp(r'^\*\s*');
  static final RegExp _leadingDashBulletPattern = RegExp(r'^-\s*');

  bool _collapsed = false;

  @override
  void initState() {
    super.initState();
    _collapsed = widget.reasoning.isCollapsed;
  }

  @override
  void didUpdateWidget(ReasoningCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.reasoning.isCollapsed != oldWidget.reasoning.isCollapsed) {
      _collapsed = widget.reasoning.isCollapsed;
    }
  }

  void _toggle() {
    setState(() => _collapsed = !_collapsed);
    widget.onToggle?.call();
  }

  bool get isExpanded => !_collapsed;

  String _latestThoughtLine(String raw) {
    if (raw.isEmpty) return '';
    final int lastNewline = raw.lastIndexOf('\n');
    final String candidate =
        lastNewline == -1 ? raw.trim() : raw.substring(lastNewline + 1).trim();
    if (candidate.isNotEmpty) {
      return _stripMarkdownSymbols(candidate);
    }
    final List<String> lines = raw.split('\n');
    for (int i = lines.length - 1; i >= 0; i--) {
      final String trimmed = lines[i].trim();
      if (trimmed.isNotEmpty) {
        return _stripMarkdownSymbols(trimmed);
      }
    }
    return '';
  }

  static String _stripMarkdownSymbols(String line) {
    return line
        .replaceAll(_leadingHeadingPattern, '')
        .replaceAll('**', '')
        .replaceAll(_leadingStarBulletPattern, '')
        .replaceAll(_leadingDashBulletPattern, '')
        .replaceAll('`', '')
        .trim();
  }

  @override
  Widget build(BuildContext context) {
    final ReasoningState reasoning = widget.reasoning;
    if (reasoning.isEmpty) return const SizedBox.shrink();

    final ThemeData theme = Theme.of(context);
    final String latestLine = (_collapsed && reasoning.isGenerating)
        ? _latestThoughtLine(reasoning.text)
        : '';

    return RepaintBoundary(
      child: Semantics(
        label: _collapsed
            ? StringConstants.showReasoning
            : StringConstants.hideReasoning,
        child: _buildCardContainer(theme, reasoning, latestLine),
      ),
    );
  }

  Widget _buildCardContainer(
    ThemeData theme,
    ReasoningState reasoning,
    String latestLine,
  ) {
    final bool isCompact =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;

    return Card(
      elevation: 0,
      surfaceTintColor: Colors.transparent,
      margin: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingMicro,
      ),
      color: _collapsed
          ? Colors.transparent
          : theme.colorScheme.surfaceContainerLow.withValues(
              alpha: ThemeConstants.reasoningCardBgOpacity,
            ),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        side: BorderSide.none,
      ),
      child: InkWell(
        key: const Key(ToolActionConstants.reasoningCardToggleKey),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        onTap: _toggle,
        child: Padding(
          padding: _collapsed
              ? const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.spacingTiny,
                  vertical: LayoutConstants.spacingTiny,
                )
              : (isCompact
                  ? const EdgeInsets.symmetric(
                      horizontal: LayoutConstants.spacingCompact,
                      vertical: LayoutConstants.spacingSmall,
                    )
                  : const EdgeInsets.all(LayoutConstants.spacingCompact)),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              _buildHeader(theme, reasoning, latestLine),
              if (!_collapsed)
                _buildExpandedMarkdownBody(
                  theme,
                  reasoning,
                  isCompact: isCompact,
                ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildExpandedMarkdownBody(
    ThemeData theme,
    ReasoningState reasoning, {
    required bool isCompact,
  }) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        SizedBox(
          height: isCompact
              ? LayoutConstants.spacingTiny
              : LayoutConstants.spacingSmall,
        ),
        DefaultTextStyle.merge(
          style: TextStyle(
            color: theme.colorScheme.onSurfaceVariant,
          ),
          child: FlmMarkdownDocumentView(
            markdown: reasoning.text,
            isStreaming: reasoning.isGenerating,
            padding: EdgeInsets.zero,
            scrollable: false,
          ),
        ),
      ],
    );
  }

  Widget _buildHeader(
    ThemeData theme,
    ReasoningState reasoning,
    String latestLine,
  ) {
    final String durationStr = FormattingUtils.formatDuration(
      reasoning.elapsedDuration,
    );
    final Color mutedColor = theme.colorScheme.onSurfaceVariant.withValues(
      alpha: McpAndReasoningConstants.reasoningHeaderMutedAlpha,
    );
    final bool showInlinePreview =
        _collapsed && reasoning.isGenerating && latestLine.isNotEmpty;
    const List<FontFeature> tabular = <FontFeature>[
      FontFeature.tabularFigures(),
    ];

    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (reasoning.isGenerating) ...<Widget>[
          const _ReasoningPulseDot(),
          const SizedBox(width: LayoutConstants.spacingFine),
        ],
        if (showInlinePreview) ...<Widget>[
          Expanded(
            child: Text(
              latestLine,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.bodySmall?.copyWith(
                fontStyle: FontStyle.italic,
                color: theme.colorScheme.onSurfaceVariant.withValues(
                  alpha:
                      McpAndReasoningConstants.reasoningCollapsedPreviewAlpha,
                ),
              ),
            ),
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Text(
            reasoning.tokenCount > 0
                ? '$durationStr · ${reasoning.tokenCount} ${StringConstants.thinkingTokens}'
                : durationStr,
            maxLines: 1,
            style: theme.textTheme.labelSmall?.copyWith(
              color: mutedColor,
              fontFeatures: tabular,
            ),
          ),
        ] else
          Flexible(
            child: Text(
              _headerSummary(reasoning, durationStr),
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                color: mutedColor,
                fontFeatures: tabular,
              ),
            ),
          ),
        if (widget.onReference != null &&
            !_collapsed &&
            !reasoning.isGenerating) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingMicro),
          _buildReferenceButton(theme),
        ],
        const SizedBox(width: LayoutConstants.spacingMicro),
        Icon(
          _collapsed ? Icons.expand_more : Icons.expand_less,
          size: LayoutConstants.iconSizeSmall,
          color: mutedColor,
        ),
      ],
    );
  }

  /// Header metrics: live stage + duration and token count when recorded, otherwise
  /// (traces restored from history) the trace title and its word count.
  static String _headerSummary(ReasoningState reasoning, String durationStr) {
    if (!reasoning.hasLiveMetrics) {
      return '${StringConstants.thinkingTitle} · ${reasoning.wordCount} ${StringConstants.thinkingWords}';
    }
    final String prefix = reasoning.isGenerating
        ? StringConstants.inferenceStageThinking
        : StringConstants.thinkingTitle;
    return reasoning.tokenCount > 0
        ? '$prefix · $durationStr · ${reasoning.tokenCount} ${StringConstants.thinkingTokens}'
        : '$prefix · $durationStr';
  }

  Widget _buildReferenceButton(ThemeData theme) {
    return IconButton(
      key: const Key(ToolActionConstants.reasoningCardReferenceKey),
      icon: Icon(
        Icons.add_link_rounded,
        size: LayoutConstants.iconSizeMini,
        color: theme.colorScheme.onSurfaceVariant.withValues(
          alpha: McpAndReasoningConstants.reasoningHeaderReferenceIconAlpha,
        ),
      ),
      tooltip: StringConstants.referenceThought,
      visualDensity: VisualDensity.compact,
      padding: EdgeInsets.zero,
      constraints: const BoxConstraints(
        minWidth: LayoutConstants.minIconTouchTargetCompact,
        minHeight: LayoutConstants.minIconTouchTargetCompact,
      ),
      onPressed: widget.onReference,
    );
  }
}

/// Raster-isolated live indicator for active `<think>` reasoning so pulse frames
/// never rebuild [ReasoningCard] or its expanded [FlmMarkdownDocumentView].
class _ReasoningPulseDot extends StatefulWidget {
  const _ReasoningPulseDot();

  @override
  State<_ReasoningPulseDot> createState() => _ReasoningPulseDotState();
}

class _ReasoningPulseDotState extends State<_ReasoningPulseDot> {
  static const double _minStrokeAlpha = 0.55;
  static const double _strokeAlphaRange = 0.45;
  static const double _maxHaloAlpha = 0.18;
  static const double _arcSweepFraction = 0.72;
  static const int _tickIntervalMs = 64;
  static const String _testBindingMarker = 'Test';

  final ValueNotifier<double> _phaseNotifier = ValueNotifier<double>(0.0);
  Timer? _pulseTimer;

  bool get _shouldRunContinuousLoop {
    if (AnimatedFerrisMascot.debugForceAnimationInTests) {
      return true;
    }
    final String bindingType = WidgetsBinding.instance.runtimeType.toString();
    return !bindingType.contains(_testBindingMarker);
  }

  void _syncTimer({required bool shouldAnimate}) {
    if (!shouldAnimate) {
      _pulseTimer?.cancel();
      _pulseTimer = null;
      return;
    }
    if (_pulseTimer != null) return;
    final int periodMs = McpAndReasoningConstants.reasoningPulseDurationMs;
    final double step = periodMs > 0 ? _tickIntervalMs / periodMs : 0.05;
    _pulseTimer = Timer.periodic(
      const Duration(milliseconds: _tickIntervalMs),
      (_) {
        if (!mounted) return;
        _phaseNotifier.value = (_phaseNotifier.value + step) % 1.0;
      },
    );
  }

  @override
  void initState() {
    super.initState();
    _syncTimer(shouldAnimate: _shouldRunContinuousLoop);
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    final bool disableAnimations =
        MediaQuery.maybeDisableAnimationsOf(context) ?? false;
    _syncTimer(shouldAnimate: !disableAnimations && _shouldRunContinuousLoop);
  }

  @override
  void dispose() {
    _pulseTimer?.cancel();
    _pulseTimer = null;
    _phaseNotifier.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return RepaintBoundary(
      child: ValueListenableBuilder<double>(
        valueListenable: _phaseNotifier,
        builder: (BuildContext context, double progress, Widget? _) {
          final double phase = progress *
              McpAndReasoningConstants.reasoningPhaseTwoPiFactor *
              math.pi;
          final double pulse =
              McpAndReasoningConstants.reasoningPulseHalfAmplitude +
                  McpAndReasoningConstants.reasoningPulseHalfAmplitude *
                      math.sin(phase);
          final double strokeAlpha =
              (_minStrokeAlpha + _strokeAlphaRange * pulse).clamp(0.0, 1.0);
          return DecoratedBox(
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: ThemeConstants.primarySeedColor.withValues(
                alpha: _maxHaloAlpha * pulse,
              ),
            ),
            child: SizedBox(
              width: LayoutConstants.reasoningSpinnerSize,
              height: LayoutConstants.reasoningSpinnerSize,
              child: Transform.rotate(
                angle: phase,
                child: CircularProgressIndicator(
                  value: _arcSweepFraction,
                  strokeWidth: LayoutConstants.reasoningSpinnerStrokeWidth,
                  color: ThemeConstants.primarySeedColor.withValues(
                    alpha: strokeAlpha,
                  ),
                ),
              ),
            ),
          );
        },
      ),
    );
  }
}

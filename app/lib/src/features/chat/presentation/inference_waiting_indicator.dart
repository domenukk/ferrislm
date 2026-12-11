import 'dart:async';

import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/services/turn_event.dart';
import '../../../core/widgets/animated_ferris_mascot.dart';

/// Strongly-typed inference waiting stages displayed before first response token arrives.
enum InferenceWaitStage {
  mountingWeights(
    title: 'Loading model…',
    subtitle: 'Loading model weights into memory',
    badgeLabel: 'Loading',
    icon: Icons.download_rounded,
  ),
  warmingUp(
    title: 'Loading model…',
    subtitle: 'Preparing model for generation',
    badgeLabel: 'Warming Up',
    icon: Icons.whatshot_rounded,
  ),
  tokenizingPrompt(
    title: 'Reading prompt…',
    subtitle: 'Processing your message and attachments',
    badgeLabel: 'Reading prompt',
    icon: Icons.text_fields_rounded,
  ),
  restoringPrefix(
    title: 'Reusing prompt context…',
    subtitle: 'Reusing cached context from earlier turns',
    badgeLabel: 'Cached',
    icon: Icons.history_rounded,
  ),
  prefillingKvCache(
    title: 'Reading prompt…',
    subtitle: 'Processing prompt and conversation context',
    badgeLabel: 'Reading prompt',
    icon: Icons.memory_rounded,
  ),
  compactingContext(
    title: 'Compacting conversation context…',
    subtitle: 'Summarizing older messages to free up space',
    badgeLabel: 'Compacting',
    icon: Icons.compress_rounded,
  ),
  awaitingCompute(
    title: 'Waiting for available capacity…',
    subtitle: 'Queued behind another active conversation',
    badgeLabel: 'Queued',
    icon: Icons.schedule_rounded,
  ),
  prefill(
    title: 'Reading prompt…',
    subtitle: 'Processing prompt and conversation context',
    badgeLabel: 'Reading prompt',
    icon: Icons.memory_rounded,
  ),
  executingTool(
    title: 'Running tool…',
    subtitle: 'Waiting for tool output before continuing',
    badgeLabel: 'Running tool',
    icon: Icons.build_circle_outlined,
  ),
  swarmActive(
    title: 'Coordinating subagents…',
    subtitle: 'Running parallel subagent tasks',
    badgeLabel: 'Subagents',
    icon: Icons.hub_outlined,
  ),
  moeRouting(
    title: 'Thinking…',
    subtitle: 'Selecting active model layers for this step',
    badgeLabel: 'Thinking',
    icon: Icons.hub_rounded,
  ),
  synthesizing(
    title: 'Generating response…',
    subtitle: 'Streaming response tokens',
    badgeLabel: 'Generating',
    icon: Icons.auto_awesome_rounded,
  ),
  reasoning(
    title: 'Thinking…',
    subtitle: 'Working through the problem step by step',
    badgeLabel: 'Thinking',
    icon: Icons.psychology_rounded,
  ),
  routing(
    title: 'Routing request…',
    subtitle: 'Selecting the best model for this message',
    badgeLabel: 'Router',
    icon: Icons.alt_route_rounded,
  ),
  osNpuInferring(
    title: 'Running on built-in model…',
    subtitle: 'Using the built-in device model',
    badgeLabel: 'Built-in',
    icon: Icons.developer_board_rounded,
  ),
  connectingToServer(
    title: 'Connecting…',
    subtitle: 'Opening connection to server',
    badgeLabel: 'Connecting',
    icon: Icons.cloud_outlined,
  ),
  serverBackoffRetry(
    title: 'Server unavailable — retrying shortly…',
    subtitle: 'Reconnecting automatically',
    badgeLabel: 'Retrying',
    icon: Icons.cloud_sync_rounded,
  ),
  serverRateLimited(
    title: 'Rate limited — retrying shortly…',
    subtitle: 'Waiting for rate limit window to reset',
    badgeLabel: 'Rate Limited',
    icon: Icons.hourglass_bottom_rounded,
  ),
  serverFailoverToLocal(
    title: 'Switching to on-device model…',
    subtitle: 'Server unreachable; continuing on this device',
    badgeLabel: 'On-device',
    icon: Icons.swap_horiz_rounded,
  );

  final String title;
  final String subtitle;
  final String badgeLabel;
  final IconData icon;

  const InferenceWaitStage({
    required this.title,
    required this.subtitle,
    required this.badgeLabel,
    required this.icon,
  });
}

/// Compact inline indicator shown inside an assistant message bubble while waiting for
/// prefill, sparse MoE expert routing, tool execution, subagent swarm, server backoff/retry,
/// or initial token generation (`L165.B.1`).
class InferenceWaitingIndicator extends StatefulWidget {
  final bool isReasoning;
  final bool isAwaitingCompute;
  final int reasoningTokenCount;
  final String? reasoningPreview;
  final String? activeToolName;
  final String? livePhaseStatus;
  final LiveRuntimePhaseSnapshot? livePhase;
  final int activeSwarmCount;
  final String? swarmStatusLabel;
  final bool isRemote;
  final bool initiallyExpanded;
  final VoidCallback? onExpanded;

  const InferenceWaitingIndicator({
    super.key,
    this.isReasoning = false,
    this.isAwaitingCompute = false,
    this.reasoningTokenCount = 0,
    this.reasoningPreview,
    this.activeToolName,
    this.livePhaseStatus,
    this.livePhase,
    this.activeSwarmCount = 0,
    this.swarmStatusLabel,
    this.isRemote = false,
    this.initiallyExpanded = false,
    this.onExpanded,
  });

  @override
  State<InferenceWaitingIndicator> createState() =>
      _InferenceWaitingIndicatorState();
}

class _InferenceWaitingIndicatorState extends State<InferenceWaitingIndicator>
    with AutomaticKeepAliveClientMixin {
  static const double _dotSize = 6.0;
  static const double _dotAlpha = 0.88;
  static const double _badgeBgAlpha = 0.12;
  static const double _badgeHorizontalPad = 8.0;
  static const double _badgeVerticalPad = 2.5;
  static const double _badgeDotGap = 5.0;
  static const double _badgeFontSize = 10.5;
  static const double _badgeLetterSpacing = 0.2;
  static const double _reasoningPreviewHeight = 30.0;
  static const double _reasoningPreviewFontSize = 11.0;
  static const double _reasoningPreviewLineHeight = 1.35;
  static const double _reasoningPreviewTextAlpha = 0.82;
  static const int _reasoningPreviewMaxLines = 2;
  static const TextHeightBehavior _reasoningPreviewHeightBehavior =
      TextHeightBehavior(
    applyHeightToFirstAscent: true,
    applyHeightToLastDescent: true,
  );

  bool _isExpanded = false;

  @override
  bool get wantKeepAlive => _isExpanded;

  @override
  void initState() {
    _isExpanded = widget.initiallyExpanded;
    super.initState();
  }

  bool get _effectiveIsRemote {
    if (widget.isRemote) return true;
    final LiveRuntimePhaseSnapshot? phase = widget.livePhase;
    if (phase == null) return false;
    return phase.runtimeFamily == 'cloud_api' ||
        phase.modelId.startsWith('cloud:') ||
        phase.kind == LiveRuntimePhaseKind.connectingToServer ||
        phase.kind == LiveRuntimePhaseKind.serverBackoffRetry ||
        phase.kind == LiveRuntimePhaseKind.serverRateLimited ||
        phase.kind == LiveRuntimePhaseKind.serverUnreachable;
  }

  InferenceWaitStage get _currentStage {
    final bool remote = _effectiveIsRemote;
    final phase = widget.livePhase;
    if (phase != null) {
      switch (phase.kind) {
        case LiveRuntimePhaseKind.serverBackoffRetry:
        case LiveRuntimePhaseKind.serverUnreachable:
          return InferenceWaitStage.serverBackoffRetry;
        case LiveRuntimePhaseKind.serverRateLimited:
          return InferenceWaitStage.serverRateLimited;
        case LiveRuntimePhaseKind.serverFailoverToLocal:
          return InferenceWaitStage.serverFailoverToLocal;
        case LiveRuntimePhaseKind.connectingToServer:
          return InferenceWaitStage.connectingToServer;
        case LiveRuntimePhaseKind.osNpuInferring:
          return InferenceWaitStage.osNpuInferring;
        case LiveRuntimePhaseKind.preAgentTriage:
          return InferenceWaitStage.routing;
        case LiveRuntimePhaseKind.routingMoeExperts:
          return remote
              ? InferenceWaitStage.reasoning
              : InferenceWaitStage.moeRouting;
        case LiveRuntimePhaseKind.executingTool:
          return InferenceWaitStage.executingTool;
        case LiveRuntimePhaseKind.spawningSubagent:
        case LiveRuntimePhaseKind.awaitingSubagent:
          return InferenceWaitStage.swarmActive;
        case LiveRuntimePhaseKind.decodingTokens:
          return InferenceWaitStage.synthesizing;
        case LiveRuntimePhaseKind.mountingWeights:
          return remote
              ? InferenceWaitStage.connectingToServer
              : InferenceWaitStage.mountingWeights;
        case LiveRuntimePhaseKind.warmingUp:
          return remote
              ? InferenceWaitStage.connectingToServer
              : InferenceWaitStage.warmingUp;
        case LiveRuntimePhaseKind.tokenizingPrompt:
          return remote
              ? InferenceWaitStage.connectingToServer
              : InferenceWaitStage.tokenizingPrompt;
        case LiveRuntimePhaseKind.restoringPrefix:
          return remote
              ? InferenceWaitStage.connectingToServer
              : InferenceWaitStage.restoringPrefix;
        case LiveRuntimePhaseKind.prefillingKvCache:
          return remote
              ? InferenceWaitStage.reasoning
              : InferenceWaitStage.prefillingKvCache;
        case LiveRuntimePhaseKind.compactingContext:
          return InferenceWaitStage.compactingContext;
        case LiveRuntimePhaseKind.completed:
          return InferenceWaitStage.synthesizing;
      }
    }
    if (widget.isAwaitingCompute) {
      return InferenceWaitStage.awaitingCompute;
    }
    if (widget.activeToolName != null && widget.activeToolName!.isNotEmpty) {
      return InferenceWaitStage.executingTool;
    }
    if (widget.activeSwarmCount > 0 ||
        (widget.swarmStatusLabel != null &&
            widget.swarmStatusLabel!.trim().isNotEmpty)) {
      return InferenceWaitStage.swarmActive;
    }
    if (widget.isReasoning) {
      return InferenceWaitStage.reasoning;
    }
    return remote
        ? InferenceWaitStage.connectingToServer
        : InferenceWaitStage.prefill;
  }

  String _resolvePrimaryStatusText(InferenceWaitStage stage) {
    final livePhase = widget.livePhase;
    if (widget.livePhaseStatus != null &&
        widget.livePhaseStatus!.trim().isNotEmpty) {
      return widget.livePhaseStatus!;
    }
    if (livePhase != null && livePhase.statusLine.trim().isNotEmpty) {
      return livePhase.statusLine;
    }
    if (widget.activeToolName != null && widget.activeToolName!.isNotEmpty) {
      return 'Executing tool: ${widget.activeToolName}...';
    }
    if (widget.swarmStatusLabel != null &&
        widget.swarmStatusLabel!.trim().isNotEmpty) {
      return widget.swarmStatusLabel!;
    }
    if (widget.activeSwarmCount > 0) {
      final String suffix = widget.activeSwarmCount == 1 ? '' : 's';
      return 'Coordinating ${widget.activeSwarmCount} active subagent$suffix...';
    }
    if (_effectiveIsRemote) {
      if (stage == InferenceWaitStage.connectingToServer) {
        return 'Connecting…';
      }
      if (stage == InferenceWaitStage.reasoning) {
        return 'Thinking…';
      }
      if (stage == InferenceWaitStage.synthesizing) {
        return 'Streaming response…';
      }
    }
    return stage.title;
  }

  static String _humanizePhaseBadgeLabel(String raw) {
    final String trimmed = raw.trim();
    if (trimmed.isEmpty) return trimmed;
    const String kvPrefillPrefix = 'KV Prefill';
    if (trimmed.startsWith(kvPrefillPrefix)) {
      return 'Reading prompt${trimmed.substring(kvPrefillPrefix.length)}';
    }
    const String triagePrefix = 'Triage';
    if (trimmed == triagePrefix || trimmed.startsWith('$triagePrefix ')) {
      return 'Router${trimmed.substring(triagePrefix.length)}';
    }
    return trimmed;
  }

  @override
  Widget build(BuildContext context) {
    super.build(context);
    final theme = Theme.of(context);
    final stage = _currentStage;
    final livePhase = widget.livePhase;
    final isDegraded = livePhase?.isDegradedOrRetrying == true;
    final accentColor = isDegraded
        ? theme.colorScheme.tertiary
        : ThemeConstants.primarySeedColor;
    final String rawBadgeLabel =
        (livePhase != null && livePhase.badgeLabel.trim().isNotEmpty)
            ? livePhase.badgeLabel
            : ((livePhase != null &&
                    livePhase.compositeBadgeLabel.trim().isNotEmpty)
                ? livePhase.compositeBadgeLabel
                : stage.badgeLabel);
    final resolvedBadgeLabel = _humanizePhaseBadgeLabel(rawBadgeLabel);
    final resolvedStatusText = _resolvePrimaryStatusText(stage);
    final resolvedDetailText = livePhase?.detail;

    return Semantics(
      container: true,
      liveRegion: true,
      label: '$resolvedBadgeLabel: $resolvedStatusText',
      child: RepaintBoundary(
        child: Material(
          color: Colors.transparent,
          child: InkWell(
            key: const Key('inference_waiting_indicator_tap_target'),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
            onTap: () {
              final bool nextExpanded = !_isExpanded;
              setState(() => _isExpanded = nextExpanded);
              updateKeepAlive();
              if (nextExpanded) {
                widget.onExpanded?.call();
              }
            },
            child: Padding(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingTiny,
                vertical: LayoutConstants.spacingTiny,
              ),
              child: AnimatedSize(
                duration: ThemeConstants.animationFast,
                curve: Curves.easeOutCubic,
                alignment: Alignment.topLeft,
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    _buildCompactStatusHeaderRow(
                      theme: theme,
                      resolvedBadgeLabel: resolvedBadgeLabel,
                      resolvedStatusText: resolvedStatusText,
                      accentColor: accentColor,
                    ),
                    if (resolvedDetailText != null &&
                        resolvedDetailText.trim().isNotEmpty) ...<Widget>[
                      const SizedBox(height: 2.0),
                      Text(
                        resolvedDetailText,
                        key: const Key('inference_waiting_detail_text'),
                        style: theme.textTheme.bodySmall?.copyWith(
                          fontSize: 11.0,
                          color: theme.colorScheme.onSurfaceVariant,
                        ),
                      ),
                    ] else if (widget.isReasoning &&
                        widget.reasoningTokenCount > 0) ...<Widget>[
                      const SizedBox(height: 2.0),
                      Text(
                        _effectiveIsRemote
                            ? '${widget.reasoningTokenCount} thinking tokens evaluated'
                            : '${widget.reasoningTokenCount} thinking tokens evaluated · routing active experts',
                        style: theme.textTheme.bodySmall?.copyWith(
                          fontSize: 11.0,
                          color: theme.colorScheme.onSurfaceVariant,
                          fontFeatures: const <FontFeature>[
                            FontFeature.tabularFigures(),
                          ],
                        ),
                      ),
                    ],
                    if (_isExpanded)
                      _buildExpandedDetailSection(
                        theme,
                        stage: stage,
                        accentColor: accentColor,
                      ),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  static String _normalizeStatusLabel(String raw) =>
      raw.trim().replaceAll(RegExp(r'(?:…|\.{3})+$'), '').trim().toLowerCase();

  Widget _buildCompactStatusHeaderRow({
    required ThemeData theme,
    required String resolvedBadgeLabel,
    required String resolvedStatusText,
    required Color accentColor,
  }) {
    final bool isRedundantBadge = resolvedBadgeLabel.trim().isNotEmpty &&
        _normalizeStatusLabel(resolvedBadgeLabel) ==
            _normalizeStatusLabel(resolvedStatusText);
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (isRedundantBadge)
          Container(
            key: const Key('inference_waiting_breathing_dot'),
            width: _dotSize,
            height: _dotSize,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: accentColor.withValues(alpha: _dotAlpha),
            ),
          )
        else
          _buildStageBadge(
            theme,
            resolvedBadgeLabel,
            accentColor,
          ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Flexible(
          child: AnimatedDefaultTextStyle(
            duration: ThemeConstants.animationFast,
            curve: Curves.easeOutCubic,
            style: (theme.textTheme.bodySmall ?? const TextStyle()).copyWith(
              fontWeight: FontWeight.w500,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            child: Text(
              resolvedStatusText,
              key: const Key('inference_waiting_status_text'),
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        const _InferenceElapsedTimerText(),
        const SizedBox(width: 2.0),
        Icon(
          _isExpanded ? Icons.expand_less_rounded : Icons.expand_more_rounded,
          key: const Key('inference_waiting_expand_chevron'),
          size: 14.0,
          color: theme.colorScheme.onSurfaceVariant.withValues(
            alpha: 0.65,
          ),
        ),
      ],
    );
  }

  Widget _buildExpandedDetailSection(
    ThemeData theme, {
    required InferenceWaitStage stage,
    required Color accentColor,
  }) {
    final livePhase = widget.livePhase;
    final String? reasoningSnippet = widget.reasoningPreview?.trim();
    final String? swarmText = widget.swarmStatusLabel?.trim().isNotEmpty == true
        ? widget.swarmStatusLabel!.trim()
        : (widget.activeSwarmCount > 0
            ? '${widget.activeSwarmCount} active subagent run${widget.activeSwarmCount == 1 ? '' : 's'}'
            : null);

    return Container(
      key: const Key('inference_waiting_expanded_detail'),
      margin: const EdgeInsets.only(top: LayoutConstants.spacingTiny),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingTiny,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.72),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Text(
            stage.subtitle,
            key: const Key('inference_waiting_stage_subtitle'),
            style: theme.textTheme.bodySmall?.copyWith(
              fontSize: 11.0,
              color: theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.85),
            ),
          ),
          if (livePhase != null &&
              livePhase.modelId.trim().isNotEmpty) ...<Widget>[
            const SizedBox(height: 2.0),
            Text(
              livePhase.runtimeFamily.trim().isNotEmpty
                  ? '${livePhase.modelId} · ${livePhase.runtimeFamily}'
                  : livePhase.modelId,
              key: const Key('inference_waiting_model_provenance'),
              style: theme.textTheme.labelSmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: 10.5,
                color:
                    theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.74),
              ),
            ),
          ],
          if (reasoningSnippet != null &&
              reasoningSnippet.isNotEmpty) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingMicro),
            ConstrainedBox(
              key: const Key('inference_waiting_reasoning_preview_box'),
              constraints: const BoxConstraints(
                minHeight: _reasoningPreviewHeight,
              ),
              child: Text(
                reasoningSnippet,
                key: const Key('inference_waiting_reasoning_preview'),
                maxLines: _reasoningPreviewMaxLines,
                overflow: TextOverflow.ellipsis,
                textHeightBehavior: _reasoningPreviewHeightBehavior,
                strutStyle: const StrutStyle(
                  fontSize: _reasoningPreviewFontSize,
                  height: _reasoningPreviewLineHeight,
                  forceStrutHeight: true,
                ),
                style: theme.textTheme.bodySmall?.copyWith(
                  fontSize: _reasoningPreviewFontSize,
                  height: _reasoningPreviewLineHeight,
                  fontStyle: FontStyle.italic,
                  color: theme.colorScheme.onSurfaceVariant.withValues(
                    alpha: _reasoningPreviewTextAlpha,
                  ),
                ),
              ),
            ),
          ],
          if (swarmText != null) ...<Widget>[
            const SizedBox(height: 2.0),
            Text(
              swarmText,
              key: const Key('inference_waiting_swarm_detail'),
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: 10.5,
                fontWeight: FontWeight.w600,
                color: accentColor,
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildStageBadge(
    ThemeData theme,
    String badgeLabel,
    Color accentColor,
  ) {
    return AnimatedContainer(
      key: const Key('inference_waiting_badge'),
      duration: ThemeConstants.animationFast,
      curve: Curves.easeOutCubic,
      padding: const EdgeInsets.symmetric(
        horizontal: _badgeHorizontalPad,
        vertical: _badgeVerticalPad,
      ),
      decoration: BoxDecoration(
        color: accentColor.withValues(alpha: _badgeBgAlpha),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Container(
            key: const Key('inference_waiting_breathing_dot'),
            width: _dotSize,
            height: _dotSize,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: accentColor.withValues(alpha: _dotAlpha),
            ),
          ),
          const SizedBox(width: _badgeDotGap),
          Text(
            badgeLabel,
            style: theme.textTheme.labelSmall?.copyWith(
              fontWeight: FontWeight.w700,
              fontSize: _badgeFontSize,
              color: accentColor,
              letterSpacing: _badgeLetterSpacing,
            ),
          ),
        ],
      ),
    );
  }
}

/// Narrow raster-isolated 2Hz elapsed timer readout with tabular figures and
/// fixed minimum width so [InferenceWaitingIndicator] never rebuilds on ticks.
class _InferenceElapsedTimerText extends StatefulWidget {
  const _InferenceElapsedTimerText();

  @override
  State<_InferenceElapsedTimerText> createState() =>
      _InferenceElapsedTimerTextState();
}

class _InferenceElapsedTimerTextState
    extends State<_InferenceElapsedTimerText> {
  static const int _tickIntervalMs = 500;
  static const double _msPerSecond = 1000.0;
  static const double _minReadoutWidth = 28.0;
  static const double _fontSize = 10.5;
  static const double _textAlpha = 0.70;
  static const String _testBindingMarker = 'Test';

  Timer? _elapsedTimer;
  int _elapsedMs = 0;

  bool get _shouldRunContinuousLoop {
    if (AnimatedFerrisMascot.debugForceAnimationInTests) {
      return true;
    }
    final String bindingType = WidgetsBinding.instance.runtimeType.toString();
    return !bindingType.contains(_testBindingMarker);
  }

  @override
  void initState() {
    super.initState();
    if (_shouldRunContinuousLoop) {
      _elapsedTimer = Timer.periodic(
        const Duration(milliseconds: _tickIntervalMs),
        (_) {
          if (mounted) {
            setState(() {
              _elapsedMs += _tickIntervalMs;
            });
          }
        },
      );
    }
  }

  @override
  void dispose() {
    _elapsedTimer?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String seconds = (_elapsedMs / _msPerSecond).toStringAsFixed(1);
    return RepaintBoundary(
      child: ConstrainedBox(
        constraints: const BoxConstraints(minWidth: _minReadoutWidth),
        child: Text(
          '${seconds}s',
          textAlign: TextAlign.right,
          maxLines: 1,
          style: theme.textTheme.labelSmall?.copyWith(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontSize: _fontSize,
            fontWeight: FontWeight.w500,
            color: theme.colorScheme.onSurfaceVariant.withValues(
              alpha: _textAlpha,
            ),
            fontFeatures: const <FontFeature>[
              FontFeature.tabularFigures(),
            ],
          ),
        ),
      ),
    );
  }
}

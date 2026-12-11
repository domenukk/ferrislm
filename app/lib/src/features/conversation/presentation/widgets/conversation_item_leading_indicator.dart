import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../../core/constants/conversation_rail_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../models/conversation_item.dart';

/// Strongly-typed ongoing animation mode for [ConversationItemLeadingIndicator].
enum LiveOngoingAnimationMode {
  generating(ConversationRailConstants.animKindGenerating),
  runningTools(ConversationRailConstants.animKindTools),
  runningSubagents(ConversationRailConstants.animKindSubagents),
  waiting(ConversationRailConstants.animKindWaiting),
  queued(ConversationRailConstants.animKindQueued);

  final String kindKey;
  const LiveOngoingAnimationMode(this.kindKey);

  static LiveOngoingAnimationMode? fromLiveState(
    ConversationLiveStateModel state,
  ) {
    return switch (state) {
      ConversationGeneratingState() => LiveOngoingAnimationMode.generating,
      ConversationRunningToolsState() => LiveOngoingAnimationMode.runningTools,
      ConversationRunningSubagentsState() =>
        LiveOngoingAnimationMode.runningSubagents,
      ConversationWaitingState() => LiveOngoingAnimationMode.waiting,
      ConversationQueuedState() => LiveOngoingAnimationMode.queued,
      ConversationIdleState() ||
      ConversationAwaitingDecisionState() ||
      ConversationFailedState() =>
        null,
    };
  }
}

/// Leading indicator icon or bespoke vector animation for [ConversationListItem] based on live state.
class ConversationItemLeadingIndicator extends StatefulWidget {
  final ConversationItem conversation;

  const ConversationItemLeadingIndicator({
    super.key,
    required this.conversation,
  });

  /// Whether [conversation] warrants a leading glyph (live activity, decision,
  /// error, archived, or pinned — never a redundant chat bubble on idle rows).
  static bool hasVisibleIndicator(ConversationItem conversation) {
    final ConversationLiveStateModel live = conversation.liveState;
    if (LiveOngoingAnimationMode.fromLiveState(live) != null) {
      return true;
    }
    return switch (live) {
      ConversationAwaitingDecisionState() || ConversationFailedState() => true,
      ConversationIdleState() ||
      ConversationQueuedState() ||
      ConversationGeneratingState() ||
      ConversationRunningToolsState() ||
      ConversationRunningSubagentsState() ||
      ConversationWaitingState() =>
        conversation.isArchived || conversation.isPinned,
    };
  }

  @override
  State<ConversationItemLeadingIndicator> createState() =>
      _ConversationItemLeadingIndicatorState();
}

class _ConversationItemLeadingIndicatorState
    extends State<ConversationItemLeadingIndicator> {
  static const int _tickIntervalMs = 64;
  static const String _testBindingMarker = 'Test';

  final ValueNotifier<double> _progress = ValueNotifier<double>(0.0);
  Timer? _animTimer;

  bool get _isTestBinding => WidgetsBinding.instance.runtimeType
      .toString()
      .contains(_testBindingMarker);

  @override
  void initState() {
    super.initState();
    _syncAnimationState(readMediaQuery: false);
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    _syncAnimationState();
  }

  @override
  void didUpdateWidget(covariant ConversationItemLeadingIndicator oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.conversation.liveState.isRunning !=
        widget.conversation.liveState.isRunning) {
      _syncAnimationState();
    }
  }

  void _syncAnimationState({bool readMediaQuery = true}) {
    final bool disableAnimations = readMediaQuery &&
        mounted &&
        (MediaQuery.maybeDisableAnimationsOf(context) ?? false);
    final bool shouldAnimate = widget.conversation.liveState.isRunning &&
        !disableAnimations &&
        !_isTestBinding;
    if (shouldAnimate) {
      if (_animTimer == null) {
        final int periodMs =
            ConversationRailConstants.liveAnimationDuration.inMilliseconds;
        final double step = periodMs > 0 ? _tickIntervalMs / periodMs : 0.05;
        _animTimer = Timer.periodic(
          const Duration(milliseconds: _tickIntervalMs),
          (_) {
            if (!mounted) return;
            _progress.value = (_progress.value + step) % 1.0;
          },
        );
      }
    } else {
      _animTimer?.cancel();
      _animTimer = null;
    }
  }

  @override
  void dispose() {
    _animTimer?.cancel();
    _animTimer = null;
    _progress.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ConversationLiveStateModel live = widget.conversation.liveState;
    final LiveOngoingAnimationMode? animMode =
        LiveOngoingAnimationMode.fromLiveState(live);
    if (animMode != null) {
      return RepaintBoundary(
        child: SizedBox(
          key: Key(
            ConversationRailConstants.liveSpinnerKey(widget.conversation.id),
          ),
          width: ConversationOverviewConstants.liveSpinnerSize,
          height: ConversationOverviewConstants.liveSpinnerSize,
          child: ValueListenableBuilder<double>(
            valueListenable: _progress,
            builder: (BuildContext context, double progress, Widget? _) {
              return CustomPaint(
                key: Key(
                  ConversationRailConstants.liveAnimationKindKey(
                    widget.conversation.id,
                    animMode.kindKey,
                  ),
                ),
                painter: _LiveOngoingVectorPainter(
                  mode: animMode,
                  progress: progress,
                  primaryColor: theme.colorScheme.primary,
                  secondaryColor:
                      ThemeConstants.decisionAccentFor(theme.brightness),
                ),
              );
            },
          ),
        ),
      );
    }

    return switch (live) {
      ConversationAwaitingDecisionState(:final kind) => Icon(
          kind.icon,
          key: Key(
            ConversationRailConstants.decisionIconKey(widget.conversation.id),
          ),
          size: LayoutConstants.iconSizeSmall,
          color: ThemeConstants.decisionAccentFor(theme.brightness),
        ),
      ConversationFailedState() => OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.cancel,
          fallbackIcon: Icons.error_outline_rounded,
          size: LayoutConstants.iconSizeSmall,
          color: theme.colorScheme.error,
          isHighlighted: true,
        ),
      ConversationIdleState() ||
      ConversationQueuedState() ||
      ConversationGeneratingState() ||
      ConversationRunningToolsState() ||
      ConversationRunningSubagentsState() ||
      ConversationWaitingState() =>
        widget.conversation.isArchived
            ? OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.archiveBox,
                fallbackIcon: Icons.archive_outlined,
                size: LayoutConstants.iconSizeSmall,
                color: theme.colorScheme.onSurfaceVariant,
              )
            : (widget.conversation.isPinned
                ? OnboardingSvgIcon(
                    key: Key(
                      ConversationRailConstants.pinnedIconKey(
                        widget.conversation.id,
                      ),
                    ),
                    glyph: OnboardingSvgGlyph.pushPin,
                    fallbackIcon: Icons.push_pin_rounded,
                    size: 14.0,
                    color: theme.colorScheme.onSurfaceVariant,
                  )
                : const SizedBox.shrink()),
    };
  }
}

class _LiveOngoingVectorPainter extends CustomPainter {
  static const double _twoPi = math.pi * 2.0;
  static const int _gearTeethCount = 6;
  static const int _subagentSatelliteCount = 3;

  final LiveOngoingAnimationMode mode;
  final double progress;
  final Color primaryColor;
  final Color secondaryColor;

  const _LiveOngoingVectorPainter({
    required this.mode,
    required this.progress,
    required this.primaryColor,
    required this.secondaryColor,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final Offset center = Offset(size.width / 2.0, size.height / 2.0);
    final double radius = math.min(size.width, size.height) / 2.0;

    switch (mode) {
      case LiveOngoingAnimationMode.generating:
        _paintGenerating(canvas, center, radius);
      case LiveOngoingAnimationMode.runningTools:
        _paintRunningTools(canvas, center, radius);
      case LiveOngoingAnimationMode.runningSubagents:
        _paintRunningSubagents(canvas, center, radius);
      case LiveOngoingAnimationMode.waiting:
      case LiveOngoingAnimationMode.queued:
        _paintWaitingOrQueued(canvas, center, radius);
    }
  }

  void _paintGenerating(Canvas canvas, Offset center, double radius) {
    final Paint arcPaint = Paint()
      ..color = primaryColor
      ..style = PaintingStyle.stroke
      ..strokeWidth = ConversationOverviewConstants.liveSpinnerStrokeWidth
      ..strokeCap = StrokeCap.round;

    final double startAngle = progress * _twoPi;
    canvas.drawArc(
      Rect.fromCircle(center: center, radius: radius * 0.85),
      startAngle,
      math.pi * 1.25,
      false,
      arcPaint,
    );

    final double pulse = 0.25 + 0.15 * math.sin(progress * _twoPi);
    final Paint corePaint = Paint()
      ..color = secondaryColor.withValues(alpha: 0.85)
      ..style = PaintingStyle.fill;
    canvas.drawCircle(center, radius * pulse, corePaint);
  }

  void _paintRunningTools(Canvas canvas, Offset center, double radius) {
    final Paint ringPaint = Paint()
      ..color = primaryColor
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.6;
    canvas.drawCircle(center, radius * 0.58, ringPaint);

    final Paint toothPaint = Paint()
      ..color = primaryColor
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.8
      ..strokeCap = StrokeCap.round;

    final double baseAngle = progress * _twoPi;
    for (int i = 0; i < _gearTeethCount; i++) {
      final double angle = baseAngle + (i * _twoPi / _gearTeethCount);
      final Offset inner = Offset(
        center.dx + math.cos(angle) * (radius * 0.55),
        center.dy + math.sin(angle) * (radius * 0.55),
      );
      final Offset outer = Offset(
        center.dx + math.cos(angle) * (radius * 0.92),
        center.dy + math.sin(angle) * (radius * 0.92),
      );
      canvas.drawLine(inner, outer, toothPaint);
    }
  }

  void _paintRunningSubagents(Canvas canvas, Offset center, double radius) {
    final Paint spokePaint = Paint()
      ..color = primaryColor.withValues(alpha: 0.55)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.2;
    final Paint nodePaint = Paint()
      ..color = secondaryColor
      ..style = PaintingStyle.fill;
    final Paint hubPaint = Paint()
      ..color = primaryColor
      ..style = PaintingStyle.fill;

    final double baseAngle = progress * _twoPi;
    for (int i = 0; i < _subagentSatelliteCount; i++) {
      final double angle = baseAngle + (i * _twoPi / _subagentSatelliteCount);
      final Offset sat = Offset(
        center.dx + math.cos(angle) * (radius * 0.78),
        center.dy + math.sin(angle) * (radius * 0.78),
      );
      canvas.drawLine(center, sat, spokePaint);
      canvas.drawCircle(sat, radius * 0.22, nodePaint);
    }
    canvas.drawCircle(center, radius * 0.28, hubPaint);
  }

  void _paintWaitingOrQueued(Canvas canvas, Offset center, double radius) {
    final double waveRadius = radius * (0.45 + 0.45 * progress);
    final Paint wavePaint = Paint()
      ..color = secondaryColor.withValues(alpha: 1.0 - progress * 0.75)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.5;
    canvas.drawCircle(center, waveRadius, wavePaint);

    final Paint outerRing = Paint()
      ..color = primaryColor.withValues(alpha: 0.7)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.4;
    canvas.drawCircle(center, radius * 0.85, outerRing);

    final double handAngle = -math.pi / 2.0 + (progress * _twoPi);
    final Offset handEnd = Offset(
      center.dx + math.cos(handAngle) * (radius * 0.55),
      center.dy + math.sin(handAngle) * (radius * 0.55),
    );
    canvas.drawLine(center, handEnd, outerRing);
  }

  @override
  bool shouldRepaint(covariant _LiveOngoingVectorPainter oldDelegate) {
    return oldDelegate.mode != mode ||
        oldDelegate.progress != progress ||
        oldDelegate.primaryColor != primaryColor ||
        oldDelegate.secondaryColor != secondaryColor;
  }
}

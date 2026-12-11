import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';

import '../../../../core/constants/layout_constants.dart';

/// Extension on [SelectableRegionState] exposing whether an active selection
/// or selection toolbar is present so horizontal swipe gestures can yield (`L150.G.1`).
extension SelectableRegionSwipeGuardExtension on SelectableRegionState {
  /// Whether this [SelectableRegion] currently has an active uncollapsed text
  /// selection or visible selection toolbar.
  bool get isToolbarVisible {
    if (!mounted) {
      return false;
    }
    return contextMenuButtonItems.any(
      (ContextMenuButtonItem item) => item.type == ContextMenuButtonType.copy,
    );
  }
}

/// Touch-only, direction-locked swipe-to-reply wrapper for chat [MessageBubble]s (`L150.G.1`).
///
/// Guards against gesture arena collisions with [SelectionArea], selection handle
/// dragging, desktop mouse selection, and inner horizontally scrollable code blocks,
/// diffs, and Markdown tables.
class SwipeToReplyWrapper extends StatefulWidget {
  /// Horizontal drag distance (in dp) required to trigger haptic feedback and
  /// dispatch [onReply] upon pointer release.
  static const double replyTriggerThresholdDp = 56.0;

  /// Maximum horizontal translation (in dp) applied to the wrapped bubble.
  static const double maxSwipeTranslationDp = 72.0;

  /// Minimum horizontal slop (in dp) to lock into a rightward swipe gesture.
  static const double minDirectionLockSlopDp =
      LayoutConstants.selectionAreaStationaryTouchSlop;

  /// Horizontal exclusion zone (in dp) reserved along the left and right
  /// viewport edges so Android/iOS system back and navigation gestures are
  /// never intercepted by bubble swipe-to-reply.
  static const double systemEdgeGestureExclusionDp = 24.0;

  /// Duration of the spring return animation back to `0.0` dp on release/cancel.
  static const Duration springReturnDuration = Duration(milliseconds: 240);

  /// Curve used to animate the bubble translation back to `0.0` dp.
  static const Curve springReturnCurve = Curves.easeOutCubic;

  /// Diameter (in dp) of the circular reply indicator badge revealed behind the bubble.
  static const double replyBadgeSizeDp = 32.0;

  /// Icon size (in dp) inside the circular reply indicator badge.
  static const double replyIconSizeDp = 18.0;

  /// Left inset (in dp) for the circular reply indicator badge.
  static const double replyBadgeLeftInsetDp = 8.0;

  /// Optional message identifier used for deterministic widget keys.
  final String? messageId;

  /// Wrapped message bubble display container.
  final Widget child;

  /// Callback invoked on pointer release when the rightward drag reached
  /// [replyTriggerThresholdDp].
  final VoidCallback onReply;

  /// Optional external predicate reporting whether text selection or the
  /// selection toolbar is currently active in the parent [MessageListView].
  final bool Function()? isSelectionActive;

  /// Whether swipe-to-reply is enabled for this bubble.
  final bool enabled;

  /// Optional initial horizontal translation (in dp) for visual tests and demos.
  final double initialDragOffset;

  const SwipeToReplyWrapper({
    super.key,
    this.messageId,
    required this.child,
    required this.onReply,
    this.isSelectionActive,
    this.enabled = true,
    this.initialDragOffset = 0.0,
  });

  @override
  State<SwipeToReplyWrapper> createState() => SwipeToReplyWrapperState();
}

/// State for [SwipeToReplyWrapper], exposing [dragOffset] and [isGestureEnabled]
/// for deterministic inspection in widget tests.
class SwipeToReplyWrapperState extends State<SwipeToReplyWrapper>
    with SingleTickerProviderStateMixin {
  late final AnimationController _returnController;
  double _dragOffset = 0.0;
  double _releaseStartOffset = 0.0;
  bool _thresholdHapticTriggered = false;
  bool _lastHitWasInnerHorizontalScrollable = false;

  /// Current horizontal translation (in dp) applied to the bubble (`0.0 .. 72.0`).
  double get dragOffset => _dragOffset;

  /// Whether the current drag has reached or exceeded [SwipeToReplyWrapper.replyTriggerThresholdDp].
  bool get hasReachedThreshold =>
      _dragOffset >= SwipeToReplyWrapper.replyTriggerThresholdDp;

  /// Whether the swipe-to-reply gesture recognizer is currently allowed to accept touch input.
  bool get isGestureEnabled => widget.enabled && !_isSelectionOrToolbarActive();

  @override
  void initState() {
    super.initState();
    _dragOffset = widget.initialDragOffset;
    _returnController = AnimationController(
      vsync: this,
      duration: SwipeToReplyWrapper.springReturnDuration,
    )..addListener(_onReturnAnimationTick);
  }

  @override
  void dispose() {
    _returnController
      ..removeListener(_onReturnAnimationTick)
      ..dispose();
    super.dispose();
  }

  void _onReturnAnimationTick() {
    if (!mounted) {
      return;
    }
    final double curved = SwipeToReplyWrapper.springReturnCurve.transform(
      _returnController.value,
    );
    setState(() {
      _dragOffset = _releaseStartOffset * (1.0 - curved);
    });
  }

  bool _isSelectionOrToolbarActive() {
    if (!widget.enabled) {
      return true;
    }
    if (widget.isSelectionActive?.call() ?? false) {
      return true;
    }
    if (!mounted) {
      return false;
    }
    final SelectableRegionState? region =
        context.findAncestorStateOfType<SelectableRegionState>();
    if (region != null && region.isToolbarVisible) {
      return true;
    }
    return false;
  }

  bool _canAcceptSwipe() {
    if (_lastHitWasInnerHorizontalScrollable) {
      return false;
    }
    return !_isSelectionOrToolbarActive();
  }

  void _animateReturnToZero() {
    if (_dragOffset <= 0.0) {
      if (_dragOffset != 0.0 && mounted) {
        setState(() {
          _dragOffset = 0.0;
        });
      }
      return;
    }
    _releaseStartOffset = _dragOffset;
    _returnController.forward(from: 0.0);
  }

  void _handleDragStart(DragStartDetails details) {
    if (details.kind != PointerDeviceKind.touch || !_canAcceptSwipe()) {
      return;
    }
    if (_returnController.isAnimating) {
      _returnController.stop();
    }
    _thresholdHapticTriggered =
        _dragOffset >= SwipeToReplyWrapper.replyTriggerThresholdDp;
  }

  void _handleDragUpdate(DragUpdateDetails details) {
    if (!_canAcceptSwipe()) {
      _thresholdHapticTriggered = false;
      _animateReturnToZero();
      return;
    }
    final double deltaX = details.primaryDelta ?? details.delta.dx;
    final double nextOffset = (_dragOffset + deltaX).clamp(
      0.0,
      SwipeToReplyWrapper.maxSwipeTranslationDp,
    );
    if (nextOffset >= SwipeToReplyWrapper.replyTriggerThresholdDp &&
        !_thresholdHapticTriggered) {
      _thresholdHapticTriggered = true;
      HapticFeedback.lightImpact();
    } else if (nextOffset < SwipeToReplyWrapper.replyTriggerThresholdDp) {
      _thresholdHapticTriggered = false;
    }
    if (nextOffset != _dragOffset && mounted) {
      setState(() {
        _dragOffset = nextOffset;
      });
    }
  }

  void _handleDragEnd(DragEndDetails details) {
    final bool shouldTriggerReply =
        _dragOffset >= SwipeToReplyWrapper.replyTriggerThresholdDp &&
            !_isSelectionOrToolbarActive();
    _thresholdHapticTriggered = false;
    _animateReturnToZero();
    if (shouldTriggerReply) {
      widget.onReply();
    }
  }

  void _handleDragCancel() {
    _thresholdHapticTriggered = false;
    _animateReturnToZero();
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final double viewportWidth = MediaQuery.sizeOf(context).width;
    final double progress =
        (_dragOffset / SwipeToReplyWrapper.replyTriggerThresholdDp)
            .clamp(0.0, 1.0);
    final bool isArmed = hasReachedThreshold;

    return RawGestureDetector(
      key: widget.messageId != null
          ? Key('swipe_to_reply_detector_${widget.messageId}')
          : null,
      behavior: HitTestBehavior.deferToChild,
      gestures: <Type, GestureRecognizerFactory>{
        _SwipeToReplyGestureRecognizer: GestureRecognizerFactoryWithHandlers<
            _SwipeToReplyGestureRecognizer>(
          () => _SwipeToReplyGestureRecognizer(
            debugOwner: this,
            canAcceptSwipe: _canAcceptSwipe,
            viewportWidth: viewportWidth,
          ),
          (_SwipeToReplyGestureRecognizer instance) {
            instance
              ..gestureSettings = const DeviceGestureSettings(
                touchSlop: SwipeToReplyWrapper.minDirectionLockSlopDp,
              )
              ..viewportWidth = viewportWidth
              ..onStart = _handleDragStart
              ..onUpdate = _handleDragUpdate
              ..onEnd = _handleDragEnd
              ..onCancel = _handleDragCancel;
          },
        ),
      },
      child: _InnerHorizontalScrollGuard(
        onHitTestInnerScrollable: (bool hitInnerScrollable) {
          _lastHitWasInnerHorizontalScrollable = hitInnerScrollable;
        },
        child: Stack(
          alignment: Alignment.centerLeft,
          children: <Widget>[
            if (_dragOffset > 0.0)
              Positioned(
                left: SwipeToReplyWrapper.replyBadgeLeftInsetDp,
                child: Opacity(
                  opacity: progress,
                  child: Transform.scale(
                    scale: 0.65 + (0.35 * progress),
                    child: Container(
                      key: widget.messageId != null
                          ? Key('swipe_to_reply_badge_${widget.messageId}')
                          : const Key('swipe_to_reply_badge'),
                      width: SwipeToReplyWrapper.replyBadgeSizeDp,
                      height: SwipeToReplyWrapper.replyBadgeSizeDp,
                      decoration: BoxDecoration(
                        shape: BoxShape.circle,
                        color: isArmed
                            ? theme.colorScheme.primaryContainer
                            : theme.colorScheme.surfaceContainerHighest,
                      ),
                      alignment: Alignment.center,
                      child: Icon(
                        Icons.reply_rounded,
                        size: SwipeToReplyWrapper.replyIconSizeDp,
                        color: isArmed
                            ? theme.colorScheme.primary
                            : theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                  ),
                ),
              ),
            Transform.translate(
              key: widget.messageId != null
                  ? Key('swipe_to_reply_transform_${widget.messageId}')
                  : null,
              offset: Offset(_dragOffset, 0.0),
              child: widget.child,
            ),
          ],
        ),
      ),
    );
  }
}

/// Touch-only, rightward-direction-locked horizontal drag recognizer (`L150.G.1`).
class _SwipeToReplyGestureRecognizer extends HorizontalDragGestureRecognizer {
  final bool Function() canAcceptSwipe;
  double viewportWidth;

  Offset? _pointerDownPosition;
  Offset _totalDelta = Offset.zero;
  bool _acceptedInArena = false;

  _SwipeToReplyGestureRecognizer({
    required super.debugOwner,
    required this.canAcceptSwipe,
    this.viewportWidth = 0.0,
  }) : super(
          supportedDevices: const <PointerDeviceKind>{PointerDeviceKind.touch},
        ) {
    dragStartBehavior = DragStartBehavior.down;
  }

  @override
  bool isPointerAllowed(PointerEvent event) {
    if (event.kind != PointerDeviceKind.touch) {
      return false;
    }
    final double edgeExclusion =
        SwipeToReplyWrapper.systemEdgeGestureExclusionDp;
    if (event.position.dx < edgeExclusion ||
        (viewportWidth > 0.0 &&
            event.position.dx > viewportWidth - edgeExclusion)) {
      return false;
    }
    if (!canAcceptSwipe()) {
      return false;
    }
    return super.isPointerAllowed(event);
  }

  @override
  void addAllowedPointer(PointerDownEvent event) {
    _pointerDownPosition = event.position;
    _totalDelta = Offset.zero;
    _acceptedInArena = false;
    super.addAllowedPointer(event);
  }

  @override
  void acceptGesture(int pointer) {
    _acceptedInArena = true;
    super.acceptGesture(pointer);
  }

  @override
  void rejectGesture(int pointer) {
    _acceptedInArena = false;
    super.rejectGesture(pointer);
  }

  @override
  void handleEvent(PointerEvent event) {
    if (!canAcceptSwipe()) {
      resolve(GestureDisposition.rejected);
      return;
    }
    if (event is PointerMoveEvent && !_acceptedInArena) {
      final Offset? downPos = _pointerDownPosition;
      if (downPos != null) {
        _totalDelta = event.position - downPos;
        final double absDx = _totalDelta.dx.abs();
        final double absDy = _totalDelta.dy.abs();
        if (absDy > absDx &&
            absDy > SwipeToReplyWrapper.minDirectionLockSlopDp) {
          resolve(GestureDisposition.rejected);
          return;
        }
        if (_totalDelta.dx < -SwipeToReplyWrapper.minDirectionLockSlopDp) {
          resolve(GestureDisposition.rejected);
          return;
        }
      }
    }
    super.handleEvent(event);
  }

  @override
  bool hasSufficientGlobalDistanceToAccept(
    PointerDeviceKind pointerDeviceKind,
    double? deviceTouchSlop,
  ) {
    if (pointerDeviceKind != PointerDeviceKind.touch || !canAcceptSwipe()) {
      return false;
    }
    final double absDx = _totalDelta.dx.abs();
    final double absDy = _totalDelta.dy.abs();
    return globalDistanceMoved > SwipeToReplyWrapper.minDirectionLockSlopDp &&
        _totalDelta.dx > SwipeToReplyWrapper.minDirectionLockSlopDp &&
        absDx > absDy;
  }
}

/// Render-object guard that inspects the subtree hit-test path using
/// [HitTestBehavior.deferToChild] semantics and reports whether the pointer
/// originated inside an inner horizontally scrollable viewport (code blocks,
/// diffs, tables) or a [RenderTable].
class _InnerHorizontalScrollGuard extends SingleChildRenderObjectWidget {
  final ValueChanged<bool> onHitTestInnerScrollable;

  const _InnerHorizontalScrollGuard({
    required this.onHitTestInnerScrollable,
    required super.child,
  });

  @override
  RenderObject createRenderObject(BuildContext context) {
    return _RenderInnerHorizontalScrollGuard(
      onHitTestInnerScrollable: onHitTestInnerScrollable,
    );
  }

  @override
  void updateRenderObject(
    BuildContext context,
    covariant _RenderInnerHorizontalScrollGuard renderObject,
  ) {
    renderObject.onHitTestInnerScrollable = onHitTestInnerScrollable;
  }
}

class _RenderInnerHorizontalScrollGuard extends RenderProxyBox {
  ValueChanged<bool> onHitTestInnerScrollable;

  _RenderInnerHorizontalScrollGuard({
    required this.onHitTestInnerScrollable,
  });

  @override
  bool hitTest(BoxHitTestResult result, {required Offset position}) {
    if (!size.contains(position)) {
      return false;
    }
    final int pathLengthBefore = result.path.length;
    if (hitTestChildren(result, position: position) || hitTestSelf(position)) {
      bool hitInnerHorizontalScrollable = false;
      final List<HitTestEntry<HitTestTarget>> entries =
          result.path.toList(growable: false);
      for (int i = pathLengthBefore; i < entries.length; i++) {
        final HitTestTarget target = entries[i].target;
        if (target is RenderViewportBase && target.axis == Axis.horizontal) {
          hitInnerHorizontalScrollable = true;
          break;
        }
        if (target is RenderTable ||
            target is RenderClipRRect ||
            target is RenderClipPath) {
          hitInnerHorizontalScrollable = true;
          break;
        }
      }
      onHitTestInnerScrollable(hitInnerHorizontalScrollable);
      result.add(BoxHitTestEntry(this, position));
      return true;
    }
    return false;
  }
}

import 'package:flutter/material.dart';

import '../../domain/composer_ghost_completion.dart';

/// Wraps an autocomplete popup row so swiping right accepts that row in addition to tapping.
class SwipeRightToAcceptRow extends StatefulWidget {
  static const double _maxVisualShiftDx = 10.0;
  static const double _visualShiftDamping = 0.25;

  final VoidCallback onAccept;
  final Widget child;

  const SwipeRightToAcceptRow({
    super.key,
    required this.onAccept,
    required this.child,
  });

  @override
  State<SwipeRightToAcceptRow> createState() => _SwipeRightToAcceptRowState();
}

class _SwipeRightToAcceptRowState extends State<SwipeRightToAcceptRow> {
  double _dragDx = 0.0;
  double _dragDy = 0.0;
  double _visualShiftDx = 0.0;

  void _resetDrag() {
    _dragDx = 0.0;
    _dragDy = 0.0;
    if (_visualShiftDx != 0.0 && mounted) {
      setState(() => _visualShiftDx = 0.0);
    }
  }

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      behavior: HitTestBehavior.translucent,
      onHorizontalDragStart: (_) {
        _dragDx = 0.0;
        _dragDy = 0.0;
      },
      onHorizontalDragUpdate: (DragUpdateDetails details) {
        _dragDx += details.delta.dx;
        _dragDy += details.delta.dy;
        final double nextShift =
            (_dragDx * SwipeRightToAcceptRow._visualShiftDamping)
                .clamp(0.0, SwipeRightToAcceptRow._maxVisualShiftDx);
        if (nextShift != _visualShiftDx) {
          setState(() => _visualShiftDx = nextShift);
        }
      },
      onHorizontalDragEnd: (DragEndDetails details) {
        final double dx = _dragDx;
        final double dy = _dragDy;
        _resetDrag();
        if (ComposerSwipeThresholds.isSwipeRightOffset(dx: dx, dy: dy) ||
            ComposerSwipeThresholds.isSwipeRightVelocity(
              details.primaryVelocity,
            )) {
          widget.onAccept();
        }
      },
      onHorizontalDragCancel: _resetDrag,
      child: _visualShiftDx == 0.0
          ? widget.child
          : Transform.translate(
              offset: Offset(_visualShiftDx, 0.0),
              child: widget.child,
            ),
    );
  }
}

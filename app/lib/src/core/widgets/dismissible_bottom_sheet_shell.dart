import 'dart:async';

import 'package:flutter/material.dart';

import '../constants/layout_constants.dart';
import '../constants/theme_constants.dart';

/// Shared borderless bottom-sheet modal shell with desktop `maxWidth` centering,
/// a tactile drag handle pill, and interactive swipe-down-to-dismiss gestures.
class DismissibleBottomSheetShell extends StatefulWidget {
  const DismissibleBottomSheetShell({
    super.key,
    required this.child,
    this.maxWidth = defaultMaxWidth,
    this.maxHeightFraction = LayoutConstants.modalSheetMaxHeightFraction,
    this.dragHandleKey,
    this.canDismiss = true,
    this.onDismissed,
  });

  /// Default centered maximum width on wide desktop/tablet viewports.
  static const double defaultMaxWidth = 600.0;

  /// Downward drag distance (logical px) that immediately dismisses the sheet.
  static const double _dismissDistancePx = 92.0;

  /// Downward drag fraction of sheet height that dismisses the sheet.
  static const double _dismissHeightFraction = 0.28;

  /// Downward fling velocity (px/s) that dismisses the sheet.
  static const double _dismissVelocityPxPerSec = 280.0;

  static const double _handleHitHeight = 26.0;
  static const Duration _springBackDuration = Duration(milliseconds: 180);

  final Widget child;
  final double maxWidth;
  final double maxHeightFraction;
  final Key? dragHandleKey;
  final bool canDismiss;
  final VoidCallback? onDismissed;

  @override
  State<DismissibleBottomSheetShell> createState() =>
      _DismissibleBottomSheetShellState();
}

class _DismissibleBottomSheetShellState
    extends State<DismissibleBottomSheetShell>
    with SingleTickerProviderStateMixin {
  late final AnimationController _resetController;
  Animation<double>? _resetAnimation;
  double _dragOffsetY = 0.0;
  bool _dismissTriggered = false;

  @override
  void initState() {
    super.initState();
    _resetController = AnimationController(
      vsync: this,
      duration: DismissibleBottomSheetShell._springBackDuration,
    )..addListener(() {
        final Animation<double>? anim = _resetAnimation;
        if (anim != null && mounted) {
          setState(() => _dragOffsetY = anim.value);
        }
      });
  }

  @override
  void dispose() {
    _resetController.dispose();
    super.dispose();
  }

  void _dismissOnce() {
    if (_dismissTriggered || !widget.canDismiss || !mounted) return;
    _dismissTriggered = true;
    final VoidCallback? callback = widget.onDismissed;
    if (callback != null) {
      callback();
      return;
    }
    unawaited(Navigator.of(context).maybePop());
  }

  void _handleDragUpdate(DragUpdateDetails details) {
    if (_dismissTriggered || !widget.canDismiss) return;
    if (_resetController.isAnimating) {
      _resetController.stop();
    }
    final double next =
        (_dragOffsetY + (details.primaryDelta ?? 0.0)).clamp(0.0, 600.0);
    if (next != _dragOffsetY) {
      setState(() => _dragOffsetY = next);
    }
  }

  void _handleDragEnd(DragEndDetails details) {
    if (_dismissTriggered || !widget.canDismiss) return;
    final double velocity = details.primaryVelocity ?? 0.0;
    final RenderBox? box = context.findRenderObject() as RenderBox?;
    final double sheetHeight = box?.size.height ?? 320.0;
    final double threshold =
        (sheetHeight * DismissibleBottomSheetShell._dismissHeightFraction)
            .clamp(56.0, DismissibleBottomSheetShell._dismissDistancePx);
    if (velocity > DismissibleBottomSheetShell._dismissVelocityPxPerSec ||
        _dragOffsetY >= threshold) {
      _dismissOnce();
      return;
    }
    _springBack();
  }

  void _springBack() {
    if (_dragOffsetY == 0.0 || !mounted) return;
    _resetAnimation = Tween<double>(begin: _dragOffsetY, end: 0.0).animate(
      CurvedAnimation(parent: _resetController, curve: Curves.easeOutCubic),
    );
    unawaited(_resetController.forward(from: 0.0));
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final double maxHeight =
        MediaQuery.sizeOf(context).height * widget.maxHeightFraction;
    return Align(
      alignment: Alignment.bottomCenter,
      child: ConstrainedBox(
        constraints: BoxConstraints(
          maxWidth: widget.maxWidth,
          maxHeight: maxHeight,
        ),
        child: Transform.translate(
          offset: Offset(0.0, _dragOffsetY),
          child: Material(
            color: theme.colorScheme.surface,
            borderRadius: const BorderRadius.vertical(
              top: Radius.circular(LayoutConstants.radiusLarge),
            ),
            clipBehavior: Clip.antiAlias,
            child: SafeArea(
              top: false,
              child: GestureDetector(
                behavior: HitTestBehavior.translucent,
                onVerticalDragUpdate: _handleDragUpdate,
                onVerticalDragEnd: _handleDragEnd,
                onVerticalDragCancel: _springBack,
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: <Widget>[
                    MouseRegion(
                      cursor: SystemMouseCursors.grab,
                      child: SizedBox(
                        key: widget.dragHandleKey,
                        height: DismissibleBottomSheetShell._handleHitHeight,
                        width: double.infinity,
                        child: Center(
                          child: Container(
                            width: LayoutConstants.bottomSheetHandleWidth,
                            height: LayoutConstants.bottomSheetHandleHeight,
                            decoration: BoxDecoration(
                              color:
                                  theme.colorScheme.onSurfaceVariant.withValues(
                                alpha: ThemeConstants.bottomSheetHandleAlpha,
                              ),
                              borderRadius: BorderRadius.circular(
                                LayoutConstants.radiusPill,
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                    Flexible(child: widget.child),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

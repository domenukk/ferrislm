import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';

/// Step delta in logical pixels when resizing a pane with Left/Right arrow keys.
const double _keyboardResizeStep = 16.0;

/// Draggable and keyboard-focusable vertical divider handle providing interactive
/// panel resizing with mouse cursor affordance, arrow-key adjustment, and glowing focus feedback.
class ResizeHandle extends StatefulWidget {
  final ValueChanged<double> onResize;
  final VoidCallback? onResizeEnd;
  final VoidCallback? onReset;
  final String? semanticLabel;

  const ResizeHandle({
    super.key,
    required this.onResize,
    this.onResizeEnd,
    this.onReset,
    this.semanticLabel,
  });

  @override
  State<ResizeHandle> createState() => _ResizeHandleState();
}

class _ResizeHandleState extends State<ResizeHandle> {
  bool _isHovered = false;
  bool _isDragging = false;
  bool _isFocused = false;

  bool get _isActive => _isHovered || _isDragging || _isFocused;

  void _nudge(double delta) {
    widget.onResize(delta);
    widget.onResizeEnd?.call();
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final indicatorColor = _isActive
        ? theme.colorScheme.primary
        : theme.colorScheme.outlineVariant.withValues(
            alpha: ThemeConstants.borderOpacitySubtle,
          );

    return Focus(
      includeSemantics: false,
      onFocusChange: (focused) => setState(() => _isFocused = focused),
      onKeyEvent: (node, event) {
        if (event is! KeyDownEvent && event is! KeyRepeatEvent) {
          return KeyEventResult.ignored;
        }
        if (event.logicalKey == LogicalKeyboardKey.arrowLeft) {
          _nudge(-_keyboardResizeStep);
          return KeyEventResult.handled;
        }
        if (event.logicalKey == LogicalKeyboardKey.arrowRight) {
          _nudge(_keyboardResizeStep);
          return KeyEventResult.handled;
        }
        if (event.logicalKey == LogicalKeyboardKey.enter ||
            event.logicalKey == LogicalKeyboardKey.space) {
          widget.onReset?.call();
          return KeyEventResult.handled;
        }
        return KeyEventResult.ignored;
      },
      child: MouseRegion(
        cursor: SystemMouseCursors.resizeColumn,
        onEnter: (_) => setState(() => _isHovered = true),
        onExit: (_) => setState(() => _isHovered = false),
        child: GestureDetector(
          behavior: HitTestBehavior.opaque,
          excludeFromSemantics: true,
          onDoubleTap: widget.onReset,
          onHorizontalDragStart: (_) => setState(() => _isDragging = true),
          onHorizontalDragUpdate: (details) =>
              widget.onResize(details.delta.dx),
          onHorizontalDragEnd: (_) {
            setState(() => _isDragging = false);
            widget.onResizeEnd?.call();
          },
          onHorizontalDragCancel: () {
            setState(() => _isDragging = false);
            widget.onResizeEnd?.call();
          },
          child: Semantics(
            label: widget.semanticLabel,
            slider: true,
            focusable: true,
            focused: _isFocused,
            onIncrease: () => _nudge(_keyboardResizeStep),
            onDecrease: () => _nudge(-_keyboardResizeStep),
            onTap: widget.onReset,
            child: SizedBox(
              width: LayoutConstants.resizeHandleHitWidth,
              height: double.infinity,
              child: Center(
                child: AnimatedContainer(
                  duration: ThemeConstants.animationFast,
                  width: _isActive
                      ? LayoutConstants.resizeDividerActiveWidth
                      : LayoutConstants.resizeDividerWidth,
                  height: double.infinity,
                  decoration: BoxDecoration(
                    color: indicatorColor,
                    borderRadius: _isActive
                        ? BorderRadius.circular(LayoutConstants.radiusSmall)
                        : null,
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

/// Intercepts hardware [LogicalKeyboardKey.escape] events for the topmost active
/// modal route, ensuring `Escape` dismisses dialogs and bottom sheets even when
/// a focused CanvasKit `<input>` (`TextField`) intercepts standard `Shortcuts`.
class EscapeDismissible extends StatefulWidget {
  final Widget child;
  final bool enabled;
  final VoidCallback? onEscape;

  const EscapeDismissible({
    super.key,
    required this.child,
    this.enabled = true,
    this.onEscape,
  });

  @override
  State<EscapeDismissible> createState() => _EscapeDismissibleState();
}

class _EscapeDismissibleState extends State<EscapeDismissible> {
  @override
  void initState() {
    super.initState();
    HardwareKeyboard.instance.addHandler(_handleHardwareKey);
  }

  @override
  void dispose() {
    HardwareKeyboard.instance.removeHandler(_handleHardwareKey);
    super.dispose();
  }

  bool _handleHardwareKey(KeyEvent event) {
    if (!mounted || !widget.enabled) {
      return false;
    }
    if (event is KeyDownEvent &&
        event.logicalKey == LogicalKeyboardKey.escape) {
      final ModalRoute<dynamic>? route = ModalRoute.of(context);
      if (route != null && !route.isCurrent) {
        return false;
      }
      if (widget.onEscape != null) {
        widget.onEscape!();
      } else {
        Navigator.of(context).maybePop();
      }
      return true;
    }
    return false;
  }

  @override
  Widget build(BuildContext context) => widget.child;
}

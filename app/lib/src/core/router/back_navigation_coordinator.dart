import 'dart:async';

import 'package:flutter/widgets.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

/// Signature for a scoped back-action callback.
/// Returns `true` if the back action was handled and consumed, or `false` to
/// let the parent or outer navigation stack handle it.
typedef BackActionCallback = bool Function();

/// Coordinator that tracks active inner back-handlers in LIFO order
/// (e.g. modal sheets, search overlays, file previews, sub-tabs).
class BackNavigationCoordinator extends ChangeNotifier {
  final List<BackActionCallback> _handlers = <BackActionCallback>[];
  bool _notificationScheduled = false;
  bool _disposed = false;

  /// Registers a scoped [handler]. Returns an unregister [VoidCallback].
  VoidCallback registerHandler(BackActionCallback handler) {
    _handlers.add(handler);
    _scheduleNotification();
    return () {
      _handlers.remove(handler);
      _scheduleNotification();
    };
  }

  void _scheduleNotification() {
    if (_disposed || _notificationScheduled) return;
    _notificationScheduled = true;
    scheduleMicrotask(() {
      if (_disposed) return;
      _notificationScheduled = false;
      if (_disposed) return;
      notifyListeners();
    });
  }

  @override
  void dispose() {
    _disposed = true;
    _handlers.clear();
    super.dispose();
  }

  /// Whether any inner back-handler is currently registered and active.
  bool get hasActiveHandler => _handlers.isNotEmpty;

  /// Invokes the topmost handler in LIFO order.
  /// Returns `true` if a handler consumed the back event, `false` otherwise.
  bool handleBack() {
    for (int i = _handlers.length - 1; i >= 0; i--) {
      final handler = _handlers[i];
      if (handler()) {
        return true;
      }
    }
    return false;
  }
}

/// Global provider for the back-navigation coordinator.
final backNavigationCoordinatorProvider =
    ChangeNotifierProvider<BackNavigationCoordinator>((ref) {
  return BackNavigationCoordinator();
});

/// Declarative widget that registers a [BackActionCallback] with the
/// [BackNavigationCoordinator] while mounted and [enabled].
class AppBackHandler extends ConsumerStatefulWidget {
  final BackActionCallback onBack;
  final bool enabled;
  final Widget child;

  const AppBackHandler({
    super.key,
    required this.onBack,
    this.enabled = true,
    required this.child,
  });

  @override
  ConsumerState<AppBackHandler> createState() => _AppBackHandlerState();
}

class _AppBackHandlerState extends ConsumerState<AppBackHandler> {
  VoidCallback? _unregister;

  @override
  void initState() {
    super.initState();
    _updateRegistration();
  }

  @override
  void didUpdateWidget(covariant AppBackHandler oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.enabled != widget.enabled ||
        oldWidget.onBack != widget.onBack) {
      _updateRegistration();
    }
  }

  void _updateRegistration() {
    _unregister?.call();
    _unregister = null;
    if (widget.enabled) {
      _unregister = ref
          .read(backNavigationCoordinatorProvider)
          .registerHandler(widget.onBack);
    }
  }

  @override
  void dispose() {
    _unregister?.call();
    _unregister = null;
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => widget.child;
}

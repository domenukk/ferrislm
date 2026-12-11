import 'dart:async';

import 'package:flutter/foundation.dart';

/// Root-zone `_nullFuture` sentinel returned by `StreamSubscription.cancel()`
/// when no async `onCancel` callback is pending (`dart:async` `stream_impl.dart`).
final Future<void> _rootNullCancelFuture = Zone.root.run(
  () => StreamController<void>.broadcast().stream.listen(null).cancel(),
);

/// Cancels [subscription] safely without hanging `FakeAsync` on root-zone
/// `_nullFuture` sentinels or crashing on `SynchronousFuture.catchError`.
Future<void> cancelSubscriptionSafely(
  StreamSubscription<dynamic>? subscription, {
  required String tag,
}) {
  if (subscription == null) {
    return SynchronousFuture<void>(null);
  }
  final Future<void> cancelFuture = subscription.cancel();
  if (identical(cancelFuture, _rootNullCancelFuture)) {
    return SynchronousFuture<void>(null);
  }
  return cancelFuture.then<void>(
    (_) {},
    onError: (Object err, StackTrace st) {
      debugPrint('[$tag] subscription cancel error: $err\n$st');
    },
  );
}

/// Evaluates [action] (which may return either a synchronous `SynchronousFuture`
/// or a standard async `Future`) and invokes [onValue], handling errors via
/// `Future.then(..., onError: ...)` instead of `SynchronousFuture`-unsafe `.catchError`.
void runFutureSafely<T>(
  FutureOr<T> Function() action, {
  required void Function(T value) onValue,
  required String tag,
  void Function(Object error, StackTrace stackTrace)? onError,
}) {
  try {
    final FutureOr<T> result = action();
    if (result is Future<T>) {
      result.then<void>(
        onValue,
        onError: (Object err, StackTrace st) {
          if (onError != null) {
            onError(err, st);
          } else {
            debugPrint('[$tag] async error: $err');
          }
        },
      );
    } else {
      onValue(result);
    }
  } on Object catch (err, st) {
    if (onError != null) {
      onError(err, st);
    } else {
      debugPrint('[$tag] sync error: $err');
    }
  }
}

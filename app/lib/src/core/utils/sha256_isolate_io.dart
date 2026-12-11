import 'dart:async';
import 'dart:isolate';
import 'dart:typed_data';

void _noopTimer() {}

/// Returns `true` when executing inside a synthetic `FakeAsync` test clock zone
/// where OS isolate `ReceivePort` callbacks and real `dart:io` file futures are frozen.
bool isRunningInFakeAsyncZone() {
  final Timer probe = Timer(Duration.zero, _noopTimer)..cancel();
  return probe.runtimeType.toString().contains('Fake');
}

/// Offloads raw media SHA-256 hashing onto a background [Isolate] via zero-copy
/// [TransferableTypedData] and [Isolate.run].
Future<String> runOffMainIsolateSha256(
  Uint8List bytes,
  String Function(List<int> input) computeFn,
) {
  final TransferableTypedData transferable =
      TransferableTypedData.fromList(<Uint8List>[bytes]);
  if (isRunningInFakeAsyncZone()) {
    final Uint8List materialized = transferable.materialize().asUint8List();
    return Future<String>.microtask(() => computeFn(materialized));
  }
  return Isolate.run<String>(
    () => computeFn(transferable.materialize().asUint8List()),
  );
}

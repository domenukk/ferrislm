import 'dart:typed_data';

/// Stubbed zone check on Web where `dart:isolate` is unavailable.
bool isRunningInFakeAsyncZone() => false;

/// Computes SHA-256 hex asynchronously (in-isolate fallback on Web/stub).
Future<String> runOffMainIsolateSha256(
  Uint8List bytes,
  String Function(List<int> input) computeFn,
) async =>
    computeFn(bytes);

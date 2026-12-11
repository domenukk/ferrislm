import 'dart:async';

import 'web_worker_transport.dart';
import 'webgpu_worker_providers.dart';

/// Wire key carrying the request identifier on `WorkerRequest` JSON payloads.
const String kWorkerRequestIdKey = 'request_id';

/// Request identifier reported for worker requests that carry none (`probe`, `initialize`).
const int kWorkerRequestIdUnassigned = 0;

/// Typed reason surfaced when the WebGPU worker transport is requested off the web platform.
const String kWorkerTransportUnavailableReason =
    'WebGPU worker transport is unavailable on this platform: the flm_worker.js '
    'Dedicated Web Worker only exists in browser builds.';

/// Creates the non-web [WebWorkerRpcTransport]: every request fails with a typed
/// [WebGpuWorkerException] instead of being silently recorded until a timeout elapses.
WebWorkerRpcTransport createPlatformWebWorkerTransport() =>
    const UnavailableWorkerRpcTransport();

/// [WebWorkerRpcTransport] for platforms without a browser worker.
///
/// It never fabricates worker replies and never stays silent: [sendRequestJson] throws
/// [WebGpuWorkerException] with [kWorkerTransportUnavailableReason], and [responses] is an
/// empty stream that completes immediately.
class UnavailableWorkerRpcTransport implements WebWorkerRpcTransport {
  /// Creates the typed-unavailable transport.
  const UnavailableWorkerRpcTransport();

  @override
  Stream<Map<String, dynamic>> get responses =>
      const Stream<Map<String, dynamic>>.empty();

  @override
  Future<void> sendRequestJson(Map<String, dynamic> req) {
    final Object? rawRequestId = req[kWorkerRequestIdKey];
    final int requestId =
        rawRequestId is int ? rawRequestId : kWorkerRequestIdUnassigned;
    return Future<void>.error(
      WebGpuWorkerException(
        requestId: requestId,
        error: kWorkerTransportUnavailableReason,
      ),
    );
  }

  @override
  void dispose() {}
}

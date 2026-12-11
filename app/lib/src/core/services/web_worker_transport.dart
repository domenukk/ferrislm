import 'dart:async';

import 'web_worker_transport_stub.dart'
    if (dart.library.js_interop) 'web_worker_transport_web.dart';
import 'worker_protocol_generated.dart';

/// Callback signature for handling outgoing worker JSON requests in tests or custom bridges.
typedef WorkerRequestCallback = FutureOr<void> Function(
  Map<String, dynamic> request,
  void Function(Map<String, dynamic> response) emit,
);

/// `WorkerOptions.type` value used when spawning a Dedicated Worker.
enum WebWorkerScriptType {
  /// Classic script worker (`importScripts` only).
  classic('classic'),

  /// ES module worker (`import` statements allowed).
  module('module');

  const WebWorkerScriptType(this.jsType);

  /// Wire value passed to the `Worker` constructor options.
  final String jsType;
}

/// Bring-up stage of the browser transport that failed.
enum WebWorkerTransportFailureStage {
  /// `new BroadcastChannel(...)` threw.
  broadcastChannel('BroadcastChannel'),

  /// `new Worker(...)` threw synchronously.
  workerSpawn('Dedicated Worker spawn'),

  /// The spawned worker fired `onerror` (script load or uncaught runtime error).
  workerRuntime('Dedicated Worker runtime'),

  /// The worker posted a payload that is not valid JSON.
  malformedMessage('Dedicated Worker message decode');

  const WebWorkerTransportFailureStage(this.label);

  /// Human-readable stage label used in diagnostics.
  final String label;
}

/// Typed failure raised when the browser transport cannot reach `flm_worker.js`.
///
/// It is reported twice on purpose: thrown from [WebWorkerRpcTransport.sendRequestJson]
/// so request-bound callers fail typed, and emitted on [WebWorkerRpcTransport.responses]
/// as a `WorkerResponse::Error` with [diagnosticRequestId] so the backend verdict pipeline
/// can mark the worker unavailable.
class WebWorkerTransportException implements Exception {
  /// `request_id` the worker protocol reserves for diagnostics not tied to a request.
  static const int diagnosticRequestId = 0;

  final WebWorkerTransportFailureStage stage;

  /// Script URL or channel name the stage was operating on.
  final String resource;

  /// Underlying browser error text.
  final String detail;

  const WebWorkerTransportException({
    required this.stage,
    required this.resource,
    required this.detail,
  });

  /// Serializes this failure as the worker protocol's diagnostic error event.
  Map<String, dynamic> toWorkerErrorJson() => WorkerResponseMessage.error(
        requestId: diagnosticRequestId,
        error: toString(),
      ).toJson();

  @override
  String toString() => '${stage.label} failed for $resource: $detail';
}

/// Abstract transport interface for communicating with the `flm_worker.js` Dedicated Web Worker
/// and `BroadcastChannel('ferrislm_engine_rpc_bus')` multi-tab coordination bus.
abstract interface class WebWorkerRpcTransport {
  /// Factory creating the platform-default transport (`BrowserWorkerRpcTransport` on Web,
  /// `InMemoryWorkerRpcTransport` on native host VM).
  factory WebWorkerRpcTransport() => createPlatformWebWorkerTransport();

  /// Sends a serialized JSON `WorkerRequest` payload to the Web Worker.
  ///
  /// Throws [WebWorkerTransportException] when the worker is unavailable.
  Future<void> sendRequestJson(Map<String, dynamic> req);

  /// Stream of incoming JSON `WorkerResponse` payloads emitted by the Web Worker.
  Stream<Map<String, dynamic>> get responses;

  /// Releases underlying worker or broadcast channel subscriptions.
  void dispose();
}

/// Origin transport channel of an incoming worker event.
enum WorkerEventSource {
  /// Primary `worker.onmessage` channel for the tab that directly owns the Dedicated Worker.
  dedicatedWorker('dedicated_worker'),

  /// Cross-tab `BroadcastChannel` bus (`ferrislm_engine_rpc_bus`) for follower tabs.
  broadcastChannel('broadcast_channel');

  const WorkerEventSource(this.wireName);

  /// Canonical wire label for this transport channel.
  final String wireName;
}

/// Deduplicates incoming worker events across `worker.onmessage` and `BroadcastChannel` (`L66.5`).
///
/// Enforces two invariants so every token delta and download progress event is emitted strictly once:
/// 1. When [isDirectWorkerOwner] is `true`, `worker.onmessage` ([WorkerEventSource.dedicatedWorker])
///    is the single primary transport for the owning tab; frames arriving on
///    [WorkerEventSource.broadcastChannel] are rejected.
/// 2. Any payload carrying a monotonic integer `_event_seq` key is accepted at most once.
class WorkerEventDeduplicator {
  /// JSON field name carrying the worker-assigned monotonic sequence number.
  static const String eventSeqField = '_event_seq';

  /// Whether this tab directly owns the spawned Dedicated Web Worker.
  bool isDirectWorkerOwner;

  final Set<int> _seenEventSeqs = <int>{};

  /// Creates a deduplicator for a worker transport instance.
  WorkerEventDeduplicator({this.isDirectWorkerOwner = true});

  /// Returns `true` if [event] from [source] should be forwarded to listeners, or `false` if duplicate/suppressed.
  bool shouldAccept(
    Map<String, dynamic> event, {
    required WorkerEventSource source,
  }) {
    if (isDirectWorkerOwner && source == WorkerEventSource.broadcastChannel) {
      return false;
    }
    final Object? rawSeq = event[eventSeqField];
    if (rawSeq is int && rawSeq > 0) {
      if (!_seenEventSeqs.add(rawSeq)) {
        return false;
      }
    }
    return true;
  }
}

/// In-memory [WebWorkerRpcTransport] that records requests and forwards them to [onRequest].
///
/// It never fabricates worker replies: without an [onRequest] handler a request is only
/// recorded, so callers observe the same silence a missing worker would produce.
class InMemoryWorkerRpcTransport implements WebWorkerRpcTransport {
  /// Recorded list of all JSON requests sent through [sendRequestJson].
  final List<Map<String, dynamic>> sentRequests = <Map<String, dynamic>>[];

  /// Optional request handler invoked on each [sendRequestJson] call.
  final WorkerRequestCallback? onRequest;

  /// Event deduplicator enforcing single delivery across `worker.onmessage` and `BroadcastChannel`.
  final WorkerEventDeduplicator deduplicator;

  final StreamController<Map<String, dynamic>> _responseController =
      StreamController<Map<String, dynamic>>.broadcast();

  /// Creates a recording in-memory worker RPC transport.
  InMemoryWorkerRpcTransport({this.onRequest, bool isDirectWorkerOwner = true})
      : deduplicator = WorkerEventDeduplicator(
          isDirectWorkerOwner: isDirectWorkerOwner,
        );

  @override
  Stream<Map<String, dynamic>> get responses => _responseController.stream;

  /// Pushes a `WorkerResponse` JSON map into [responses] from [source], applying [deduplicator].
  void emitResponse(
    Map<String, dynamic> response, {
    WorkerEventSource source = WorkerEventSource.dedicatedWorker,
  }) {
    if (!_responseController.isClosed &&
        deduplicator.shouldAccept(response, source: source)) {
      _responseController.add(response);
    }
  }

  @override
  Future<void> sendRequestJson(Map<String, dynamic> req) async {
    final Map<String, dynamic> snapshot = Map<String, dynamic>.from(req);
    sentRequests.add(snapshot);
    final WorkerRequestCallback? handler = onRequest;
    if (handler != null) {
      await handler(snapshot, emitResponse);
    }
  }

  @override
  void dispose() {
    _responseController.close();
  }
}

import 'dart:async';
import 'dart:convert';
import 'dart:js_interop';

import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

import 'web_worker_transport.dart';

/// Creates the browser-native [BrowserWorkerRpcTransport] backed by `flm_worker.js`
/// and `BroadcastChannel('ferrislm_engine_rpc_bus')`.
WebWorkerRpcTransport createPlatformWebWorkerTransport() =>
    BrowserWorkerRpcTransport();

/// Request-routing state of [BrowserWorkerRpcTransport] once bring-up has been attempted.
sealed class _WorkerConnection {
  const _WorkerConnection();
}

/// Worker and channel are live; requests go to [worker].
final class _Connected extends _WorkerConnection {
  final web.Worker worker;
  const _Connected(this.worker);
}

/// Bring-up failed or the worker crashed; every request rethrows [failure].
final class _Failed extends _WorkerConnection {
  final WebWorkerTransportException failure;
  const _Failed(this.failure);
}

/// Browser implementation of [WebWorkerRpcTransport] connecting to the Dedicated Web Worker
/// (`flm_worker.js`) and `BroadcastChannel('ferrislm_engine_rpc_bus')` (`docs/design/web_engine.md` §13.5).
///
/// A failure to bring up either endpoint is never swallowed: it is recorded as a typed
/// [WebWorkerTransportException], emitted on [responses] as a diagnostic error event and
/// rethrown from every subsequent [sendRequestJson].
class BrowserWorkerRpcTransport implements WebWorkerRpcTransport {
  /// Default Dedicated Worker script path relative to the web application root.
  static const String defaultWorkerScriptUrl = 'flm_worker.js';

  /// `flm_worker.js` uses ES `import` statements, so it must be spawned as a module worker.
  static const WebWorkerScriptType workerScriptType =
      WebWorkerScriptType.module;

  /// Multi-tab engine coordination BroadcastChannel name (`LeaderTabGpuHost`).
  static const String rpcBroadcastChannelName = 'ferrislm_engine_rpc_bus';

  final String workerScriptUrl;
  final String broadcastChannelName;

  /// `null` until the first bring-up attempt.
  _WorkerConnection? _connection;
  web.Worker? _worker;
  web.BroadcastChannel? _broadcastChannel;
  final WorkerEventDeduplicator _deduplicator = WorkerEventDeduplicator(
    isDirectWorkerOwner: true,
  );
  final StreamController<Map<String, dynamic>> _responseController =
      StreamController<Map<String, dynamic>>.broadcast();

  /// Creates a browser worker RPC transport.
  BrowserWorkerRpcTransport({
    this.workerScriptUrl = defaultWorkerScriptUrl,
    this.broadcastChannelName = rpcBroadcastChannelName,
  });

  /// Runs bring-up once and returns the resulting routing state.
  _WorkerConnection _ensureConnected() {
    final _WorkerConnection? existing = _connection;
    if (existing != null) {
      return existing;
    }

    try {
      final web.BroadcastChannel channel = web.BroadcastChannel(
        broadcastChannelName,
      );
      channel.onmessage = ((web.MessageEvent event) {
        _handleIncomingEventData(
          event.data,
          source: WorkerEventSource.broadcastChannel,
        );
      }).toJS;
      _broadcastChannel = channel;
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[BrowserWorkerRpcTransport] BroadcastChannel($broadcastChannelName) failed: $err\n$stackTrace',
      );
      return _recordFailure(
        WebWorkerTransportException(
          stage: WebWorkerTransportFailureStage.broadcastChannel,
          resource: broadcastChannelName,
          detail: err.toString(),
        ),
      );
    }

    final web.Worker worker;
    try {
      worker = web.Worker(
        workerScriptUrl.toJS,
        web.WorkerOptions(type: workerScriptType.jsType),
      );
    } on Object catch (err, stackTrace) {
      debugPrint(
        '[BrowserWorkerRpcTransport] Worker($workerScriptUrl) spawn failed: $err\n$stackTrace',
      );
      _deduplicator.isDirectWorkerOwner = false;
      return _recordFailure(
        WebWorkerTransportException(
          stage: WebWorkerTransportFailureStage.workerSpawn,
          resource: workerScriptUrl,
          detail: err.toString(),
        ),
      );
    }
    _worker = worker;
    _deduplicator.isDirectWorkerOwner = true;
    worker.onmessage = ((web.MessageEvent event) {
      _handleIncomingEventData(
        event.data,
        source: WorkerEventSource.dedicatedWorker,
      );
    }).toJS;
    worker.onerror = ((web.ErrorEvent event) {
      debugPrint(
        '[BrowserWorkerRpcTransport] Worker($workerScriptUrl) runtime error: ${event.message}',
      );
      _recordFailure(
        WebWorkerTransportException(
          stage: WebWorkerTransportFailureStage.workerRuntime,
          resource: workerScriptUrl,
          detail: event.message,
        ),
      );
    }).toJS;
    final _Connected connected = _Connected(worker);
    _connection = connected;
    return connected;
  }

  /// Moves to the failed state and publishes [failure] as a diagnostic error event.
  ///
  /// The event is delivered in a microtask so a listener attached right after the
  /// first [responses] access (synchronous spawn failure) still observes it.
  _Failed _recordFailure(WebWorkerTransportException failure) {
    final _Failed failed = _Failed(failure);
    _connection = failed;
    scheduleMicrotask(() {
      if (!_responseController.isClosed) {
        _responseController.add(failure.toWorkerErrorJson());
      }
    });
    return failed;
  }

  void _handleIncomingEventData(
    JSAny? rawData, {
    required WorkerEventSource source,
  }) {
    if (rawData == null || _responseController.isClosed) {
      return;
    }
    final Object? dartObj = rawData.dartify();
    try {
      Map<String, dynamic>? payload;
      if (dartObj is String) {
        final dynamic decoded = jsonDecode(dartObj);
        if (decoded is Map) {
          payload = Map<String, dynamic>.from(decoded);
        }
      } else if (dartObj is Map) {
        payload = Map<String, dynamic>.from(dartObj);
      }
      if (payload != null &&
          _deduplicator.shouldAccept(payload, source: source)) {
        _responseController.add(payload);
      }
    } on FormatException catch (err, stackTrace) {
      debugPrint(
        '[BrowserWorkerRpcTransport] Malformed worker message from $workerScriptUrl: $err\n$stackTrace',
      );
      _recordFailure(
        WebWorkerTransportException(
          stage: WebWorkerTransportFailureStage.malformedMessage,
          resource: workerScriptUrl,
          detail: err.message,
        ),
      );
    }
  }

  @override
  Stream<Map<String, dynamic>> get responses {
    _ensureConnected();
    return _responseController.stream;
  }

  @override
  Future<void> sendRequestJson(Map<String, dynamic> req) async {
    switch (_ensureConnected()) {
      case _Connected(:final web.Worker worker):
        worker.postMessage(jsonEncode(req).toJS);
      case _Failed(:final WebWorkerTransportException failure):
        throw failure;
    }
  }

  @override
  void dispose() {
    _worker?.terminate();
    _broadcastChannel?.close();
    _responseController.close();
  }
}

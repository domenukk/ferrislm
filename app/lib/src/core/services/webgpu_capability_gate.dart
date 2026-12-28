import 'dart:async';

import 'package:flutter/foundation.dart';

import 'web_worker_transport.dart';
import 'worker_protocol_generated.dart';

/// Browser capability state behind `WebGpuWorkerBackendService.getCapabilities`.
///
/// Owns the browser support flags, the last worker probe result, the last
/// diagnostic worker failure and the single in-flight capability probe. Every
/// change calls [onChanged] so the `HfBrowserDownloadNotifier` verdict follows.
class WebGpuCapabilityGate {
  /// Default [probeTimeout], sized for cold-CDN WASM download and compilation.
  static const Duration defaultProbeTimeout = Duration(seconds: 60);

  /// Diagnostic recorded when the worker does not answer a capability probe within [probeTimeout].
  static String probeTimeoutError(Duration timeout) =>
      'The browser engine did not respond within ${timeout.inSeconds}s.';

  final WebWorkerRpcTransport transport;

  /// Maximum time [awaitProbe] waits for the worker's probe reply before
  /// recording the worker as unavailable.
  final Duration probeTimeout;

  /// Invoked after every state change (verdict inputs changed).
  final void Function() onChanged;

  bool _hasWebGpuAdapter;
  bool _supportsBrowserApis;
  WorkerCapabilityProbeStatus? _lastProbeStatus;

  /// Last diagnostic worker error (`request_id` [WebWorkerTransportException.diagnosticRequestId]):
  /// transport bring-up failures, worker crashes, worker-side init failures and probe timeouts.
  String? _workerFailure;

  /// Outstanding capability probe awaited by [awaitProbe]; `null` when none is in flight.
  Completer<void>? _probeCompleter;

  WebGpuCapabilityGate({
    required this.transport,
    required this.onChanged,
    this.probeTimeout = defaultProbeTimeout,
    bool hasWebGpuAdapter = true,
    bool supportsBrowserApis = true,
    WorkerCapabilityProbeStatus? initialProbeStatus,
  })  : _hasWebGpuAdapter = hasWebGpuAdapter,
        _supportsBrowserApis = supportsBrowserApis,
        _lastProbeStatus = initialProbeStatus;

  /// Last diagnostic worker failure, or `null` while the worker is believed healthy.
  String? get workerFailure => _workerFailure;

  /// Updates browser support flags / the worker probe status (`L67.6.5`).
  void update({
    bool? hasWebGpuAdapter,
    bool? supportsBrowserApis,
    WorkerCapabilityProbeStatus? probeStatus,
  }) {
    if (hasWebGpuAdapter != null) {
      _hasWebGpuAdapter = hasWebGpuAdapter;
    }
    if (supportsBrowserApis != null) {
      _supportsBrowserApis = supportsBrowserApis;
    }
    if (probeStatus != null) {
      _lastProbeStatus = probeStatus;
    }
    onChanged();
  }

  /// Evaluates the typed [BrowserModelVerdict] (`L67.6.5`) from browser support, worker failures and the last probe.
  BrowserModelVerdict evaluate() {
    return BrowserModelVerdict.evaluate(
      supportsBrowserApis: _supportsBrowserApis,
      hasWebGpuAdapter: _hasWebGpuAdapter,
      probeStatus: _lastProbeStatus,
      workerFailure: _workerFailure,
    );
  }

  /// Sends a `WorkerRequest::Probe`; a transport failure is recorded before being rethrown.
  Future<void> sendProbe() async {
    try {
      await transport.sendRequestJson(
        const WorkerRequestMessage.probe().toJson(),
      );
    } on WebWorkerTransportException catch (err, stackTrace) {
      debugPrint(
          '[WebGpuCapabilityGate] sendProbe transport failure: $err\n$stackTrace');
      recordWorkerFailure(err.toString());
      rethrow;
    }
  }

  /// Ensures the worker has answered a capability probe, sending one if none is in flight.
  ///
  /// Resolves once a `probe_result` arrives, a diagnostic worker error is reported,
  /// or [probeTimeout] elapses (recorded as a worker failure). A previously recorded
  /// failure does not short-circuit, so a caps retry re-probes. Never throws; callers
  /// read the outcome from [workerFailure].
  Future<void> awaitProbe() async {
    if (_lastProbeStatus != null) {
      return;
    }
    Completer<void>? completer = _probeCompleter;
    if (completer == null) {
      completer = Completer<void>();
      _probeCompleter = completer;
      try {
        await transport.sendRequestJson(
          const WorkerRequestMessage.probe().toJson(),
        );
      } on WebWorkerTransportException catch (err, stackTrace) {
        debugPrint(
            '[WebGpuCapabilityGate] awaitProbe send transport failure: $err\n$stackTrace');
        recordWorkerFailure(err.toString());
        return;
      }
    }
    try {
      await completer.future.timeout(probeTimeout);
    } on TimeoutException catch (err, stackTrace) {
      debugPrint(
          '[WebGpuCapabilityGate] awaitProbe timed out after $probeTimeout: $err\n$stackTrace');
      recordWorkerFailure(probeTimeoutError(probeTimeout));
    }
  }

  /// Applies a `probe_result`: clears any worker failure and releases probe waiters.
  void onProbeResult(WorkerCapabilityProbeStatus status) {
    _lastProbeStatus = status;
    _workerFailure = null;
    releaseProbeWaiters();
    onChanged();
  }

  /// Records a diagnostic worker failure, releases probe waiters and notifies.
  void recordWorkerFailure(String error) {
    _workerFailure = error;
    releaseProbeWaiters();
    onChanged();
  }

  /// Completes the in-flight probe waiter, if any, without changing state.
  void releaseProbeWaiters() {
    final Completer<void>? completer = _probeCompleter;
    _probeCompleter = null;
    if (completer != null && !completer.isCompleted) {
      completer.complete();
    }
  }
}

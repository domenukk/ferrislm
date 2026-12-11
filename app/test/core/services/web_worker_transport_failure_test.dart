import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';

/// Covers the VM-testable half of the browser worker transport: the typed failure
/// value, its wire form, and how the backend service turns it into a verdict and a
/// capability error, including the automatic capability probe run by
/// `getCapabilities`. Spawning `flm_worker.js` itself (`BrowserWorkerRpcTransport`)
/// needs `dart:js_interop` and is only exercised in the web build.
void main() {
  const WebWorkerTransportException spawnFailure = WebWorkerTransportException(
    stage: WebWorkerTransportFailureStage.workerRuntime,
    resource: 'flm_worker.js',
    detail:
        'Uncaught SyntaxError: Cannot use import statement outside a module',
  );

  /// Short probe timeout so the "silent worker" cases finish quickly.
  const Duration shortProbeTimeout = Duration(milliseconds: 50);

  bool isProbe(Map<String, dynamic> req) =>
      req[kWorkerProtocolTypeKey] == WorkerRequestWireType.probe.wireName;

  /// Transport whose worker answers every probe with [status].
  InMemoryWorkerRpcTransport answeringTransport(
    WorkerCapabilityProbeStatus status,
  ) =>
      InMemoryWorkerRpcTransport(
        onRequest: (Map<String, dynamic> req,
            void Function(Map<String, dynamic>) emit) {
          if (isProbe(req)) {
            emit(WorkerResponseMessage.probeResult(status).toJson());
          }
        },
      );

  group('WebWorkerScriptType', () {
    test('module type carries the WorkerOptions wire value', () {
      expect(WebWorkerScriptType.module.jsType, equals('module'));
      expect(WebWorkerScriptType.classic.jsType, equals('classic'));
    });
  });

  group('WebWorkerTransportException', () {
    test('serializes as the diagnostic worker error event', () {
      final WorkerResponseMessage parsed = WorkerResponseMessage.fromJson(
        spawnFailure.toWorkerErrorJson(),
      );
      expect(
        parsed,
        equals(
          WorkerResponseMessage.error(
            requestId: WebWorkerTransportException.diagnosticRequestId,
            error: spawnFailure.toString(),
          ),
        ),
      );
      expect(spawnFailure.toString(), contains(spawnFailure.stage.label));
      expect(spawnFailure.toString(), contains(spawnFailure.resource));
      expect(spawnFailure.toString(), contains(spawnFailure.detail));
    });
  });

  group('WebGpuWorkerBackendService automatic capability probe', () {
    test(
      'getCapabilities sends one shared probe and caches the answer',
      () async {
        final InMemoryWorkerRpcTransport transport = answeringTransport(
          const WorkerCapabilityProbeStatus.supported(),
        );
        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
          probeTimeout: shortProbeTimeout,
        );
        addTearDown(service.dispose);
        expect(
          service.evaluateModelVerdict().status,
          equals(BrowserModelVerdictStatus.probePending),
        );

        final List<BackendCaps> caps = await Future.wait(<Future<BackendCaps>>[
          service.getCapabilities(),
          service.getCapabilities(),
        ]);

        expect(
          caps.map((BackendCaps c) => c.executionPath),
          everyElement(equals(ExecutionPath.webGpu)),
        );
        expect(transport.sentRequests.where(isProbe), hasLength(1));
        expect(
          service.evaluateModelVerdict().status,
          equals(BrowserModelVerdictStatus.runnable),
        );

        await service.getCapabilities();
        expect(
          transport.sentRequests.where(isProbe),
          hasLength(1),
          reason: 'an answered probe is cached',
        );
      },
    );

    test('a blocking probe reply is reflected in the verdict', () async {
      const String limitReason = 'maxBufferSize below requested';
      final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
        transport: answeringTransport(
          const WorkerCapabilityProbeStatus.insufficientLimits(
            reason: limitReason,
          ),
        ),
        probeTimeout: shortProbeTimeout,
      );
      addTearDown(service.dispose);

      await service.getCapabilities();

      final BrowserModelVerdict verdict = service.evaluateModelVerdict();
      expect(
        verdict.status,
        equals(BrowserModelVerdictStatus.insufficientAdapterLimits),
      );
      expect(verdict.reason, equals(limitReason));
    });

    test(
      'a silent worker times out into workerUnavailable and retries re-probe',
      () async {
        final InMemoryWorkerRpcTransport transport =
            InMemoryWorkerRpcTransport();
        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
          probeTimeout: shortProbeTimeout,
        );
        addTearDown(service.dispose);

        final String expectedError =
            WebGpuWorkerBackendService.probeTimeoutError(shortProbeTimeout);
        await expectLater(
          service.getCapabilities(),
          throwsA(
            isA<WebGpuWorkerException>().having(
              (WebGpuWorkerException e) => e.error,
              'error',
              expectedError,
            ),
          ),
        );
        final BrowserModelVerdict verdict = service.evaluateModelVerdict();
        expect(
          verdict.status,
          equals(BrowserModelVerdictStatus.workerUnavailable),
        );
        expect(verdict.reason, equals(expectedError));
        expect(transport.sentRequests.where(isProbe), hasLength(1));

        await expectLater(
          service.getCapabilities(),
          throwsA(isA<WebGpuWorkerException>()),
        );
        expect(
          transport.sentRequests.where(isProbe),
          hasLength(2),
          reason: 'a retry while unanswered sends a fresh probe',
        );
      },
    );

    test(
      'a transport that cannot send fails caps typed without waiting',
      () async {
        final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
          onRequest: (
            Map<String, dynamic> req,
            void Function(Map<String, dynamic>) emit,
          ) {
            throw spawnFailure;
          },
        );
        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
          probeTimeout: const Duration(days: 1),
        );
        addTearDown(service.dispose);

        await expectLater(
          service.getCapabilities(),
          throwsA(
            isA<WebGpuWorkerException>().having(
              (WebGpuWorkerException e) => e.error,
              'error',
              spawnFailure.toString(),
            ),
          ),
        );
        expect(
          service.evaluateModelVerdict().status,
          equals(BrowserModelVerdictStatus.workerUnavailable),
        );
        await expectLater(
          service.probeCapabilities(),
          throwsA(isA<WebWorkerTransportException>()),
        );
      },
    );
  });

  group('WebGpuWorkerBackendService worker failure pipeline', () {
    late InMemoryWorkerRpcTransport transport;
    late WebGpuWorkerBackendService service;

    setUp(() {
      transport = answeringTransport(
        const WorkerCapabilityProbeStatus.supported(),
      );
      service = WebGpuWorkerBackendService(
        transport: transport,
        probeTimeout: shortProbeTimeout,
      );
    });

    tearDown(() => service.dispose());

    test(
      'diagnostic error marks the worker unavailable and fails caps typed',
      () async {
        final BackendCaps capsBefore = await service.getCapabilities();
        expect(capsBefore.executionPath, equals(ExecutionPath.webGpu));

        transport.emitResponse(spawnFailure.toWorkerErrorJson());
        await Future<void>.delayed(Duration.zero);

        final BrowserModelVerdict verdict = service.evaluateModelVerdict();
        expect(
          verdict.status,
          equals(BrowserModelVerdictStatus.workerUnavailable),
        );
        expect(verdict.isRunnable, isFalse);
        expect(verdict.reason, equals(spawnFailure.toString()));
        expect(
          service.downloadNotifier.currentState.verdict.status,
          equals(BrowserModelVerdictStatus.workerUnavailable),
        );
        await expectLater(
          service.getCapabilities(),
          throwsA(
            isA<WebGpuWorkerException>()
                .having(
                  (WebGpuWorkerException e) => e.requestId,
                  'requestId',
                  WebWorkerTransportException.diagnosticRequestId,
                )
                .having(
                  (WebGpuWorkerException e) => e.error,
                  'error',
                  spawnFailure.toString(),
                ),
          ),
        );
      },
    );

    test(
      'request-bound worker errors do not mark the worker unavailable',
      () async {
        transport.emitResponse(
          const WorkerResponseMessage.error(
            requestId: 7,
            error: 'model init failed',
          ).toJson(),
        );
        await Future<void>.delayed(Duration.zero);

        expect(
          service.evaluateModelVerdict().status,
          equals(BrowserModelVerdictStatus.probePending),
        );
        final BackendCaps caps = await service.getCapabilities();
        expect(caps.executionPath, equals(ExecutionPath.webGpu));
      },
    );

    test('a later successful probe clears the worker failure', () async {
      transport.emitResponse(spawnFailure.toWorkerErrorJson());
      await Future<void>.delayed(Duration.zero);
      expect(
        service.evaluateModelVerdict().status,
        equals(BrowserModelVerdictStatus.workerUnavailable),
      );

      transport.emitResponse(
        const WorkerResponseMessage.probeResult(
          WorkerCapabilityProbeStatus.supported(),
        ).toJson(),
      );
      await Future<void>.delayed(Duration.zero);

      expect(
        service.evaluateModelVerdict().status,
        equals(BrowserModelVerdictStatus.runnable),
      );
      final BackendCaps caps = await service.getCapabilities();
      expect(caps.executionPath, equals(ExecutionPath.webGpu));
    });
  });

  group('WorkerEventDeduplicator single-delivery guarantees', () {
    test(
        'owning tab accepts dedicatedWorker events and drops broadcastChannel duplicates',
        () async {
      final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
        isDirectWorkerOwner: true,
      );
      addTearDown(transport.dispose);

      final List<Map<String, dynamic>> received = <Map<String, dynamic>>[];
      final sub = transport.responses.listen(received.add);
      addTearDown(sub.cancel);

      final Map<String, dynamic> tokenDelta = <String, dynamic>{
        'type': 'token_delta',
        'request_id': 42,
        'delta': 'Hello',
        WorkerEventDeduplicator.eventSeqField: 1,
      };

      transport.emitResponse(
        tokenDelta,
        source: WorkerEventSource.dedicatedWorker,
      );
      transport.emitResponse(
        tokenDelta,
        source: WorkerEventSource.broadcastChannel,
      );
      transport.emitResponse(
        tokenDelta,
        source: WorkerEventSource.dedicatedWorker,
      );
      await Future<void>.delayed(Duration.zero);

      expect(received, hasLength(1));
      expect(received.single['delta'], equals('Hello'));
    });

    test(
        'follower tab accepts broadcastChannel events once per monotonic _event_seq',
        () async {
      final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
        isDirectWorkerOwner: false,
      );
      addTearDown(transport.dispose);

      final List<Map<String, dynamic>> received = <Map<String, dynamic>>[];
      final sub = transport.responses.listen(received.add);
      addTearDown(sub.cancel);

      final Map<String, dynamic> progressEvent = <String, dynamic>{
        'type': 'download_progress',
        'request_id': 9,
        WorkerEventDeduplicator.eventSeqField: 7,
      };

      transport.emitResponse(
        progressEvent,
        source: WorkerEventSource.broadcastChannel,
      );
      transport.emitResponse(
        progressEvent,
        source: WorkerEventSource.broadcastChannel,
      );
      await Future<void>.delayed(Duration.zero);

      expect(received, hasLength(1));
      expect(received.single['request_id'], equals(9));
    });
  });
}

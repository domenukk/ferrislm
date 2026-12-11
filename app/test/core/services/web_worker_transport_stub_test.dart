import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport_stub.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';
import 'package:flutter_test/flutter_test.dart';

const int kAbortRequestId = 17;

void main() {
  group('UnavailableWorkerRpcTransport (non-web stub)', () {
    test(
        'createPlatformWebWorkerTransport returns the typed-unavailable transport',
        () {
      final WebWorkerRpcTransport transport =
          createPlatformWebWorkerTransport();
      expect(transport, isA<UnavailableWorkerRpcTransport>());
    });

    test(
      'sendRequestJson throws WebGpuWorkerException carrying the request id',
      () async {
        const UnavailableWorkerRpcTransport transport =
            UnavailableWorkerRpcTransport();

        await expectLater(
          transport.sendRequestJson(
            const WorkerRequestMessage.abort(requestId: kAbortRequestId)
                .toJson(),
          ),
          throwsA(
            isA<WebGpuWorkerException>()
                .having((e) => e.requestId, 'requestId', kAbortRequestId)
                .having(
                  (e) => e.error,
                  'error',
                  kWorkerTransportUnavailableReason,
                ),
          ),
        );
      },
    );

    test('requests without a request_id report the unassigned id', () async {
      const UnavailableWorkerRpcTransport transport =
          UnavailableWorkerRpcTransport();

      await expectLater(
        transport.sendRequestJson(const WorkerRequestMessage.probe().toJson()),
        throwsA(
          isA<WebGpuWorkerException>().having(
            (e) => e.requestId,
            'requestId',
            kWorkerRequestIdUnassigned,
          ),
        ),
      );
    });

    test('responses stream completes without emitting anything', () async {
      const UnavailableWorkerRpcTransport transport =
          UnavailableWorkerRpcTransport();
      expect(await transport.responses.toList(), isEmpty);
    });

    test(
        'a service built on the default transport fails loudly instead of hanging',
        () async {
      final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
        transport: createPlatformWebWorkerTransport(),
        defaultModelId: 'edge0-8b',
      );
      addTearDown(service.dispose);

      await expectLater(
        service.probeCapabilities(),
        throwsA(isA<WebGpuWorkerException>()),
      );
      await expectLater(
        service.loadModel('edge0-8b'),
        throwsA(isA<WebGpuWorkerException>()),
      );
    });
  });
}

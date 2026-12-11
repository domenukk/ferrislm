import 'dart:async';
import 'dart:convert';

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';
import 'package:ferrislm_app/src/features/settings/data/sampling_defaults_config_dto.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_state.dart';
import 'package:ferrislm_app/src/features/settings/presentation/backend_picker.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

/// Test HTTP transport capturing outgoing requests for assertion (`L151.C.1`).
final class CapturingHttpTransport implements HttpTransport {
  final List<String> capturedBodies = <String>[];
  final List<Uri> capturedUris = <Uri>[];
  final List<String> sseLines;

  CapturingHttpTransport({required this.sseLines});

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) async {
    capturedUris.add(uri);
    return const HttpResponseData(statusCode: 200, body: '[]');
  }

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async {
    capturedUris.add(uri);
    if (body != null) {
      capturedBodies.add(body);
    }
    return const HttpResponseData(statusCode: 200, body: '{}');
  }

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async {
    capturedUris.add(uri);
    if (body != null) {
      capturedBodies.add(body);
    }
    return const HttpResponseData(statusCode: 200, body: '{}');
  }

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) {
    capturedUris.add(uri);
    if (body != null) {
      capturedBodies.add(body);
    }
    return Stream<String>.fromIterable(sseLines);
  }
}

void main() {
  const double customTemperature = 0.2;
  const double customTopP = 0.85;
  const int customTopK = 50;
  const int customMaxTokens = 1024;
  const int customSeed = 42;

  final SettingsState testSettings = const SettingsState().copyWith(
    temperature: customTemperature,
    topP: customTopP,
    maxOutputTokens: customMaxTokens,
    seed: customSeed,
    rustConfigToml: '''
[sampling]
temperature = 0.2
top_p = 0.85
top_k = 50
max_output_tokens = 1024
''',
  );

  group('L151.C.1: SamplingParameters model extraction', () {
    test('SamplingParameters default constructor uses DTO defaults', () {
      const SamplingParameters params = SamplingParameters();
      expect(params.temperature,
          equals(ConfigSamplingSectionDto.defaultTemperature));
      expect(params.topP, equals(ConfigSamplingSectionDto.defaultTopP));
      expect(params.topK, equals(ConfigSamplingSectionDto.defaultTopK));
      expect(params.maxOutputTokens,
          equals(ConfigSamplingSectionDto.defaultOutputCap));
      expect(params.seed, isNull);
    });

    test(
        'SamplingParameters.fromSettingsState extracts all 5 parameters correctly',
        () {
      final SamplingParameters params =
          SamplingParameters.fromSettingsState(testSettings);
      expect(params.temperature, equals(customTemperature));
      expect(params.topP, equals(customTopP));
      expect(params.topK, equals(customTopK));
      expect(params.maxOutputTokens, equals(customMaxTokens));
      expect(params.seed, equals(customSeed));
    });

    test('SamplingParameters copyWith and equality work deterministically', () {
      const SamplingParameters original = SamplingParameters();
      final SamplingParameters modified = original.copyWith(
        temperature: 0.1,
        seed: 99,
      );
      expect(modified.temperature, equals(0.1));
      expect(modified.seed, equals(99));
      expect(modified.topP, equals(original.topP));
      expect(modified, isNot(equals(original)));

      final SamplingParameters clone = modified.copyWith();
      expect(clone, equals(modified));
      expect(clone.hashCode, equals(modified.hashCode));
      expect(clone.toString(), contains('temperature: 0.1'));
    });
  });

  group('L151.C.1: RemoteBackendProtocol payload builder', () {
    test(
        'buildChatCompletionsPayload includes all customized sampling parameters',
        () {
      final List<RemoteHistoryMessage> history = <RemoteHistoryMessage>[
        const RemoteHistoryMessage(
          role: RemoteHistoryRole.user,
          content: 'Hello inference',
        ),
      ];
      final SamplingParameters sampling =
          SamplingParameters.fromSettingsState(testSettings);

      final Map<String, dynamic> payload =
          RemoteBackendProtocol.buildChatCompletionsPayload(
        history: history,
        sampling: sampling,
      );

      expect(payload['temperature'], equals(customTemperature));
      expect(payload['top_p'], equals(customTopP));
      expect(payload['top_k'], equals(customTopK));
      expect(payload['max_tokens'], equals(customMaxTokens));
      expect(payload['seed'], equals(customSeed));
      expect(payload['stream'], isTrue);
      expect(payload['enable_thinking'], isTrue);
    });

    test(
        'Gate R: payload contains exact customized temperature (fails if omitted)',
        () {
      final List<RemoteHistoryMessage> history = <RemoteHistoryMessage>[
        const RemoteHistoryMessage(
          role: RemoteHistoryRole.user,
          content: 'Gate R prompt',
        ),
      ];
      const SamplingParameters customSampling = SamplingParameters(
        temperature: customTemperature,
      );

      final Map<String, dynamic> payload =
          RemoteBackendProtocol.buildChatCompletionsPayload(
        history: history,
        sampling: customSampling,
      );

      // Gate R assertion: omitting temperature results in assertion failure.
      expect(payload['temperature'], equals(0.2));
    });

    test(
        'buildChatCompletionsPayload omits optional null parameters without error',
        () {
      final List<RemoteHistoryMessage> history = <RemoteHistoryMessage>[
        const RemoteHistoryMessage(
          role: RemoteHistoryRole.user,
          content: 'Minimal prompt',
        ),
      ];
      const SamplingParameters minimalSampling = SamplingParameters(
        temperature: 0.5,
        topP: 0.8,
        topK: null,
        maxOutputTokens: null,
        seed: null,
      );

      final Map<String, dynamic> payload =
          RemoteBackendProtocol.buildChatCompletionsPayload(
        history: history,
        sampling: minimalSampling,
      );

      expect(payload['temperature'], equals(0.5));
      expect(payload['top_p'], equals(0.8));
      expect(payload.containsKey('top_k'), isFalse);
      expect(payload.containsKey('max_tokens'), isFalse);
      expect(payload.containsKey('seed'), isFalse);
    });
  });

  group('L151.C.1: RemoteBackendService end-to-end wiring', () {
    test('send transmits customized sampling parameters in request body',
        () async {
      final CapturingHttpTransport transport = CapturingHttpTransport(
        sseLines: <String>[
          'data: {"choices":[{"delta":{"content":"Remote response"}}]}',
          'data: [DONE]',
        ],
      );

      final RemoteBackendService service = RemoteBackendService(
        baseUrl: 'http://test-server:8080',
        transport: transport,
        sampling: SamplingParameters.fromSettingsState(testSettings),
      );

      final List<TurnEvent> events = await service
          .send(
            'conv_test',
            UserInput(
              text: 'Explain quantum computing',
              attachments: const <AttachmentRef>[],
              lineComments: const <LineCommentAnchor>[],
              inputProvenance: InputProvenance.typed,
            ),
          )
          .toList();

      expect(events.whereType<TextDelta>(), isNotEmpty);
      expect(transport.capturedBodies, isNotEmpty);

      final Map<String, dynamic> requestJson =
          jsonDecode(transport.capturedBodies.first) as Map<String, dynamic>;
      expect(requestJson['temperature'], equals(customTemperature));
      expect(requestJson['top_p'], equals(customTopP));
      expect(requestJson['top_k'], equals(customTopK));
      expect(requestJson['max_tokens'], equals(customMaxTokens));
      expect(requestJson['seed'], equals(customSeed));
    });
  });

  group('L151.C.1: WebGpuWorkerBackendService end-to-end wiring', () {
    test(
        'sendMessage transmits customized sampling parameters to worker transport',
        () async {
      late final InMemoryWorkerRpcTransport transport;
      transport = InMemoryWorkerRpcTransport(
        onRequest: (
          Map<String, dynamic> req,
          void Function(Map<String, dynamic>) emit,
        ) {
          final WorkerRequestMessage request =
              WorkerRequestMessage.fromJson(req);
          if (request is WorkerRequestInitialize) {
            emit(
                const WorkerResponseMessage.initResult(success: true).toJson());
          } else if (request case WorkerRequestGenerate(:final int requestId)) {
            scheduleMicrotask(() {
              emit(
                WorkerResponseMessage.tokenChunk(
                  requestId: requestId,
                  text: 'WebGPU output',
                  isReasoning: false,
                ).toJson(),
              );
              emit(
                WorkerResponseMessage.finish(
                  requestId: requestId,
                  reason: 'stop',
                ).toJson(),
              );
            });
          }
        },
      );

      final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
        transport: transport,
        defaultModelId: 'edge0-8b',
        sampling: SamplingParameters.fromSettingsState(testSettings),
      );
      addTearDown(service.dispose);

      final List<TurnEvent> events =
          await service.sendMessage('Explain WebGPU sampling').toList();

      expect(events.whereType<TextDelta>(), isNotEmpty);
      expect(transport.sentRequests.length, greaterThanOrEqualTo(2));

      final Map<String, dynamic> generateReq =
          transport.sentRequests.firstWhere(
        (Map<String, dynamic> r) => r['type'] == 'generate',
      );

      expect(generateReq['temperature'], equals(customTemperature));
      expect(generateReq['top_p'], equals(customTopP));
      expect(generateReq['max_tokens'], equals(customMaxTokens));
    });
  });

  group('L151.C.1: Riverpod backendServiceProvider integration', () {
    test(
        'backendServiceProvider syncs sampling parameters to RemoteBackendService',
        () {
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          settingsProvider.overrideWith(
            (ref) => _FakeSettingsNotifier(
              testSettings.copyWith(
                backendMode: InferenceBackendMode.remoteServer,
                isRemoteBackend: true,
              ),
            ),
          ),
          platformDetectorProvider.overrideWithValue(
            const DefaultPlatformDetector(
              platformOverride: TargetPlatformType.web,
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      final BackendService backend = container.read(backendServiceProvider);
      expect(backend, isA<RemoteBackendService>());
      final RemoteBackendService remote = backend as RemoteBackendService;
      expect(remote.sampling.temperature, equals(customTemperature));
      expect(remote.sampling.topP, equals(customTopP));
      expect(remote.sampling.topK, equals(customTopK));
      expect(remote.sampling.maxOutputTokens, equals(customMaxTokens));
      expect(remote.sampling.seed, equals(customSeed));
    });

    test(
        'backendServiceProvider syncs sampling parameters to WebGpuWorkerBackendService',
        () {
      final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport();
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          webWorkerRpcTransportProvider.overrideWithValue(transport),
          settingsProvider.overrideWith(
            (ref) => _FakeSettingsNotifier(
              testSettings.copyWith(
                backendMode: InferenceBackendMode.webGpuBrowser,
                isRemoteBackend: false,
              ),
            ),
          ),
          platformDetectorProvider.overrideWithValue(
            const DefaultPlatformDetector(
              platformOverride: TargetPlatformType.web,
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      final BackendService backend = container.read(backendServiceProvider);
      expect(backend, isA<WebGpuWorkerBackendService>());
      final WebGpuWorkerBackendService webGpu =
          backend as WebGpuWorkerBackendService;
      expect(webGpu.sampling.temperature, equals(customTemperature));
      expect(webGpu.sampling.topP, equals(customTopP));
      expect(webGpu.sampling.topK, equals(customTopK));
      expect(webGpu.sampling.maxOutputTokens, equals(customMaxTokens));
      expect(webGpu.sampling.seed, equals(customSeed));
    });
  });
}

/// Minimal notifier subclass providing test SettingsState.
final class _FakeSettingsNotifier extends ConfigProjectionNotifier {
  _FakeSettingsNotifier(SettingsState initial) : super() {
    state = initial;
  }
}

import 'dart:convert';

import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:flutter_test/flutter_test.dart';

final class _RecordedHubRequest {
  final Uri uri;
  final Map<String, String> headers;

  const _RecordedHubRequest({
    required this.uri,
    required this.headers,
  });
}

final class _RecordingHubHttpTransport implements HttpTransport {
  final List<_RecordedHubRequest> requests = <_RecordedHubRequest>[];
  final HttpResponseData response;

  _RecordingHubHttpTransport(this.response);

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) async {
    requests.add(
      _RecordedHubRequest(
        uri: uri,
        headers: Map<String, String>.from(headers ?? const <String, String>{}),
      ),
    );
    return response;
  }

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      throw UnsupportedError('POST not expected in Hub search tests');

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      throw UnsupportedError('PUT not expected in Hub search tests');

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      throw UnsupportedError('SSE not expected in Hub search tests');
}

void main() {
  const String kFlmServeBaseUrl = 'http://flm.local:8084';
  const String kFlmServeToken = 'flm-local-secret';
  const String kOpenAiBaseUrl = 'https://api.openai.com/v1';
  const String kAnthropicBaseUrl = 'https://api.anthropic.com';
  const String kGeminiBaseUrl =
      'https://generativelanguage.googleapis.com/v1beta';

  final List<Map<String, Object?>> kHuggingFacePublicPayload =
      <Map<String, Object?>>[
    <String, Object?>{
      'id': 'Qwen/Qwen3-4B-Instruct',
      'author': 'Qwen',
      'downloads': 240000,
      'likes': 980,
      'trendingScore': 91.5,
      'lastModified': '2026-04-01T12:00:00.000Z',
      'pipeline_tag': 'text-generation',
      'tags': <String>['transformers', 'safetensors', 'qwen3'],
      'safetensors': <String, Object?>{
        'total': 4022468096,
      },
    },
  ];

  group('RemoteBackendService.searchHubModelsOnBackend', () {
    test(
      'flmServe dialect queries /v1/flm/hub/search with Authorization header',
      () async {
        final _RecordingHubHttpTransport transport = _RecordingHubHttpTransport(
          HttpResponseData(
            statusCode: 200,
            body: jsonEncode(<Map<String, Object?>>[
              <String, Object?>{
                'repo_id': 'Qwen/Qwen3-4B-Instruct',
                'author': 'Qwen',
                'model_name': 'Qwen3-4B-Instruct',
                'parameter_count': 4000000000,
                'formatted_params': '4.0B',
                'downloads': 123000,
                'likes': 540,
                'trending_score': 88.0,
              },
            ]),
          ),
        );
        final RemoteBackendService service = RemoteBackendService(
          baseUrl: kFlmServeBaseUrl,
          bearerToken: kFlmServeToken,
          providerWire: 'flm_serve',
          transport: transport,
        );
        addTearDown(service.dispose);

        final List<HubModelSummaryDto> models =
            await service.searchHubModelsOnBackend(
          const HubSearchRequestDto(
            query: 'qwen',
            author: 'Qwen',
            sizeBucket: ModelSizeBucketDto.b3To5,
            sort: HubSortOrderDto.optimal,
            limit: 12,
          ),
        );

        expect(transport.requests, hasLength(1));
        final _RecordedHubRequest req = transport.requests.single;
        expect(req.uri.scheme, equals('http'));
        expect(req.uri.host, equals('flm.local'));
        expect(req.uri.port, equals(8084));
        expect(req.uri.path, equals('/v1/flm/hub/search'));
        expect(
          req.uri.queryParameters,
          equals(<String, String>{
            'search': 'qwen',
            'author': 'Qwen',
            'size': '4b',
            'sort': 'optimal',
            'limit': '12',
          }),
        );
        expect(req.headers['Authorization'], equals('Bearer $kFlmServeToken'));
        expect(models, hasLength(1));
        expect(models.single.repoId, equals('Qwen/Qwen3-4B-Instruct'));
      },
    );

    test(
      'openAiCloud dialect queries public Hugging Face API directly without cloud Authorization header',
      () async {
        final _RecordingHubHttpTransport transport = _RecordingHubHttpTransport(
          HttpResponseData(
            statusCode: 200,
            body: jsonEncode(kHuggingFacePublicPayload),
          ),
        );
        final RemoteBackendService service = RemoteBackendService(
          baseUrl: kOpenAiBaseUrl,
          bearerToken: 'sk-openai-do-not-leak',
          providerWire: 'openai',
          transport: transport,
        );
        addTearDown(service.dispose);

        final List<HubModelSummaryDto> models =
            await service.searchHubModelsOnBackend(
          const HubSearchRequestDto(
            query: 'qwen',
            author: 'Qwen',
            sizeBucket: ModelSizeBucketDto.b3To5,
            sort: HubSortOrderDto.optimal,
            limit: 15,
          ),
        );

        expect(transport.requests, hasLength(1));
        final _RecordedHubRequest req = transport.requests.single;
        expect(req.uri.scheme, equals('https'));
        expect(req.uri.host, equals('huggingface.co'));
        expect(req.uri.path, equals('/api/models'));
        expect(
          req.uri.queryParameters,
          equals(<String, String>{
            'search': 'qwen',
            'author': 'Qwen',
            'sort': 'trendingScore',
            'direction': '-1',
            'limit': '60',
            'full': 'true',
          }),
        );
        expect(req.headers.containsKey('Authorization'), isFalse);
        expect(req.headers.containsKey('x-api-key'), isFalse);
        expect(req.headers.containsKey('x-goog-api-key'), isFalse);

        expect(models, hasLength(1));
        expect(models.single.repoId, equals('Qwen/Qwen3-4B-Instruct'));
        expect(models.single.parameterCount, equals(4022468096));
        expect(models.single.formattedParams, equals('4.0B'));
        expect(models.single.trendingScore, closeTo(91.5, 0.01));
      },
    );

    test(
      'anthropic dialect queries public Hugging Face API directly without x-api-key header',
      () async {
        final _RecordingHubHttpTransport transport = _RecordingHubHttpTransport(
          HttpResponseData(
            statusCode: 200,
            body: jsonEncode(kHuggingFacePublicPayload),
          ),
        );
        final RemoteBackendService service = RemoteBackendService(
          baseUrl: kAnthropicBaseUrl,
          bearerToken: 'sk-ant-do-not-leak',
          providerWire: 'anthropic',
          transport: transport,
        );
        addTearDown(service.dispose);

        final List<HubModelSummaryDto> models =
            await service.searchHubModelsOnBackend(
          const HubSearchRequestDto(
            query: 'qwen',
            sizeBucket: ModelSizeBucketDto.all,
            sort: HubSortOrderDto.likes,
            limit: 8,
          ),
        );

        expect(transport.requests, hasLength(1));
        final _RecordedHubRequest req = transport.requests.single;
        expect(req.uri.host, equals('huggingface.co'));
        expect(req.uri.path, equals('/api/models'));
        expect(req.uri.queryParameters['sort'], equals('likes'));
        expect(req.uri.queryParameters['full'], equals('true'));
        expect(req.headers.containsKey('x-api-key'), isFalse);
        expect(req.headers.containsKey('Authorization'), isFalse);
        expect(req.headers.containsKey('anthropic-version'), isFalse);
        expect(models, hasLength(1));
      },
    );

    test(
      'gemini dialect queries public Hugging Face API directly without x-goog-api-key header',
      () async {
        final _RecordingHubHttpTransport transport = _RecordingHubHttpTransport(
          HttpResponseData(
            statusCode: 200,
            body: jsonEncode(kHuggingFacePublicPayload),
          ),
        );
        final RemoteBackendService service = RemoteBackendService(
          baseUrl: kGeminiBaseUrl,
          bearerToken: 'AIza-do-not-leak',
          providerWire: 'google',
          transport: transport,
        );
        addTearDown(service.dispose);

        final List<HubModelSummaryDto> models =
            await service.searchHubModelsOnBackend(
          const HubSearchRequestDto(
            sizeBucket: ModelSizeBucketDto.all,
            sort: HubSortOrderDto.downloads,
            limit: 20,
          ),
        );

        expect(transport.requests, hasLength(1));
        final _RecordedHubRequest req = transport.requests.single;
        expect(req.uri.host, equals('huggingface.co'));
        expect(req.uri.path, equals('/api/models'));
        expect(req.uri.queryParameters['sort'], equals('downloads'));
        expect(req.uri.queryParameters['direction'], equals('-1'));
        expect(req.uri.queryParameters['limit'], equals('60'));
        expect(req.uri.queryParameters['full'], equals('true'));
        expect(req.headers.containsKey('x-goog-api-key'), isFalse);
        expect(req.headers.containsKey('Authorization'), isFalse);
        expect(models, hasLength(1));
      },
    );

    test(
      'explicit request.hubEndpoint takes precedence and strips cloud auth headers on cloud dialects',
      () async {
        final _RecordingHubHttpTransport transport = _RecordingHubHttpTransport(
          HttpResponseData(
            statusCode: 200,
            body: jsonEncode(kHuggingFacePublicPayload),
          ),
        );
        final RemoteBackendService service = RemoteBackendService(
          baseUrl: kOpenAiBaseUrl,
          bearerToken: 'sk-openai-do-not-leak',
          providerWire: 'openai',
          transport: transport,
        );
        addTearDown(service.dispose);

        await service.searchHubModelsOnBackend(
          const HubSearchRequestDto(
            query: 'gemma',
            sizeBucket: ModelSizeBucketDto.all,
            sort: HubSortOrderDto.trending,
            limit: 5,
            hubEndpoint: 'https://hf-mirror.com/api/models',
          ),
        );

        expect(transport.requests, hasLength(1));
        final _RecordedHubRequest req = transport.requests.single;
        expect(req.uri.host, equals('hf-mirror.com'));
        expect(req.uri.path, equals('/api/models'));
        expect(req.uri.queryParameters['direction'], equals('-1'));
        expect(req.uri.queryParameters['full'], equals('true'));
        expect(req.headers.containsKey('Authorization'), isFalse);
      },
    );

    test(
      'Gate R [#14 SECURITY]: flmServe dialect with explicit hubEndpoint NEVER leaks bearer token, appends /api/models, and uses HF query params',
      () async {
        final _RecordingHubHttpTransport transport = _RecordingHubHttpTransport(
          HttpResponseData(
            statusCode: 200,
            body: jsonEncode(kHuggingFacePublicPayload),
          ),
        );
        final RemoteBackendService service = RemoteBackendService(
          baseUrl: kFlmServeBaseUrl,
          bearerToken: kFlmServeToken,
          providerWire: 'flm_serve',
          transport: transport,
        );
        addTearDown(service.dispose);

        await service.searchHubModelsOnBackend(
          const HubSearchRequestDto(
            query: 'qwen',
            sizeBucket: ModelSizeBucketDto.b3To5,
            sort: HubSortOrderDto.optimal,
            limit: 10,
            hubEndpoint: 'https://hf-mirror.com/',
          ),
        );

        expect(transport.requests, hasLength(1));
        final _RecordedHubRequest req = transport.requests.single;
        expect(req.uri.host, equals('hf-mirror.com'));
        expect(req.uri.path, equals('/api/models'));
        expect(req.uri.queryParameters['sort'], equals('trendingScore'));
        expect(req.uri.queryParameters['direction'], equals('-1'));
        expect(req.uri.queryParameters['full'], equals('true'));
        expect(req.uri.queryParameters['limit'], equals('40'));
        expect(req.uri.queryParameters.containsKey('size'), isFalse);
        expect(
          req.headers.containsKey('Authorization'),
          isFalse,
          reason:
              'flm-serve bearer token must never be forwarded to an external hubEndpoint mirror',
        );
      },
    );

    test(
      'Gate R [#15]: skips over-fetch when compatibleOnly=false & sizeBucket=all, filters unsupported pipelines/LoRAs, extracts GGUF/packed params + disk + createdAt, and sorts Smallest/Largest',
      () async {
        final List<Map<String, Object?>> mixedPayload = <Map<String, Object?>>[
          <String, Object?>{
            'id': 'org/flux-diffuser-12b',
            'pipeline_tag': 'text-to-image',
            'tags': <String>['diffusers', 'safetensors'],
            'downloads': 999999,
            'likes': 5000,
            'safetensors': <String, Object?>{'total': 12000000000},
          },
          <String, Object?>{
            'id': 'org/qwen3-4b-lora-adapter',
            'pipeline_tag': 'text-generation',
            'tags': <String>['peft', 'lora', 'safetensors'],
            'downloads': 888888,
            'likes': 4000,
            'siblings': <Map<String, Object?>>[
              <String, Object?>{
                'rfilename': 'adapter_config.json',
                'size': 512
              },
              <String, Object?>{
                'rfilename': 'adapter_model.safetensors',
                'size': 20000000,
              },
            ],
          },
          <String, Object?>{
            'id': 'org/whisper-asr-1b',
            'pipeline_tag': 'automatic-speech-recognition',
            'tags': <String>['transformers', 'safetensors'],
            'downloads': 777777,
          },
          <String, Object?>{
            'id': 'org/large-14b-gguf',
            'pipeline_tag': 'text-generation',
            'tags': <String>['gguf'],
            'downloads': 50000,
            'likes': 300,
            'createdAt': '2026-03-10T00:00:00.000Z',
            'siblings': <Map<String, Object?>>[
              <String, Object?>{
                'rfilename': 'model-q4_k_m.gguf',
                'lfs': <String, Object?>{'size': 8500000000},
              },
              <String, Object?>{
                'rfilename': 'model-q8_0.gguf',
                'lfs': <String, Object?>{'size': 15000000000},
              },
            ],
          },
          <String, Object?>{
            'id': 'mlx-community/Qwen3.5-4B-MLX-4bit',
            'pipeline_tag': 'text-generation',
            'tags': <String>['mlx', 'safetensors', '4-bit'],
            'downloads': 120000,
            'likes': 900,
            'createdAt': '2026-04-02T00:00:00.000Z',
            'usedStorage': 99000000000, // bloated LFS history
            'safetensors': <String, Object?>{
              'total': 520000000,
              'parameters': <String, Object?>{
                'U32': 500000000,
                'BF16': 20000000
              },
            },
          },
          <String, Object?>{
            'id': 'org/tiny-0.6B-4bit',
            'pipeline_tag': 'text-generation',
            'tags': <String>['safetensors', '4-bit'],
            'downloads': 40000,
            'likes': 150,
            'createdAt': '2026-04-05T00:00:00.000Z',
            'usedStorage': 400000000,
          },
        ];

        final _RecordingHubHttpTransport transport = _RecordingHubHttpTransport(
          HttpResponseData(statusCode: 200, body: jsonEncode(mixedPayload)),
        );
        final RemoteBackendService service = RemoteBackendService(
          baseUrl: kOpenAiBaseUrl,
          providerWire: 'openai',
          transport: transport,
        );
        addTearDown(service.dispose);

        // 1. compatibleOnly=true + sizeAsc filters out diffusers/LoRA/ASR and sorts Smallest first.
        final List<HubModelSummaryDto> smallest =
            await service.searchHubModelsOnBackend(
          const HubSearchRequestDto(
            sizeBucket: ModelSizeBucketDto.all,
            sort: HubSortOrderDto.sizeAsc,
            limit: 10,
            compatibleOnly: true,
          ),
        );
        expect(
          smallest.map((HubModelSummaryDto m) => m.repoId).toList(),
          equals(<String>[
            'org/tiny-0.6B-4bit',
            'mlx-community/Qwen3.5-4B-MLX-4bit',
            'org/large-14b-gguf',
          ]),
        );
        expect(smallest[0].createdAt, equals('2026-04-05T00:00:00.000Z'));
        expect(smallest[0].estimatedDiskBytes, equals(BigInt.from(400000000)));
        // Packed U32 4B model resolves true 4B param count and rejects bloated 99GB usedStorage.
        expect(smallest[1].parameterCount, equals(4000000000));
        expect(smallest[1].formattedParams, equals('4.0B'));
        expect(smallest[1].estimatedDiskBytes, equals(BigInt.from(2200000000)));
        // GGUF model extracts 14B from name and picks Q4_K_M sibling size.
        expect(smallest[2].parameterCount, equals(14000000000));
        expect(smallest[2].estimatedDiskBytes, equals(BigInt.from(8500000000)));

        // 2. sizeDesc sorts Largest first.
        final List<HubModelSummaryDto> largest =
            await service.searchHubModelsOnBackend(
          const HubSearchRequestDto(
            sizeBucket: ModelSizeBucketDto.all,
            sort: HubSortOrderDto.sizeDesc,
            limit: 10,
            compatibleOnly: true,
          ),
        );
        expect(
          largest.map((HubModelSummaryDto m) => m.repoId).toList(),
          equals(<String>[
            'org/large-14b-gguf',
            'mlx-community/Qwen3.5-4B-MLX-4bit',
            'org/tiny-0.6B-4bit',
          ]),
        );

        // 3. compatibleOnly=false + sizeBucket=all + downloads skips over-fetch and marks diffusers/LoRA/ASR unsupported.
        final List<HubModelSummaryDto> allUnfiltered =
            await service.searchHubModelsOnBackend(
          const HubSearchRequestDto(
            sizeBucket: ModelSizeBucketDto.all,
            sort: HubSortOrderDto.downloads,
            limit: 12,
            compatibleOnly: false,
          ),
        );
        expect(
            transport.requests.last.uri.queryParameters['limit'], equals('12'));
        final Map<String, FlmCompatibilityKindDto> compatById =
            <String, FlmCompatibilityKindDto>{
          for (final HubModelSummaryDto m in allUnfiltered)
            m.repoId: m.compatibilityKind,
        };
        expect(
          compatById['org/flux-diffuser-12b'],
          equals(FlmCompatibilityKindDto.unsupported),
        );
        expect(
          compatById['org/qwen3-4b-lora-adapter'],
          equals(FlmCompatibilityKindDto.unsupported),
        );
        expect(
          compatById['org/whisper-asr-1b'],
          equals(FlmCompatibilityKindDto.unsupported),
        );
      },
    );
  });
}

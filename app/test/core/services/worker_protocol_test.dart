import 'dart:async';
import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/markdown/flm_markdown_ast.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_markdown.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_providers.dart';
import 'package:ferrislm_app/src/core/services/worker_protocol_generated.dart';

void main() {
  group('L67.6.1 & L67.6.2 WorkerProtocol Round-Trip Conformance Tests', () {
    test(
        'All 7 WorkerRequestMessage variants round-trip with exact snake_case tags matching Rust serde JSON',
        () {
      final List<(WorkerRequestMessage, String, String)> cases =
          <(WorkerRequestMessage, String, String)>[
        (
          const WorkerRequestMessage.initialize(
            modelName: 'edge0-8b',
            maxContextLength: 4096,
          ),
          'initialize',
          '{"type":"initialize","model_name":"edge0-8b","max_context_length":4096}',
        ),
        (
          WorkerRequestMessage.generate(
            requestId: 42,
            messages: <WorkerChatMessage>[
              WorkerChatMessage.text(
                id: 'msg_42',
                role: WorkerChatRole.user,
                text: 'Explain MoE routing',
              ),
            ],
            temperature: 0.7,
            topP: 0.9,
            maxTokens: 256,
          ),
          'generate',
          '{"type":"generate","request_id":42,"messages":[{"id":"msg_42","role":"User","content":[{"Text":"Explain MoE routing"}],"meta":{"token_count":null,"model":null,"created_at":null,"stats":null,"parent":null}}],"temperature":0.7,"top_p":0.9,"max_tokens":256}',
        ),
        (
          const WorkerRequestMessage.abort(requestId: 42),
          'abort',
          '{"type":"abort","request_id":42}',
        ),
        (const WorkerRequestMessage.probe(), 'probe', '{"type":"probe"}'),
        (
          const WorkerRequestMessage.downloadHfModel(
            requestId: 7,
            repoId: 'Edge0-AI/edge0-8b',
            revision: 'main',
            hfToken: 'hf_secret',
          ),
          'download_hf_model',
          '{"type":"download_hf_model","request_id":7,"repo_id":"Edge0-AI/edge0-8b","revision":"main","hf_token":"hf_secret","base_url":null}',
        ),
        (
          const WorkerRequestMessage.listCachedOpfsModels(requestId: 8),
          'list_cached_opfs_models',
          '{"type":"list_cached_opfs_models","request_id":8}',
        ),
        (
          const WorkerRequestMessage.deleteOpfsModel(
            requestId: 9,
            repoId: 'Edge0-AI/edge0-8b',
          ),
          'delete_opfs_model',
          '{"type":"delete_opfs_model","request_id":9,"repo_id":"Edge0-AI/edge0-8b"}',
        ),
      ];

      for (final (
            WorkerRequestMessage msg,
            String expectedWireTag,
            String canonicalRustJson,
          ) in cases) {
        final Map<String, dynamic> encodedMap = msg.toJson();
        expect(encodedMap[kWorkerProtocolTypeKey], equals(expectedWireTag));
        expect(msg.toJsonString(), equals(canonicalRustJson));

        final WorkerRequestMessage decodedFromRust =
            WorkerRequestMessage.fromJsonString(canonicalRustJson);
        expect(decodedFromRust, equals(msg));
        expect(decodedFromRust.toJsonString(), equals(canonicalRustJson));
      }
    });

    test(
        'All 8 WorkerResponseMessage variants round-trip with exact snake_case tags matching Rust serde JSON',
        () {
      final List<(WorkerResponseMessage, String, String)> cases =
          <(WorkerResponseMessage, String, String)>[
        (
          const WorkerResponseMessage.initResult(success: true),
          'init_result',
          '{"type":"init_result","success":true,"error":null}',
        ),
        (
          const WorkerResponseMessage.tokenChunk(
            requestId: 42,
            text: 'ferrisLM ',
            isReasoning: false,
          ),
          'token_chunk',
          '{"type":"token_chunk","request_id":42,"text":"ferrisLM ","is_reasoning":false}',
        ),
        (
          const WorkerResponseMessage.finish(requestId: 42, reason: 'stop'),
          'finish',
          '{"type":"finish","request_id":42,"reason":"stop"}',
        ),
        (
          const WorkerResponseMessage.error(requestId: 42, error: 'OOM'),
          'error',
          '{"type":"error","request_id":42,"error":"OOM"}',
        ),
        (
          const WorkerResponseMessage.probeResult(
            WorkerCapabilityProbeStatus.quotaRefused(
              requiredBytes: 4972000000,
              availableBytes: 2000000000,
            ),
          ),
          'probe_result',
          '{"type":"probe_result","status":"quota_refused","required_bytes":4972000000,"available_bytes":2000000000}',
        ),
        (
          const WorkerResponseMessage.downloadProgress(
            requestId: 7,
            repoId: 'Edge0-AI/edge0-8b',
            progress: WorkerDownloadProgressPayload.downloading(
              doneBytes: 1024,
              totalBytes: 2048,
              bytesPerS: 512.0,
              etaSecs: 2,
            ),
          ),
          'download_progress',
          '{"type":"download_progress","request_id":7,"repo_id":"Edge0-AI/edge0-8b","progress":{"Downloading":{"done_bytes":1024,"total_bytes":2048,"bytes_per_s":512.0,"eta_secs":2}}}',
        ),
        (
          const WorkerResponseMessage.downloadProgress(
            requestId: 7,
            repoId: 'Edge0-AI/edge0-8b',
            progress: WorkerDownloadProgressPayload.verifying(
              bytesDone: 2048,
              bytesTotal: 2048,
            ),
          ),
          'download_progress',
          '{"type":"download_progress","request_id":7,"repo_id":"Edge0-AI/edge0-8b","progress":{"Verifying":{"bytes_done":2048,"bytes_total":2048}}}',
        ),
        (
          const WorkerResponseMessage.downloadProgress(
            requestId: 7,
            repoId: 'Edge0-AI/edge0-8b',
            progress: WorkerDownloadProgressPayload.ready(
              path: 'opfs://models/Edge0-AI/edge0-8b',
              bytesOnDisk: 2048,
            ),
          ),
          'download_progress',
          '{"type":"download_progress","request_id":7,"repo_id":"Edge0-AI/edge0-8b","progress":{"Ready":{"path":"opfs://models/Edge0-AI/edge0-8b","bytes_on_disk":2048}}}',
        ),
        (
          const WorkerResponseMessage.cachedModelsList(
            requestId: 8,
            models: <WorkerOpfsCachedModelEntry>[
              WorkerOpfsCachedModelEntry(
                repoId: 'Edge0-AI/edge0-8b',
                totalBytes: 4972000000,
                verifiedFiles: 4,
              ),
            ],
          ),
          'cached_models_list',
          '{"type":"cached_models_list","request_id":8,"models":[{"repo_id":"Edge0-AI/edge0-8b","total_bytes":4972000000,"verified_files":4}]}',
        ),
        (
          const WorkerResponseMessage.modelDeleted(
            requestId: 9,
            repoId: 'Edge0-AI/edge0-8b',
          ),
          'model_deleted',
          '{"type":"model_deleted","request_id":9,"repo_id":"Edge0-AI/edge0-8b"}',
        ),
      ];

      for (final (
            WorkerResponseMessage msg,
            String expectedWireTag,
            String canonicalRustJson,
          ) in cases) {
        final Map<String, dynamic> encodedMap = msg.toJson();
        expect(encodedMap[kWorkerProtocolTypeKey], equals(expectedWireTag));
        expect(msg.toJsonString(), equals(canonicalRustJson));

        final WorkerResponseMessage decodedFromRust =
            WorkerResponseMessage.fromJsonString(canonicalRustJson);
        expect(decodedFromRust, equals(msg));
        expect(decodedFromRust.toJsonString(), equals(canonicalRustJson));
      }
    });

    test(
        'Legacy PascalCase type tags are strictly rejected with FormatException',
        () {
      for (final String legacyReq in <String>[
        '{"type":"Initialize","model_name":"edge0-8b"}',
        '{"type":"DownloadHfModel","request_id":1,"repo_id":"Edge0-AI/edge0-8b"}',
        '{"type":"Generate","request_id":1,"messages":[],"temperature":0.7,"top_p":0.9}',
      ]) {
        expect(
          () => WorkerRequestMessage.fromJsonString(legacyReq),
          throwsA(isA<FormatException>()),
        );
      }

      for (final String legacyResp in <String>[
        '{"type":"InitResult","success":true,"error":null}',
        '{"type":"TokenChunk","request_id":1,"text":"hi","is_reasoning":false}',
        '{"type":"DownloadProgress","request_id":1,"repo_id":"Edge0-AI/edge0-8b"}',
      ]) {
        expect(
          () => WorkerResponseMessage.fromJsonString(legacyResp),
          throwsA(isA<FormatException>()),
        );
      }
    });

    test(
        'Required protocol fields are never defaulted: missing or mistyped fields raise FormatException',
        () {
      for (final String malformed in <String>[
        '{"type":"token_chunk","request_id":1,"text":"hi"}',
        '{"type":"finish","request_id":1}',
        '{"type":"download_progress","request_id":1,"repo_id":"org/repo"}',
        '{"type":"cached_models_list","request_id":1,"models":[{"repo_id":"org/repo"}]}',
        '{"type":"probe_result"}',
        '{"type":"probe_result","status":"ready"}',
        '{"type":"probe_result","status":"quota_refused","required_bytes":1}',
        // Retired spelling (serde `rename_all` before the explicit rename).
        '{"type":"probe_result","status":"missing_web_gpu"}',
        // Externally tagged forms emitted by a stale `flm_web` binary built
        // before `WebGpuCapabilityStatus` became internally tagged.
        '{"type":"probe_result","missing_web_gpu":null}',
        '{"type":"probe_result","supported":null}',
        '{"type":"probe_result","quota_refused":{"required_bytes":1,"available_bytes":2}}',
      ]) {
        expect(
          () => WorkerResponseMessage.fromJsonString(malformed),
          throwsA(isA<FormatException>()),
          reason: malformed,
        );
      }
      for (final String malformed in <String>[
        '{"type":"initialize"}',
        '{"type":"generate","request_id":1,"messages":[],"temperature":0.7}',
        '{"type":"generate","request_id":1,"messages":[{"id":"m","role":"User"}],"temperature":0.7,"top_p":0.9}',
        '{"type":"download_hf_model","request_id":1}',
      ]) {
        expect(
          () => WorkerRequestMessage.fromJsonString(malformed),
          throwsA(isA<FormatException>()),
          reason: malformed,
        );
      }
    });

    test(
        'probe_result wire contract matches crates/flm-web/tests/test_probe_status_wire.rs byte for byte',
        () {
      // Constants mirror the Rust test: LIMITS_REASON, REQUIRED_BYTES,
      // AVAILABLE_BYTES, MODEL_NAME and `every_status`.
      const String limitsReason = 'maxStorageBufferBindingSize below 1 GiB';
      const int requiredBytes = 4972000000;
      const int availableBytes = 2000000000;
      const String modelName = 'edge0-8b';
      const List<(WorkerCapabilityProbeStatus, String)> rustWire =
          <(WorkerCapabilityProbeStatus, String)>[
        (
          WorkerCapabilityProbeStatus.supported(),
          '{"type":"probe_result","status":"supported"}',
        ),
        (
          WorkerCapabilityProbeStatus.missingWebGpu(),
          '{"type":"probe_result","status":"missing_webgpu"}',
        ),
        (
          WorkerCapabilityProbeStatus.insufficientLimits(reason: limitsReason),
          '{"type":"probe_result","status":"insufficient_limits","reason":"$limitsReason"}',
        ),
        (
          WorkerCapabilityProbeStatus.quotaRefused(
            requiredBytes: requiredBytes,
            availableBytes: availableBytes,
          ),
          '{"type":"probe_result","status":"quota_refused","required_bytes":$requiredBytes,"available_bytes":$availableBytes}',
        ),
        (
          WorkerCapabilityProbeStatus.persistenceRefused(),
          '{"type":"probe_result","status":"persistence_refused"}',
        ),
        (
          WorkerCapabilityProbeStatus.modelMissing(modelName: modelName),
          '{"type":"probe_result","status":"model_missing","model_name":"$modelName"}',
        ),
      ];
      for (final (WorkerCapabilityProbeStatus status, String rustJson)
          in rustWire) {
        final WorkerResponseMessage message = WorkerResponseMessage.probeResult(
          status,
        );
        expect(message.toJsonString(), rustJson);
        expect(WorkerResponseMessage.fromJsonString(rustJson), message);
        expect(
          message.toJson()[WorkerCapabilityProbeStatus.statusKey],
          status.wireName,
        );
      }
    });

    test(
        'L67.6.5 BrowserModelVerdict maps browser support and the worker probe onto typed statuses',
        () {
      final BrowserModelVerdict pending = BrowserModelVerdict.evaluate(
        supportsBrowserApis: true,
        hasWebGpuAdapter: true,
        probeStatus: null,
      );
      expect(pending.status, equals(BrowserModelVerdictStatus.probePending));
      expect(pending.isRunnable, isTrue);
      expect(pending.showsDiagnostic, isTrue);

      final BrowserModelVerdict runnable = BrowserModelVerdict.evaluate(
        supportsBrowserApis: true,
        hasWebGpuAdapter: true,
        probeStatus: const WorkerCapabilityProbeStatus.supported(),
      );
      expect(runnable.status, equals(BrowserModelVerdictStatus.runnable));
      expect(runnable.isRunnable, isTrue);
      expect(runnable.showsDiagnostic, isFalse);

      final BrowserModelVerdict notCached = BrowserModelVerdict.evaluate(
        supportsBrowserApis: true,
        hasWebGpuAdapter: true,
        probeStatus: const WorkerCapabilityProbeStatus.modelMissing(
          modelName: 'org/repo',
        ),
      );
      expect(notCached.status, equals(BrowserModelVerdictStatus.runnable));
      expect(notCached.reason, contains('org/repo'));

      final BrowserModelVerdict quota = BrowserModelVerdict.evaluate(
        supportsBrowserApis: true,
        hasWebGpuAdapter: true,
        probeStatus: const WorkerCapabilityProbeStatus.quotaRefused(
          requiredBytes: 4972000000,
          availableBytes: 2000000000,
        ),
      );
      expect(quota.status, equals(BrowserModelVerdictStatus.needsMoreStorage));
      expect(quota.isRunnable, isFalse);
      expect(quota.requiredBytes, equals(4972000000));
      expect(quota.availableBytes, equals(2000000000));
      expect(quota.reason, contains('4972000000'));
      expect(quota.reason, contains('2000000000'));

      const String limitReason = 'maxStorageBufferBindingSize too small';
      final BrowserModelVerdict limits = BrowserModelVerdict.evaluate(
        supportsBrowserApis: true,
        hasWebGpuAdapter: true,
        probeStatus: const WorkerCapabilityProbeStatus.insufficientLimits(
          reason: limitReason,
        ),
      );
      expect(
        limits.status,
        equals(BrowserModelVerdictStatus.insufficientAdapterLimits),
      );
      expect(limits.isRunnable, isFalse);
      expect(limits.reason, equals(limitReason));

      final BrowserModelVerdict persistence = BrowserModelVerdict.evaluate(
        supportsBrowserApis: true,
        hasWebGpuAdapter: true,
        probeStatus: const WorkerCapabilityProbeStatus.persistenceRefused(),
      );
      expect(
        persistence.status,
        equals(BrowserModelVerdictStatus.persistenceRefused),
      );
      expect(persistence.isRunnable, isFalse);

      final BrowserModelVerdict missingGpu = BrowserModelVerdict.evaluate(
        supportsBrowserApis: true,
        hasWebGpuAdapter: true,
        probeStatus: const WorkerCapabilityProbeStatus.missingWebGpu(),
      );
      expect(
        missingGpu.status,
        equals(BrowserModelVerdictStatus.noWebGpuAdapter),
      );

      final BrowserModelVerdict noAdapter = BrowserModelVerdict.evaluate(
        supportsBrowserApis: true,
        hasWebGpuAdapter: false,
        probeStatus: const WorkerCapabilityProbeStatus.supported(),
      );
      expect(
        noAdapter.status,
        equals(BrowserModelVerdictStatus.noWebGpuAdapter),
      );

      final BrowserModelVerdict unsupported = BrowserModelVerdict.evaluate(
        supportsBrowserApis: false,
        hasWebGpuAdapter: true,
        probeStatus: const WorkerCapabilityProbeStatus.supported(),
      );
      expect(
        unsupported.status,
        equals(BrowserModelVerdictStatus.unsupportedBrowser),
      );
      expect(unsupported.isRunnable, isFalse);

      const String workerError =
          'Dedicated Worker runtime failed for flm_worker.js: SyntaxError';
      final BrowserModelVerdict workerDown = BrowserModelVerdict.evaluate(
        supportsBrowserApis: true,
        hasWebGpuAdapter: true,
        probeStatus: const WorkerCapabilityProbeStatus.supported(),
        workerFailure: workerError,
      );
      expect(
        workerDown.status,
        equals(BrowserModelVerdictStatus.workerUnavailable),
      );
      expect(workerDown.reason, equals(workerError));
      expect(workerDown.isRunnable, isFalse);
      expect(workerDown.showsDiagnostic, isTrue);
    });
  });

  group('L84.C.4 markdown worker messages', () {
    const String canonicalRenderMarkdown =
        '{"type":"render_markdown","request_id":11,"text":"# h"}';
    const String canonicalRenderHighlightedCode =
        '{"type":"render_highlighted_code","request_id":12,"language":"rust","code":"fn x() {}"}';
    const String canonicalMarkdownDocument =
        '{"type":"markdown_document","request_id":11,"document":{"blocks":[{"Heading":{"level":"H1","inlines":[{"Text":"h"}]}}]}}';
    const String canonicalHighlightedCode =
        '{"type":"highlighted_code","request_id":12,"lines":[{"spans":[{"kind":"Keyword","text":"fn"},{"kind":"Plain","text":" x() {}"}]}]}';

    test(
        'RenderMarkdown / RenderHighlightedCode / MarkdownDocument / HighlightedCode round-trip with snake_case tags',
        () {
      final List<(WorkerRequestMessage, String, String)> requestCases =
          <(WorkerRequestMessage, String, String)>[
        (
          const WorkerRequestMessage.renderMarkdown(
            requestId: 11,
            text: '# h',
          ),
          WorkerRequestWireType.renderMarkdown.wireName,
          canonicalRenderMarkdown,
        ),
        (
          const WorkerRequestMessage.renderHighlightedCode(
            requestId: 12,
            language: 'rust',
            code: 'fn x() {}',
          ),
          WorkerRequestWireType.renderHighlightedCode.wireName,
          canonicalRenderHighlightedCode,
        ),
      ];
      for (final (WorkerRequestMessage msg, String tag, String json)
          in requestCases) {
        expect(msg.toJson()[kWorkerProtocolTypeKey], equals(tag));
        expect(msg.toJsonString(), equals(json));
        final WorkerRequestMessage decoded =
            WorkerRequestMessage.fromJsonString(json);
        expect(decoded, equals(msg));
        expect(decoded.toJsonString(), equals(json));
      }

      final List<(WorkerResponseMessage, String, String)> responseCases =
          <(WorkerResponseMessage, String, String)>[
        (
          const WorkerResponseMessage.markdownDocument(
            requestId: 11,
            documentJson: <String, dynamic>{
              'blocks': <Object?>[
                <String, dynamic>{
                  'Heading': <String, dynamic>{
                    'level': 'H1',
                    'inlines': <Object?>[
                      <String, dynamic>{'Text': 'h'},
                    ],
                  },
                },
              ],
            },
          ),
          WorkerResponseWireType.markdownDocument.wireName,
          canonicalMarkdownDocument,
        ),
        (
          const WorkerResponseMessage.highlightedCode(
            requestId: 12,
            linesJson: <Map<String, dynamic>>[
              <String, dynamic>{
                'spans': <Object?>[
                  <String, dynamic>{'kind': 'Keyword', 'text': 'fn'},
                  <String, dynamic>{'kind': 'Plain', 'text': ' x() {}'},
                ],
              },
            ],
          ),
          WorkerResponseWireType.highlightedCode.wireName,
          canonicalHighlightedCode,
        ),
      ];
      for (final (WorkerResponseMessage msg, String tag, String json)
          in responseCases) {
        expect(msg.toJson()[kWorkerProtocolTypeKey], equals(tag));
        expect(msg.requestId, isNotNull);
        expect(msg.toJsonString(), equals(json));
        final WorkerResponseMessage decoded =
            WorkerResponseMessage.fromJsonString(json);
        expect(decoded, equals(msg));
        expect(decoded.toJsonString(), equals(json));
      }
    });

    test(
      'markdown replies missing their payload are rejected, never emptied',
      () {
        expect(
          () => WorkerResponseMessage.fromJsonString(
            '{"type":"markdown_document","request_id":11}',
          ),
          throwsFormatException,
        );
        expect(
          () => WorkerResponseMessage.fromJsonString(
            '{"type":"highlighted_code","request_id":12,"lines":["not-an-object"]}',
          ),
          throwsFormatException,
        );
        expect(
          () => WorkerRequestMessage.fromJsonString(
            '{"type":"render_markdown","request_id":11}',
          ),
          throwsFormatException,
        );
      },
    );

    test(
        'WebGpuWorkerMarkdownRenderer decodes the worker reply into the typed FlmMdDocument',
        () async {
      final _ReplayingMarkdownTransport transport = _ReplayingMarkdownTransport(
        canonicalMarkdownDocument,
      );
      final FlmMdDocument document = await WebGpuWorkerMarkdownRenderer(
        transport,
      ).renderMarkdown('# h', requestId: 11);
      expect(transport.sentRequests, hasLength(1));
      expect(
        transport.sentRequests.single,
        equals(
          const WorkerRequestMessage.renderMarkdown(requestId: 11, text: '# h'),
        ),
      );
      expect(document.blocks, hasLength(1));
      expect(document.blocks.single, isA<FlmMdHeadingBlock>());
      transport.dispose();
    });

    test(
      'WebGpuWorkerMarkdownRenderer surfaces worker errors as typed failures',
      () async {
        final _ReplayingMarkdownTransport transport =
            _ReplayingMarkdownTransport(
          '{"type":"error","request_id":11,"error":"markdown unavailable"}',
        );
        await expectLater(
          WebGpuWorkerMarkdownRenderer(transport)
              .renderMarkdown('# h', requestId: 11),
          throwsA(isA<WebGpuWorkerException>()),
        );
        transport.dispose();
      },
    );
  });
}

/// Test transport that answers every request with one pre-recorded worker reply.
class _ReplayingMarkdownTransport implements WebWorkerRpcTransport {
  _ReplayingMarkdownTransport(this.replyJson);

  final String replyJson;
  final List<WorkerRequestMessage> sentRequests = <WorkerRequestMessage>[];
  final StreamController<Map<String, dynamic>> _responses =
      StreamController<Map<String, dynamic>>.broadcast();

  @override
  Stream<Map<String, dynamic>> get responses => _responses.stream;

  @override
  Future<void> sendRequestJson(Map<String, dynamic> req) async {
    sentRequests.add(WorkerRequestMessage.fromJson(req));
    _responses.add(Map<String, dynamic>.from(jsonDecode(replyJson) as Map));
  }

  @override
  void dispose() {
    unawaited(_responses.close());
  }
}

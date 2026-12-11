import 'dart:async';
import 'dart:typed_data';

import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/ssh_key_vault_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../support/test_vault_delegate.dart';

final class _FakeSseHttpTransport implements HttpTransport {
  final List<String> sseLines;

  const _FakeSseHttpTransport(this.sseLines);

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) async =>
      const HttpResponseData(statusCode: 200, body: '{}');

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async =>
      const HttpResponseData(statusCode: 200, body: '{}');

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async =>
      const HttpResponseData(statusCode: 200, body: '{}');

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      Stream<String>.fromIterable(sseLines);
}

final class _ThrowingWorkerTransport implements WebWorkerRpcTransport {
  int activeListeners = 0;
  late final StreamController<Map<String, dynamic>> _controller =
      StreamController<Map<String, dynamic>>.broadcast(
    onListen: () => activeListeners++,
    onCancel: () => activeListeners--,
  );

  @override
  Stream<Map<String, dynamic>> get responses => _controller.stream;

  @override
  Future<void> sendRequestJson(Map<String, dynamic> req) async {
    throw const WebWorkerTransportException(
      stage: WebWorkerTransportFailureStage.workerRuntime,
      resource: 'flm_worker.js',
      detail: 'Simulated sendRequestJson failure',
    );
  }

  @override
  void dispose() {
    _controller.close();
  }
}

final class _MockSshVaultCoordinator extends SshVaultFfiDispatchCoordinator {
  final Map<String, Map<String, String>> cloneFilesByUrl;

  const _MockSshVaultCoordinator({
    this.cloneFilesByUrl = const <String, Map<String, String>>{},
  });

  @override
  Map<String, dynamic> clone({
    required String workspaceRootKey,
    required String rawUrl,
    required bool isWeb,
    required bool isMobile,
  }) {
    final Map<String, String> files =
        cloneFilesByUrl[rawUrl] ?? const <String, String>{};
    return <String, dynamic>{
      'ok': true,
      'repo_name': 'repo',
      'transport_mode': 'in_process_pure_rust_ssh',
      'status_message': 'Cloned',
      'materialized_files': files,
      'scp_string': rawUrl,
    };
  }

  @override
  Map<String, dynamic> push({
    required String workspaceRootKey,
    required String targetUrl,
    required bool isWeb,
    required bool isMobile,
    required String headChangeId,
    required String headCommitId,
  }) =>
      const <String, dynamic>{
        'ok': false,
        'error': 'Remote rejected push',
      };

  @override
  Map<String, dynamic> recordCommit({
    required String workspaceRootKey,
    required String message,
    required int seq,
  }) =>
      const <String, dynamic>{
        'ok': false,
        'error': 'Working copy commit failed',
      };
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('RemoteBackendProtocol & SSE Streamer', () {
    test(
      'decodeSseChunk supports data: without space, multi-line data:, and error payloads',
      () {
        final RemoteSseDelta noSpace = RemoteBackendProtocol.decodeSseChunk(
          'data:{"id":"cmpl-1","choices":[{"delta":{"content":"Hello"}}]}',
        );
        expect(noSpace.completionId, equals('cmpl-1'));
        expect(noSpace.content, equals('Hello'));
        expect(noSpace.errorMessage, isNull);

        final RemoteSseDelta multiLine = RemoteBackendProtocol.decodeSseChunk(
          'data: {"id": "cmpl-2", "choices": [\n'
          'data:{"delta": {"reasoning_content": "plan", "content": " world"}}\n'
          'data: ]}',
        );
        expect(multiLine.completionId, equals('cmpl-2'));
        expect(multiLine.reasoning, equals('plan'));
        expect(multiLine.content, equals(' world'));

        final RemoteSseDelta mapError = RemoteBackendProtocol.decodeSseChunk(
          '{"error":{"message":"Quota exceeded for model"}}',
        );
        expect(mapError.errorMessage, equals('Quota exceeded for model'));

        final RemoteSseDelta stringError = RemoteBackendProtocol.decodeSseChunk(
          'data:{"error":"Backend overloaded"}',
        );
        expect(stringError.errorMessage, equals('Backend overloaded'));
      },
    );

    test(
      'RemoteBackendService streams multi-line data:, data: without space, data:[DONE], and emits TurnFailed on error chunk',
      () async {
        final RemoteBackendService okBackend = RemoteBackendService(
          baseUrl: 'http://127.0.0.1:8080',
          transport: const _FakeSseHttpTransport(<String>[
            'data:{"id":"c1","choices":[{"delta":{"content":"First "}}]}',
            '',
            'data: {"id":"c1","choices":[',
            'data: {"delta":{"content":"Second"}, "finish_reason":"stop"}',
            'data: ]}',
            '',
            'data:[DONE]',
          ]),
        );

        final List<TurnEvent> okEvents = await okBackend
            .send(
              'conv_1',
              const UserInput(
                text: 'Hi',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();

        final List<String> deltas = okEvents
            .whereType<TextDelta>()
            .map((TextDelta e) => e.text)
            .toList();
        expect(deltas, equals(<String>['First ', 'Second']));
        expect(okEvents.whereType<TurnCompleted>(), hasLength(1));

        final RemoteBackendService errBackend = RemoteBackendService(
          baseUrl: 'http://127.0.0.1:8080',
          transport: const _FakeSseHttpTransport(<String>[
            'data: {"error": {"message": "Upstream GPU OOM"}}',
            '',
            'data:[DONE]',
          ]),
        );

        final List<TurnEvent> errEvents = await errBackend
            .send(
              'conv_err',
              const UserInput(
                text: 'Crash',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();

        final List<TurnFailed> failures =
            errEvents.whereType<TurnFailed>().toList();
        expect(failures, hasLength(1));
        expect(failures.first.message, contains('Upstream GPU OOM'));
        expect(errEvents.whereType<TurnCompleted>(), isEmpty);
      },
    );
  });

  group('SshKeyPublicDescriptor & SshKeyVaultService', () {
    test('matchesHost rejects .github.com and * as candidate hosts', () {
      const SshKeyPublicDescriptor desc = SshKeyPublicDescriptor(
        keyId: 'k1',
        label: 'GitHub Wildcard',
        algorithm: SshKeyAlgorithm.ed25519,
        publicKeyOpenSsh: 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA...',
        fingerprintSha256: 'SHA256:test',
        allowedHosts: <String>['*.github.com', '*'],
        createdAtEpochMs: 1760000000000,
      );

      expect(desc.matchesHost('*'), isFalse);
      expect(desc.matchesHost(' * '), isFalse);
      expect(desc.matchesHost('.github.com'), isFalse);

      const SshKeyPublicDescriptor subdomainOnly = SshKeyPublicDescriptor(
        keyId: 'k2',
        label: 'Subdomain Only',
        algorithm: SshKeyAlgorithm.ed25519,
        publicKeyOpenSsh: 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA...',
        fingerprintSha256: 'SHA256:test2',
        allowedHosts: <String>['*.github.com'],
        createdAtEpochMs: 1760000000000,
      );

      expect(subdomainOnly.matchesHost('.github.com'), isFalse);
      expect(subdomainOnly.matchesHost('github.com'), isFalse);
      expect(subdomainOnly.matchesHost('*'), isFalse);
      expect(subdomainOnly.matchesHost('api.github.com'), isTrue);
    });

    test(
      'SshKeyVaultService persists and deletes keys in KeystoreSecureTokenStorage and validates seed length',
      () async {
        final KeystoreSecureTokenStorage keystore = KeystoreSecureTokenStorage(
          forceVolatileTestMode: true,
          testVaultDelegate: InMemoryTestVaultDelegate(),
        );
        final SshKeyVaultService vault = SshKeyVaultService(keystore: keystore);

        expect(
          () => vault.generateEd25519Keypair(
            label: 'Bad Seed Key',
            deterministicSeed32: Uint8List.fromList(<int>[1, 2, 3]),
          ),
          throwsArgumentError,
        );

        final SshVaultOperationOutcome generated =
            await vault.generateEd25519Keypair(
          label: 'Persisted Key',
          deterministicSeed32: Uint8List.fromList(
            List<int>.generate(32, (int i) => i + 1),
          ),
          allowedHosts: const <String>['github.com'],
        );
        expect(generated, isA<SshVaultOperationSuccess>());
        final String keyId =
            (generated as SshVaultOperationSuccess).descriptor.keyId;

        final String? storedSecret =
            await keystore.readSecret('ssh_key_$keyId');
        expect(storedSecret, isNotNull);
        expect(storedSecret, isNotEmpty);

        await vault.deleteKey(keyId);
        expect(await keystore.readSecret('ssh_key_$keyId'), isNull);
      },
    );

    test(
      'SshKeyVaultService clears previous clone files and throws StateError on failed commit or push',
      () {
        final SshKeyVaultService vault = SshKeyVaultService(
          keystore: KeystoreSecureTokenStorage(forceVolatileTestMode: true),
          coordinator: const _MockSshVaultCoordinator(
            cloneFilesByUrl: <String, Map<String, String>>{
              'git@github.com:org/one.git': <String, String>{
                'only_in_one.txt': '1',
              },
              'git@github.com:org/two.git': <String, String>{
                'only_in_two.txt': '2',
              },
            },
          ),
        );

        vault.executeInAppGitOrJjClone('git@github.com:org/one.git');
        expect(vault.clonedRepositoryFiles.keys,
            equals(<String>['only_in_one.txt']));

        vault.executeInAppGitOrJjClone('git@github.com:org/two.git');
        expect(vault.clonedRepositoryFiles.keys,
            equals(<String>['only_in_two.txt']));

        expect(() => vault.recordCommit('feat: test'), throwsStateError);
        expect(() => vault.executeInAppGitOrJjPush(), throwsStateError);
      },
    );
  });

  group('WebGpuWorkerChatOrchestrator & Pause/Resume', () {
    test(
      'streamGenerationTurn cancels subscription and closes controller when sendRequestJson throws',
      () async {
        final _ThrowingWorkerTransport transport = _ThrowingWorkerTransport();
        addTearDown(transport.dispose);
        final WebGpuWorkerChatOrchestrator orchestrator =
            WebGpuWorkerChatOrchestrator(transport: transport);

        await expectLater(
          () => orchestrator
              .streamGenerationTurn(
                requestId: 42,
                workerMessages: const <WorkerChatMessage>[],
                temperature: 0.7,
                topP: 0.9,
                maxTokens: 64,
                onEmitLiveStats: ({
                  required StreamController<TurnEvent> eventController,
                  required int promptTokens,
                  required int completionTokens,
                  required double tokPerSec,
                  required double ttftMs,
                  required double itlMs,
                }) {},
                onFinish: (_) {},
              )
              .toList(),
          throwsA(isA<WebWorkerTransportException>()),
        );

        expect(transport.activeListeners, equals(0));
      },
    );

    test(
      'WebGpuWorkerBackendService pauseTurn(convId) and resumeTurn(convId) unpauses both convId and active turnId',
      () async {
        final Completer<void> finishGate = Completer<void>();
        late final InMemoryWorkerRpcTransport transport;
        transport = InMemoryWorkerRpcTransport(
          onRequest: (Map<String, dynamic> req,
              void Function(Map<String, dynamic>) emit) async {
            final String type = (req['type'] as String? ?? '').trim();
            final int reqId = (req['request_id'] as num?)?.toInt() ?? 1;
            if (type == 'initialize') {
              emit(
                const WorkerResponseMessage.initResult(
                  success: true,
                ).toJson(),
              );
            } else if (type == 'generate') {
              emit(
                WorkerResponseMessage.tokenChunk(
                  requestId: reqId,
                  text: 'Hello',
                  isReasoning: false,
                ).toJson(),
              );
              await finishGate.future;
              emit(
                WorkerResponseMessage.finish(
                  requestId: reqId,
                  reason: 'stop',
                ).toJson(),
              );
            }
          },
        );
        addTearDown(transport.dispose);

        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
          defaultModelId: 'org/model',
          storage: <String, Object?>{},
        );
        addTearDown(service.dispose);

        final String convId = await service.createConversation('default');
        await service.pauseTurn(convId);
        expect(service.isTurnPaused(convId), isTrue);

        String? startedTurnId;
        final List<TurnEvent> received = <TurnEvent>[];
        final StreamSubscription<TurnEvent> sub = service
            .send(
          convId,
          const UserInput(
            text: 'Hello',
            attachments: <AttachmentRef>[],
            lineComments: <LineCommentAnchor>[],
            inputProvenance: InputProvenance.typed,
          ),
        )
            .listen((TurnEvent event) {
          received.add(event);
          if (event is TurnStarted) {
            startedTurnId = event.turnId;
          }
        });

        await Future<void>.delayed(const Duration(milliseconds: 20));
        expect(startedTurnId, isNotNull);
        expect(service.isTurnPaused(convId), isTrue);
        expect(service.isTurnPaused(startedTurnId!), isTrue);

        await service.resumeTurn(convId);
        expect(service.isTurnPaused(convId), isFalse);
        expect(service.isTurnPaused(startedTurnId!), isFalse);

        finishGate.complete();
        await sub.asFuture<void>();
        await sub.cancel();
        expect(received.whereType<TurnCompleted>(), hasLength(1));
      },
    );
  });
}

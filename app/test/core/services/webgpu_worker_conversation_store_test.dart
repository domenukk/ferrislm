import 'dart:convert';

import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';
import 'package:ferrislm_app/src/features/settings/data/browser_config_storage.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart'
    show BackendCaps, ExecutionPath;
import 'package:ferrislm_app/src/rust/api/mirror/errors.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_test/flutter_test.dart';

const String _kModelId = 'Qwen/Qwen3-0.6B';

/// Faithful JSON-round-tripping mirror of Rust `OpfsChatStore`
/// (`crates/flm-web/src/chat_store/{mod,types}.rs`) driving
/// [InMemoryWorkerRpcTransport] in host VM tests (`L181.C`).
final class _SimulatedOpfsChatStoreDisk {
  String rawOpfsJson = '';
  bool failSaves = false;
  final List<String> observedRpcTypes = <String>[];

  Map<String, Object?> _readSnapshot() {
    if (rawOpfsJson.isEmpty) {
      return <String, Object?>{
        'schema_version': WebGpuWorkerStoreCodec.opfsChatStoreSchemaVersion,
        'session': <String, Object?>{},
        'conversations': <String, Object?>{},
      };
    }
    return Map<String, Object?>.from(
      jsonDecode(rawOpfsJson) as Map<Object?, Object?>,
    );
  }

  void _writeAtomic(Map<String, Object?> snapshot) {
    rawOpfsJson = jsonEncode(snapshot);
  }

  InMemoryWorkerRpcTransport createTransport({bool supportEngine = false}) {
    return InMemoryWorkerRpcTransport(
      onRequest: (
        Map<String, dynamic> req,
        void Function(Map<String, dynamic>) emit,
      ) {
        final String? type = req[WebGpuWorkerStoreCodec.wireKeyType] as String?;
        if (type == null) {
          return;
        }
        observedRpcTypes.add(type);
        final int reqId =
            (req[WebGpuWorkerStoreCodec.wireKeyRequestId] as num?)?.toInt() ??
                0;

        switch (type) {
          case WebGpuWorkerStoreCodec.rpcChatStoreLoad:
            final Map<String, Object?> snap = _readSnapshot();
            final bool recover =
                (req[WebGpuWorkerStoreCodec.wireKeyRecoverInFlight] as bool?) ??
                    false;
            if (recover) {
              bool dirty = false;
              final Map<String, Object?> session = Map<String, Object?>.from(
                (snap['session'] as Map<Object?, Object?>?) ??
                    const <Object?, Object?>{},
              );
              if (session.remove('in_flight') != null) {
                snap['session'] = session;
                dirty = true;
              }
              final Map<String, Object?> convs = Map<String, Object?>.from(
                (snap['conversations'] as Map<Object?, Object?>?) ??
                    const <Object?, Object?>{},
              );
              for (final String convId in convs.keys.toList()) {
                final Map<String, Object?> conv = Map<String, Object?>.from(
                  convs[convId]! as Map<Object?, Object?>,
                );
                final List<Object?> nodes = List<Object?>.of(
                  (conv['nodes'] as List<Object?>?) ?? const <Object?>[],
                );
                for (int i = 0; i < nodes.length; i++) {
                  final Map<String, Object?> node = Map<String, Object?>.from(
                    nodes[i]! as Map<Object?, Object?>,
                  );
                  if (node['status'] == 'in_progress' ||
                      node['status'] == 'paused') {
                    node['status'] = 'interrupted';
                    nodes[i] = node;
                    dirty = true;
                  }
                }
                conv['nodes'] = nodes;
                convs[convId] = conv;
              }
              snap['conversations'] = convs;
              if (dirty) {
                _writeAtomic(snap);
              }
            }
            emit(_roundTrip(<String, Object?>{
              'type': WebGpuWorkerStoreCodec.respChatStoreSnapshotReady,
              'request_id': reqId,
              'snapshot': snap,
            }));

          case WebGpuWorkerStoreCodec.rpcChatStoreSave:
            if (failSaves) {
              emit(<String, dynamic>{
                'type': WebGpuWorkerStoreCodec.respError,
                'request_id': reqId,
                'error': 'Simulated OPFS write failure on chat_store_save',
              });
              return;
            }
            final Map<String, Object?> incoming = Map<String, Object?>.from(
              req[WebGpuWorkerStoreCodec.wireKeySnapshot]
                  as Map<Object?, Object?>,
            );
            _writeAtomic(incoming);
            emit(_roundTrip(<String, Object?>{
              'type': WebGpuWorkerStoreCodec.respChatStoreSnapshotReady,
              'request_id': reqId,
              'snapshot': _readSnapshot(),
            }));

          case WebGpuWorkerStoreCodec.rpcChatStoreUpsert:
            if (failSaves) {
              emit(<String, dynamic>{
                'type': WebGpuWorkerStoreCodec.respError,
                'request_id': reqId,
                'error': 'Simulated OPFS write failure on chat_store_upsert',
              });
              return;
            }
            final Map<String, Object?> snap = _readSnapshot();
            final Map<String, Object?> convs = Map<String, Object?>.from(
              (snap['conversations'] as Map<Object?, Object?>?) ??
                  const <Object?, Object?>{},
            );
            final Map<String, Object?> conv = Map<String, Object?>.from(
              req[WebGpuWorkerStoreCodec.wireKeyConversation]
                  as Map<Object?, Object?>,
            );
            convs[conv['id']! as String] = conv;
            snap['conversations'] = convs;
            if (req.containsKey(WebGpuWorkerStoreCodec.wireKeySession) &&
                req[WebGpuWorkerStoreCodec.wireKeySession] is Map) {
              snap['session'] = Map<String, Object?>.from(
                req[WebGpuWorkerStoreCodec.wireKeySession]
                    as Map<Object?, Object?>,
              );
            }
            _writeAtomic(snap);
            emit(_roundTrip(<String, Object?>{
              'type': WebGpuWorkerStoreCodec.respChatStoreSnapshotReady,
              'request_id': reqId,
              'snapshot': _readSnapshot(),
            }));

          case WebGpuWorkerStoreCodec.rpcChatStoreDelete:
            final Map<String, Object?> snap = _readSnapshot();
            final String targetId =
                req[WebGpuWorkerStoreCodec.wireKeyConversationId] as String;
            final Map<String, Object?> convs = Map<String, Object?>.from(
              (snap['conversations'] as Map<Object?, Object?>?) ??
                  const <Object?, Object?>{},
            )..remove(targetId);
            snap['conversations'] = convs;
            final Map<String, Object?> session = Map<String, Object?>.from(
              (snap['session'] as Map<Object?, Object?>?) ??
                  const <Object?, Object?>{},
            );
            if (session['active_conversation_id'] == targetId) {
              final List<String> remaining = convs.keys.toList()..sort();
              if (remaining.isEmpty) {
                session.remove('active_conversation_id');
              } else {
                session['active_conversation_id'] = remaining.first;
              }
              snap['session'] = session;
            }
            _writeAtomic(snap);
            emit(_roundTrip(<String, Object?>{
              'type': WebGpuWorkerStoreCodec.respChatStoreSnapshotReady,
              'request_id': reqId,
              'snapshot': _readSnapshot(),
            }));

          case WebGpuWorkerStoreCodec.rpcChatStoreList:
            final Map<String, Object?> snap = _readSnapshot();
            final Map<String, Object?> convs = Map<String, Object?>.from(
              (snap['conversations'] as Map<Object?, Object?>?) ??
                  const <Object?, Object?>{},
            );
            final List<Map<String, Object?>> summaries = <Map<String, Object?>>[
              for (final Object? raw in convs.values)
                if (raw is Map<Object?, Object?>)
                  <String, Object?>{
                    'id': raw['id'],
                    'title': raw['title'],
                    'created_at_ms': raw['created_at_ms'] ?? 0,
                    'updated_at_ms': raw['updated_at_ms'] ?? 0,
                    'message_count':
                        ((raw['nodes'] as List<Object?>?) ?? const <Object?>[])
                            .length,
                    if (raw['active_branch'] != null)
                      'active_branch': raw['active_branch'],
                    if (raw['preset'] != null) 'preset': raw['preset'],
                  },
            ]..sort((Map<String, Object?> a, Map<String, Object?> b) {
                final int cmp = ((b['updated_at_ms'] as num?)?.toInt() ?? 0)
                    .compareTo((a['updated_at_ms'] as num?)?.toInt() ?? 0);
                return cmp != 0
                    ? cmp
                    : (a['id']! as String).compareTo(b['id']! as String);
              });
            emit(_roundTrip(<String, Object?>{
              'type': WebGpuWorkerStoreCodec.respChatStoreConversationsList,
              'request_id': reqId,
              'conversations': summaries,
              'session': snap['session'] ?? const <String, Object?>{},
            }));

          case WebGpuWorkerStoreCodec.rpcChatStoreGet:
            final Map<String, Object?> snap = _readSnapshot();
            final String targetId =
                req[WebGpuWorkerStoreCodec.wireKeyConversationId] as String;
            final Map<String, Object?> convs = Map<String, Object?>.from(
              (snap['conversations'] as Map<Object?, Object?>?) ??
                  const <Object?, Object?>{},
            );
            final Object? found = convs[targetId];
            emit(_roundTrip(<String, Object?>{
              'type': WebGpuWorkerStoreCodec.respChatStoreConversationReady,
              'request_id': reqId,
              if (found != null) 'conversation': found,
            }));

          case WebGpuWorkerStoreCodec.rpcChatStorePutSession:
            final Map<String, Object?> snap = _readSnapshot();
            snap['session'] = Map<String, Object?>.from(
              req[WebGpuWorkerStoreCodec.wireKeySession]
                  as Map<Object?, Object?>,
            );
            _writeAtomic(snap);
            emit(_roundTrip(<String, Object?>{
              'type': WebGpuWorkerStoreCodec.respChatStoreSnapshotReady,
              'request_id': reqId,
              'snapshot': _readSnapshot(),
            }));

          case 'probe':
            if (supportEngine) {
              emit(
                const WorkerResponseMessage.probeResult(
                  WorkerCapabilityProbeStatus.supported(),
                ).toJson(),
              );
            }

          case 'initialize':
            if (supportEngine) {
              emit(
                const WorkerResponseMessage.initResult(success: true).toJson(),
              );
            }

          case 'generate':
            if (supportEngine) {
              emit(
                WorkerResponseMessage.tokenChunk(
                  requestId: reqId,
                  text: 'Persisted in OPFS via OpfsChatStore.',
                  isReasoning: false,
                ).toJson(),
              );
              emit(
                WorkerResponseMessage.finish(
                  requestId: reqId,
                  reason: 'stop',
                ).toJson(),
              );
            }
        }
      },
    );
  }

  static Map<String, dynamic> _roundTrip(Map<String, Object?> map) =>
      Map<String, dynamic>.from(
        jsonDecode(jsonEncode(map)) as Map<Object?, Object?>,
      );
}

void main() {
  group('WebGpuWorkerConversationStore OpfsChatStore RPC & migration (L181.C)',
      () {
    test(
      'persists save/load/list/get/delete and in-flight crash recovery in '
      'OpfsChatStore across browser reload and tabs with zero localStorage writes',
      () async {
        final _SimulatedOpfsChatStoreDisk opfsDisk =
            _SimulatedOpfsChatStoreDisk();
        const BrowserConfigStorage browserStorage = BrowserConfigStorage();
        const String storageKey = 'l181c_opfs_primary_no_localstorage_v1';
        browserStorage.write(storageKey, '');

        final InMemoryWorkerRpcTransport tabATransport =
            opfsDisk.createTransport();
        final WebGpuWorkerConversationStore tabAStore =
            WebGpuWorkerConversationStore(
          <String, Object?>{},
          workerTransport: tabATransport,
          browserStorage: browserStorage,
          browserStorageKey: storageKey,
          streamingPersistDebounce: Duration.zero,
        );
        addTearDown(() {
          tabAStore.dispose();
          tabATransport.dispose();
        });

        final String conv1 = await tabAStore.create('coder');
        await tabAStore.renameAsync(conv1, 'OPFS Trajectory & Tool Test');
        await tabAStore.setBranch(conv1, 'feature-opfs');

        tabAStore.recordUserTurn(
          convId: conv1,
          promptText: 'Calculate 6 * 7 and attach spec.',
          userMsgId: 'u_1',
          targetModel: _kModelId,
          attachments: <AttachmentRef>[
            AttachmentRef(
              hash: 'ab' * 32,
              name: 'spec.md',
              mimeType: 'text/markdown',
              sizeBytes: BigInt.from(512),
            ),
          ],
        );

        final WebGpuGenerationStreamDecoder dec1 =
            WebGpuGenerationStreamDecoder(requestId: 10);
        dec1.reasoningReply.write('Need calculator tool.');
        dec1.assistantReply.write('Result is 42.');
        dec1.completionTokens = 8;
        dec1.promptTokens = 24;
        dec1.lastTtftMs = 14.5;
        dec1.lastTokPerSec = 62.0;
        tabAStore.recordAssistantReply(
          convId: conv1,
          messageId: 'a_1',
          targetModel: _kModelId,
          decoder: dec1,
        );
        tabAStore.recordToolTurn(
          convId: conv1,
          toolMsgId: 't_1',
          toolOutputText: '{"result":42}',
          targetModel: _kModelId,
          assistantMessageId: 'a_1',
          toolCallId: 'call_calc_1',
          toolName: 'calculator',
          argumentsJson: '{"expression":"6*7"}',
          duration: const Duration(milliseconds: 9),
        );

        // Second conversation left mid-stream to verify interrupted recovery on reload.
        final String conv2 = await tabAStore.create('assistant');
        tabAStore.recordUserTurn(
          convId: conv2,
          promptText: 'Stream before reload',
          userMsgId: 'u_2',
          targetModel: _kModelId,
        );
        final WebGpuGenerationStreamDecoder partialDec =
            WebGpuGenerationStreamDecoder(requestId: 11);
        partialDec.reasoningReply.write('Halfway thought');
        partialDec.assistantReply.write('Partial streamed answer');
        partialDec.completionTokens = 5;
        tabAStore.upsertStreamingAssistantPartial(
          convId: conv2,
          messageId: 'a_2_partial',
          targetModel: _kModelId,
          decoder: partialDec,
        );
        await tabAStore.putSessionState(
          SessionState(
            activeConversationId: ConversationId(field0: conv1),
            composerDraft: 'Follow-up stored in OPFS',
            backlog: const <String>['queued item 1'],
            modelOverride: _kModelId,
            sessionModeOverride: SessionExecutionMode.standard,
            inFlight: InFlightTurnRef(
              convId: ConversationId(field0: conv2),
              turnId: const TurnId(field0: 'a_2_partial'),
              startedAtSecs: BigInt.from(1700000000),
            ),
          ),
        );
        await tabAStore.flushPendingWrites(rethrowLastError: true);

        // Zero trajectories written to `window.localStorage`!
        expect(browserStorage.read(storageKey), isEmpty);
        expect(opfsDisk.rawOpfsJson, isNotEmpty);
        expect(
          opfsDisk.observedRpcTypes,
          containsAll(<String>[
            WebGpuWorkerStoreCodec.rpcChatStoreLoad,
            WebGpuWorkerStoreCodec.rpcChatStoreUpsert,
            WebGpuWorkerStoreCodec.rpcChatStorePutSession,
          ]),
        );

        // Simulate browser reload into a brand-new store instance.
        final InMemoryWorkerRpcTransport reloadTransport =
            opfsDisk.createTransport();
        final WebGpuWorkerConversationStore reloadedStore =
            WebGpuWorkerConversationStore(
          <String, Object?>{},
          workerTransport: reloadTransport,
          browserStorage: browserStorage,
          browserStorageKey: storageKey,
        );
        addTearDown(() {
          reloadedStore.dispose();
          reloadTransport.dispose();
        });

        final List<ConversationSummary> listed = await reloadedStore.list(
          Page(offset: BigInt.zero, limit: BigInt.from(20)),
        );
        expect(listed, hasLength(2));
        expect(
          opfsDisk.observedRpcTypes,
          contains(WebGpuWorkerStoreCodec.rpcChatStoreLoad),
        );
        expect(
          opfsDisk.observedRpcTypes,
          isNot(contains(WebGpuWorkerStoreCodec.rpcChatStoreList)),
          reason:
              'Cold-boot list() reuses chat_store_load snapshot without a redundant chat_store_list RPC',
        );
        final List<ConversationSummary> refreshed = await reloadedStore.list(
          Page(offset: BigInt.zero, limit: BigInt.from(20)),
        );
        expect(refreshed, hasLength(2));
        expect(
          opfsDisk.observedRpcTypes,
          contains(WebGpuWorkerStoreCodec.rpcChatStoreList),
        );

        final ConversationSummary reloadedConv1 =
            await reloadedStore.get(conv1);
        expect(reloadedConv1.title, 'OPFS Trajectory & Tool Test');
        expect(reloadedConv1.activeBranch.field0, 'feature-opfs');
        expect(reloadedConv1.preset.field0, 'coder');

        final TrajectoryPage conv1Page =
            await reloadedStore.loadMessagesPage(conv1, limit: 20);
        expect(conv1Page.messages, hasLength(2));
        expect(conv1Page.messages[0].attachments.single.name, 'spec.md');
        final TrajectoryMessage reloadedAsst = conv1Page.messages[1];
        expect(reloadedAsst.executionStatus, TurnExecutionStatus.completed);
        expect(reloadedAsst.stats?.tokensGenerated, 8);
        expect(reloadedAsst.toolTimings.single.durationMs, BigInt.from(9));
        expect(
          reloadedAsst.content.whereType<ContentPart_ToolCall>().single.name,
          'calculator',
        );
        expect(
          reloadedAsst.content
              .whereType<ContentPart_ToolResult>()
              .single
              .output,
          '{"result":42}',
        );

        // In-flight streaming partial recovered as `TurnExecutionStatus.interrupted`.
        final TrajectoryMessage? recoveredPartial =
            await reloadedStore.loadMessageFullPayload(conv2, 'a_2_partial');
        expect(recoveredPartial, isNotNull);
        expect(
          recoveredPartial!.executionStatus,
          TurnExecutionStatus.interrupted,
        );
        expect(
          recoveredPartial.content.whereType<ContentPart_Text>().single.field0,
          'Partial streamed answer',
        );

        final SessionState? reloadedSession =
            await reloadedStore.getSessionState();
        expect(reloadedSession?.activeConversationId?.field0, conv1);
        expect(reloadedSession?.composerDraft, 'Follow-up stored in OPFS');
        expect(reloadedSession?.backlog, <String>['queued item 1']);
        expect(reloadedSession?.modelOverride, _kModelId);
        expect(reloadedSession?.inFlight, isNull);

        // Verify lazy `chat_store_get` when a peer tab discovers a new conversation.
        final String conv3 = await tabAStore.create('assistant');
        tabAStore.recordUserTurn(
          convId: conv3,
          promptText: 'Created on peer tab A',
          userMsgId: 'u_3',
          targetModel: _kModelId,
        );
        await tabAStore.flushPendingWrites(rethrowLastError: true);

        final TrajectoryPage peerFetched =
            await reloadedStore.loadMessagesPage(conv3, limit: 10);
        expect(
          opfsDisk.observedRpcTypes,
          contains(WebGpuWorkerStoreCodec.rpcChatStoreGet),
        );
        expect(peerFetched.messages, hasLength(1));
        expect(
          peerFetched.messages.single.content
              .whereType<ContentPart_Text>()
              .single
              .field0,
          'Created on peer tab A',
        );

        // Verify delete persists to OPFS across another reload.
        await reloadedStore.delete(conv2);
        expect(
          opfsDisk.observedRpcTypes,
          contains(WebGpuWorkerStoreCodec.rpcChatStoreDelete),
        );
        await expectLater(
          reloadedStore.get(conv2),
          throwsA(isA<ChatError>()),
        );

        final InMemoryWorkerRpcTransport postDeleteTransport =
            opfsDisk.createTransport();
        final WebGpuWorkerConversationStore postDeleteStore =
            WebGpuWorkerConversationStore(
          <String, Object?>{},
          workerTransport: postDeleteTransport,
          browserStorage: browserStorage,
          browserStorageKey: storageKey,
        );
        addTearDown(() {
          postDeleteStore.dispose();
          postDeleteTransport.dispose();
        });
        final List<ConversationSummary> remaining = await postDeleteStore.list(
          Page(offset: BigInt.zero, limit: BigInt.from(20)),
        );
        expect(
          remaining.map((ConversationSummary c) => c.id.field0).toSet(),
          equals(<String>{conv1, conv3}),
        );
      },
    );

    test(
      'migrates legacy localStorage conversations once into OpfsChatStore, '
      'retains localStorage if save fails, and logs malformed entries explicitly',
      () async {
        const BrowserConfigStorage browserStorage = BrowserConfigStorage();
        const String legacyKey = 'l181c_legacy_migration_test_v1';

        final Map<String, Object?> legacyPayload = <String, Object?>{
          'conversations': <Object?>[
            <String, Object?>{
              'id': 'conv_legacy_valid',
              'title': 'Migrated Legacy Chat',
              'created_at': 1710000100,
              'updated_at': 1710000200,
              'message_count': 2,
              'active_branch': 'main',
              'preset': 'assistant',
            },
            // Malformed summary (missing title and empty id).
            <String, Object?>{'id': '', 'created_at': 'not-a-number'},
          ],
          'trajectories': <String, Object?>{
            'conv_legacy_valid': <Object?>[
              WebGpuWorkerStoreCodec.encodeMessage(
                TrajectoryNodeBuilder.buildNode(
                  id: 'legacy_m1',
                  role: Role.user,
                  text: 'Hello from legacy localStorage',
                  model: _kModelId,
                ),
              ),
              // Malformed message node inside valid conversation.
              <String, Object?>{'id': 999, 'role': 'invalid_role'},
              WebGpuWorkerStoreCodec.encodeMessage(
                TrajectoryNodeBuilder.buildNode(
                  id: 'legacy_m2',
                  role: Role.assistant,
                  text: 'Recovered into OpfsChatStore!',
                  model: _kModelId,
                ),
              ),
            ],
            // Orphaned trajectory whose summary is absent.
            'conv_legacy_orphan': <Object?>[],
          },
          // Malformed session_state field.
          'session_state': 'corrupted-session-string',
        };
        browserStorage.write(legacyKey, jsonEncode(legacyPayload));

        final _SimulatedOpfsChatStoreDisk opfsDisk =
            _SimulatedOpfsChatStoreDisk()..failSaves = true;
        final List<String> firstAttemptWarnings = <String>[];
        final InMemoryWorkerRpcTransport failingTransport =
            opfsDisk.createTransport();
        final WebGpuWorkerConversationStore failedMigrationStore =
            WebGpuWorkerConversationStore(
          <String, Object?>{},
          workerTransport: failingTransport,
          browserStorage: browserStorage,
          browserStorageKey: legacyKey,
          onMigrationWarning: firstAttemptWarnings.add,
        );
        addTearDown(() {
          failedMigrationStore.dispose();
          failingTransport.dispose();
        });

        await failedMigrationStore.ensureHydrated();
        // Because `chat_store_save` failed, legacy localStorage MUST NOT be erased!
        expect(browserStorage.read(legacyKey), isNotEmpty);
        expect(opfsDisk.rawOpfsJson, isEmpty);

        // Now allow OPFS saves and verify one-time migration completes cleanly.
        opfsDisk.failSaves = false;
        final List<String> migrationWarnings = <String>[];
        final InMemoryWorkerRpcTransport okTransport =
            opfsDisk.createTransport();
        final WebGpuWorkerConversationStore migratedStore =
            WebGpuWorkerConversationStore(
          <String, Object?>{},
          workerTransport: okTransport,
          browserStorage: browserStorage,
          browserStorageKey: legacyKey,
          onMigrationWarning: migrationWarnings.add,
        );
        addTearDown(() {
          migratedStore.dispose();
          okTransport.dispose();
        });

        final List<ConversationSummary> convs = await migratedStore.list(
          Page(offset: BigInt.zero, limit: BigInt.from(10)),
        );
        expect(convs, hasLength(1));
        expect(convs.single.id.field0, 'conv_legacy_valid');
        expect(convs.single.title, 'Migrated Legacy Chat');

        final TrajectoryPage msgs = await migratedStore.loadMessagesPage(
          'conv_legacy_valid',
          limit: 10,
        );
        expect(msgs.messages, hasLength(2));
        expect(msgs.messages[0].id.field0, 'legacy_m1');
        expect(msgs.messages[1].id.field0, 'legacy_m2');

        // Legacy `localStorage` entry cleared after OPFS save succeeded!
        expect(browserStorage.read(legacyKey), isEmpty);
        expect(opfsDisk.rawOpfsJson, contains('conv_legacy_valid'));

        // Every malformed item produced an explicit diagnostic warning.
        expect(
          migrationWarnings.any(
            (String w) =>
                w.contains('malformed legacy conversation summary') &&
                w.contains('conversations[1]'),
          ),
          isTrue,
          reason: 'Warnings: $migrationWarnings',
        );
        expect(
          migrationWarnings.any(
            (String w) =>
                w.contains('Skipping malformed message conv_legacy_valid[1]'),
          ),
          isTrue,
          reason: 'Warnings: $migrationWarnings',
        );
        expect(
          migrationWarnings.any(
            (String w) =>
                w.contains('orphaned legacy trajectory') &&
                w.contains('conv_legacy_orphan'),
          ),
          isTrue,
          reason: 'Warnings: $migrationWarnings',
        );
        expect(
          migrationWarnings.any(
            (String w) => w.contains('Skipping malformed session_state'),
          ),
          isTrue,
          reason: 'Warnings: $migrationWarnings',
        );

        // Reload again: migration must NOT re-run `chat_store_save`, and data stays in OPFS.
        opfsDisk.observedRpcTypes.clear();
        final InMemoryWorkerRpcTransport secondReloadTransport =
            opfsDisk.createTransport();
        final WebGpuWorkerConversationStore secondReloadStore =
            WebGpuWorkerConversationStore(
          <String, Object?>{},
          workerTransport: secondReloadTransport,
          browserStorage: browserStorage,
          browserStorageKey: legacyKey,
        );
        addTearDown(() {
          secondReloadStore.dispose();
          secondReloadTransport.dispose();
        });
        final List<ConversationSummary> afterSecondReload =
            await secondReloadStore.list(
          Page(offset: BigInt.zero, limit: BigInt.from(10)),
        );
        expect(afterSecondReload, hasLength(1));
        expect(
          opfsDisk.observedRpcTypes,
          isNot(contains(WebGpuWorkerStoreCodec.rpcChatStoreSave)),
        );
      },
    );

    test(
      'quarantines corrupt non-JSON legacy localStorage payload with warning',
      () async {
        const BrowserConfigStorage browserStorage = BrowserConfigStorage();
        const String corruptKey = 'l181c_corrupt_root_legacy_v1';
        const String rawCorrupt = '{not valid json!!!';
        browserStorage.write(corruptKey, rawCorrupt);

        final _SimulatedOpfsChatStoreDisk opfsDisk =
            _SimulatedOpfsChatStoreDisk();
        final List<String> warnings = <String>[];
        final InMemoryWorkerRpcTransport transport = opfsDisk.createTransport();
        final WebGpuWorkerConversationStore store =
            WebGpuWorkerConversationStore(
          <String, Object?>{},
          workerTransport: transport,
          browserStorage: browserStorage,
          browserStorageKey: corruptKey,
          onMigrationWarning: warnings.add,
        );
        addTearDown(() {
          store.dispose();
          transport.dispose();
        });

        final List<ConversationSummary> convs = await store.list(
          Page(offset: BigInt.zero, limit: BigInt.from(10)),
        );
        expect(convs, isEmpty);
        expect(browserStorage.read(corruptKey), isEmpty);
        expect(browserStorage.read('$corruptKey.corrupt'), rawCorrupt);
        expect(
          warnings.any(
            (String w) =>
                w.contains('Failed to decode snapshot from $corruptKey'),
          ),
          isTrue,
        );
      },
    );

    test(
      'WebGpuWorkerBackendService(enableOpfsChatStore: true) routes turns to '
      'OpfsChatStore, preserves getCapabilities health, and survives reload',
      () async {
        final _SimulatedOpfsChatStoreDisk opfsDisk =
            _SimulatedOpfsChatStoreDisk();
        const BrowserConfigStorage browserStorage = BrowserConfigStorage();
        const String key = 'l181c_backend_service_opfs_v1';
        browserStorage.write(key, '');

        final InMemoryWorkerRpcTransport transport1 =
            opfsDisk.createTransport(supportEngine: true);
        final WebGpuWorkerBackendService service1 = WebGpuWorkerBackendService(
          transport: transport1,
          storage: <String, Object?>{},
          defaultModelId: _kModelId,
          enableOpfsChatStore: true,
          legacyBrowserStorage: browserStorage,
          legacyBrowserStorageKey: key,
        );
        addTearDown(() {
          service1.dispose();
          transport1.dispose();
        });

        final String convId = await service1.createConversation('assistant');
        final List<TurnEvent> turnEvents = await service1
            .send(
              convId,
              const UserInput(
                text: 'Verify backend OPFS chat store wiring',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();
        expect(
          turnEvents.whereType<TextDelta>().map((TextDelta d) => d.text).join(),
          'Persisted in OPFS via OpfsChatStore.',
        );
        await service1.renameConversation(convId, 'Verified OPFS Session');
        await service1.flushConversationStore(rethrowLastError: true);

        // Overlay `chat_store_*` frames must never poison `WebGpuCapabilityGate`.
        await service1.probeCapabilities();
        final BackendCaps caps = await service1.getCapabilities();
        expect(caps.executionPath, ExecutionPath.webGpu);
        expect(browserStorage.read(key), isEmpty);

        // Reload into a brand-new `WebGpuWorkerBackendService` with empty storage.
        final InMemoryWorkerRpcTransport transport2 =
            opfsDisk.createTransport(supportEngine: true);
        final WebGpuWorkerBackendService service2 = WebGpuWorkerBackendService(
          transport: transport2,
          storage: <String, Object?>{},
          defaultModelId: _kModelId,
          enableOpfsChatStore: true,
          legacyBrowserStorage: browserStorage,
          legacyBrowserStorageKey: key,
        );
        addTearDown(() {
          service2.dispose();
          transport2.dispose();
        });

        final List<ConversationSummary> reloaded =
            await service2.listConversations(
          Page(offset: BigInt.zero, limit: BigInt.from(10)),
        );
        expect(reloaded, hasLength(1));
        expect(reloaded.single.id.field0, convId);
        expect(reloaded.single.title, 'Verified OPFS Session');

        final TrajectoryPage reloadedMsgs =
            await service2.loadMessagesPage(convId, limit: 20);
        expect(reloadedMsgs.messages, hasLength(2));
        expect(
          reloadedMsgs.messages[1].content
              .whereType<ContentPart_Text>()
              .single
              .field0,
          'Persisted in OPFS via OpfsChatStore.',
        );

        await service2.deleteConversation(convId);
        expect(
          await service2.listConversations(
            Page(offset: BigInt.zero, limit: BigInt.from(10)),
          ),
          isEmpty,
        );
      },
    );

    test(
      'executeSlashCommandOnBackend hydrates cold OpfsChatStore before /undo '
      'and /clear so stale messages never resurrect and flushes on completion',
      () async {
        final _SimulatedOpfsChatStoreDisk opfsDisk =
            _SimulatedOpfsChatStoreDisk();
        const BrowserConfigStorage browserStorage = BrowserConfigStorage();
        const String key = 'l181c_cold_slash_undo_clear_v1';
        browserStorage.write(key, '');

        final Future<SlashCommandOutcome> Function(String, String)? prevEval =
            BackendServiceSlashAndRuntimeCatalog
                .ffiSlashCommandEvaluatorOverride;
        BackendServiceSlashAndRuntimeCatalog.ffiSlashCommandEvaluatorOverride =
            (String convId, String cmd) async => switch (cmd.trim()) {
                  '/clear' => const SlashCommandOutcome.clear(),
                  '/undo' => const SlashCommandOutcome.undone(messageCount: 0),
                  _ => throw StateError('Unexpected slash command: $cmd'),
                };
        addTearDown(() {
          BackendServiceSlashAndRuntimeCatalog
              .ffiSlashCommandEvaluatorOverride = prevEval;
        });

        WebGpuWorkerBackendService newColdService(
          InMemoryWorkerRpcTransport transport,
        ) =>
            WebGpuWorkerBackendService(
              transport: transport,
              storage: <String, Object?>{},
              defaultModelId: _kModelId,
              enableOpfsChatStore: true,
              legacyBrowserStorage: browserStorage,
              legacyBrowserStorageKey: key,
            );

        UserInput prompt(String text) => UserInput(
              text: text,
              attachments: const <AttachmentRef>[],
              lineComments: const <LineCommentAnchor>[],
              inputProvenance: InputProvenance.typed,
            );

        // 1. Seed primary conversation (2 full turns = 4 nodes) and sibling
        //    conversation (1 full turn = 2 nodes); send() flushes automatically.
        final InMemoryWorkerRpcTransport t1 =
            opfsDisk.createTransport(supportEngine: true);
        final WebGpuWorkerBackendService s1 = newColdService(t1);
        final String primaryConv = await s1.createConversation('assistant');
        await s1.send(primaryConv, prompt('First prompt kept')).drain<void>();
        await s1
            .send(primaryConv, prompt('Second prompt undone'))
            .drain<void>();
        final String siblingConv = await s1.createConversation('coder');
        await s1
            .send(siblingConv, prompt('Sibling must survive'))
            .drain<void>();
        s1.dispose();
        t1.dispose();

        // 2. Cold unhydrated reload -> execute `/undo` directly without calling
        //    listConversations / loadMessagesPage / ensureHydrated first.
        opfsDisk.observedRpcTypes.clear();
        final InMemoryWorkerRpcTransport t2 =
            opfsDisk.createTransport(supportEngine: true);
        final WebGpuWorkerBackendService s2 = newColdService(t2);
        addTearDown(() {
          s2.dispose();
          t2.dispose();
        });
        await s2.executeSlashCommand(primaryConv, '/undo');
        expect(
          opfsDisk.observedRpcTypes.first,
          WebGpuWorkerStoreCodec.rpcChatStoreLoad,
          reason:
              '/undo on a cold store must hydrate from OPFS before mutating',
        );

        // 3. Reload into a third cold instance: primary has strictly turn 1
        //    (2 messages, turn 2 never resurrected) and sibling retains 2;
        //    then execute `/clear` directly on another cold instance!
        final InMemoryWorkerRpcTransport t3 =
            opfsDisk.createTransport(supportEngine: true);
        final WebGpuWorkerBackendService s3 = newColdService(t3);
        addTearDown(() {
          s3.dispose();
          t3.dispose();
        });
        final TrajectoryPage afterUndo =
            await s3.loadMessagesPage(primaryConv, limit: 20);
        expect(afterUndo.messages, hasLength(2));
        expect(
          afterUndo.messages.first.content
              .whereType<ContentPart_Text>()
              .single
              .field0,
          'First prompt kept',
        );

        opfsDisk.observedRpcTypes.clear();
        final InMemoryWorkerRpcTransport t4 =
            opfsDisk.createTransport(supportEngine: true);
        final WebGpuWorkerBackendService s4 = newColdService(t4);
        addTearDown(() {
          s4.dispose();
          t4.dispose();
        });
        await s4.executeSlashCommand(primaryConv, '/clear');
        expect(
          opfsDisk.observedRpcTypes.first,
          WebGpuWorkerStoreCodec.rpcChatStoreLoad,
          reason:
              '/clear on a cold store must hydrate from OPFS before clearing',
        );

        // 4. Reload into a fifth cold instance: primary conversation stays
        //    completely empty (0 messages, zero stale resurrection) while
        //    sibling conversation still has both persisted messages.
        final InMemoryWorkerRpcTransport t5 =
            opfsDisk.createTransport(supportEngine: true);
        final WebGpuWorkerBackendService s5 = newColdService(t5);
        addTearDown(() {
          s5.dispose();
          t5.dispose();
        });
        final TrajectoryPage afterClear =
            await s5.loadMessagesPage(primaryConv, limit: 20);
        expect(afterClear.messages, isEmpty);
        expect(
          (await s5.getConversation(primaryConv)).messageCount,
          BigInt.zero,
        );
        final TrajectoryPage siblingAfterClear =
            await s5.loadMessagesPage(siblingConv, limit: 20);
        expect(siblingAfterClear.messages, hasLength(2));
        expect(
          siblingAfterClear.messages.first.content
              .whereType<ContentPart_Text>()
              .single
              .field0,
          'Sibling must survive',
        );
      },
    );
  });
}

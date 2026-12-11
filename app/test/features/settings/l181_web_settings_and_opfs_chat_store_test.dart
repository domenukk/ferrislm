import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/tts_models.dart'
    show TtsResponseMode;
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme_mode.dart';
import 'package:ferrislm_app/src/features/settings/data/autoresume_policy.dart';
import 'package:ferrislm_app/src/features/settings/data/browser_config_storage.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/models/agent_config.dart';
import 'package:ferrislm_app/src/features/settings/models/mcp_server_ui_model.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_category.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_test/flutter_test.dart';

final class _DeterministicWebCryptoDelegate
    implements WebSessionCryptoDelegate {
  const _DeterministicWebCryptoDelegate();

  @override
  Future<Uint8List> encryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required String plaintext,
  }) async {
    final List<int> payload = utf8.encode('$wireKey\u0000$plaintext');
    return Uint8List.fromList(<int>[
      for (int i = 0; i < payload.length; i++)
        payload[i] ^ masterKey[i % masterKey.length],
    ]);
  }

  @override
  Future<String> decryptSecret({
    required Uint8List masterKey,
    required String wireKey,
    required Uint8List envelope,
  }) async {
    final List<int> decoded = <int>[
      for (int i = 0; i < envelope.length; i++)
        envelope[i] ^ masterKey[i % masterKey.length],
    ];
    final String joined = utf8.decode(decoded);
    final String prefix = '$wireKey\u0000';
    if (!joined.startsWith(prefix)) {
      throw StateError('AAD mismatch for $wireKey');
    }
    return joined.substring(prefix.length);
  }
}

/// Simulated `flm-web` `OpfsChatStore` Web Worker honoring `load_chat_store_snapshot`,
/// `save_chat_store_snapshot`, `upsert_conversation`, and `delete_conversation`.
final class _SimulatedOpfsChatStoreTransport implements WebWorkerRpcTransport {
  final StreamController<Map<String, dynamic>> _responses =
      StreamController<Map<String, dynamic>>.broadcast();
  final List<String> recordedControlOps = <String>[];
  Map<String, dynamic> persistedOpfsDoc = <String, dynamic>{
    'schema_version': 1,
    'session': <String, dynamic>{},
    'conversations': <String, dynamic>{},
  };

  @override
  Stream<Map<String, dynamic>> get responses => _responses.stream;

  @override
  Future<void> sendRequestJson(Map<String, dynamic> request) async {
    final String? op = request['control_op'] as String?;
    if (op == null) return;
    recordedControlOps.add(op);
    final int reqId = (request['request_id'] as num?)?.toInt() ?? 0;
    final Map<String, dynamic> convs = Map<String, dynamic>.from(
      (persistedOpfsDoc['conversations'] as Map?) ?? const <String, dynamic>{},
    );
    switch (op) {
      case OpfsChatStoreWire.opLoadSnapshot:
        if (request['recover_in_flight'] == true) {
          for (final String cid in convs.keys.toList()) {
            final Map<String, dynamic> conv =
                Map<String, dynamic>.from(convs[cid] as Map);
            final List<dynamic> nodes = List<dynamic>.from(
                (conv['nodes'] as List?) ?? const <dynamic>[]);
            for (int i = 0; i < nodes.length; i++) {
              final Map<String, dynamic> n =
                  Map<String, dynamic>.from(nodes[i] as Map);
              if (n['status'] == 'in_progress' || n['status'] == 'paused') {
                n['status'] = 'interrupted';
              }
              nodes[i] = n;
            }
            conv['nodes'] = nodes;
            convs[cid] = conv;
          }
          persistedOpfsDoc['conversations'] = convs;
        }
      case OpfsChatStoreWire.opSaveSnapshot:
        persistedOpfsDoc = jsonDecode(
          jsonEncode(request['snapshot']),
        ) as Map<String, dynamic>;
      case OpfsChatStoreWire.opUpsertConversation:
        final Map<String, dynamic> conv = jsonDecode(
          jsonEncode(request['conversation']),
        ) as Map<String, dynamic>;
        convs[conv['id'] as String] = conv;
        persistedOpfsDoc['conversations'] = convs;
        if (request['session'] is Map) {
          persistedOpfsDoc['session'] = jsonDecode(
            jsonEncode(request['session']),
          ) as Map<String, dynamic>;
        }
      case OpfsChatStoreWire.opDeleteConversation:
        convs.remove(request['conversation_id']);
        persistedOpfsDoc['conversations'] = convs;
    }
    scheduleMicrotask(() {
      if (!_responses.isClosed) {
        _responses.add(<String, dynamic>{
          'type': OpfsChatStoreWire.respSnapshotReady,
          'request_id': reqId,
          'snapshot': jsonDecode(
            jsonEncode(persistedOpfsDoc),
          ) as Map<String, dynamic>,
        });
      }
    });
  }

  @override
  void dispose() {
    unawaited(_responses.close());
  }
}

void main() {
  group('L181.D Full Web Settings Reload & Volatile Token Hygiene', () {
    const BrowserConfigStorage storage = BrowserConfigStorage();

    setUp(() {
      storage.delete('flm_browser_config_v1');
      storage.delete(WebGpuWorkerStoreCodec.webGpuStoreStorageKey);
    });

    test(
      'BrowserSettingsConfigGateway preserves full tomlText and every settings card across reload',
      () async {
        final BrowserSettingsConfigGateway writer =
            BrowserSettingsConfigGateway(storage: storage);
        addTearDown(writer.dispose);

        await writer.apply(const ThemeModePatch(AppThemeMode.dark));
        await writer.apply(const OnboardingCompletedPatch(true));
        await writer.apply(
          const SettingsLastCategoryPatch(SettingsCategory.modelsAndBackend),
        );
        await writer.apply(
          const AutoresumePatch(AutoresumePolicy.off),
        );
        await writer.apply(
          const TtsResponseModePatch(TtsResponseMode.alwaysEnabled),
        );
        await writer.apply(const LocalMaxContextPatch(32768));
        await writer.apply(const SamplingTemperaturePatch(0.35));
        await writer.apply(const SamplingTopPPatch(0.82));
        await writer.apply(const SamplingMaxOutputTokensPatch(4096));
        await writer.apply(const SamplingSeedPatch(42));
        await writer.apply(const ActivePresetPatch('rust_ace'));
        await writer.apply(
          const AllowedModelsPatch(<String>['qwen3.5-4b', 'edge0-8b']),
        );
        await writer.apply(const AllowAgentConfigEditPatch(false));
        await writer.apply(
          const ToolEnabledPatch(tool: 'web_fetch', enabled: false),
        );
        await writer.apply(
          const ImportMcpJsonPatch(
            '{"mcpServers":{"fs":{"command":"mcp-fs","args":["--ro"]}}}',
          ),
        );
        await writer.apply(
          const McpServerEnabledPatch(serverId: 'fs', enabled: false),
        );
        await writer.apply(
          const McpServerExposureScopePatch(
            McpServerExposureScopeUi.unixSocketOnly,
          ),
        );
        await writer.apply(const McpServerAuthTokenPatch('mcp-tok-xyz'));
        await writer.apply(const ShellUseInternalShellPatch(true));
        await writer.apply(
          const ShellCommandPatternsPatch(<String>['cargo *', 'git status']),
        );
        await writer.apply(
          const PolicyClassDecisionPatch(
            className: 'write_workspace',
            decision: PolicyDecisionOption.approve,
          ),
        );
        await writer.apply(
          const PolicyToolOverridePatch(
            tool: 'bash',
            decision: PolicyDecisionOption.deny,
          ),
        );
        await writer.apply(
          const PolicyAllowlistFilesPatch(<String>['/workspace/README.md']),
        );
        await writer.apply(
          const PolicyAllowlistDirectoriesPatch(<String>['/workspace/src']),
        );
        await writer.apply(const SandboxAllowLanPatch(true));
        await writer.apply(
          const SandboxLimitsPatch(
            maxToolMemoryMb: 1024,
            maxPythonSuspensions: 64,
            maxTraversalEntries: 2500,
          ),
        );
        await writer.apply(
          const TrajectoryMaintenancePatch(
            TrajectoryMaintenanceConfig(
              compressionMode: TrajectoryCompressionMode.off,
              compressAfterDays: 7,
              retentionDays: 45,
              maxRetainedConversations: 250,
              artifactCleanupPolicy: ArtifactCleanupPolicy.keepAll,
              artifactRetentionDays: 60,
              maxArtifactVersions: 12,
              preserveBookmarkedConversations: true,
              pruneUnreferencedAttachments: false,
              maintenanceBatchSize: 25,
            ),
          ),
        );
        await writer.apply(
          const PythonToolsSandboxPatch(
            PythonToolsSandboxConfig(
              pythonEnableRequests: true,
              pythonEnableVfs: false,
              pythonEnabledTools: <String, bool>{'calculator': true},
              toolTimeoutSecs: 240,
            ),
          ),
        );

        // Tier, scheduling, MoE, agent tunables, notifications, keybindings, CPU, Hub, speculative patches!
        await writer.applyPatch(
          const SchedulingLimitsPatch(
            quantumTokens: 16,
            interactiveWeight: 8,
            backgroundWeight: 3,
            bulkWeight: 1,
            maxConcurrentRuns: 4,
          ),
        );
        await writer.applyPatch(
          const EngineMoePatch(
            minK: 2,
            maxK: 6,
            topPExperts: 0.88,
            localityBiasDelta: 0.15,
            maxColdExpertsPerLayer: 3,
            singletonMissWeightFloor: 0.04,
          ),
        );
        await writer.applyPatch(
          const AgentTunablesPatch(
            maxTurnSteps: 48,
            toolTimeoutSecs: 180,
            asyncUpgradeThresholdMs: 7500,
          ),
        );
        await writer.applyPatch(
          const NotificationSettingsPatch(
            systemNotifications: true,
            sound: true,
            attentionBanner: false,
          ),
        );
        await writer.applyPatch(
          const KeybindingsConfigPatch(
            vimMode: true,
            leaderKey: 'ctrl+k',
          ),
        );
        await writer.applyPatch(
          CpuExecutionConfigPatch(
            threads: 8,
            threadsBatch: 12,
            repack: false,
            pollUs: 25,
          ),
        );
        await writer.applyPatch(
          const HubSettingsPatch(
            endpoint: 'https://hf-mirror.example.com',
            maxParallelFiles: 6,
          ),
        );
        await writer.applyPatch(
          SpeculativeDecodingPatch(
            mode: SpeculativeModeUi.draftModel,
            draftModel: 'qwen3.5-0.8b',
            draftMax: 6,
            draftMin: 2,
            draftPMin: 0.65,
          ),
        );
        await writer.applyPatch(
          SettingsTierPatch.modelTierSlotActive('small', 'qwen3.5-4b'),
        );
        await writer.applyPatch(
          SettingsTierPatch.subagentRoleTier('researcher', 'small'),
        );

        // Simulate full browser reload with a brand-new gateway instance.
        final BrowserSettingsConfigGateway reloaded =
            BrowserSettingsConfigGateway(storage: storage);
        addTearDown(reloaded.dispose);
        final frb_config.ConfigOverviewDto snap = await reloaded.snapshot();

        expect(snap.themeMode, equals(AppThemeMode.dark.wireName));
        expect(snap.onboardingCompleted, isTrue);
        expect(snap.settingsLastCategory, equals('modelsAndBackend'));
        expect(snap.autoresumePolicy, equals(AutoresumePolicy.off.wireName));
        expect(
          snap.ttsResponseMode,
          equals(TtsResponseMode.alwaysEnabled.tomlValue),
        );
        expect(snap.maxContextLength, equals(32768));
        expect(snap.temperature, closeTo(0.35, 1e-6));
        expect(snap.topP, closeTo(0.82, 1e-6));
        expect(snap.maxOutputTokens, equals(4096));
        expect(snap.seed, equals(BigInt.from(42)));
        expect(snap.activePreset, equals('rust_ace'));
        expect(snap.allowedModels, equals(<String>['qwen3.5-4b', 'edge0-8b']));
        expect(snap.allowAgentConfigEdit, isFalse);
        expect(
          snap.mcpServers
              .firstWhere(
                  (frb_config.ConfigMcpServerEntryDto s) => s.id == 'fs')
              .enabled,
          isFalse,
        );
        expect(snap.shell.useInternalShell, isTrue);
        expect(snap.shell.allowedCommands,
            equals(<String>['cargo *', 'git status']));
        expect(snap.policy.allowlistFiles,
            equals(<String>['/workspace/README.md']));
        expect(snap.policy.allowlistDirectories,
            equals(<String>['/workspace/src']));
        expect(
          snap.policy.classDecisions.any(
            (frb_config.ConfigPolicyDecisionEntryDto e) =>
                e.key == 'write_workspace' && e.decision == 'approve',
          ),
          isTrue,
        );
        expect(
          snap.policy.toolOverrides.any(
            (frb_config.ConfigPolicyDecisionEntryDto e) =>
                e.key == 'bash' && e.decision == 'deny',
          ),
          isTrue,
        );
        expect(snap.sandbox.allowLan, isTrue);
        expect(snap.sandbox.maxToolMemoryMb, equals(BigInt.from(1024)));
        expect(snap.sandbox.maxPythonSuspensions, equals(BigInt.from(64)));
        expect(snap.sandbox.maxTraversalEntries, equals(BigInt.from(2500)));
        expect(snap.trajectoryMaintenance.compressAfterDays, equals(7));
        expect(snap.trajectoryMaintenance.retentionDays, equals(45));
        expect(
            snap.trajectoryMaintenance.maxRetainedConversations, equals(250));
        expect(
            snap.trajectoryMaintenance.pruneUnreferencedAttachments, isFalse);
        expect(snap.pythonSandbox.pythonEnableRequests, isTrue);
        expect(snap.pythonSandbox.pythonEnableVfs, isFalse);
        expect(snap.scheduling.quantumTokens, equals(BigInt.from(16)));
        expect(snap.scheduling.interactiveWeight, equals(8));
        expect(snap.scheduling.maxConcurrentRuns, equals(BigInt.from(4)));
        expect(snap.engineMoe.minK, equals(BigInt.from(2)));
        expect(snap.engineMoe.maxK, equals(BigInt.from(6)));
        expect(snap.engineMoe.topPExperts, closeTo(0.88, 1e-6));
        expect(snap.agentTunables.maxTurnSteps, equals(BigInt.from(48)));
        expect(snap.agentTunables.toolTimeoutSecs, equals(BigInt.from(180)));
        expect(
          snap.agentTunables.asyncUpgradeThresholdMs,
          equals(BigInt.from(7500)),
        );

        // Verify TOML-backed cards survived reload intact!
        final projected = TomlConfigMutator.projectOverviewDto(snap);
        expect(
          projected.scope,
          equals(McpServerExposureScopeUi.unixSocketOnly),
        );
        expect(projected.token, equals('mcp-tok-xyz'));
        final notifDto = ConfigNotificationDto.fromTomlText(snap.tomlText);
        expect(notifDto.systemNotifications, isTrue);
        expect(notifDto.sound, isTrue);
        expect(notifDto.attentionBanner, isFalse);
        final kbDto = ConfigKeybindingsDto.fromTomlText(snap.tomlText);
        expect(kbDto.vimMode, isTrue);
        expect(kbDto.leaderKey, equals('ctrl+k'));
        final hubDto = ConfigHubSectionDto.fromTomlText(snap.tomlText);
        expect(hubDto.endpoint, equals('https://hf-mirror.example.com'));
        expect(hubDto.maxParallelFiles, equals(6));
        expect(snap.tomlText, contains('threads = 8'));
        expect(snap.tomlText, contains('threads_batch = 12'));
        expect(snap.tomlText, contains('repack = false'));
        expect(snap.tomlText, contains('draft_model = "qwen3.5-0.8b"'));
        expect(snap.tomlText, contains('draft_max = 6'));
      },
    );

    test(
      'Fresh browser reload with empty volatileBrowserSession never misreports stale hasApiKey: true',
      () async {
        final KeystoreSecureTokenStorage session1Tokens =
            KeystoreSecureTokenStorage(
          isWebRuntimeOverride: true,
          testWebCryptoDelegate: const _DeterministicWebCryptoDelegate(),
        );
        expect(
          session1Tokens.securityMode,
          equals(StorageSecurityMode.volatileBrowserSession),
        );
        await session1Tokens.writeRemoteModelApiKey(
          'openai/gpt-4o',
          'sk-session-secret',
        );

        final BrowserSettingsConfigGateway session1Gateway =
            BrowserSettingsConfigGateway(
          storage: storage,
          tokenStorage: session1Tokens,
        );
        addTearDown(session1Gateway.dispose);
        final frb_config.ConfigOverviewDto liveSnap =
            await session1Gateway.applyPatch(
          SettingsTierPatch.upsertRemoteModel(
            const frb_config.ConfigRemoteModelEntryDto(
              id: 'openai/gpt-4o',
              displayName: 'GPT-4o',
              preset: 'openai',
              endpointUrl: 'https://api.openai.com/v1',
              remoteModelId: 'gpt-4o',
              hasApiKey: true,
              candidateTiers: <String>['large_cloud'],
              useCaseTags: <String>[],
            ),
          ),
        );
        expect(liveSnap.remoteModels.single.hasApiKey, isTrue);

        // Simulate browser F5 reload: fresh volatileBrowserSession has NO stored keys.
        final KeystoreSecureTokenStorage reloadedTokens =
            KeystoreSecureTokenStorage(
          isWebRuntimeOverride: true,
          testWebCryptoDelegate: const _DeterministicWebCryptoDelegate(),
        );
        final BrowserSettingsConfigGateway reloadedGateway =
            BrowserSettingsConfigGateway(
          storage: storage,
          tokenStorage: reloadedTokens,
        );
        addTearDown(reloadedGateway.dispose);
        final frb_config.ConfigOverviewDto afterReload =
            await reloadedGateway.snapshot();
        expect(afterReload.remoteModels.single.id, equals('openai/gpt-4o'));
        expect(afterReload.remoteModels.single.hasApiKey, isFalse);

        // Even if legacy localStorage explicitly wrote `"hasApiKey": true`, reconcile clears it!
        final Map<String, dynamic> staleJson = jsonDecode(
          storage.read('flm_browser_config_v1')!,
        ) as Map<String, dynamic>;
        ((staleJson['remoteModels'] as List<dynamic>).single
            as Map<String, dynamic>)['hasApiKey'] = true;
        storage.write('flm_browser_config_v1', jsonEncode(staleJson));

        final BrowserSettingsConfigGateway staleReloadGateway =
            BrowserSettingsConfigGateway(
          storage: storage,
          tokenStorage: reloadedTokens,
        );
        addTearDown(staleReloadGateway.dispose);
        expect(
          (await staleReloadGateway.snapshot()).remoteModels.single.hasApiKey,
          isFalse,
        );
      },
    );

    test(
      'WebGpuWorkerBackendService persists & recovers trajectories via OpfsChatStore and purges localStorage dump',
      () async {
        // Seed legacy localStorage trajectory dump to verify automatic OPFS migration + cleanup.
        WebGpuWorkerStoreCodec.saveStoreSnapshot(
          storage: storage,
          storageKey: WebGpuWorkerStoreCodec.webGpuStoreStorageKey,
          conversations: <ConversationSummary>[
            ConversationSummary(
              id: const ConversationId(field0: 'conv_legacy'),
              title: 'Migrated Chat',
              createdAt: BigInt.from(1700000000),
              updatedAt: BigInt.from(1700000010),
              messageCount: BigInt.from(1),
              activeBranch: const BranchId(field0: 'main'),
              preset: const PresetId(field0: 'assistant'),
            ),
          ],
          trajectories: <String, List<MessageNodeDto>>{
            'conv_legacy': <MessageNodeDto>[
              MessageNodeDto(
                id: const MessageId(field0: 'm_stream'),
                role: Role.assistant,
                content: const <ContentPart>[
                  ContentPart.text('Partial streaming turn'),
                ],
                createdAtSecs: BigInt.from(1700000005),
                executionStatus: TurnExecutionStatus.streaming,
                attachments: const <AttachmentRef>[],
                siblingBranches: const <BranchId>[],
                activeSiblingIndex: BigInt.zero,
                effectiveTokens: 4,
                toolTimings: const <ToolCallTiming>[],
              ),
            ],
          },
          sessionState: const SessionState(
            activeConversationId: ConversationId(field0: 'conv_legacy'),
            composerDraft: 'unsent draft',
            backlog: <String>[],
          ),
        );
        expect(
          storage.read(WebGpuWorkerStoreCodec.webGpuStoreStorageKey),
          isNotNull,
        );

        final _SimulatedOpfsChatStoreTransport sharedOpfsWorker =
            _SimulatedOpfsChatStoreTransport();
        addTearDown(sharedOpfsWorker.dispose);

        final WebGpuWorkerBackendService tab1 = WebGpuWorkerBackendService(
          transport: sharedOpfsWorker,
          storage: <String, Object?>{},
          browserStorage: storage,
          enableOpfsChatStore: true,
        );
        addTearDown(tab1.dispose);
        await Future<void>.delayed(const Duration(milliseconds: 20));

        // Legacy dump was migrated to OpfsChatStore and deleted from 5 MiB localStorage!
        expect(
          storage.read(WebGpuWorkerStoreCodec.webGpuStoreStorageKey),
          isNull,
        );
        final String newConvId = await tab1.createConversation('assistant');
        await Future<void>.delayed(const Duration(milliseconds: 20));
        expect(
          storage.read(WebGpuWorkerStoreCodec.webGpuStoreStorageKey),
          isNull,
        );

        // Simulate page reload with empty RAM and empty localStorage, reading solely from OpfsChatStore.
        final WebGpuWorkerBackendService tab2 = WebGpuWorkerBackendService(
          transport: sharedOpfsWorker,
          storage: <String, Object?>{},
          browserStorage: storage,
          enableOpfsChatStore: true,
        );
        addTearDown(tab2.dispose);
        final List<ConversationSummary> restored = await tab2.listConversations(
          Page(offset: BigInt.zero, limit: BigInt.from(20)),
        );
        expect(
          restored.map((ConversationSummary c) => c.id.field0).toSet(),
          containsAll(<String>{'conv_legacy', newConvId}),
        );
        final TrajectoryPage page =
            await tab2.loadMessagesPage('conv_legacy', limit: 20);
        expect(
          page.messages.single.executionStatus,
          equals(TurnExecutionStatus.interrupted),
        );
        final SessionState? restoredSession = await tab2.getSessionState();
        expect(restoredSession?.composerDraft, equals('unsent draft'));

        await tab2.deleteConversation(newConvId);
        await Future<void>.delayed(const Duration(milliseconds: 20));
        expect(
          sharedOpfsWorker.recordedControlOps,
          contains(OpfsChatStoreWire.opDeleteConversation),
        );
      },
    );
  });
}

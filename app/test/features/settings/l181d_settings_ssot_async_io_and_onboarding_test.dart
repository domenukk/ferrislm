// FLM_VERIFICATION_LEVEL: V5
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge.dart';
import 'package:ferrislm_app/src/core/services/attachment_store_io.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart'
    as ffi_bridge;
import 'package:ferrislm_app/src/core/services/tts_service.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/theme/app_theme_mode.dart';
import 'package:ferrislm_app/src/core/utils/formatting_utils.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage_io.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_models.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_training_studio_sheet.dart';
import 'package:ferrislm_app/src/features/model/presentation/onboarding_wizard_modal.dart';
import 'package:ferrislm_app/src/features/model/providers/hf_browser_download_notifier.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/autoresume_policy.dart';
import 'package:ferrislm_app/src/features/settings/data/browser_config_storage.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/data/storage_retention_config_dto.dart';
import 'package:ferrislm_app/src/features/settings/models/agent_config.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_state.dart';
import 'package:ferrislm_app/src/features/settings/presentation/backend_picker.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;

void main() {
  group(
    'L181.D — Settings Rust SSOT, Web OpfsConfigStore, Fail-Loud FFI & Async I/O',
    () {
      test(
        '1. Zero patchAutoresume smuggling, zero RegExp in settings/data, and zero as dynamic in app/lib',
        () {
          final String frbGatewaySrc = File(
            'lib/src/features/settings/data/frb_settings_config_gateway.dart',
          ).readAsStringSync();
          final List<String> patchAutoresumeLines = frbGatewaySrc
              .split('\n')
              .where((String line) => line.contains('patchAutoresume('))
              .toList();
          expect(
            patchAutoresumeLines,
            hasLength(1),
            reason:
                'FrbSettingsConfigGateway must call patchAutoresume strictly for AutoresumePatch',
          );
          expect(patchAutoresumeLines.single, contains('policy.wireName'));

          final String patchesSrc = File(
            'lib/src/features/settings/data/settings_config_patches.dart',
          ).readAsStringSync();
          expect(patchesSrc.contains('patchAutoresume'), isFalse);

          final Directory settingsDataDir =
              Directory('lib/src/features/settings/data');
          for (final FileSystemEntity entity
              in settingsDataDir.listSync(recursive: true)) {
            if (entity is! File || !entity.path.endsWith('.dart')) continue;
            final String text = entity.readAsStringSync();
            expect(
              text.contains('RegExp'),
              isFalse,
              reason: '${entity.path} must not contain regex TOML mutators',
            );
          }

          final Directory libDir = Directory('lib');
          for (final FileSystemEntity entity
              in libDir.listSync(recursive: true)) {
            if (entity is! File || !entity.path.endsWith('.dart')) continue;
            final String p = entity.path.replaceAll(r'\', '/');
            expect(
              entity.readAsStringSync().contains('as dynamic'),
              isFalse,
              reason: '$p must not contain `as dynamic` casts',
            );
          }
        },
      );

      test(
        '2. Typed structuredConfigPatchJson covers all SettingsGatewayPatch variants without colon wire strings',
        () {
          expect(
            structuredConfigPatchJson(
              const LocalModelPathPatch('/models/qwen-4b'),
            ),
            equals(<String, Object?>{
              'kind': 'local_model_path',
              'value': '/models/qwen-4b',
            }),
          );
          expect(
            structuredConfigPatchJson(
              const McpServerExposureScopePatch(
                McpServerExposureScopeUi.unixSocketOnly,
              ),
            ),
            equals(<String, Object?>{
              'kind': 'mcp_server_exposure_scope',
              'value': 'unix_socket_only',
            }),
          );
          expect(
            structuredConfigPatchJson(
              SettingsTierPatch.modelTierSlotActive(
                ModelTierSlotOption.small,
                'cloud:openai/gpt-4.1-mini',
              ),
            ),
            equals(<String, Object?>{
              'kind': 'model_tier_slot_active',
              'slot': 'small',
              'model_id': 'openai/gpt-4.1-mini',
            }),
          );
          expect(
            structuredConfigPatchJson(
              SettingsTierPatch.subagentRoleTier(
                'coder',
                ModelTierSlotOption.large,
              ),
            ),
            equals(<String, Object?>{
              'kind': 'subagent_role_tier',
              'role': 'coder',
              'slot': 'large',
            }),
          );
          expect(
            structuredConfigPatchJson(
              const SchedulingLimitsPatch(
                quantumTokens: 96,
                interactiveWeight: 6,
                backgroundWeight: 3,
                bulkWeight: 1,
                maxConcurrentRuns: 4,
              ),
            ),
            equals(<String, Object?>{
              'kind': 'scheduling_limits',
              'quantum_tokens': 96,
              'interactive_weight': 6,
              'background_weight': 3,
              'bulk_weight': 1,
              'max_concurrent_runs': 4,
            }),
          );
          expect(
            structuredConfigPatchJson(
              const CodeIntelligencePatch(lspEnabled: true, formatOnSave: true),
            ),
            equals(<String, Object?>{
              'kind': 'code_intelligence',
              'lsp_enabled': true,
              'format_on_edit': true,
            }),
          );
          expect(
            structuredConfigPatchJson(
              AdaptersAndPlacementPatch(
                remotePeers: const <PlacementRemotePeerDto>[
                  PlacementRemotePeerDto(
                    url: 'http://192.168.1.41:8080',
                    layers: LayerRangeDto(start: 16, end: 32),
                    tokenRef: 'env:FLM_REMOTE_PEER',
                  ),
                ],
                clusterPeers: const <ClusterPeerEntryDto>[
                  ClusterPeerEntryDto(
                    slug: 'mac-studio',
                    url: 'http://192.168.1.42:8080',
                    tokenRef: 'env:FLM_PEER_TOKEN_MAC_STUDIO',
                    routing: true,
                    pipeline: true,
                    mcp: false,
                    layers: LayerRangeDto(start: 16, end: 32),
                  ),
                ],
              ),
            ),
            equals(<String, Object?>{
              'kind': 'placement_and_adapters',
              'layer_range': const <String, Object?>{'op': 'keep'},
              'remote_peers': <Map<String, Object?>>[
                <String, Object?>{
                  'url': 'http://192.168.1.41:8080',
                  'layers': '16..32',
                  'token_ref': 'env:FLM_REMOTE_PEER',
                },
              ],
              'cluster_peers': <Map<String, Object?>>[
                <String, Object?>{
                  'name': 'mac-studio',
                  'url': 'http://192.168.1.42:8080',
                  'token_ref': 'env:FLM_PEER_TOKEN_MAC_STUDIO',
                  'roles': <String, Object?>{
                    'request_routing': true,
                    'layer_range_worker': true,
                    'mcp_tools': false,
                  },
                  'layer_range': '16..32',
                },
              ],
              'control_vector_layers': const <String, Object?>{'op': 'keep'},
            }),
          );
          expect(
            structuredConfigPatchJson(
              AdaptersAndPlacementPatch(
                clearRemotePeers: true,
                clearClusterPeers: true,
              ),
            ),
            equals(<String, Object?>{
              'kind': 'placement_and_adapters',
              'layer_range': const <String, Object?>{'op': 'keep'},
              'remote_peers': const <Object?>[],
              'cluster_peers': const <Object?>[],
              'control_vector_layers': const <String, Object?>{'op': 'keep'},
            }),
          );
          final Map<String, Object?> maintJson = structuredConfigPatchJson(
            const TrajectoryMaintenancePatch(
              TrajectoryMaintenanceConfig(
                backgroundPythonHeapLimitMb: 384,
              ),
            ),
          )!;
          expect(maintJson['kind'], equals('batch'));
          expect(
            maintJson['patches'],
            contains(
              equals(<String, Object?>{
                'key': 'execution.background_python_heap_limit_mb',
                'value': 384,
              }),
            ),
          );
          final Map<String, Object?> pySandboxJson = structuredConfigPatchJson(
            const PythonToolsSandboxPatch(
              PythonToolsSandboxConfig(
                pythonEnableRequests: true,
                pythonEnableVfs: false,
                toolTimeoutSecs: 245,
                pythonEnabledTools: <String, bool>{'run_python': true},
              ),
            ),
          )!;
          expect(pySandboxJson['kind'], equals('batch'));
          expect(
            pySandboxJson['patches'],
            contains(
              equals(<String, Object?>{
                'key': 'agent.tool_timeout_secs',
                'value': 245,
              }),
            ),
          );
        },
      );

      test(
        '3. BrowserSettingsConfigGateway dispatches all patches to OpfsConfigStore RPC and survives reload with empty localStorage',
        () async {
          const BrowserConfigStorage storage = BrowserConfigStorage();
          storage.write('flm_browser_config_v1', '');

          final InMemoryWorkerRpcTransport transportPage1 =
              InMemoryWorkerRpcTransport();
          final BrowserSettingsConfigGateway gatewayPage1 =
              BrowserSettingsConfigGateway(
            storage: storage,
            transport: transportPage1,
          );

          await gatewayPage1
              .apply(const ThemeModePatch(AppThemeMode.lightsOut));
          await gatewayPage1.apply(const OnboardingCompletedPatch(true));
          await gatewayPage1.apply(
            const DefaultSessionModePatch(SessionExecutionMode.planReadOnly),
          );
          await gatewayPage1.apply(
            const TtsResponseModePatch(TtsResponseMode.alwaysEnabled),
          );
          await gatewayPage1.apply(
            const DefaultBackendPatch(InferenceBackendMode.remoteServer),
          );
          await gatewayPage1.apply(
            const RemoteEndpointPatch('https://api.openai.com/v1'),
          );
          await gatewayPage1.apply(const RemoteProviderPatch('openai'));
          await gatewayPage1.apply(const RemoteDefaultModelPatch('gpt-4.1'));
          await gatewayPage1.apply(
            const LocalModelPathPatch('/models/edge0-8b'),
          );
          await gatewayPage1.apply(const LocalMaxContextPatch(65536));
          await gatewayPage1.apply(
            const AutoresumePatch(AutoresumePolicy.continueOutput),
          );
          await gatewayPage1.apply(const RedactSecretsInLogsPatch(false));
          await gatewayPage1.apply(const ShellEnabledOnMobilePatch(true));
          await gatewayPage1.apply(const ShellTermuxBridgeEnabledPatch(true));
          await gatewayPage1.apply(const ShellDefaultEnginePatch('zsh'));
          await gatewayPage1.apply(
            const MemoryBudgetSettingsPatch(
              coexistenceMode: 'coexist_friendly',
              customMaxRamBytes: 8589934592,
              maxRssGib: 16,
              vramHeadroomMib: 1024,
              classSChunkSize: 8192,
            ),
          );
          await gatewayPage1.apply(
            const PolicyClassDecisionPatch(
              className: 'write_local',
              decision: PolicyDecisionOption.approve,
            ),
          );
          await gatewayPage1.apply(const SandboxAllowLanPatch(true));

          await gatewayPage1.applyPatch(
            SettingsTierPatch.upsertRemoteModel(
              const frb_config.ConfigRemoteModelEntryDto(
                id: 'openai/gpt-4.1',
                displayName: 'GPT-4.1',
                preset: 'openai',
                endpointUrl: 'https://api.openai.com/v1',
                remoteModelId: 'gpt-4.1',
                hasApiKey: true,
                contextWindow: 128000,
                supportsTools: true,
                candidateTiers: <String>['large_cloud'],
                useCaseTags: <String>['coding'],
              ),
            ),
          );
          await gatewayPage1.applyPatch(
            SettingsTierPatch.modelTierSlotActive(
              ModelTierSlotOption.small,
              'qwen3.5-4b',
            ),
          );
          await gatewayPage1.applyPatch(
            SettingsTierPatch.subagentRoleTier(
              'coder',
              ModelTierSlotOption.large,
            ),
          );
          await gatewayPage1.applyPatch(
            const SchedulingLimitsPatch(
              quantumTokens: 96,
              interactiveWeight: 6,
              backgroundWeight: 3,
              bulkWeight: 1,
              maxConcurrentRuns: 4,
            ),
          );
          await gatewayPage1.applyPatch(
            const KeybindingsConfigPatch(vimMode: true, leaderKey: ','),
          );
          await gatewayPage1.applyPatch(
            const NotificationSettingsPatch(
              systemNotifications: false,
              sound: false,
              attentionBanner: true,
            ),
          );
          await gatewayPage1.applyPatch(
            const HubSettingsPatch(
              endpoint: 'https://hf-mirror.com',
              maxParallelFiles: 8,
            ),
          );
          await gatewayPage1.applyPatch(
            StorageRetentionConfigPatch(
              retentionDays: 30,
              snapshotIntervalTurns: 5,
            ),
          );
          await gatewayPage1.applyPatch(
            const SamplingDefaultsPatch(
              temperature: 0.4,
              topP: 0.85,
              topK: 48,
              maxTokens: 8192,
            ),
          );
          await gatewayPage1.applyPatch(
            const CodeIntelligencePatch(lspEnabled: true, formatOnSave: true),
          );
          await gatewayPage1.applyPatch(
            CpuExecutionConfigPatch(
              threads: 8,
              threadsBatch: 16,
              priority: CpuPriorityUi.high,
              repack: false,
            ),
          );
          await gatewayPage1.applyPatch(
            SpeculativeDecodingPatch(
              mode: SpeculativeModeUi.draftModel,
              draftModel: 'qwen3.5-0.8b',
              draftMax: 6,
            ),
          );

          final List<Map<String, dynamic>> applyRpcs =
              transportPage1.sentRequests
                  .where(
                    (Map<String, dynamic> r) =>
                        r['type'] == 'config_apply_key_values',
                  )
                  .toList();
          expect(
            applyRpcs.length,
            greaterThanOrEqualTo(28),
            reason:
                'Every settings AND tier/advanced patch must dispatch config_apply_key_values to OpfsConfigStore',
          );

          final frb_config.ConfigOverviewDto page1Dto =
              await gatewayPage1.snapshot();
          final String persistedOpfsToml = page1Dto.tomlText;
          gatewayPage1.dispose();

          // Wipe localStorage completely to prove reload hydrates 100% from OpfsConfigStore snapshot!
          storage.write('flm_browser_config_v1', '');

          final InMemoryWorkerRpcTransport transportPage2 =
              InMemoryWorkerRpcTransport();
          final BrowserSettingsConfigGateway gatewayPage2 =
              BrowserSettingsConfigGateway(
            storage: storage,
            transport: transportPage2,
          );

          transportPage2.emitResponse(<String, dynamic>{
            'type': 'config_snapshot_ready',
            'request_id': 1001,
            'toml_text': persistedOpfsToml,
            'mcp_json_text': '{"mcpServers":{}}',
            'persisted_path': 'opfs://config/agent.toml',
            'config': <String, dynamic>{
              'ext': <String, dynamic>{
                'ui.theme_mode': 'lights_out',
                'ui.onboarding_completed': true,
                'ui.redact_secrets_in_logs': false,
                'ui.max_rss_gib': 16,
                'ui.vram_headroom_mib': 1024,
                'ui.class_s_chunk_size': 8192,
              },
              'execution': <String, dynamic>{
                'default_mode': 'plan_read_only',
              },
              'voice': <String, dynamic>{
                'tts_response_mode': 'always_enabled',
              },
              'routing': <String, dynamic>{
                'default': 'remote',
                'allowed_models': <String>[],
              },
              'backends': <String, dynamic>{
                'local': <String, dynamic>{
                  'max_context': 65536,
                  'model_path': '/models/edge0-8b',
                },
                'remote': <Map<String, dynamic>>[
                  <String, dynamic>{
                    'id': 'remote',
                    'endpoint': 'https://api.openai.com/v1',
                    'default_model': 'gpt-4.1',
                    'provider': 'openai',
                  },
                ],
              },
              'session': <String, dynamic>{
                'autoresume': 'continue_output',
              },
              'sampling': <String, dynamic>{
                'temperature': 0.4,
                'top_p': 0.85,
                'top_k': 48,
                'max_output_tokens': 8192,
                'seed': null,
              },
              'policy': <String, dynamic>{
                'write_local': 'approve',
                'max_tool_memory_mb': 512,
                'max_python_suspensions': 32,
                'max_traversal_entries': 1000,
              },
              'network': <String, dynamic>{
                'allow_lan_access': true,
              },
              'model_tiers': <String, dynamic>{
                'remote_models': <Map<String, dynamic>>[
                  <String, dynamic>{
                    'id': 'openai/gpt-4.1',
                    'display_name': 'GPT-4.1',
                    'preset': 'openai',
                    'endpoint_url': 'https://api.openai.com/v1',
                    'remote_model_id': 'gpt-4.1',
                    'api_key': 'sk-test',
                    'context_window': 128000,
                    'supports_tools': true,
                    'candidate_tiers': <String>['large_cloud'],
                    'use_case_tags': <String>['coding'],
                  },
                ],
                'active': <String, dynamic>{
                  'small': 'qwen3.5-4b',
                },
                'subagent_role_tiers': <String, dynamic>{
                  'coder': 'large',
                },
              },
              'scheduling': <String, dynamic>{
                'quantum_tokens': 96,
                'interactive_weight': 6,
                'background_weight': 3,
                'bulk_weight': 1,
                'max_concurrent_runs': 4,
              },
            },
          });
          await Future<void>.delayed(Duration.zero);

          final frb_config.ConfigOverviewDto reloaded =
              await gatewayPage2.snapshot();
          final SettingsState projected = SettingsState.fromDto(reloaded);

          expect(projected.themeMode, AppThemeMode.lightsOut);
          expect(projected.hasCompletedOnboarding, isTrue);
          expect(
            reloaded.defaultSessionMode,
            frb_config.ConfigSessionMode.planReadOnly,
          );
          expect(projected.ttsResponseMode, TtsResponseMode.alwaysEnabled);
          expect(projected.backendMode, InferenceBackendMode.remoteServer);
          expect(projected.remoteUrl, 'https://api.openai.com/v1');
          expect(projected.remoteProvider, 'openai');
          expect(projected.remoteDefaultModel, 'gpt-4.1');
          expect(projected.maxContextLength, 65536);
          expect(projected.autoresumePolicy, AutoresumePolicy.continueOutput);
          expect(projected.redactSecretsInLogs, isFalse);
          expect(projected.shellEnabledOnMobile, isTrue);
          expect(projected.shellTermuxBridgeEnabled, isTrue);
          expect(projected.shellDefaultEngine, 'zsh');
          expect(projected.memoryCoexistenceMode, 'coexist_friendly');
          expect(projected.customMaxRamBytes, 8589934592);
          expect(projected.maxRssGib, 16);
          expect(projected.vramHeadroomMib, 1024);
          expect(projected.classSChunkSize, 8192);
          expect(projected.temperature, closeTo(0.4, 1e-5));
          expect(projected.topP, closeTo(0.85, 1e-5));
          expect(projected.maxOutputTokens, 8192);
          expect(reloaded.sandbox.allowLan, isTrue);
          expect(
            reloaded.policy.classDecisions.any(
              (frb_config.ConfigPolicyDecisionEntryDto e) =>
                  e.key == 'write_local' && e.decision == 'approve',
            ),
            isTrue,
          );
          expect(reloaded.remoteModels.single.id, 'openai/gpt-4.1');
          expect(
            reloaded.activeModelTiers.any(
              (frb_config.ConfigActiveTierEntryDto e) =>
                  e.slot == 'small' && e.modelId == 'qwen3.5-4b',
            ),
            isTrue,
          );
          expect(
            reloaded.subagentRoleTiers.any(
              (frb_config.ConfigSubagentRoleTierDto e) =>
                  e.role == 'coder' && e.slot == 'large',
            ),
            isTrue,
          );
          expect(reloaded.scheduling.quantumTokens, BigInt.from(96));
          expect(reloaded.keybindings.vimMode, isTrue);
          expect(reloaded.keybindings.leaderKey, ',');
          expect(reloaded.notifications.systemNotifications, isFalse);
          expect(reloaded.hub.endpoint, 'https://hf-mirror.com');
          expect(reloaded.storageRetention.retentionDays, 30);
          expect(reloaded.codeIntelligence.lspEnabled, isTrue);
          expect(reloaded.cpuConfig.threads, 8);
          expect(reloaded.speculativeConfig.draftModel, 'qwen3.5-0.8b');

          gatewayPage2.dispose();
        },
      );

      test(
        '4. Uninitialized FrbBackendService and RustMarkdownBridge fail loudly with typed StateErrors',
        () async {
          final FrbBackendFfiBindings? previousBindings =
              FrbBackendFfiBindings.active;
          FrbBackendFfiBindings.active = null;
          try {
            const FrbBackendService uninitializedBackend = FrbBackendService();
            await expectLater(
              uninitializedBackend.getCapabilities(),
              throwsA(isA<FrbBackendUninitializedException>()),
            );
            await expectLater(
              uninitializedBackend.createConversation('assistant'),
              throwsA(isA<FrbBackendUninitializedException>()),
            );
            await expectLater(
              uninitializedBackend.deleteConversation('conv_1'),
              throwsA(isA<FrbBackendUninitializedException>()),
            );
            await expectLater(
              uninitializedBackend.getConversation('conv_1'),
              throwsA(isA<FrbBackendUninitializedException>()),
            );
          } finally {
            FrbBackendFfiBindings.active = previousBindings;
          }

          RustMarkdownBridge.debugSimulateParserUnavailable = true;
          try {
            expect(
              () => RustMarkdownBridge.parse('# Heading'),
              throwsA(isA<RustMarkdownBridgeUnavailableException>()),
            );
            expect(
              () => RustMarkdownBridge.parseStreaming('# Heading'),
              throwsA(isA<RustMarkdownBridgeUnavailableException>()),
            );
          } finally {
            RustMarkdownBridge.debugSimulateParserUnavailable = false;
          }
        },
      );

      testWidgets(
        '5. ModelTrainingStudioSheet refuses Web training loudly without fake Admitted & queued receipts',
        (WidgetTester tester) async {
          await tester.pumpWidget(
            const ProviderScope(
              child: MaterialApp(
                home: Scaffold(
                  body: ModelTrainingStudioSheet(
                    initialModelId: 'qwen3.5-0.8b',
                    debugIsWebOverride: true,
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();

          expect(
            find.textContaining(
              ModelTrainingStudioSheet.webTrainingUnsupportedMessage,
            ),
            findsWidgets,
          );
          expect(find.textContaining('Admitted & queued'), findsNothing);
        },
      );

      test(
        '6. AttachmentStoreIo writes single content-addressed .bin file asynchronously and FerrisSessionStorage reloads async',
        () async {
          final Directory ferrisTmp =
              await Directory.systemTemp.createTemp('l181d_ferris_');
          final Directory mediaDbDir = Directory(
            '${Directory.systemTemp.path}/ferrislm_test_${pid}_media_db',
          );
          if (await mediaDbDir.exists()) {
            await mediaDbDir.delete(recursive: true);
          }
          clearAttachmentIoMemoryCacheForTesting();
          try {
            final Uint8List payload =
                Uint8List.fromList(<int>[1, 2, 3, 4, 5, 42, 99]);
            const String hash = 'deadbeefcafebabe0011223344556677';
            await persistAttachmentToDiskOrDb(
              id: 'att_1',
              contentHash: hash,
              filename: 'sample.bin',
              mimeType: 'application/octet-stream',
              bytes: payload,
            );
            await persistAttachmentToDiskOrDb(
              id: 'att_2',
              contentHash: hash,
              filename: 'sample_copy.bin',
              mimeType: 'application/octet-stream',
              bytes: payload,
            );
            await flushAttachmentStoreIo();

            final List<File> binFiles = mediaDbDir
                .listSync()
                .whereType<File>()
                .where((File f) => f.path.endsWith('.bin'))
                .toList();
            expect(
              binFiles,
              hasLength(1),
              reason:
                  'Must store a single content-addressed $hash.bin without duplicate att_1.bin / att_2.bin copies',
            );
            expect(binFiles.single.path, endsWith('$hash.bin'));

            clearAttachmentIoMemoryCacheForTesting();
            final Uint8List? coldLoaded = await loadAttachmentFromDiskOrDbAsync(
              id: 'att_1',
              contentHash: '',
            );
            expect(coldLoaded, equals(payload));

            final FerrisSessionStoragePlatform ferrisStorage =
                FerrisSessionStoragePlatform(
              customSessionDirectoryPath: ferrisTmp.path,
            );
            ferrisStorage.writeAutosave(<String, Object?>{
              'level': 9,
              'xp': 1337,
            });
            await ferrisStorage.flush();
            FerrisSessionStoragePlatform.clearInMemoryCacheForTesting();

            final Map<String, Object?>? coldAutosave =
                await ferrisStorage.readAutosaveAsync();
            expect(coldAutosave?['level'], equals(9));
            expect(coldAutosave?['xp'], equals(1337));
          } finally {
            if (await mediaDbDir.exists()) {
              await mediaDbDir.delete(recursive: true);
            }
            await ferrisTmp.delete(recursive: true);
          }
        },
      );

      testWidgets(
        '7. Scoped Riverpod streaming selectors prevent per-token rebuilds of sibling chrome',
        (WidgetTester tester) async {
          int sidebarBuilds = 0;
          int tokenBadgeBuilds = 0;

          final StateNotifierProvider<_TestStreamingChatNotifier, ChatState>
              testChatStreamProvider =
              StateNotifierProvider<_TestStreamingChatNotifier, ChatState>(
            (Ref ref) => _TestStreamingChatNotifier(),
          );

          await tester.pumpWidget(
            ProviderScope(
              child: MaterialApp(
                home: Scaffold(
                  body: Row(
                    children: <Widget>[
                      Consumer(
                        builder: (BuildContext context, WidgetRef ref, _) {
                          sidebarBuilds++;
                          final String title = ref.watch(
                            testChatStreamProvider.select(
                              (ChatState s) => s.conversationTitle,
                            ),
                          );
                          return Text('Thread: $title');
                        },
                      ),
                      Consumer(
                        builder: (BuildContext context, WidgetRef ref, _) {
                          tokenBadgeBuilds++;
                          final int tokens = ref.watch(
                            testChatStreamProvider
                                .select((ChatState s) => s.totalTokens),
                          );
                          return Text('Tokens: $tokens');
                        },
                      ),
                    ],
                  ),
                ),
              ),
            ),
          );

          expect(sidebarBuilds, 1);
          expect(tokenBadgeBuilds, 1);

          final ProviderContainer container = ProviderScope.containerOf(
            tester.element(find.text('Thread: First Thread')),
          );
          final _TestStreamingChatNotifier notifier =
              container.read(testChatStreamProvider.notifier);

          for (int step = 1; step <= 5; step++) {
            notifier.appendStreamingToken('tok_$step ', step * 4);
            await tester.pump();
          }

          expect(
            sidebarBuilds,
            equals(1),
            reason:
                'Sibling chrome watching conversationTitle via .select must not rebuild on per-token updates',
          );
          expect(tokenBadgeBuilds, equals(6));
        },
      );

      test(
        '8. HfBrowserDownloadNotifier isolates per-model cancel and ModelManagerNotifier registers local checkpoint without Hub download',
        () async {
          final HfBrowserDownloadNotifier dlNotifier =
              HfBrowserDownloadNotifier();
          const String repoA = 'Qwen/Qwen3-0.6B';
          const String repoB = 'Qwen/Qwen3-4B';

          dlNotifier.setDownloading(
            repoId: repoA,
            doneBytes: 450,
            totalBytes: 1000,
            bytesPerSec: 100.0,
          );
          dlNotifier.setDownloading(
            repoId: repoB,
            doneBytes: 800,
            totalBytes: 1000,
            bytesPerSec: 200.0,
          );

          expect(dlNotifier.state.progressForModel(repoA), closeTo(0.45, 1e-6));
          expect(dlNotifier.state.progressForModel(repoB), closeTo(0.80, 1e-6));

          await dlNotifier.cancelDownload(repoB);
          expect(dlNotifier.state.isModelDownloading(repoB), isFalse);
          expect(dlNotifier.state.progressForModel(repoB), equals(0.0));
          expect(
            dlNotifier.state.isModelDownloading(repoA),
            isTrue,
            reason:
                'Cancelling focused repoB must never cancel or wipe background repoA progress',
          );
          expect(dlNotifier.state.progressForModel(repoA), closeTo(0.45, 1e-6));
          dlNotifier.dispose();

          final Directory ckptDir =
              await Directory.systemTemp.createTemp('l181d_local_ckpt_');
          try {
            await File('${ckptDir.path}/config.json')
                .writeAsString('{"model_type":"qwen3"}');
            final ModelManagerNotifier modelNotifier = ModelManagerNotifier(
              const FrbBackendService(),
            );
            final String registeredId =
                modelNotifier.registerLocalCheckpointPath(ckptDir.path);
            expect(registeredId, ckptDir.path);
            expect(modelNotifier.state.activeModelId, ckptDir.path);
            expect(
              modelNotifier.state.models.any(
                (m) => m.id == ckptDir.path && m.isInstalled && m.isReady,
              ),
              isTrue,
            );
            modelNotifier.dispose();
          } finally {
            await ckptDir.delete(recursive: true);
          }

          expect(
            FormattingUtils.formatTimestamp(
              DateTime.utc(2026, 10, 3, 14, 5, 9),
            ),
            equals('Oct 3, 2026 · 14:05:09 UTC'),
          );
        },
      );

      testWidgets(
        '9. OnboardingWizardModal isolates pathway controllers and discrete GPU banner avoids fabricated 8 GB / OPFS',
        (WidgetTester tester) async {
          const ffi_bridge.HardwareProbeResult discreteProbe =
              ffi_bridge.HardwareProbeResult(
            gpuOrNpuName: 'NVIDIA GeForce RTX 4090',
            availableVramMib: 24576,
            availableRamMib: 65536,
            totalRamMib: 65536,
            recommendedModelPreset: 'edge0-8b-q4',
            hardwareTier: 'class_r_resident',
          );

          await tester.binding.setSurfaceSize(const Size(1280, 900));
          addTearDown(() => tester.binding.setSurfaceSize(null));

          await tester.pumpWidget(
            ProviderScope(
              child: MaterialApp(
                home: Scaffold(
                  body: Column(
                    children: <Widget>[
                      const OnboardingHardwareProbeBanner(
                        overrideProbe: discreteProbe,
                      ),
                      Expanded(
                        child: OnboardingWizardModal(
                          hardwareProbe: discreteProbe,
                          initialPathway: OnboardingPathway.localDisk,
                          onComplete: (_, __) {},
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          );
          await tester.pump(const Duration(milliseconds: 300));

          expect(find.textContaining('24 GB'), findsWidgets);
          expect(find.textContaining('OPFS'), findsNothing);

          // Enter path in Local Disk field, then switch to Remote Server and verify isolated controller
          await tester.enterText(
            find.byKey(OnboardingWizardModal.localDiskPathFieldKey),
            '/opt/models/my-local-qwen',
          );
          await tester.pump();

          await tester.tap(
            find.text(OnboardingPathway.remoteServer.shortLabel).first,
          );
          await tester.pump(const Duration(milliseconds: 300));
          final TextField remoteField = tester.widget<TextField>(
            find.byKey(OnboardingWizardModal.remoteServerEndpointFieldKey),
          );
          expect(
            remoteField.controller?.text,
            isNot(equals('/opt/models/my-local-qwen')),
            reason:
                'Switching from Local Disk to Remote Server must use an isolated TextEditingController',
          );
        },
      );
    },
  );
}

class _TestStreamingChatNotifier extends StateNotifier<ChatState> {
  _TestStreamingChatNotifier()
      : super(
          ChatState(
            conversationId: 'conv_1',
            conversationTitle: 'First Thread',
            messages: <ChatMessage>[
              ChatMessage(
                id: 'msg_1',
                role: MessageRole.assistant,
                content: '',
                createdAt: DateTime.utc(2026, 10, 1),
                isStreaming: true,
              ),
            ],
            isStreaming: true,
            totalTokens: 0,
          ),
        );

  void appendStreamingToken(String delta, int totalTokens) {
    final ChatMessage current = state.messages.single;
    state = state.copyWith(
      messages: <ChatMessage>[
        current.copyWith(content: '${current.content}$delta'),
      ],
      totalTokens: totalTokens,
    );
  }
}

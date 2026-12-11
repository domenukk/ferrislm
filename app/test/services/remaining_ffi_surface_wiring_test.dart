import 'dart:io';

import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/core/services/host_device_bridge.dart';
import 'package:ferrislm_app/src/rust/api/catalogue.dart' as rust_catalogue;
import 'package:ferrislm_app/src/rust/api/chat.dart' as rust_chat;
import 'package:ferrislm_app/src/rust/api/device_bridge.dart' as rust_device;
import 'package:ferrislm_app/src/rust/api/diagnostics.dart' as rust_diag;
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/embedded_server.dart'
    as rust_embedded;
import 'package:ferrislm_app/src/rust/api/model.dart' as rust_model;
import 'package:ferrislm_app/src/rust/api/personal_assistant.dart' as rust_pa;
import 'package:ferrislm_app/src/rust/api/storage.dart' as rust_storage;
import 'package:ferrislm_app/src/rust/api/training.dart' as rust_training;
import 'package:ferrislm_app/src/rust/api/workspace_inspect.dart'
    as rust_studio;
import 'package:ferrislm_app/src/rust/frb_generated.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

class _TestRustLibApi implements RustLibApi {
  @override
  Future<rust_studio.StudioSnapshot>
      crateApiWorkspaceInspectInspectStudioSnapshot() async {
    return const rust_studio.StudioSnapshot(
      workspaceRoot: '/workspace',
      activeCwd: '/workspace/app',
      terminalBlocks: <rust_studio.WireTerminalCommandBlock>[],
      scrollback: 'ready',
    );
  }

  @override
  Future<bool> crateApiCatalogueSetOsSystemModelEnabled({
    required String id,
    required bool enabled,
  }) async =>
      enabled;

  @override
  Future<rust_catalogue.TurnRoutingDirective>
      crateApiCatalogueParseTurnRoutingDirective({
    String? cloudPolicy,
    String? pinModelId,
    String? pinTier,
  }) async {
    if (pinModelId != null && pinModelId.trim().isNotEmpty) {
      return rust_catalogue.TurnRoutingDirective.pinModel(
        modelId: pinModelId.trim(),
      );
    }
    if (pinTier != null && pinTier.trim().isNotEmpty) {
      return rust_catalogue.TurnRoutingDirective.pinTier(
        tier: rust_catalogue.ModelTierSlot.parse(pinTier),
      );
    }
    return rust_catalogue.TurnRoutingDirective.smartSchedule(
      cloudPolicy: rust_catalogue.TurnCloudPolicy.parse(cloudPolicy),
    );
  }

  @override
  Future<String> crateApiKeybindingsDispatchKeyAction({
    required String actionId,
  }) async =>
      '{}';

  @override
  Future<String> crateApiKeybindingsGetKeybindingsSnapshot({
    required String platformName,
    String? agentTomlOverride,
  }) async {
    return '{"platform":"$platformName","bindings":[]}';
  }

  @override
  Future<void> crateApiKeybindingsSetModalKeyContext({
    required String contextName,
    required bool active,
  }) async {}

  @override
  Future<String> crateApiKeybindingsImportClaudeCodeKeybindingsJson({
    required String rawJson,
  }) async {
    return '{"imported":1}';
  }

  @override
  Future<bool> crateApiScriptsCancelScriptRun() async => true;

  @override
  dynamic noSuchMethod(Invocation invocation) => super.noSuchMethod(invocation);
}

class _DummyTerminalSessionHub implements rust_studio.TerminalSessionHub {
  @override
  void dispose() {}

  @override
  bool get isDisposed => false;
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('L139.F.1 — Remaining FFI Surface Wiring & Dead Shim Cleanup', () {
    test(
      'orphaned 3-line frb_chat_event_ffi.dart shim is deleted',
      () {
        final File shimFile = File(
          'lib/src/core/services/frb_chat_event_ffi.dart',
        );
        expect(shimFile.existsSync(), isFalse);
      },
    );

    test(
      'FrbBackendService wires downloadModelWithOptions, cancelDownload, and cancelScriptRun via injectable bindings',
      () async {
        final List<String> calls = <String>[];
        final FrbBackendFfiBindings base = createDefaultFrbBackendFfiBindings();
        final FrbBackendService service = FrbBackendService(
          ffiBindings: FrbBackendFfiBindings(
            isInitialized: () => true,
            executeSlashCommandJson: base.executeSlashCommandJson,
            runModelBenchmarkStream: base.runModelBenchmarkStream,
            cancelActiveModelBenchmark: base.cancelActiveModelBenchmark,
            searchHuggingfaceHub: base.searchHuggingfaceHub,
            inspectHuggingfaceRepoCompatibility:
                base.inspectHuggingfaceRepoCompatibility,
            downloadModelWithOptions: ({
              required String id,
              String? hubTokenEnv,
              String? hubEndpoint,
            }) {
              calls.add(
                'downloadModelWithOptions:$id:${hubTokenEnv ?? "none"}:${hubEndpoint ?? "default"}',
              );
              return Stream<DownloadProgress>.fromIterable(
                <DownloadProgress>[
                  DownloadProgress.downloading(
                    doneBytes: BigInt.from(512),
                    totalBytes: BigInt.from(1024),
                    bytesPerS: 2048.0,
                    etaSecs: BigInt.from(1),
                  ),
                  DownloadProgress.ready(
                    path: '/tmp/models/$id',
                    bytesOnDisk: BigInt.from(1024),
                  ),
                ],
              );
            },
            cancelDownload: ({required String id}) async {
              calls.add('cancelDownload:$id');
              return true;
            },
            cancelScriptRun: () async {
              calls.add('cancelScriptRun');
              return true;
            },
          ),
        );

        final List<DownloadProgress> events = await service
            .downloadModelWithOptions(
              'qwen2.5-coder-3b',
              hubTokenEnv: 'HF_TOKEN',
              hubEndpoint: 'https://huggingface.co',
            )
            .toList();
        expect(events, hasLength(2));
        expect(events.first, isA<DownloadProgress_Downloading>());
        expect(events.last, isA<DownloadProgress_Ready>());

        final bool cancelDl = await service.cancelDownload('qwen2.5-coder-3b');
        expect(cancelDl, isTrue);

        final bool cancelScript = await service.cancelScriptRun();
        expect(cancelScript, isTrue);

        expect(
          calls,
          equals(<String>[
            'downloadModelWithOptions:qwen2.5-coder-3b:HF_TOKEN:https://huggingface.co',
            'cancelDownload:qwen2.5-coder-3b',
            'cancelScriptRun',
          ]),
        );
      },
    );

    test(
      'TurnControlAndHandoffFfiBridge wires download/script cancel, diagnostics, keybindings, and studio snapshot',
      () async {
        final List<String> calls = <String>[];
        final TurnControlAndHandoffFfiBridge bridge =
            TurnControlAndHandoffFfiBridge(
          bindings: TurnControlAndHandoffBindings(
            pauseTurn: (String turn) async {},
            inspectPausedTool: (String turn) async => null,
            stepTurn: (String turn, String? mutatedArgsJson) async {},
            rejectPausedTool: (String turn, String? reason) async {},
            steerTurn: (
              String conv,
              String text,
              rust_chat.SteerMode? mode,
            ) async {},
            cancelToolCall: (String conv, String callId) async {},
            steerRun: (String run, String note) async {},
            grantRunBudget: (String run, BigInt additionalTokens) async {},
            setConversationPinned: (String id, bool pinned) async {},
            exportConversationHandoff: (String id) async => '{}',
            importConversationHandoff: (String capsuleJson) async => 'conv-1',
            handleComposerKeyEvent: (
              String keystrokeStr,
              String? activeTaint,
            ) async =>
                '{}',
            dispatchKeyAction: (String actionId) async => '{}',
            downloadModelWithOptions: ({
              required String id,
              String? hubTokenEnv,
              String? hubEndpoint,
            }) {
              calls.add(
                'downloadModelWithOptions:$id:${hubTokenEnv ?? "none"}:${hubEndpoint ?? "default"}',
              );
              return Stream<DownloadProgress>.value(
                DownloadProgress.ready(
                  path: '/models/$id',
                  bytesOnDisk: BigInt.from(1024),
                ),
              );
            },
            cancelDownload: ({required String id}) async {
              calls.add('cancelDownload:$id');
              return true;
            },
            cancelScriptRun: () async {
              calls.add('cancelScriptRun');
              return true;
            },
            countTokens: ({required String text}) async {
              calls.add('countTokens:$text');
              return 17;
            },
            measureConversationContextLedger: ({
              required rust_diag.ContextCapacityDto capacity,
              String systemPrompt = '',
              String toolSchemas = '',
              String skillCatalog = '',
              String workspaceAndMemories = '',
              String conversationText = '',
              List<int> attachmentSpans = const <int>[],
            }) async {
              calls.add(
                'measureConversationContextLedger:$systemPrompt:$conversationText:${attachmentSpans.length}',
              );
              return rust_diag.ContextLedgerDto(
                capacity: capacity,
                zones: const <rust_diag.ContextZoneUsageDto>[
                  rust_diag.ContextZoneUsageDto(
                    zone: rust_diag.ContextZoneDto.systemPrompt,
                    tokens: 120,
                    cachedInZone0: true,
                  ),
                ],
                used: 300,
              );
            },
            renderContextHudLabel: ({
              required rust_diag.ContextLedgerDto ledger,
            }) async {
              calls.add('renderContextHudLabel:${ledger.used}');
              return '300 / 8192 tok (3%)';
            },
            captureLastRenderedPromptDiagnostic: () async {
              calls.add('captureLastRenderedPromptDiagnostic');
              return const rust_diag.RenderedPromptDiagnosticDto(
                chatTemplateStyle: 'chatml',
                modelType: 'qwen2',
                renderedByteLen: 32,
                leadingPreview: '<|im_start|>user',
                trailingPreview: '<|im_end|>',
              );
            },
            captureLastSubmittedSamplingDiagnostic: () async {
              calls.add('captureLastSubmittedSamplingDiagnostic');
              return const rust_diag.SubmittedSamplingDiagnosticDto(
                temperature: 0.2,
                topP: 0.9,
                topK: 40,
                repetitionPenalty: 1.05,
                seed: 7,
              );
            },
            getKeybindingsSnapshot: ({
              required String platformName,
              String? agentTomlOverride,
            }) async {
              calls.add(
                'getKeybindingsSnapshot:$platformName:${agentTomlOverride ?? "default"}',
              );
              return '{"active_context":"chat_input","bindings":[]}';
            },
            setModalKeyContext: ({
              required String contextName,
              required bool active,
            }) async {
              calls.add('setModalKeyContext:$contextName:$active');
            },
            importClaudeCodeKeybindingsJson: ({
              required String rawJson,
            }) async {
              calls.add('importClaudeCodeKeybindingsJson:$rawJson');
              return '{"imported_count":2}';
            },
            inspectStudioSnapshot: () async {
              calls.add('inspectStudioSnapshot');
              return const rust_studio.StudioSnapshot(
                workspaceRoot: '/workspace',
                activeCwd: '/workspace/crates',
                terminalBlocks: <rust_studio.WireTerminalCommandBlock>[
                  rust_studio.WireTerminalCommandBlock(
                    id: 1,
                    blockId: 1,
                    engine: 'flm_box',
                    origin: 'user_interactive',
                    command: 'cargo test',
                    stdout: 'ok',
                    stderr: '',
                    status: 'succeeded',
                    exitCode: 0,
                    startedAtMs: 1700000000000,
                    durationMs: 120,
                  ),
                ],
                scrollback: 'cargo test\nok\n',
              );
            },
            inspectStudioSnapshotJson: ({
              rust_studio.TerminalSessionHub? hub,
            }) async {
              calls.add('inspectStudioSnapshotJson:${hub != null}');
              return '{"workspace_root":"/workspace"}';
            },
          ),
        );

        final List<DownloadProgress> dlEvents = await bridge
            .downloadModelWithOptions(
              'gemma-3-4b',
              hubTokenEnv: 'HF_TOKEN',
              hubEndpoint: 'https://hf.co',
            )
            .toList();
        expect(dlEvents.single, isA<DownloadProgress_Ready>());
        expect(await bridge.cancelDownload('gemma-3-4b'), isTrue);
        expect(await bridge.cancelScriptRun(), isTrue);

        expect(await bridge.countTokens('hello ferris'), 17);
        final rust_diag.ContextLedgerDto ledger =
            await bridge.measureConversationContextLedger(
          capacity: const rust_diag.ContextCapacityDto.known(8192),
          systemPrompt: 'sys',
          conversationText: 'user msg',
          attachmentSpans: const <int>[64],
        );
        expect(ledger.used, 300);
        expect(
          await bridge.renderContextHudLabel(ledger),
          '300 / 8192 tok (3%)',
        );

        final rust_diag.RenderedPromptDiagnosticDto? promptDiag =
            await bridge.captureLastRenderedPromptDiagnostic();
        expect(promptDiag, isNotNull);
        expect(promptDiag?.chatTemplateStyle, 'chatml');
        expect(promptDiag?.renderedByteLen, 32);

        final rust_diag.SubmittedSamplingDiagnosticDto? samplingDiag =
            await bridge.captureLastSubmittedSamplingDiagnostic();
        expect(samplingDiag, isNotNull);
        expect(samplingDiag?.temperature, closeTo(0.2, 1e-6));
        expect(samplingDiag?.topK, 40);

        final Map<String, dynamic> kbSnap = await bridge.getKeybindingsSnapshot(
          'linux',
          agentTomlOverride: 'vim = true',
        );
        expect(kbSnap['active_context'], 'chat_input');

        await bridge.setModalKeyContext('vim_normal', active: true);

        final Map<String, dynamic> importReport =
            await bridge.importClaudeCodeKeybindingsJson('{"bindings":[]}');
        expect(importReport['imported_count'], 2);

        final rust_studio.StudioSnapshot studioSnap =
            await bridge.inspectStudioSnapshot();
        expect(studioSnap.workspaceRoot, '/workspace');
        expect(studioSnap.terminalBlocks.single.command, 'cargo test');

        final String studioJson = await bridge.inspectStudioSnapshotJson(
          hub: _DummyTerminalSessionHub(),
        );
        expect(studioJson, '{"workspace_root":"/workspace"}');

        expect(
          calls,
          equals(<String>[
            'downloadModelWithOptions:gemma-3-4b:HF_TOKEN:https://hf.co',
            'cancelDownload:gemma-3-4b',
            'cancelScriptRun',
            'countTokens:hello ferris',
            'measureConversationContextLedger:sys:user msg:1',
            'renderContextHudLabel:300',
            'captureLastRenderedPromptDiagnostic',
            'captureLastSubmittedSamplingDiagnostic',
            'getKeybindingsSnapshot:linux:vim = true',
            'setModalKeyContext:vim_normal:true',
            'importClaudeCodeKeybindingsJson:{"bindings":[]}',
            'inspectStudioSnapshot',
            'inspectStudioSnapshotJson:true',
          ]),
        );
      },
    );

    test(
      'FlutterHostDeviceBridge wires OS local model & mobile broadcast/intent FFI methods',
      () async {
        final List<String> calls = <String>[];
        const MethodChannel testChannel = MethodChannel(
          'test.ferrislm/host_device_bridge_l139_f1',
        );
        final FlutterHostDeviceBridge hostBridge = FlutterHostDeviceBridge(
          channel: testChannel,
          rustSyncBindings: HostDeviceRustSyncBindings(
            attachSystemHostDeviceBridge: () async {},
            syncHostDeviceStatus: ({
              required int batteryPercent,
              required bool isCharging,
              required String thermalState,
              required String networkType,
              required bool lowPowerMode,
              int availableRamBytes = 0,
              int freeStorageBytes = 0,
              bool isMetered = false,
            }) async {},
            syncHostDeviceLocation: ({
              required double latitudeDeg,
              required double longitudeDeg,
              double? altitudeM,
              double? accuracyM,
              String? streetAddress,
              String? city,
              String? postalCode,
              String? country,
              String? timezone,
              String motionState = 'stationary',
              bool headphonesConnected = false,
            }) async {},
            syncHostCalendarEvents: ({
              required List<Map<String, Object?>> events,
            }) async {},
            syncHostContacts: ({
              required List<Map<String, Object?>> contacts,
            }) async {},
            syncHostHealthSummary: ({
              required Map<String, Object?> summary,
            }) async {},
            syncHostOcrResult: ({
              required String pathOrUri,
              required Map<String, Object?> result,
            }) async {},
            drainCreatedCalendarEvents: () async =>
                const <Map<String, Object?>>[],
            drainLaunchedExternalIntents: () async =>
                const <Map<String, Object?>>[],
            setOsSystemModelEnabled: ({
              required String id,
              required bool enabled,
            }) async {
              calls.add('setOsSystemModelEnabled:$id:$enabled');
              return enabled;
            },
            parseTurnRoutingDirective: ({
              String? cloudPolicy,
              String? pinModelId,
              String? pinTier,
            }) async {
              calls.add(
                'parseTurnRoutingDirective:${cloudPolicy ?? "null"}:${pinModelId ?? "null"}:${pinTier ?? "null"}',
              );
              return const rust_catalogue.TurnRoutingDirective.pinTier(
                tier: rust_catalogue.ModelTierSlot.small,
              );
            },
            pushOsBroadcastEvent: ({
              required String action,
              String? senderPackage,
              String? dataUri,
              Map<String, Object?> extras = const <String, Object?>{},
            }) async {
              calls.add(
                'pushOsBroadcastEvent:$action:${senderPackage ?? "none"}:${extras["level"]}',
              );
              return 2;
            },
            pushInboundAiIntent: ({
              required rust_device.AiIntentKind kind,
              String? nativeIntentId,
              String? sourcePackage,
              String? instruction,
              String? selectedText,
              List<String> sharedUris = const <String>[],
              Map<String, Object?> extras = const <String, Object?>{},
              bool expectsReply = false,
            }) async {
              calls.add(
                'pushInboundAiIntent:${kind.wireKey}:${sourcePackage ?? "none"}:$selectedText:$expectsReply',
              );
              return rust_device.AiIntentEnvelope(
                intentId: 'intent-77',
                kind: kind,
                sourcePackage: sourcePackage,
                instruction: instruction,
                selectedText: selectedText,
                sharedUris: sharedUris,
                extras: extras,
                expectsReply: expectsReply,
                tainted: true,
              );
            },
            syncOsLocalModelAvailability: ({
              required rust_device.OsModelAvailability availability,
            }) async {
              calls.add(
                'syncOsLocalModelAvailability:${availability.runtimeKind.wireKey}:${availability.isAvailable}',
              );
            },
            probeOsLocalModelAvailability: () async {
              calls.add('probeOsLocalModelAvailability');
              return const rust_device.OsModelAvailability.available(
                runtimeKind:
                    rust_device.OsLocalModelRuntimeKind.iosFoundationModels,
                modelId: 'apple-fm-3b',
                maxContextTokens: 4096,
                supportsGuidedJson: true,
              );
            },
            submitOsLocalModelCompletion: ({
              required rust_device.OsTeacherCompletion completion,
            }) async {
              calls.add(
                'submitOsLocalModelCompletion:${completion.promptId}:${completion.modelId}',
              );
            },
            clearOsLocalModelCompletions: () async {
              calls.add('clearOsLocalModelCompletions');
            },
          ),
        );

        final bool enabledResult = await hostBridge.setOsSystemModelEnabled(
          id: 'os/apple-foundation-models',
          enabled: true,
        );
        expect(enabledResult, isTrue);

        final rust_catalogue.TurnRoutingDirective directive =
            await hostBridge.parseTurnRoutingDirective(
          cloudPolicy: 'local_only',
          pinTier: 'small',
        );
        expect(directive, isA<rust_catalogue.TurnRoutingPinTier>());

        final int matchedCount = await hostBridge.pushOsBroadcastEvent(
          action: 'android.intent.action.BATTERY_LOW',
          senderPackage: 'android',
          extras: const <String, Object?>{'level': 15},
        );
        expect(matchedCount, 2);

        final rust_device.AiIntentEnvelope envelope =
            await hostBridge.pushInboundAiIntent(
          kind: rust_device.AiIntentKind.processSelectedText,
          sourcePackage: 'com.android.chrome',
          selectedText: 'Refactor this function',
          expectsReply: true,
        );
        expect(envelope.intentId, 'intent-77');
        expect(envelope.tainted, isTrue);

        const rust_device.OsModelAvailability availability =
            rust_device.OsModelAvailability.available(
          runtimeKind:
              rust_device.OsLocalModelRuntimeKind.androidAiCoreGeminiNano,
          modelId: 'gemini-nano-v2',
          maxContextTokens: 4096,
          supportsGuidedJson: false,
        );
        await hostBridge.syncOsLocalModelAvailability(
          availability: availability,
        );

        final rust_device.OsModelAvailability probed =
            await hostBridge.probeOsLocalModelAvailability();
        expect(probed.isAvailable, isTrue);
        expect(
          probed.runtimeKind,
          rust_device.OsLocalModelRuntimeKind.iosFoundationModels,
        );

        await hostBridge.submitOsLocalModelCompletion(
          completion: const rust_device.OsTeacherCompletion(
            promptId: 'prompt-42',
            completionText: 'Rust ownership ensures memory safety.',
            runtimeKind:
                rust_device.OsLocalModelRuntimeKind.iosFoundationModels,
            modelId: 'apple-fm-3b',
          ),
        );

        await hostBridge.clearOsLocalModelCompletions();

        expect(
          calls,
          equals(<String>[
            'setOsSystemModelEnabled:os/apple-foundation-models:true',
            'parseTurnRoutingDirective:local_only:null:small',
            'pushOsBroadcastEvent:android.intent.action.BATTERY_LOW:android:15',
            'pushInboundAiIntent:process_selected_text:com.android.chrome:Refactor this function:true',
            'syncOsLocalModelAvailability:android_ai_core_gemini_nano:true',
            'probeOsLocalModelAvailability',
            'submitOsLocalModelCompletion:prompt-42:apple-fm-3b',
            'clearOsLocalModelCompletions',
          ]),
        );
      },
    );

    test(
      'default FFI functions fail loudly with StateError when RustLib is uninitialized and round-trip when initialized',
      () async {
        if (RustLib.instance.initialized) {
          RustLib.dispose();
        }

        expect(
          () => rust_model.downloadModelWithOptions(
            id: 'm',
            hubTokenEnv: 'HF_TOKEN',
          ),
          throwsA(isA<StateError>()),
        );
        await expectLater(
          () => rust_model.cancelDownload(id: 'm'),
          throwsA(isA<StateError>()),
        );
        await expectLater(
          () => rust_diag.countTokens(text: 'hello'),
          throwsA(isA<StateError>()),
        );
        await expectLater(
          () => rust_diag.measureConversationContextLedger(
            capacity: const rust_diag.ContextCapacityDto.known(4096),
          ),
          throwsA(isA<StateError>()),
        );
        await expectLater(
          () => rust_diag.renderContextHudLabel(
            ledger: const rust_diag.ContextLedgerDto(
              capacity: rust_diag.ContextCapacityDto.known(4096),
              zones: <rust_diag.ContextZoneUsageDto>[],
              used: 0,
            ),
          ),
          throwsA(isA<StateError>()),
        );
        await expectLater(
          () => rust_diag.captureLastRenderedPromptDiagnostic(),
          throwsA(isA<StateError>()),
        );
        await expectLater(
          () => rust_diag.captureLastSubmittedSamplingDiagnostic(),
          throwsA(isA<StateError>()),
        );
        await expectLater(
          () => rust_studio.inspectStudioSnapshot(),
          throwsA(isA<StateError>()),
        );
        await expectLater(
          () => rust_catalogue.setOsSystemModelEnabled(
            id: 'os/apple-foundation-models',
            enabled: true,
          ),
          throwsA(isA<StateError>()),
        );
        await expectLater(
          () => rust_catalogue.parseTurnRoutingDirective(pinModelId: 'qwen'),
          throwsA(isA<StateError>()),
        );
        await expectLater(
          () => rust_device.pushOsBroadcastEvent(action: 'act'),
          throwsA(isA<StateError>()),
        );
        await expectLater(
          () => rust_device.probeOsLocalModelAvailability(),
          throwsA(isA<StateError>()),
        );
        await expectLater(
          () => rust_training.planTrainingStudioJob(
            req: const rust_training.TrainingStudioJobRequestDto(
              workflow: 'post_train_chats',
              modelId: 'qwen',
              paramFilter: 'attn-router-lora',
              outputPath: 'adapters/out.safetensors',
            ),
          ),
          throwsA(isA<StateError>()),
        );
        await expectLater(
          () => rust_storage.scanStorage(),
          throwsA(isA<StateError>()),
        );
        await expectLater(
          () => rust_embedded.pairMeshNodeUri(
            uri: 'flm-node://pair?endpoint=http://127.0.0.1:8080/mcp&token=tok',
          ),
          throwsA(isA<StateError>()),
        );
        await expectLater(
          () => rust_pa.listPersonaMarkdownSlots(),
          throwsA(isA<StateError>()),
        );

        RustLib.initMock(api: _TestRustLibApi());
        try {
          final TurnControlAndHandoffFfiBridge defaultBridge =
              TurnControlAndHandoffFfiBridge();
          expect(
            await defaultBridge.countTokens('one two three'),
            greaterThanOrEqualTo(3),
          );
          final rust_diag.ContextLedgerDto ledger =
              await defaultBridge.measureConversationContextLedger(
            capacity: const rust_diag.ContextCapacityDto.known(4096),
            systemPrompt: 'system prompt',
            conversationText: 'hello world',
          );
          expect(ledger.used, greaterThanOrEqualTo(4));
          expect(
            await defaultBridge.renderContextHudLabel(ledger),
            contains('4096 tok'),
          );
          expect(await defaultBridge.cancelScriptRun(), isTrue);
          final Map<String, dynamic> kb =
              await defaultBridge.getKeybindingsSnapshot('linux');
          expect(kb['platform'], 'linux');
          final rust_studio.StudioSnapshot studio =
              await defaultBridge.inspectStudioSnapshot();
          expect(studio.workspaceRoot, '/workspace');

          const FlutterHostDeviceBridge defaultHostBridge =
              FlutterHostDeviceBridge();
          final bool enabled = await defaultHostBridge.setOsSystemModelEnabled(
            id: 'os/apple-foundation-models',
            enabled: true,
          );
          expect(enabled, isTrue);
          final rust_catalogue.TurnRoutingDirective parsed =
              await defaultHostBridge.parseTurnRoutingDirective(
            pinModelId: 'qwen2.5-coder',
          );
          expect(parsed, isA<rust_catalogue.TurnRoutingPinModel>());
          await defaultHostBridge.syncOsLocalModelAvailability(
            availability: const rust_device.OsModelAvailability.available(
              runtimeKind:
                  rust_device.OsLocalModelRuntimeKind.iosFoundationModels,
              modelId: 'apple-fm',
              maxContextTokens: 4096,
              supportsGuidedJson: true,
            ),
          );
          final rust_device.OsModelAvailability probed =
              await defaultHostBridge.probeOsLocalModelAvailability();
          expect(probed, isA<rust_device.OsModelAvailability>());
        } finally {
          RustLib.dispose();
        }
      },
    );
  });
}

// verification-level: V5
import 'dart:async';
import 'dart:ui' show AppExitResponse;

import 'package:ferrislm_app/main.dart'
    show
        activeDesktopLifecycleForTesting,
        activeDesktopLifecycleListenerForTesting,
        activeIosLifecycleHandlerForTesting,
        activeIosLifecycleListenerForTesting,
        configureDesktopLifecycle,
        configureIosLifecycle,
        resetMainLifecycleForTesting;
import 'package:ferrislm_app/src/core/platform/desktop_lifecycle.dart';
import 'package:ferrislm_app/src/core/platform/ios_lifecycle.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_mounted_workbench_section.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/chat_app_bar_title.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/presentation/multimodal_attachment_sheet.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/nerd_stats_data.dart';
import 'package:ferrislm_app/src/features/nerd_stats/state/nerd_stats_providers.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/rust/api/system.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';

const int _kStreamingDeltaCount = 25;
const int _kBytesPerGib = 1024 * 1024 * 1024;
const int _kMibPerGib = 1024;
const int _kDefault512MibBytes = 536870912;
const int _kClamped256MibBytes = 268435456;
const int _kReclaimed64MibBytes = 67108864;
const int _kReclaimed128MibBytes = 134217728;
const int _kReclaimed1MibBytes = 1048576;
const int _kTrimLevelUiHidden = 20;
const int _kTrimLevelBackground = 40;
const int _kTrimLevelModerate = 60;
const int _kLowRam4GibMib = 4096;
const double _kDesktopViewportWidth = 1280.0;
const double _kDesktopViewportHeight = 900.0;
const Duration _kCoalesceFlushTick = Duration(milliseconds: 25);

final class _ControlledStreamBackendService extends MockBackendService {
  final Stream<TurnEvent> Function(String conv, UserInput input) _onSend;

  _ControlledStreamBackendService({
    required Stream<TurnEvent> Function(String conv, UserInput input) onSend,
  })  : _onSend = onSend,
        super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  @override
  Stream<TurnEvent> send(String conv, UserInput input) => _onSend(conv, input);
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  tearDown(() {
    resetMainLifecycleForTesting();
    setDeviceTelemetryOverrideForTesting(null);
  });

  group('L177.D.1 — ChatScreen 60 FPS Streaming Rebuild Selectors', () {
    testWidgets(
      'streaming 25 content and reasoning deltas causes 0 AppBar or Workbench rebuilds, while title and isStreaming updates rebuild immediately',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(
          const Size(_kDesktopViewportWidth, _kDesktopViewportHeight),
        );
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final StreamController<TurnEvent> streamController =
            StreamController<TurnEvent>();
        addTearDown(() async {
          if (!streamController.isClosed) {
            await streamController.close();
          }
        });

        final _ControlledStreamBackendService backend =
            _ControlledStreamBackendService(
          onSend: (String conv, UserInput input) => streamController.stream,
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(home: ChatScreen()),
          ),
        );
        await tester.pumpAndSettle();

        unawaited(
          container
              .read(chatProvider.notifier)
              .sendMessage('Stream 25 tokens', const <AttachmentItem>[]),
        );
        await tester.pump();
        await tester.pump();

        streamController.add(
          const TurnStarted(turnId: 'turn_l177', messageId: 'msg_l177'),
        );
        await tester.pump(_kCoalesceFlushTick);

        int appBarRebuilds = 0;
        int workbenchRebuilds = 0;
        final RebuildDirtyWidgetCallback? prevHook = debugOnRebuildDirtyWidget;
        debugOnRebuildDirtyWidget = (Element element, bool builtOnce) {
          prevHook?.call(element, builtOnce);
          final Widget widget = element.widget;
          final String typeName = widget.runtimeType.toString();
          if (typeName == '_ChatScreenAppBar' || widget is ChatAppBarTitle) {
            appBarRebuilds++;
          }
          if (typeName == '_ChatWorkbenchSlot' ||
              widget is ChatMountedWorkbenchSection) {
            workbenchRebuilds++;
          }
        };
        addTearDown(() {
          debugOnRebuildDirtyWidget = prevHook;
        });

        final StringBuffer expectedText = StringBuffer();
        for (int i = 0; i < _kStreamingDeltaCount; i++) {
          final String chunk = 'delta_$i ';
          expectedText.write(chunk);
          streamController.add(TextDelta(chunk));
          await tester.pump(_kCoalesceFlushTick);
        }

        final ChatNotifier notifier = container.read(chatProvider.notifier);
        final ChatState afterTextDeltas = container.read(chatProvider);
        expect(
          afterTextDeltas.messages.last.content,
          equals(expectedText.toString()),
        );
        expect(appBarRebuilds, equals(0));
        expect(workbenchRebuilds, equals(0));

        // Pure reasoning text delta (without flipping reasoning.isGenerating) also causes 0 rebuilds.
        final ChatMessage lastMsg = afterTextDeltas.messages.last;
        notifier.state = afterTextDeltas.copyWith(
          messages: <ChatMessage>[
            ...afterTextDeltas.messages
                .sublist(0, afterTextDeltas.messages.length - 1),
            lastMsg.copyWith(
              reasoning: const ReasoningState(
                text: 'updated internal chain of thought',
                isGenerating: false,
              ),
            ),
          ],
        );
        await tester.pump();
        expect(appBarRebuilds, equals(0));
        expect(workbenchRebuilds, equals(0));

        // Updating conversationTitle immediately rebuilds AppBar.
        notifier.state = container.read(chatProvider).copyWith(
              conversationTitle: 'Renamed Streaming Session',
            );
        await tester.pump();
        expect(appBarRebuilds, greaterThan(0));
        expect(find.text('Renamed Streaming Session'), findsOneWidget);

        // Flipping isStreaming immediately rebuilds AppBar and Workbench.
        final int appBarBeforeStop = appBarRebuilds;
        notifier.state = container.read(chatProvider).copyWith(
              isStreaming: false,
            );
        await tester.pump();
        expect(appBarRebuilds, greaterThan(appBarBeforeStop));
        expect(workbenchRebuilds, greaterThan(0));
      },
    );
  });

  group('L177.D.1 — NerdStatsNotifier.handleTrimMemory Byte Units', () {
    test(
      'updates slotPoolTargetBytes from target_slot_pool_bytes and never overwrites 512 MiB target with slot count 64',
      () async {
        String currentPayload = '';
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            trimMemoryFfiCallbackProvider.overrideWithValue(({
              required int level,
            }) async {
              return currentPayload;
            }),
          ],
        );
        addTearDown(container.dispose);

        final NerdStatsNotifier notifier = container.read(
          nerdStatsNotifierProvider.notifier,
        );
        expect(
          container.read(nerdStatsNotifierProvider).slotPoolTargetBytes,
          equals(kDefaultSlotPoolTargetBytes),
        );
        expect(kDefaultSlotPoolTargetBytes, equals(_kDefault512MibBytes));

        // 1. No engine attached: target_slot_pool_cap = 64, target_slot_pool_bytes = 0 -> preserves 512 MiB.
        currentPayload = '{"prefix_entries_evicted":2,'
            '"madvise_bytes_reclaimed":$_kReclaimed64MibBytes,'
            '"target_slot_pool_cap":64,'
            '"target_slot_pool_bytes":0,'
            '"active_generation_preserved":true}';
        await notifier.handleTrimMemory(_kTrimLevelUiHidden);
        final NerdStatsData afterZeroBytes =
            container.read(nerdStatsNotifierProvider);
        expect(
            afterZeroBytes.slotPoolTargetBytes, equals(_kDefault512MibBytes));
        expect(
            afterZeroBytes.memoryReclaimedBytes, equals(_kReclaimed64MibBytes));

        // 2. Engine attached: target_slot_pool_cap = 64, target_slot_pool_bytes = 256 MiB -> updates to 256 MiB.
        currentPayload = '{"prefix_entries_evicted":4,'
            '"madvise_bytes_reclaimed":$_kReclaimed128MibBytes,'
            '"target_slot_pool_cap":64,'
            '"target_slot_pool_bytes":$_kClamped256MibBytes,'
            '"active_generation_preserved":true}';
        await notifier.handleTrimMemory(_kTrimLevelBackground);
        final NerdStatsData afterEngineTrim =
            container.read(nerdStatsNotifierProvider);
        expect(
            afterEngineTrim.slotPoolTargetBytes, equals(_kClamped256MibBytes));
        expect(afterEngineTrim.slotPoolTargetBytes, isNot(equals(64)));

        // 3. Payload omitting target_slot_pool_bytes with bare slot count 32 -> never overwrites 256 MiB with 32 B.
        currentPayload = '{"prefix_entries_evicted":1,'
            '"madvise_bytes_reclaimed":$_kReclaimed1MibBytes,'
            '"target_slot_pool_cap":32,'
            '"active_generation_preserved":true}';
        await notifier.handleTrimMemory(_kTrimLevelModerate);
        final NerdStatsData afterBareCap =
            container.read(nerdStatsNotifierProvider);
        expect(afterBareCap.slotPoolTargetBytes, equals(_kClamped256MibBytes));
        expect(afterBareCap.slotPoolTargetBytes, isNot(equals(32)));
      },
    );
  });

  group('L177.D.1 — Honest Probed Hardware Telemetry', () {
    test(
      'DefaultPlatformDetector with hasVulkan: false reports 0.0.0 and empty granted_features, and probeHardware invokes _ensureLookedUp',
      () {
        final DefaultPlatformDetector noVulkanDetector =
            DefaultPlatformDetector(
          platformOverride: TargetPlatformType.linux,
          telemetryProvider: () => const DeviceTelemetrySnapshot(
            totalMemoryBytes: 8 * _kBytesPerGib,
            availableMemoryBytes: 4 * _kBytesPerGib,
            availableVramMib: 0,
            gpuOrNpuName: '',
            vulkanAvailable: false,
            vulkanSupportStatus: VulkanSupportStatus.missing,
            cpuModel: 'Generic x86_64 CPU',
            cpuCores: 8,
          ),
        );

        final Map<String, dynamic> info = noVulkanDetector.getDeviceInfo();
        final Map<String, dynamic> gpu = info['gpu'] as Map<String, dynamic>;
        expect(gpu['has_vulkan'], isFalse);
        expect(gpu['name'], equals('CPU (No Vulkan ICD)'));
        expect(gpu['vulkan_api_version'], equals('0.0.0'));
        expect(info['granted_features'], equals(const <String>[]));

        // Verify probeHardware calls _ensureLookedUp() on first invocation.
        DynamicLibraryChatRuntimeService.instance.resetForTesting();
        expect(
          DynamicLibraryChatRuntimeService.instance.debugLookupAttempted,
          isFalse,
        );
        final HardwareProbeResult hostProbe = FrbChatEventFfi.probeHardware();
        expect(
          DynamicLibraryChatRuntimeService.instance.debugLookupAttempted,
          isTrue,
        );
        expect(hostProbe.totalRamMib, greaterThan(0));

        // Verify CPU-only JSON & detector probes never fabricate 8192 MiB VRAM or edge0-8b-q4.
        final HardwareProbeResult parsedCpuJson = HardwareProbeResult.fromJson(
          const <String, dynamic>{
            'available_vram_mib': 0,
            'available_ram_mib': _kLowRam4GibMib,
          },
        );
        expect(parsedCpuJson.availableVramMib, equals(0));
        expect(parsedCpuJson.gpuOrNpuName, equals('CPU (No Vulkan driver)'));
        expect(
          parsedCpuJson.recommendedModelPreset,
          equals('edge0-8b-streaming'),
        );
        expect(parsedCpuJson.hardwareTier, equals('class_s_streaming'));

        final HardwareProbeResult cpuDetectorProbe =
            FrbChatEventFfi.probeHardware(
          detector: noVulkanDetector,
        );
        expect(cpuDetectorProbe.availableVramMib, equals(0));
        expect(cpuDetectorProbe.availableRamMib, equals(4 * _kMibPerGib));
        expect(
          cpuDetectorProbe.recommendedModelPreset,
          equals('edge0-8b-streaming'),
        );
      },
    );
  });

  group('L177.D.1 — Lifecycle Wiring & Browser Webcam Visibility', () {
    test(
      'configureDesktopLifecycle and configureIosLifecycle retain listeners and invoke real FFI shutdown/trim hooks',
      () async {
        int shutdownCalls = 0;
        final DesktopLifecycleManager? desktopManager =
            await configureDesktopLifecycle(
          detector: const DefaultPlatformDetector(
            platformOverride: TargetPlatformType.linux,
            vulkanStatusOverride: VulkanSupportStatus.supported,
          ),
          isRustInitialized: () => true,
          shutdownAppFn: () async {
            shutdownCalls++;
          },
        );
        expect(desktopManager, isNotNull);
        expect(activeDesktopLifecycleForTesting, same(desktopManager));
        expect(activeDesktopLifecycleListenerForTesting, isNotNull);
        expect(desktopManager!.state, equals(LocalBackendState.ready));

        final AppExitResponse exitResponse =
            await WidgetsBinding.instance.handleRequestAppExit();
        expect(exitResponse, equals(AppExitResponse.exit));
        expect(shutdownCalls, equals(1));
        expect(desktopManager.state, equals(LocalBackendState.stopped));

        final List<int> trimLevels = <int>[];
        final IosLifecycleHandler? iosHandler = configureIosLifecycle(
          detector: const DefaultPlatformDetector(
            platformOverride: TargetPlatformType.ios,
          ),
          isRustInitialized: () => true,
          trimMemoryFn: ({required int level}) async {
            trimLevels.add(level);
            return '{"prefix_entries_evicted":1,"madvise_bytes_reclaimed":0,"target_slot_pool_cap":32,"target_slot_pool_bytes":0,"active_generation_preserved":true}';
          },
        );
        expect(iosHandler, isNotNull);
        expect(activeIosLifecycleHandlerForTesting, same(iosHandler));
        expect(activeIosLifecycleListenerForTesting, isNotNull);

        await iosHandler!.didEnterBackground();
        expect(
          trimLevels,
          equals(<int>[_kTrimLevelUiHidden, _kTrimLevelBackground]),
        );
        expect(iosHandler.state, equals(IosExecutionState.paused));
      },
    );

    testWidgets(
      'MultimodalAttachmentSheet enables camera capture on Web and mobile while hiding on native Desktop',
      (WidgetTester tester) async {
        for (final TargetPlatform platform in TargetPlatform.values) {
          expect(
            MultimodalAttachmentSheet.shouldShowCameraCapture(
              isWeb: true,
              platform: platform,
            ),
            isTrue,
          );
        }
        expect(
          MultimodalAttachmentSheet.shouldShowCameraCapture(
            isWeb: false,
            platform: TargetPlatform.linux,
          ),
          isFalse,
        );
        expect(
          MultimodalAttachmentSheet.shouldShowCameraCapture(
            isWeb: false,
            platform: TargetPlatform.macOS,
          ),
          isFalse,
        );
        expect(
          MultimodalAttachmentSheet.shouldShowCameraCapture(
            isWeb: false,
            platform: TargetPlatform.windows,
          ),
          isFalse,
        );
        expect(
          MultimodalAttachmentSheet.shouldShowCameraCapture(
            isWeb: false,
            platform: TargetPlatform.android,
          ),
          isTrue,
        );
        expect(
          MultimodalAttachmentSheet.shouldShowCameraCapture(
            isWeb: false,
            platform: TargetPlatform.iOS,
          ),
          isTrue,
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              theme: ThemeData(platform: TargetPlatform.android),
              home: const Scaffold(body: MultimodalAttachmentSheet()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const ValueKey<String>('attach_camera_photo_tile')),
          findsOneWidget,
        );
        expect(
          find.byKey(const ValueKey<String>('attach_camera_video_tile')),
          findsOneWidget,
        );
      },
    );
  });
}

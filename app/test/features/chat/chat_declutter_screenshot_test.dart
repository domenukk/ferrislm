import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_model_binding.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/providers/context_budget_provider.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

class _PinnedModelManagerNotifier extends ModelManagerNotifier {
  final ModelManagerState _pinned;

  _PinnedModelManagerNotifier(super.service, this._pinned) {
    state = _pinned;
  }

  @override
  Future<void> refreshCatalogue() async {
    state = _pinned;
  }

  @override
  Future<void> checkCapabilities() async {
    state = _pinned;
  }
}

class _PinnedChatNotifier extends ChatNotifier {
  _PinnedChatNotifier(super.service, ChatState initial) {
    state = initial;
  }
}

Future<void> _captureRepaintBoundary(
  GlobalKey boundaryKey,
  String targetPath,
) async {
  final RenderRepaintBoundary boundary =
      boundaryKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  final ui.Image image = await boundary.toImage(pixelRatio: 2.0);
  final ByteData? byteData = await image.toByteData(
    format: ui.ImageByteFormat.png,
  );
  if (byteData != null) {
    final File file = File(targetPath);
    await file.parent.create(recursive: true);
    await file.writeAsBytes(byteData.buffer.asUint8List());
  }
}

Future<void> _loadMaterialFonts() async {
  final String cacheRoot =
      File(Platform.resolvedExecutable).parent.parent.parent.path;
  final String fontsDir = Directory('$cacheRoot/material_fonts').existsSync()
      ? '$cacheRoot/material_fonts'
      : '$cacheRoot/artifacts/material_fonts';
  final Directory dir = Directory(fontsDir);
  if (!dir.existsSync()) {
    return;
  }

  for (final String family in <String>[
    'Roboto',
    'FlutterTest',
    'sans-serif',
    '.SF UI Text',
    '.SF Pro Text',
  ]) {
    final FontLoader loader = FontLoader(family);
    for (final String fontFile in <String>[
      'Roboto-Regular.ttf',
      'Roboto-Medium.ttf',
      'Roboto-Bold.ttf',
      'Roboto-Italic.ttf',
    ]) {
      final File f = File('$fontsDir/$fontFile');
      if (f.existsSync()) {
        final Uint8List bytes = await f.readAsBytes();
        loader.addFont(Future<ByteData>.value(ByteData.view(bytes.buffer)));
      }
    }
    await loader.load();
  }

  final File systemConsolas = File('C:/Windows/Fonts/consola.ttf');
  final File monoSource = systemConsolas.existsSync()
      ? systemConsolas
      : File('$fontsDir/Roboto-Regular.ttf');
  if (monoSource.existsSync()) {
    final Uint8List monoBytes = await monoSource.readAsBytes();
    for (final String monoFamily in <String>[
      'monospace',
      'RobotoMono',
      'JetBrains Mono',
      'Courier',
    ]) {
      final FontLoader monoLoader = FontLoader(monoFamily)
        ..addFont(Future<ByteData>.value(ByteData.view(monoBytes.buffer)));
      await monoLoader.load();
    }
  }

  final File iconsFile = File('$fontsDir/MaterialIcons-Regular.otf');
  if (iconsFile.existsSync()) {
    final FontLoader icons = FontLoader('MaterialIcons');
    final Uint8List bytes = await iconsFile.readAsBytes();
    icons.addFont(Future<ByteData>.value(ByteData.view(bytes.buffer)));
    await icons.load();
  }
}

ThemeData _buildDarkTheme() {
  final ThemeData base = AppTheme.dark();
  return base.copyWith(
    textTheme: base.textTheme.apply(fontFamily: 'Roboto'),
    appBarTheme: base.appBarTheme.copyWith(
      titleTextStyle: base.appBarTheme.titleTextStyle?.copyWith(
        fontFamily: 'Roboto',
      ),
    ),
  );
}

ThemeData _buildLightTheme() {
  final ThemeData base = AppTheme.light();
  return base.copyWith(
    textTheme: base.textTheme.apply(fontFamily: 'Roboto'),
    appBarTheme: base.appBarTheme.copyWith(
      titleTextStyle: base.appBarTheme.titleTextStyle?.copyWith(
        fontFamily: 'Roboto',
      ),
    ),
  );
}

const String _kMultiLinePythonSnippet =
    '''Certainly! Here is a sandboxed benchmark script you can run or expand directly:

```python
import sys
import time

def summarize_runtime(samples):
    total = sum(samples)
    avg = total / len(samples)
    peak = max(samples)
    return avg, peak

latencies_ms = [4.2, 3.9, 4.1, 3.8, 4.0, 3.7]
avg_ms, peak_ms = summarize_runtime(latencies_ms)
print(f"Python {sys.version.split()[0]} sandbox ready")
print(f"Mean decode step: {avg_ms:.2f} ms (peak {peak_ms:.2f} ms)")
for idx, val in enumerate(latencies_ms):
    print(f"  step[{idx}] = {val:.2f} ms")
print("Benchmark complete: 0 errors")
print("All assertions passed.")
print("Ready for next workload.")
```

Tap **Run** to execute in the sandbox or **Expand** to inspect all 20 lines.''';

void main() {
  final String artifactDir = Platform.environment['FLM_SCREENSHOT_DIR'] ??
      '${Directory.systemTemp.path}/flm_test_screenshots';

  testWidgets(
    'Captures decluttered chat screen screenshots on mobile viewport',
    (WidgetTester tester) async {
      await tester.runAsync(_loadMaterialFonts);

      tester.view.physicalSize = const Size(412 * 2, 915 * 2);
      tester.view.devicePixelRatio = 2.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      final mockService = MockBackendService();

      const model35b = ModelItem(
        id: 'edge0-35b',
        name: 'edge0-35b',
        description: 'MoE 35B Checkpoint',
        sizeBytes: 18000000000,
        capabilities: ModelModalityCapabilities(
          supportsVision: true,
          supportsAudio: true,
          supportsThinking: true,
          supportsTools: true,
        ),
        status: ModelStatus.ready,
      );

      final modelState = ModelManagerState(
        hasVulkan12: true,
        executionPath: ExecutionPath.gpuVulkan,
        catalogueState: ModelCatalogueLoadState.loaded,
        models: const <ModelItem>[model35b],
        activeModelId: 'edge0-35b',
      );

      // State 1: Active turn with KV Prefill
      final activeTurnChatState = ChatState(
        conversationTitle: 'can you run some python',
        isStreaming: true,
        totalTokens: 2180,
        messages: <ChatMessage>[
          ChatMessage(
            id: 'user_msg_1',
            role: MessageRole.user,
            content: 'can you run some python',
            createdAt: DateTime.now().subtract(const Duration(minutes: 1)),
          ),
          ChatMessage(
            id: 'asst_msg_1',
            role: MessageRole.assistant,
            content: '',
            isStreaming: true,
            createdAt: DateTime.now(),
            modelBinding: const MessageModelBinding(
              modelId: 'edge0-35b',
              backend: 'local_vulkan',
              reason: 'Auto · Deep',
              resolvedAtMs: 1700000000000,
            ),
          ),
        ],
      );

      const knownBudget = ContextBudgetKnown(
        maxTokens: 8192,
        baseline: BaselineContextBreakdown.zero,
      );

      final GlobalKey boundaryKey1 = GlobalKey();

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(mockService),
            modelManagerProvider.overrideWith(
              (ref) => _PinnedModelManagerNotifier(mockService, modelState),
            ),
            chatProvider.overrideWith(
              (ref) => _PinnedChatNotifier(mockService, activeTurnChatState),
            ),
            contextBudgetProvider.overrideWith((ref) => knownBudget),
            routerProvider.overrideWith(
              (ref) => AppRouterNotifier()..navigateTo(AppRoute.chat),
            ),
          ],
          child: RepaintBoundary(
            key: boundaryKey1,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: _buildDarkTheme(),
              home: const AdaptiveScaffold(),
            ),
          ),
        ),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 100));

      // Verify compact icon-only controls (zero redundant "Persona", "New", or "Think: Auto" pill text)
      expect(
        find.byKey(const Key('chat_appbar_tune_assistant_button')),
        findsOneWidget,
      );
      expect(find.text('Persona'), findsNothing);
      expect(find.byKey(const Key('appbar_new_chat_button')), findsOneWidget);
      expect(find.text('New'), findsNothing);
      expect(
        find.byKey(const Key('composer_thinking_mode_pill_container')),
        findsOneWidget,
      );
      expect(find.text('Think: Auto'), findsNothing);

      await tester.runAsync(() async {
        await _captureRepaintBoundary(
          boundaryKey1,
          '$artifactDir/decluttered_chat_mobile_active_turn.png',
        );
      });

      // State 2: Completed turn showing:
      // - Model provenance badge (`edge0-35b · Auto · Deep`)
      // - 18-line collapsible code block with `Run` and `Expand` buttons
      // - Inline run telemetry pill (`48.6 tok/s · 310ms`) in MessageActionsBar
      final completedTurnChatState = ChatState(
        conversationTitle: 'Python script execution',
        isStreaming: false,
        totalTokens: 2450,
        messages: <ChatMessage>[
          ChatMessage(
            id: 'user_msg_1',
            role: MessageRole.user,
            content: 'can you run some python',
            createdAt: DateTime.now().subtract(const Duration(minutes: 1)),
          ),
          ChatMessage(
            id: 'asst_msg_1',
            role: MessageRole.assistant,
            content: _kMultiLinePythonSnippet,
            isStreaming: false,
            createdAt: DateTime.now(),
            modelBinding: const MessageModelBinding(
              modelId: 'edge0-35b',
              backend: 'local_vulkan',
              reason: 'Auto · Deep',
              resolvedAtMs: 1700000000000,
            ),
            stats: const MessageStats(
              promptTokens: 34,
              completionTokens: 118,
              totalDuration: Duration(milliseconds: 310),
              tokensPerSecond: 48.6,
              modelId: 'edge0-35b',
            ),
          ),
        ],
      );

      final GlobalKey boundaryKey2 = GlobalKey();

      await tester.pumpWidget(
        ProviderScope(
          key: const ValueKey<String>('completed_state'),
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(mockService),
            modelManagerProvider.overrideWith(
              (ref) => _PinnedModelManagerNotifier(mockService, modelState),
            ),
            chatProvider.overrideWith(
              (ref) => _PinnedChatNotifier(mockService, completedTurnChatState),
            ),
            contextBudgetProvider.overrideWith((ref) => knownBudget),
            routerProvider.overrideWith(
              (ref) => AppRouterNotifier()..navigateTo(AppRoute.chat),
            ),
          ],
          child: RepaintBoundary(
            key: boundaryKey2,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: _buildDarkTheme(),
              home: const AdaptiveScaffold(),
            ),
          ),
        ),
      );
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 100));

      // Tap assistant bubble to reveal model badge and actions bar (L165.B.2)
      final bubbleToggle = find.byKey(const Key('toggle_actions_asst_msg_1'));
      final Offset toggleTopLeft = tester.getTopLeft(bubbleToggle);
      await tester.tapAt(toggleTopLeft + const Offset(20.0, 12.0));
      await tester.pumpAndSettle();

      // Verify model badge, code block Run/Expand/Collapse controls, and stats pill
      expect(find.byKey(const Key('message_model_badge')), findsOneWidget);
      expect(find.text('· Auto · Deep'), findsOneWidget);
      expect(find.byKey(const Key('code_run_button')), findsOneWidget);
      expect(find.byKey(const Key('code_expand_button')), findsOneWidget);
      expect(
        find.byKey(const Key('code_inline_collapse_toggle')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('message_stats_pill_asst_msg_1')),
        findsOneWidget,
      );

      await tester.runAsync(() async {
        await _captureRepaintBoundary(
          boundaryKey2,
          '$artifactDir/decluttered_chat_mobile_completed.png',
        );
      });

      // State 3: Tap `Run` on the Python code block to execute in sandbox & show live output,
      // and test multi-turn progressive collapse of older assistant action bars!
      await tester.tap(find.byKey(const Key('code_run_button')));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 250));
      expect(find.byKey(const Key('code_run_output_drawer')), findsOneWidget);

      // Also verify `Expand` opens the full untruncated code modal and close it
      await tester.ensureVisible(find.byKey(const Key('code_expand_button')));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('code_expand_button')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('code_expanded_modal')), findsOneWidget);
      await tester.tap(find.byIcon(Icons.close_rounded).last);
      await tester.pumpAndSettle();

      // Now simulate a 2nd user reply + completed assistant turn so Turn 1 auto-collapses its action bar
      final multiTurnChatState = ChatState(
        conversationTitle: 'Python script execution',
        isStreaming: false,
        totalTokens: 2610,
        messages: <ChatMessage>[
          ...completedTurnChatState.messages,
          ChatMessage(
            id: 'user_msg_2',
            role: MessageRole.user,
            content: 'Nice! What model ran that?',
            createdAt: DateTime.now(),
          ),
          ChatMessage(
            id: 'asst_msg_2',
            role: MessageRole.assistant,
            content:
                'Turn #1 ran on **edge0-35b** (`Auto · Deep` for code synthesis), while this quick follow-up routed to **qwen3-4b** (`Auto · Fast`).',
            isStreaming: false,
            createdAt: DateTime.now(),
            modelBinding: const MessageModelBinding(
              modelId: 'qwen3-4b',
              backend: 'local_vulkan',
              reason: 'Auto · Fast',
              resolvedAtMs: 1700000005000,
            ),
            stats: const MessageStats(
              promptTokens: 160,
              completionTokens: 32,
              totalDuration: Duration(milliseconds: 180),
              tokensPerSecond: 78.4,
              modelId: 'qwen3-4b',
            ),
          ),
        ],
      );

      final GlobalKey boundaryKeyMultiTurn = GlobalKey();
      await tester.pumpWidget(
        ProviderScope(
          key: const ValueKey<String>('multi_turn_state'),
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(mockService),
            modelManagerProvider.overrideWith(
              (ref) => _PinnedModelManagerNotifier(mockService, modelState),
            ),
            chatProvider.overrideWith(
              (ref) => _PinnedChatNotifier(mockService, multiTurnChatState),
            ),
            contextBudgetProvider.overrideWith((ref) => knownBudget),
            routerProvider.overrideWith(
              (ref) => AppRouterNotifier()..navigateTo(AppRoute.chat),
            ),
          ],
          child: RepaintBoundary(
            key: boundaryKeyMultiTurn,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: _buildDarkTheme(),
              home: const AdaptiveScaffold(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Tap Turn 2 assistant bubble to reveal actions bar (L165.B.2)
      final bubbleToggle2 = find.byKey(const Key('toggle_actions_asst_msg_2'));
      final Offset toggleTopLeft2 = tester.getTopLeft(bubbleToggle2);
      await tester.tapAt(toggleTopLeft2 + const Offset(20.0, 12.0));
      await tester.pumpAndSettle();

      // Turn 1's full action bar is now auto-collapsed while Turn 2's full action bar + stats pill is visible!
      expect(
        find.byKey(const Key('toggle_actions_asst_msg_1')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('message_stats_pill_asst_msg_1')),
        findsNothing,
      );
      expect(
        find.byKey(const Key('message_stats_pill_asst_msg_2')),
        findsOneWidget,
      );

      // Re-run the code block in Turn 1 so the screenshot shows BOTH live code output AND multi-turn collapsed state
      await tester.tap(find.byKey(const Key('code_run_button')));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 250));

      await tester.runAsync(() async {
        await _captureRepaintBoundary(
          boundaryKeyMultiTurn,
          '$artifactDir/decluttered_chat_mobile_typing_and_actions.png',
        );
      });

      if (find
          .byKey(const Key('code_run_output_clear'))
          .evaluate()
          .isNotEmpty) {
        await tester.tap(find.byKey(const Key('code_run_output_clear')));
        await tester.pumpAndSettle();
      }

      // Verify tapping `toggle_actions_asst_msg_1` re-expands Turn 1's full MessageActionsBar!
      await tester.drag(find.byType(Scrollable).first, const Offset(0, 300));
      await tester.pumpAndSettle();
      if (find
          .byKey(const Key('message_stats_pill_asst_msg_1'))
          .evaluate()
          .isEmpty) {
        final Offset turn1TopLeftPos = tester.getTopLeft(
          find.byKey(const Key('toggle_actions_asst_msg_1')),
        );
        await tester.tapAt(turn1TopLeftPos + const Offset(20.0, 12.0));
        await tester.pumpAndSettle();
      }
      expect(
        find.byKey(const Key('message_stats_pill_asst_msg_1')),
        findsOneWidget,
      );

      // State 4: Switch to the "Agents" bottom tab
      await tester.tap(find.byKey(BottomNavDestination.tasks.key));
      await tester.pumpAndSettle();

      await tester.runAsync(() async {
        await _captureRepaintBoundary(
          boundaryKeyMultiTurn,
          '$artifactDir/decluttered_agents_and_tasks_overview.png',
        );
      });

      // State 5: Switch to Settings -> Models to capture positive emerald-green acceleration banner
      await tester.tap(find.byKey(BottomNavDestination.settings.key));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('settings_open_models_button')));
      await tester.pumpAndSettle();

      await tester.runAsync(() async {
        await _captureRepaintBoundary(
          boundaryKeyMultiTurn,
          '$artifactDir/decluttered_models_green_acceleration.png',
        );
      });

      // State 6: Completed turn in Light theme
      final GlobalKey boundaryKeyLight = GlobalKey();
      await tester.pumpWidget(
        ProviderScope(
          key: const ValueKey<String>('light_state'),
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(mockService),
            modelManagerProvider.overrideWith(
              (ref) => _PinnedModelManagerNotifier(mockService, modelState),
            ),
            chatProvider.overrideWith(
              (ref) => _PinnedChatNotifier(mockService, completedTurnChatState),
            ),
            contextBudgetProvider.overrideWith((ref) => knownBudget),
            routerProvider.overrideWith(
              (ref) => AppRouterNotifier()..navigateTo(AppRoute.chat),
            ),
          ],
          child: RepaintBoundary(
            key: boundaryKeyLight,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: _buildLightTheme(),
              home: const AdaptiveScaffold(),
            ),
          ),
        ),
      );

      await tester.pump();
      await tester.pump(const Duration(milliseconds: 100));

      await tester.runAsync(() async {
        await _captureRepaintBoundary(
          boundaryKeyLight,
          '$artifactDir/decluttered_chat_light_theme.png',
        );
      });
    },
  );
}

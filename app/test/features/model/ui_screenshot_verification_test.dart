import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/nerd_stats_data.dart';
import 'package:ferrislm_app/src/features/nerd_stats/state/nerd_stats_providers.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

/// Notifier pinned to a hand-built [ModelManagerState] for deterministic screenshots.
///
/// The base class refreshes the catalogue and capability probe from the backend on
/// construction; this fixture keeps the pinned state so the captured frame is stable.
class _TestModelManagerNotifier extends ModelManagerNotifier {
  final ModelManagerState _pinned;

  _TestModelManagerNotifier(super.service, this._pinned) {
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

class _TestChatNotifier extends ChatNotifier {
  _TestChatNotifier(super.service, ChatState initial) {
    state = initial;
  }
}

class _TestNerdStatsNotifier extends NerdStatsNotifier {
  _TestNerdStatsNotifier(super.ref, NerdStatsData initial) {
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
  String? flutterRoot = Platform.environment['FLUTTER_ROOT'];
  if (flutterRoot == null || flutterRoot.isEmpty) {
    final ProcessResult result = Process.runSync('which', <String>['flutter']);
    if (result.exitCode == 0) {
      final String flutterBin = (result.stdout as String).trim();
      if (flutterBin.isNotEmpty) {
        final File resolved = File(File(flutterBin).resolveSymbolicLinksSync());
        flutterRoot = resolved.parent.parent.path;
      }
    }
  }
  if (flutterRoot == null || flutterRoot.isEmpty) {
    return;
  }
  final String fontsDir = '$flutterRoot/bin/cache/artifacts/material_fonts';
  final Directory dir = Directory(fontsDir);
  if (!dir.existsSync()) {
    return;
  }

  final FontLoader roboto = FontLoader('Roboto');
  final FontLoader mono = FontLoader('monospace');
  for (final String fontFile in <String>[
    'Roboto-Regular.ttf',
    'Roboto-Medium.ttf',
    'Roboto-Bold.ttf',
  ]) {
    final File f = File('$fontsDir/$fontFile');
    if (f.existsSync()) {
      final Uint8List bytes = await f.readAsBytes();
      roboto.addFont(Future<ByteData>.value(ByteData.view(bytes.buffer)));
      mono.addFont(Future<ByteData>.value(ByteData.view(bytes.buffer)));
    }
  }
  await roboto.load();
  await mono.load();

  final File iconsFile = File('$fontsDir/MaterialIcons-Regular.otf');
  if (iconsFile.existsSync()) {
    final FontLoader icons = FontLoader('MaterialIcons');
    final Uint8List bytes = await iconsFile.readAsBytes();
    icons.addFont(Future<ByteData>.value(ByteData.view(bytes.buffer)));
    await icons.load();
  }
}

ThemeData _buildTestDarkTheme() {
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

/// Text-only capability set shared by the screenshot fixture models.
const ModelModalityCapabilities _textOnlyCapabilities =
    ModelModalityCapabilities(
  supportsVision: false,
  supportsAudio: false,
  supportsThinking: true,
  supportsTools: true,
);

void main() {
  final String artifactDir =
      Platform.environment['FLM_SCREENSHOT_DIR'] ?? Directory.systemTemp.path;

  testWidgets(
    'Renders Pixel 9 Pro screenshots for Qwen3.5 9B download, ready state, and Nerd Stats HUD',
    (WidgetTester tester) async {
      await tester.runAsync(_loadMaterialFonts);

      tester.view.physicalSize = const Size(822, 1828);
      tester.view.devicePixelRatio = 2.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      final GlobalKey boundaryKey = GlobalKey();
      final MockBackendService mockService = MockBackendService();

      // 1. Model Manager with Qwen3.5 9B (qwen3.5-9b) actively downloading
      final downloadingState = ModelManagerState(
        hasVulkan12: true,
        executionPath: ExecutionPath.gpuVulkan,
        catalogueState: ModelCatalogueLoadState.loaded,
        usedDiskBytes: 2450 * 1024 * 1024,
        totalBudgetBytes: 16 * 1024 * 1024 * 1024,
        models: <ModelItem>[
          ModelItem(
            id: 'qwen3.5-9b',
            name: 'Qwen3.5 9B (4-bit)',
            description:
                'Qwen3.5 9B hybrid KDA/GQA 4-bit checkpoint (mlx-community/Qwen3.5-9B-MLX-4bit)',
            sizeBytes: 6421000000,
            capabilities: _textOnlyCapabilities,
            status: ModelStatus.downloading,
            progress: DownloadProgress.downloading(
              doneBytes: BigInt.from(2480000000),
              totalBytes: BigInt.from(6421000000),
              bytesPerS: 118.4 * 1024 * 1024,
              etaSecs: BigInt.from(33),
            ),
          ),
          const ModelItem(
            id: 'edge0-8b',
            name: 'Edge0-8B (Bailing V3 MoE)',
            description:
                'Primary 8B streaming-expert MoE checkpoint (~1.1 GB resident)',
            sizeBytes: 1153433600,
            capabilities: _textOnlyCapabilities,
            status: ModelStatus.ready,
          ),
        ],
      );

      await tester.pumpWidget(
        ProviderScope(
          key: const ValueKey<String>('step1'),
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(mockService),
            modelManagerProvider.overrideWith(
              (ref) => _TestModelManagerNotifier(mockService, downloadingState),
            ),
            routerProvider.overrideWith(
              (ref) => AppRouterNotifier()..navigateTo(AppRoute.models),
            ),
          ],
          child: RepaintBoundary(
            key: boundaryKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: _buildTestDarkTheme(),
              home: const AdaptiveScaffold(),
            ),
          ),
        ),
      );
      await tester.pump();
      await tester.runAsync(() async {
        await _captureRepaintBoundary(
          boundaryKey,
          '$artifactDir/pixel9pro_model_manager_9b_downloading.png',
        );
      });

      // 2. Model Manager with Qwen3.5 9B (qwen3.5-9b) Ready & Mounted
      final readyState = ModelManagerState(
        hasVulkan12: true,
        executionPath: ExecutionPath.gpuVulkan,
        catalogueState: ModelCatalogueLoadState.loaded,
        usedDiskBytes: 8671000000,
        totalBudgetBytes: 16 * 1024 * 1024 * 1024,
        models: const <ModelItem>[
          ModelItem(
            id: 'qwen3.5-9b',
            name: 'Qwen3.5 9B (4-bit)',
            description:
                'Qwen3.5 9B hybrid KDA/GQA 4-bit checkpoint (mlx-community/Qwen3.5-9B-MLX-4bit)',
            sizeBytes: 6421000000,
            capabilities: _textOnlyCapabilities,
            status: ModelStatus.ready,
          ),
          ModelItem(
            id: 'edge0-8b',
            name: 'Edge0-8B (Bailing V3 MoE)',
            description:
                'Primary 8B streaming-expert MoE checkpoint (~1.1 GB resident)',
            sizeBytes: 1153433600,
            capabilities: _textOnlyCapabilities,
            status: ModelStatus.ready,
          ),
        ],
      );

      final GlobalKey boundaryKey2 = GlobalKey();
      await tester.pumpWidget(
        ProviderScope(
          key: const ValueKey<String>('step2'),
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(mockService),
            modelManagerProvider.overrideWith(
              (ref) => _TestModelManagerNotifier(mockService, readyState),
            ),
            routerProvider.overrideWith(
              (ref) => AppRouterNotifier()..navigateTo(AppRoute.models),
            ),
          ],
          child: RepaintBoundary(
            key: boundaryKey2,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: _buildTestDarkTheme(),
              home: const AdaptiveScaffold(),
            ),
          ),
        ),
      );
      await tester.pump();
      await tester.runAsync(() async {
        await _captureRepaintBoundary(
          boundaryKey2,
          '$artifactDir/pixel9pro_model_manager_9b_ready.png',
        );
      });

      // 3. Chat Screen with Qwen3.5 9B response & Expanded Nerd Stats HUD
      final chatState = ChatState(
        conversationTitle: 'Qwen3.5 9B Benchmark',
        isStreaming: false,
        messages: <ChatMessage>[
          ChatMessage(
            id: 'msg-1',
            role: MessageRole.user,
            content:
                'Explain how Qwen3.5 9B hybrid KDA and full GQA layers cooperate during inference.',
            createdAt: DateTime(2026, 9, 17, 9, 30),
          ),
          ChatMessage(
            id: 'msg-2',
            role: MessageRole.assistant,
            content:
                'Qwen3.5-9B uses a 32-layer hybrid architecture combining **KDA (Key-Driven Attention)** linear-complexity recurrent layers with **Full GQA (Grouped-Query Attention)** layers at periodic intervals (`full_attention_interval = 4`).\n\n'
                '- **KDA Layers (24 layers):** Maintain compact fixed-size recurrent state, drastically reducing KV cache footprint and memory bandwidth during token decode.\n'
                '- **Full GQA Layers (8 layers):** Provide exact global retrieval over the full context window.',
            createdAt: DateTime(2026, 9, 17, 9, 30, 5),
            stats: const MessageStats(
              tokensPerSecond: 18.4,
              ttftMs: 412,
              totalTokens: 142,
            ),
          ),
        ],
      );

      final statsData = NerdStatsData.initial().copyWith(
        tokensPerSecond: 18.4,
        prefillTokensPerSecond: 146.2,
        ttftMs: 412.0,
        interTokenLatencyP50Ms: 54.3,
        interTokenLatencyP95Ms: 61.8,
        turnTokensIn: 48,
        turnTokensOut: 142,
        contextUsed: 190,
        contextBudget: 32768,
        hostRssMb: 6140.0,
        frameRasterMs: 2.8,
        thermalState: DeviceThermalState.nominal,
      );

      final GlobalKey boundaryKey3 = GlobalKey();
      await tester.pumpWidget(
        ProviderScope(
          key: const ValueKey<String>('step3'),
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(mockService),
            modelManagerProvider.overrideWith(
              (ref) => _TestModelManagerNotifier(mockService, readyState),
            ),
            chatProvider.overrideWith(
              (ref) => _TestChatNotifier(mockService, chatState),
            ),
            nerdStatsEnabledProvider.overrideWith((ref) => true),
            nerdStatsNotifierProvider.overrideWith(
              (ref) => _TestNerdStatsNotifier(ref, statsData),
            ),
            routerProvider.overrideWith(
              (ref) => AppRouterNotifier()..navigateTo(AppRoute.chat),
            ),
          ],
          child: RepaintBoundary(
            key: boundaryKey3,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: _buildTestDarkTheme(),
              home: const AdaptiveScaffold(),
            ),
          ),
        ),
      );
      await tester.pump();
      // Expand the NerdStatsHud
      await tester.tap(find.byIcon(Icons.speed));
      await tester.pump();

      await tester.runAsync(() async {
        await _captureRepaintBoundary(
          boundaryKey3,
          '$artifactDir/pixel9pro_chat_9b_nerd_stats_hud.png',
        );
      });
    },
  );
}

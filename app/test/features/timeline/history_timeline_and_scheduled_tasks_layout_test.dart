import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/tasks/presentation/scheduled_tasks_screen.dart';
import 'package:ferrislm_app/src/features/timeline/branch_graph_view.dart';
import 'package:ferrislm_app/src/features/timeline/presentation/history_and_timeline_screen.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

bool _fontsLoaded = false;

Future<void> _loadSdkFonts() async {
  if (_fontsLoaded) return;
  final Directory cacheDir =
      File(Platform.resolvedExecutable).parent.parent.parent;
  final String sdkCache =
      (Directory("${cacheDir.path}/material_fonts").existsSync()
          ? "${cacheDir.path}/material_fonts"
          : "${cacheDir.path}/artifacts/material_fonts");
  final Map<String, List<String>> families = <String, List<String>>{
    'Roboto': <String>[
      '$sdkCache/Roboto-Regular.ttf',
      '$sdkCache/Roboto-Medium.ttf',
      '$sdkCache/Roboto-Bold.ttf',
    ],
    'monospace': <String>[
      '$sdkCache/Roboto-Regular.ttf',
      '$sdkCache/Roboto-Medium.ttf',
      '$sdkCache/Roboto-Bold.ttf',
    ],
    'RobotoMono': <String>[
      '$sdkCache/Roboto-Regular.ttf',
      '$sdkCache/Roboto-Medium.ttf',
      '$sdkCache/Roboto-Bold.ttf',
    ],
    'MaterialIcons': <String>[
      '$sdkCache/MaterialIcons-Regular.otf',
    ],
  };

  for (final MapEntry<String, List<String>> entry in families.entries) {
    final FontLoader loader = FontLoader(entry.key);
    bool anyAdded = false;
    for (final String path in entry.value) {
      final File file = File(path);
      if (file.existsSync()) {
        final Uint8List bytes = await file.readAsBytes();
        loader.addFont(Future<ByteData>.value(ByteData.sublistView(bytes)));
        anyAdded = true;
      }
    }
    if (anyAdded) {
      await loader.load();
    }
  }
  _fontsLoaded = true;
}

Future<void> _capturePng(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  final String? outDir = Platform.environment['FLM_SCREENSHOT_DIR'];
  if (outDir == null || outDir.isEmpty) return;
  final RenderRepaintBoundary? boundary =
      repaintKey.currentContext?.findRenderObject() as RenderRepaintBoundary?;
  if (boundary == null) return;
  await tester.runAsync(() async {
    final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData == null) return;
    final File outFile = File('$outDir/$filename');
    await outFile.parent.create(recursive: true);
    await outFile.writeAsBytes(byteData.buffer.asUint8List());
  });
}

void main() {
  setUpAll(() async {
    await _loadSdkFonts();
  });

  final List<({String name, Size size})> viewports =
      <({String name, Size size})>[
    (name: 'desktop', size: const Size(1440, 900)),
    (name: 'tablet', size: const Size(834, 1194)),
    (name: 'phone', size: const Size(390, 844)),
  ];

  for (final ({String name, Size size}) vp in viewports) {
    testWidgets(
      'HistoryAndTimelineScreen and ScheduledTasksScreen render cleanly on ${vp.name}',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(vp.size);
        tester.view.physicalSize = vp.size;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() async {
          await tester.binding.setSurfaceSize(null);
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final GlobalKey rootKey = GlobalKey();
        final MockBackendService mockBackend = MockBackendService();
        final SandboxMemoryWorkspaceService sandboxWorkspace =
            SandboxMemoryWorkspaceService(
          files: const <String, Map<String, String>>{
            'sandbox': defaultWorkspaceStarterFiles,
          },
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(mockBackend),
            workspaceServiceProvider.overrideWithValue(sandboxWorkspace),
          ],
        );
        addTearDown(container.dispose);

        // 1. HistoryAndTimelineScreen (Conversations tab)
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: RepaintBoundary(
              key: rootKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const HistoryAndTimelineScreen(
                  initialTab: HistorySubTab.conversations,
                ),
              ),
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));

        expect(tester.takeException(), isNull);
        expect(
            find.byKey(const Key('history_new_chat_button')), findsOneWidget);

        await _capturePng(
          tester,
          rootKey,
          'history_conversations_screen_${vp.name}.png',
        );

        // 2. Switch to Checkpoints tab (BranchGraphView)
        final Finder checkpointsSegment =
            find.byIcon(Icons.account_tree_outlined).first;
        await tester.tap(checkpointsSegment);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));

        expect(tester.takeException(), isNull);
        expect(find.byType(BranchGraphView), findsOneWidget);

        await _capturePng(
          tester,
          rootKey,
          'history_checkpoints_screen_${vp.name}.png',
        );

        // 3. ScheduledTasksScreen (Agents & Tasks overview)
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: RepaintBoundary(
              key: rootKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const ScheduledTasksScreen(),
              ),
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 400));

        expect(tester.takeException(), isNull);

        await _capturePng(
          tester,
          rootKey,
          'scheduled_tasks_screen_${vp.name}.png',
        );
      },
    );
  }
}

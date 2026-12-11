import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/markdown_fullscreen_modal.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_list_view.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/ferris_avatar.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/providers/context_budget_provider.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

class _MockModelManagerNotifier extends ModelManagerNotifier {
  final ModelManagerState _mock;
  _MockModelManagerNotifier(super.service, this._mock) {
    state = _mock;
  }
}

class _MockChatNotifier extends ChatNotifier {
  _MockChatNotifier(super.service, ChatState initial) {
    state = initial;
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

Future<void> _captureRepaintBoundary(GlobalKey key, String path) async {
  final RenderRepaintBoundary? boundary =
      key.currentContext?.findRenderObject() as RenderRepaintBoundary?;
  if (boundary == null) return;
  final ui.Image image = await boundary.toImage(pixelRatio: 2.0);
  final ByteData? byteData =
      await image.toByteData(format: ui.ImageByteFormat.png);
  if (byteData != null) {
    final File file = File(path);
    await file.parent.create(recursive: true);
    await file.writeAsBytes(byteData.buffer.asUint8List());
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

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  final messages = <ChatMessage>[
    ChatMessage(
      id: 'msg-u1',
      role: MessageRole.user,
      content: 'Can you show me how to optimize GPU shader memory access?',
      createdAt: DateTime.now().subtract(const Duration(minutes: 5)),
    ),
    ChatMessage(
      id: 'msg-a1',
      role: MessageRole.assistant,
      content: '''### GPU Workgroup Memory Optimization

To maximize throughput across Apple Silicon & Vulkan:

1. **Coalesced Memory Access**: Ensure consecutive invocation threads access consecutive 32-bit words.
2. **Subgroup Shuffle / Ballots**: Avoid round-trips to workgroup shared memory when exchanging values across threads in the same subgroup.
3. **Double Buffering**: Overlap compute cycles with asynchronous global memory read staging.

```wgsl
var<workgroup> tile: array<vec4<f32>, 64>;
// Cooperative staging
tile[local_id.x] = input_buffer[global_id.x];
workgroupBarrier();
```

Enjoy zero-overhead streaming!''',
      createdAt: DateTime.now().subtract(const Duration(minutes: 4)),
    ),
  ];

  const mockModel = ModelItem(
    id: 'edge0-35b',
    name: 'edge0-35b',
    description: 'MoE 35B Preview Model',
    sizeBytes: 18000000000,
    capabilities: ModelModalityCapabilities(
      supportsVision: true,
      supportsAudio: true,
      supportsThinking: true,
      supportsTools: true,
    ),
    status: ModelStatus.ready,
  );

  final mockState = ModelManagerState(
    models: const <ModelItem>[mockModel],
    activeModelId: mockModel.id,
    hasVulkan12: true,
    executionPath: ExecutionPath.gpuVulkan,
    catalogueState: ModelCatalogueLoadState.loaded,
  );

  testWidgets(
      'Mobile chat bubble layout provides breathing room and smaller avatar',
      (WidgetTester tester) async {
    await tester.runAsync(_loadMaterialFonts);

    final captureKey = GlobalKey();

    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          backendServiceProvider.overrideWithValue(MockBackendService()),
          modelManagerProvider.overrideWith(
            (ref) => _MockModelManagerNotifier(MockBackendService(), mockState),
          ),
          contextBudgetProvider.overrideWithValue(
            const ContextBudgetKnown(
              maxTokens: 131072,
              baseline: BaselineContextBreakdown.zero,
            ),
          ),
        ],
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: _buildDarkTheme(),
          home: MediaQuery(
            data:
                const MediaQueryData(size: Size(390, 844)), // iPhone 14/15 size
            child: RepaintBoundary(
              key: captureKey,
              child: Scaffold(
                body: SingleChildScrollView(
                  padding: const EdgeInsets.symmetric(vertical: 12.0),
                  child: Column(
                    children: [
                      MessageBubble(
                        message: ChatMessage(
                          id: 'msg-u0',
                          role: MessageRole.user,
                          content: 'What is the capital of France?',
                          createdAt: DateTime.now().subtract(
                            const Duration(minutes: 6),
                          ),
                        ),
                        turnNumber: 1,
                        promptNumber: 1,
                      ),
                      MessageBubble(
                        message: ChatMessage(
                          id: 'msg-a0',
                          role: MessageRole.assistant,
                          content: 'The capital city of France is Paris.',
                          createdAt: DateTime.now().subtract(
                            const Duration(minutes: 5, seconds: 40),
                          ),
                        ),
                        turnNumber: 2,
                        isLatestAssistant: false,
                      ),
                      MessageBubble(
                        message: messages[0],
                        turnNumber: 3,
                        promptNumber: 2,
                      ),
                      MessageBubble(
                        message: messages[1],
                        turnNumber: 4,
                        isLatestAssistant: true,
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    // Capture default 2-turn untap state (only 1 perched Ferris on the latest turn, 0px header rows)
    await tester.runAsync(() async {
      await _captureRepaintBoundary(
        captureKey,
        '${Platform.environment['FLM_SCREENSHOT_DIR'] ?? Directory.systemTemp.path}/mobile_chat_two_turns_perched_ferris.png',
      );
    });

    // Tap the assistant bubble to reveal header metadata and actions
    await tester.tap(find.textContaining('GPU Workgroup Memory Optimization'));
    await tester.pumpAndSettle();

    // Verify compact unboxed avatar renders consistently on assistant turns (26.0 on mobile)
    final avatarFinder = find.byType(FerrisAvatar);
    expect(avatarFinder, findsNWidgets(2));
    final FerrisAvatar avatar = tester.widget(avatarFinder.last);
    expect(avatar.size, 26.0);

    // Verify Expand button exists on assistant bubble
    final expandBtn = find.byKey(const Key('bubble_fullscreen_btn_msg-a1'));
    expect(expandBtn, findsOneWidget);

    // Capture screenshot with fonts and icons loaded
    await tester.runAsync(() async {
      await _captureRepaintBoundary(
        captureKey,
        '${Platform.environment['FLM_SCREENSHOT_DIR'] ?? Directory.systemTemp.path}/mobile_chat_breathing_room.png',
      );
    });
  });

  testWidgets('Tapping Expand button opens MarkdownFullscreenModal',
      (WidgetTester tester) async {
    await tester.runAsync(_loadMaterialFonts);

    final captureAppKey = GlobalKey();

    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          backendServiceProvider.overrideWithValue(MockBackendService()),
          modelManagerProvider.overrideWith(
            (ref) => _MockModelManagerNotifier(MockBackendService(), mockState),
          ),
          contextBudgetProvider.overrideWithValue(
            const ContextBudgetKnown(
              maxTokens: 131072,
              baseline: BaselineContextBreakdown.zero,
            ),
          ),
        ],
        child: RepaintBoundary(
          key: captureAppKey,
          child: MaterialApp(
            debugShowCheckedModeBanner: false,
            theme: _buildDarkTheme(),
            home: MediaQuery(
              data: const MediaQueryData(size: Size(390, 844)),
              child: Scaffold(
                body: SingleChildScrollView(
                  child: MessageBubble(
                    message: messages[1],
                    turnNumber: 2,
                    isLatestAssistant: true,
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    // Tap bubble to reveal header actions (L165.B.2 on-selection metadata)
    final bubbleToggle = find.byKey(const Key('toggle_actions_msg-a1'));
    final Offset topLeft = tester.getTopLeft(bubbleToggle);
    await tester.tapAt(topLeft + const Offset(20.0, 12.0));
    await tester.pumpAndSettle();

    final expandBtn = find.byKey(const Key('bubble_fullscreen_btn_msg-a1'));
    expect(expandBtn, findsOneWidget);
    await tester.tap(expandBtn);
    await tester.pumpAndSettle();

    // Verify full screen modal is now open
    expect(find.byType(MarkdownFullscreenModal), findsOneWidget);
    expect(find.text('Assistant Response'), findsOneWidget);

    // Capture screenshot of fullscreen markdown modal
    await tester.runAsync(() async {
      await _captureRepaintBoundary(
        captureAppKey,
        '${Platform.environment['FLM_SCREENSHOT_DIR'] ?? Directory.systemTemp.path}/fullscreen_markdown_viewer.png',
      );
    });

    // Verify toggle raw/rendered
    final toggleRawBtn = find.byTooltip('Raw Markdown');
    expect(toggleRawBtn, findsOneWidget);
    await tester.tap(toggleRawBtn);
    await tester.pumpAndSettle();
    expect(find.byTooltip('Rendered View'), findsOneWidget);
  });

  testWidgets(
      'MessageListView top padding is constant so background does not jump',
      (WidgetTester tester) async {
    final controller = ScrollController();
    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          backendServiceProvider.overrideWithValue(MockBackendService()),
          modelManagerProvider.overrideWith(
            (ref) => _MockModelManagerNotifier(MockBackendService(), mockState),
          ),
          contextBudgetProvider.overrideWithValue(
            const ContextBudgetKnown(
              maxTokens: 131072,
              baseline: BaselineContextBreakdown.zero,
            ),
          ),
          chatProvider.overrideWith(
            (ref) => _MockChatNotifier(
              MockBackendService(),
              ChatState(
                conversationId: 'test-conv',
                messages: messages,
              ),
            ),
          ),
        ],
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: _buildDarkTheme(),
          home: Scaffold(
            body: MessageListView(
              messages: messages,
              scrollController: controller,
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    final listViewFinder = find.byType(ListView);
    expect(listViewFinder, findsOneWidget);
    final ListView listView = tester.widget(listViewFinder);
    final EdgeInsets padding = listView.padding as EdgeInsets;
    expect(padding.top, LayoutConstants.spacingSmall);
  });

  testWidgets(
      'Desktop chat layout captures pinned prompt and floating navigation pill',
      (WidgetTester tester) async {
    await tester.runAsync(_loadMaterialFonts);

    final controller = ScrollController();
    final desktopKey = GlobalKey();

    final manyMessages = <ChatMessage>[
      for (int i = 0; i < 15; i++)
        ChatMessage(
          id: 'hist_$i',
          role: i % 2 == 0 ? MessageRole.user : MessageRole.assistant,
          content:
              'Message $i explaining deep inference pipeline details and token metrics across layers.',
          createdAt: DateTime.now().subtract(Duration(minutes: 30 - i)),
        ),
      messages[0],
      messages[1],
    ];

    await tester.pumpWidget(
      ProviderScope(
        overrides: [
          backendServiceProvider.overrideWithValue(MockBackendService()),
          modelManagerProvider.overrideWith(
            (ref) => _MockModelManagerNotifier(MockBackendService(), mockState),
          ),
          contextBudgetProvider.overrideWithValue(
            const ContextBudgetKnown(
              maxTokens: 131072,
              baseline: BaselineContextBreakdown.zero,
            ),
          ),
          chatProvider.overrideWith(
            (ref) => _MockChatNotifier(
              MockBackendService(),
              ChatState(
                conversationId: 'test-conv',
                messages: manyMessages,
              ),
            ),
          ),
        ],
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: _buildDarkTheme(),
          home: MediaQuery(
            data: const MediaQueryData(size: Size(1024, 768)),
            child: Scaffold(
              body: RepaintBoundary(
                key: desktopKey,
                child: MessageListView(
                  messages: manyMessages,
                  scrollController: controller,
                ),
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    // Scroll up so pinned header and jump-to-latest button appear
    controller.jumpTo(200.0);
    await tester.pumpAndSettle();

    await tester.runAsync(() async {
      await _captureRepaintBoundary(
        desktopKey,
        '${Platform.environment['FLM_SCREENSHOT_DIR'] ?? Directory.systemTemp.path}/desktop_chat_pinned_prompt.png',
      );
    });
  });
}

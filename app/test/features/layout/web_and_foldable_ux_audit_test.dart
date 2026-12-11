import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/services.dart';

import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_view.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/chat_composer.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/reasoning/presentation/reasoning_card.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_visualization.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_visualization_cards.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

String get _artifactDir =>
    Platform.environment['FLM_SCREENSHOT_DIR'] ?? Directory.systemTemp.path;

Future<void> _captureScreenshot(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String outputPath,
) async {
  await tester.runAsync(() async {
    final boundary = boundaryKey.currentContext?.findRenderObject()
        as RenderRepaintBoundary?;
    if (boundary == null) return;
    final image = await boundary.toImage(pixelRatio: 1.0);
    final byteData = await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData == null) return;
    final buffer = byteData.buffer.asUint8List();
    final file = File(outputPath);
    await file.parent.create(recursive: true);
    await file.writeAsBytes(buffer);
  });
}

String get _materialFontsDir {
  final String? flutterRoot = Platform.environment['FLUTTER_ROOT'];
  if (flutterRoot != null && flutterRoot.isNotEmpty) {
    return '$flutterRoot/bin/cache/artifacts/material_fonts';
  }
  final Directory cacheDir =
      File(Platform.resolvedExecutable).parent.parent.parent;
  return (Directory("${cacheDir.path}/material_fonts").existsSync()
      ? "${cacheDir.path}/material_fonts"
      : "${cacheDir.path}/artifacts/material_fonts");
}

const List<String> _robotoFiles = <String>[
  'Roboto-Regular.ttf',
  'Roboto-Medium.ttf',
  'Roboto-Bold.ttf',
  'Roboto-Italic.ttf',
];

const String _materialIconsFile = 'MaterialIcons-Regular.otf';

const List<String> _robotoAliases = <String>[
  'Roboto',
  'monospace',
  'RobotoMono',
  'JetBrains Mono',
  'Courier',
];

Future<ByteData> _requireFontBytes(String fileName) async {
  final file = File('$_materialFontsDir/$fileName');
  if (!file.existsSync()) {
    throw StateError('Required font file missing: ${file.path}');
  }
  final bytes = await file.readAsBytes();
  return ByteData.sublistView(bytes);
}

Future<void> _loadRealFonts() async {
  final fontsDir = Directory(_materialFontsDir);
  if (!fontsDir.existsSync()) return;

  for (final family in _robotoAliases) {
    final loader = FontLoader(family);
    for (final file in _robotoFiles) {
      loader.addFont(_requireFontBytes(file));
    }
    await loader.load();
  }

  final iconLoader = FontLoader('MaterialIcons');
  iconLoader.addFont(_requireFontBytes(_materialIconsFile));
  await iconLoader.load();
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUpAll(() async {
    await _loadRealFonts();
  });

  group('Web & Foldable Form Factor Autonomous UX Verification', () {
    testWidgets(
      'Web Browser Mode (1920x1080): Agentic Reasoning, Subagent Tree & Unified Diff View',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1920, 1080);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final boundaryKey = GlobalKey();

        final diffHunks = <DiffHunk>[
          DiffHunk(
            header: '@@ -42,8 +42,12 @@ impl KvCachePartition',
            lines: <DiffHunkLine>[
              DiffHunkLine(
                kind: DiffLineKind.context,
                lineNumberBefore: 42,
                lineNumberAfter: 42,
                text: '    pub fn acquire_lock(&self) -> Result<CacheGuard> {',
              ),
              DiffHunkLine(
                kind: DiffLineKind.removed,
                lineNumberBefore: 43,
                lineNumberAfter: null,
                text: '        let guard = self.mutex.lock().unwrap();',
              ),
              DiffHunkLine(
                kind: DiffLineKind.added,
                lineNumberBefore: null,
                lineNumberAfter: 43,
                text: '        let guard = match self.rwlock.try_read() {',
              ),
              DiffHunkLine(
                kind: DiffLineKind.added,
                lineNumberBefore: null,
                lineNumberAfter: 44,
                text: '            Some(g) => g,',
              ),
              DiffHunkLine(
                kind: DiffLineKind.added,
                lineNumberBefore: null,
                lineNumberAfter: 45,
                text: '            None => self.rwlock.read(),',
              ),
              DiffHunkLine(
                kind: DiffLineKind.added,
                lineNumberBefore: null,
                lineNumberAfter: 46,
                text: '        };',
              ),
              DiffHunkLine(
                kind: DiffLineKind.context,
                lineNumberBefore: 44,
                lineNumberAfter: 47,
                text: '        Ok(CacheGuard::new(guard))',
              ),
              DiffHunkLine(
                kind: DiffLineKind.context,
                lineNumberBefore: 45,
                lineNumberAfter: 48,
                text: '    }',
              ),
            ],
          ),
        ];

        const subagentNodes = <SubagentTreeNodeItem>[
          SubagentTreeNodeItem(
            subagentId: 'sub-coord-0',
            role: 'Orchestrator Lead',
            statusBadge: 'completed',
            tokensPerSec: 48.2,
            modelTier: 'reasoning',
            stepLogs: <String>[
              'Triage task -> Dispatched AST analyzer & test runner',
              'Verified zero deadlocks in partitioned cache benchmarks',
            ],
            canStop: false,
          ),
          SubagentTreeNodeItem(
            subagentId: 'sub-ast-1',
            role: 'Codebase AST Analyzer',
            statusBadge: 'completed',
            tokensPerSec: 54.0,
            modelTier: 'fast',
            stepLogs: <String>[
              'Parsed 14 call sites of acquire_lock in crates/flm-common',
              'Confirmed all call sites are read-dominated during generation',
            ],
            canStop: false,
          ),
          SubagentTreeNodeItem(
            subagentId: 'sub-test-2',
            role: 'Sandboxed Test Runner',
            statusBadge: 'running',
            tokensPerSec: 36.5,
            modelTier: 'inherit',
            stepLogs: <String>[
              'Running cargo test -p flm-common --test kv_cache_concurrency',
              '4/4 threads synchronized, 0 contention pauses recorded',
            ],
            canStop: true,
          ),
        ];

        const reasoningState = ReasoningState(
          text: '''
### Plan & Strategy
1. **Analyze Contention**:
   - `KvCachePartition::acquire_lock` previously held an exclusive `std::sync::Mutex`.
   - Generation decoders only read KV cache pages; writes only happen on context prompt ingest.
2. **Switch to Read-Write Lock**:
   - Replaced mutex with `parking_lot::RwLock`.
   - Use `try_read()` fast path with deterministic fallback.
3. **Verification**:
   - Spawning `flm-common` concurrent stress harness.
''',
          isGenerating: false,
          isCollapsed: false,
          tokenCount: 312,
          elapsedDuration: Duration(seconds: 1, milliseconds: 420),
        );

        final testMessages = <ChatMessage>[
          ChatMessage(
            id: 'msg_u1',
            role: MessageRole.user,
            content:
                'Refactor the KV cache lock contention in crates/flm-common and run tests.',
            createdAt: DateTime.now().subtract(const Duration(minutes: 2)),
          ),
          ChatMessage(
            id: 'msg_a1',
            role: MessageRole.assistant,
            content:
                'I have refactored `crates/flm-common/src/kv_cache.rs` to replace the exclusive Mutex with an optimistic `RwLock` and spawned a verification subagent.',
            reasoning: reasoningState,
            createdAt: DateTime.now().subtract(const Duration(seconds: 45)),
          ),
        ];

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(MockBackendService()),
              chatProvider.overrideWith(
                (ref) => ChatNotifier(MockBackendService())
                  ..state = ChatState(
                    conversationId: 'conv-refactor-kv',
                    messages: testMessages,
                  ),
              ),
            ],
            child: RepaintBoundary(
              key: boundaryKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: Scaffold(
                  body: Row(
                    children: <Widget>[
                      // Navigation rail
                      NavigationRail(
                        selectedIndex: 0,
                        destinations: const <NavigationRailDestination>[
                          NavigationRailDestination(
                            icon: Icon(Icons.chat_bubble_outline),
                            selectedIcon: Icon(Icons.chat_bubble),
                            label: Text('Chat'),
                          ),
                          NavigationRailDestination(
                            icon: Icon(Icons.dashboard_outlined),
                            selectedIcon: Icon(Icons.dashboard),
                            label: Text('Studio'),
                          ),
                          NavigationRailDestination(
                            icon: Icon(Icons.terminal_outlined),
                            selectedIcon: Icon(Icons.terminal),
                            label: Text('Terminal'),
                          ),
                          NavigationRailDestination(
                            icon: Icon(Icons.settings_outlined),
                            selectedIcon: Icon(Icons.settings),
                            label: Text('Settings'),
                          ),
                        ],
                      ),
                      const VerticalDivider(width: 1),
                      // Conversation sidebar
                      SizedBox(
                        width: 260,
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: <Widget>[
                            Padding(
                              padding: const EdgeInsets.all(12),
                              child: FilledButton.icon(
                                onPressed: () {},
                                icon: const Icon(Icons.add, size: 18),
                                label: const Text('New Chat'),
                              ),
                            ),
                            const ListTile(
                              selected: true,
                              leading: Icon(Icons.chat_outlined, size: 18),
                              title: Text(
                                'KV Cache Concurrency',
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                              ),
                              subtitle: Text('2 msgs · 312 tokens'),
                            ),
                          ],
                        ),
                      ),
                      const VerticalDivider(width: 1),
                      // Main Chat Canvas with Cards
                      Expanded(
                        flex: 5,
                        child: Column(
                          children: <Widget>[
                            Expanded(
                              child: ListView(
                                padding: const EdgeInsets.all(16),
                                children: <Widget>[
                                  // User turn
                                  Align(
                                    alignment: Alignment.centerRight,
                                    child: Container(
                                      padding: const EdgeInsets.all(12),
                                      decoration: BoxDecoration(
                                        color: ThemeConstants.primarySeedColor
                                            .withOpacity(0.18),
                                        borderRadius: BorderRadius.circular(12),
                                        border: Border.all(
                                          color: ThemeConstants.primarySeedColor
                                              .withOpacity(0.4),
                                        ),
                                      ),
                                      child: const Text(
                                        'Refactor the KV cache lock contention in crates/flm-common and run tests.',
                                      ),
                                    ),
                                  ),
                                  const SizedBox(height: 16),
                                  // Assistant turn
                                  ReasoningCard(
                                    reasoning: reasoningState,
                                  ),
                                  const SizedBox(height: 12),
                                  const SubagentTreeCard(
                                    parentRunId: 'run_kv_opt_01',
                                    nodes: subagentNodes,
                                  ),
                                  const SizedBox(height: 12),
                                  DiffViewerCard(
                                    filePath:
                                        'crates/flm-common/src/kv_cache.rs',
                                    lines:
                                        DiffViewerLineItem.fromHunks(diffHunks),
                                    linesAdded: 4,
                                    linesRemoved: 1,
                                  ),
                                  const SizedBox(height: 12),
                                  Container(
                                    padding: const EdgeInsets.all(12),
                                    decoration: BoxDecoration(
                                      color: Colors.black26,
                                      borderRadius: BorderRadius.circular(8),
                                    ),
                                    child: const Text(
                                      'I have refactored `crates/flm-common/src/kv_cache.rs` to replace the exclusive Mutex with an optimistic `RwLock` and spawned a verification subagent.',
                                    ),
                                  ),
                                ],
                              ),
                            ),
                            const Divider(height: 1),
                            // Composer bar
                            Padding(
                              padding: const EdgeInsets.all(12),
                              child: Row(
                                children: <Widget>[
                                  IconButton(
                                    icon: const Icon(Icons.attach_file),
                                    onPressed: () {},
                                  ),
                                  Expanded(
                                    child: TextField(
                                      decoration: InputDecoration(
                                        hintText:
                                            'Ask or give follow-up instructions...',
                                        border: OutlineInputBorder(
                                          borderRadius:
                                              BorderRadius.circular(8),
                                        ),
                                        contentPadding:
                                            const EdgeInsets.symmetric(
                                          horizontal: 12,
                                          vertical: 10,
                                        ),
                                      ),
                                    ),
                                  ),
                                  const SizedBox(width: 8),
                                  FilledButton(
                                    onPressed: () {},
                                    child: const Icon(Icons.send_rounded,
                                        size: 18),
                                  ),
                                ],
                              ),
                            ),
                          ],
                        ),
                      ),
                      const VerticalDivider(width: 1),
                      // Right Workbench pane (Diffs & Review tab)
                      Expanded(
                        flex: 4,
                        child: Container(
                          color: const Color(0xFF161214),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.stretch,
                            children: <Widget>[
                              Container(
                                padding: const EdgeInsets.symmetric(
                                  horizontal: 16,
                                  vertical: 12,
                                ),
                                decoration: const BoxDecoration(
                                  border: Border(
                                      bottom:
                                          BorderSide(color: Colors.white12)),
                                ),
                                child: Row(
                                  children: <Widget>[
                                    const Icon(Icons.difference_outlined,
                                        size: 18),
                                    const SizedBox(width: 8),
                                    const Text(
                                      'Workspace Diffs (1 file changed)',
                                      style: TextStyle(
                                          fontWeight: FontWeight.bold),
                                    ),
                                    const Spacer(),
                                    Chip(
                                      label: const Text('+4 / -1'),
                                      backgroundColor: ThemeConstants
                                          .budgetGreenColor
                                          .withOpacity(0.2),
                                      visualDensity: VisualDensity.compact,
                                    ),
                                  ],
                                ),
                              ),
                              Expanded(
                                child: SingleChildScrollView(
                                  padding: const EdgeInsets.all(12),
                                  child: DiffViewerCard(
                                    filePath:
                                        'crates/flm-common/src/kv_cache.rs',
                                    lines:
                                        DiffViewerLineItem.fromHunks(diffHunks),
                                    linesAdded: 4,
                                    linesRemoved: 1,
                                  ),
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(ReasoningCard), findsOneWidget);
        expect(find.byType(SubagentTreeCard), findsOneWidget);
        expect(find.byType(DiffViewerCard), findsNWidgets(2));
        expect(find.text('Orchestrator Lead'), findsOneWidget);
        expect(find.text('reasoning · 48.2 tok/s'), findsOneWidget);
        expect(find.text('Codebase AST Analyzer'), findsOneWidget);
        expect(find.text('fast · 54.0 tok/s'), findsOneWidget);

        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/web_01_browser_agentic_reasoning_and_diffs.png',
        );
      },
    );

    testWidgets(
      'Foldable Dual-Pane Viewport (884x1104): Master-Detail Chat & File Editor',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1768, 2208); // 884x1104 @ 2.0x
        tester.view.devicePixelRatio = 2.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final boundaryKey = GlobalKey();

        const fileRecord = ProjectFileItem(
          path: '/workspace/src/lib.rs',
          name: 'lib.rs',
          isDirectory: false,
          sizeBytes: 1240,
          content: '''// High performance partitioned KV cache
use parking_lot::RwLock;

pub struct KvCachePartition {
    rwlock: RwLock<RawPartition>,
}

impl KvCachePartition {
    pub fn acquire_lock(&self) -> Result<CacheGuard> {
        let guard = match self.rwlock.try_read() {
            Some(g) => g,
            None => self.rwlock.read(),
        };
        Ok(CacheGuard::new(guard))
    }
}
''',
        );

        await tester.pumpWidget(
          ProviderScope(
            child: RepaintBoundary(
              key: boundaryKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: Scaffold(
                  appBar: AppBar(
                    title: const Text('Foldable Studio (Dual-Pane)'),
                    actions: const <Widget>[
                      Chip(
                        avatar: Icon(Icons.devices_fold_rounded, size: 16),
                        label: Text('884 × 1104 dp'),
                      ),
                      SizedBox(width: 8),
                    ],
                  ),
                  body: Row(
                    children: <Widget>[
                      // Left Conversation Pane
                      Expanded(
                        flex: 1,
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: <Widget>[
                            Container(
                              padding: const EdgeInsets.symmetric(
                                  horizontal: 12, vertical: 8),
                              color: Colors.white.withOpacity(0.04),
                              child: const Row(
                                children: <Widget>[
                                  Icon(Icons.forum_outlined, size: 16),
                                  SizedBox(width: 8),
                                  Text(
                                    'Active Turn Discussion',
                                    style:
                                        TextStyle(fontWeight: FontWeight.bold),
                                  ),
                                ],
                              ),
                            ),
                            Expanded(
                              child: ListView(
                                padding: const EdgeInsets.all(12),
                                children: <Widget>[
                                  Card(
                                    child: Padding(
                                      padding: const EdgeInsets.all(12),
                                      child: Column(
                                        crossAxisAlignment:
                                            CrossAxisAlignment.start,
                                        children: <Widget>[
                                          const Row(
                                            children: <Widget>[
                                              Icon(Icons.person, size: 16),
                                              SizedBox(width: 6),
                                              Text('You',
                                                  style: TextStyle(
                                                      fontWeight:
                                                          FontWeight.bold)),
                                            ],
                                          ),
                                          const SizedBox(height: 6),
                                          const Text(
                                              'Please review line 42 lock preference and edit.'),
                                        ],
                                      ),
                                    ),
                                  ),
                                  const SizedBox(height: 8),
                                  Card(
                                    color: const Color(0xFF1E161A),
                                    child: Padding(
                                      padding: const EdgeInsets.all(12),
                                      child: Column(
                                        crossAxisAlignment:
                                            CrossAxisAlignment.start,
                                        children: <Widget>[
                                          const Row(
                                            children: <Widget>[
                                              Icon(Icons.smart_toy, size: 16),
                                              SizedBox(width: 6),
                                              Text('Agent',
                                                  style: TextStyle(
                                                      fontWeight:
                                                          FontWeight.bold)),
                                            ],
                                          ),
                                          const SizedBox(height: 6),
                                          const FlmMarkdownDocumentView(
                                            markdown:
                                                'Opened `lib.rs` in the editor right pane. Added comment on L42.',
                                            scrollable: false,
                                            padding: EdgeInsets.zero,
                                          ),
                                        ],
                                      ),
                                    ),
                                  ),
                                ],
                              ),
                            ),
                            const Divider(height: 1),
                            // Compact Chat Composer on Left
                            Padding(
                              padding: const EdgeInsets.all(8),
                              child: Row(
                                children: <Widget>[
                                  Expanded(
                                    child: TextField(
                                      decoration: InputDecoration(
                                        isDense: true,
                                        hintText: 'Reply on foldable...',
                                        border: OutlineInputBorder(
                                            borderRadius:
                                                BorderRadius.circular(8)),
                                      ),
                                    ),
                                  ),
                                  const SizedBox(width: 6),
                                  IconButton.filled(
                                    icon: const Icon(Icons.arrow_upward,
                                        size: 18),
                                    onPressed: () {},
                                  ),
                                ],
                              ),
                            ),
                          ],
                        ),
                      ),
                      const VerticalDivider(width: 1),
                      // Right Workbench / File Preview & Editor Pane
                      const Expanded(
                        flex: 1,
                        child: FilePreviewWorkbench(
                          item: fileRecord,
                          forcedMode: FilePreviewMode.preview,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(FilePreviewWorkbench), findsOneWidget);
        expect(find.textContaining('pub fn acquire_lock'), findsWidgets);

        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/foldable_01_dual_pane_workbench_and_editor.png',
        );
      },
    );

    testWidgets(
      'Mobile Phone Portrait (390x844): Unfolded Prompt History Sheet & Composer History Action',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1170, 2532); // 390x844 @ 3.0x
        tester.view.devicePixelRatio = 3.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final boundaryKey = GlobalKey();

        final historyController = PromptHistoryController(
          initialEntries: <String>[
            'Refactor the KV cache lock contention in crates/flm-common and run tests',
            'Benchmark decoding throughput with batch size 16',
            'Explain the MoE routing latency breakdown',
            'Audit Vulkan SPIR-V shader allocations for leaks',
          ],
        );

        await tester.pumpWidget(
          ProviderScope(
            child: RepaintBoundary(
              key: boundaryKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: Scaffold(
                  appBar: AppBar(
                    title: const Text('Mobile Prompt History'),
                  ),
                  body: Stack(
                    children: <Widget>[
                      // Background chat messages
                      Column(
                        children: <Widget>[
                          Expanded(
                            child: ListView(
                              padding: const EdgeInsets.all(12),
                              children: <Widget>[
                                Align(
                                  alignment: Alignment.centerLeft,
                                  child: Container(
                                    padding: const EdgeInsets.all(12),
                                    decoration: BoxDecoration(
                                      color: Colors.white10,
                                      borderRadius: BorderRadius.circular(12),
                                    ),
                                    child:
                                        const Text('Ready for next command.'),
                                  ),
                                ),
                              ],
                            ),
                          ),
                          // Composer with history controller
                          ChatComposer(
                            isStreaming: false,
                            totalContextTokens: 2460,
                            promptHistoryController: historyController,
                            onSubmit: (_) {},
                            onStop: () {},
                          ),
                        ],
                      ),
                      // Unfolded Prompt History Sheet modal
                      Positioned(
                        left: 0,
                        right: 0,
                        bottom: 0,
                        height: 480,
                        child: Material(
                          elevation: 16,
                          borderRadius: const BorderRadius.vertical(
                              top: Radius.circular(16)),
                          color: const Color(0xFF221A1E),
                          child: PromptHistorySheet(
                            controller: historyController,
                            onInsertPrompt: (text) {},
                            onSendPrompt: (text) {},
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(PromptHistorySheet), findsOneWidget);
        expect(find.text('Prompt History'), findsOneWidget);
        expect(find.text('Audit Vulkan SPIR-V shader allocations for leaks'),
            findsOneWidget);
        expect(find.text('Benchmark decoding throughput with batch size 16'),
            findsOneWidget);

        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/mobile_05_unfolded_prompt_history_and_quote_chip.png',
        );
      },
    );
  });
}

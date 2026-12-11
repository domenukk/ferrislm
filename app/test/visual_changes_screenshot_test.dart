import 'support/test_fonts.dart';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/platform/scheduled_script_wakeups.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/models/line_review_comment.dart';
import 'package:ferrislm_app/src/features/composer/models/trajectory_quote_link.dart';
import 'package:ferrislm_app/src/features/composer/models/trajectory_ref.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';
import 'package:ferrislm_app/src/features/tasks/presentation/scheduled_tasks_screen.dart';
import 'package:ferrislm_app/src/features/tasks/providers/scheduled_tasks_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

String get _screenshotDir =>
    Platform.environment['FLM_SCREENSHOT_DIR'] ?? Directory.systemTemp.path;

Future<void> _loadTestFonts() => loadRealTestFonts();

Future<void> _capturePng(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String filename,
) async {
  await tester.pump();
  await tester.runAsync(() async {
    final Directory dir = Directory(_screenshotDir);
    if (!dir.existsSync()) {
      dir.createSync(recursive: true);
    }
    final RenderRepaintBoundary boundary = boundaryKey.currentContext!
        .findRenderObject()! as RenderRepaintBoundary;
    final ui.Image image = await boundary.toImage(pixelRatio: 2.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    image.dispose();
    if (byteData != null) {
      final File outFile = File('$_screenshotDir/$filename');
      await outFile.writeAsBytes(byteData.buffer.asUint8List(), flush: true);
    }
  });
}

/// Wraps any center workbench widget in the full adaptive app shell
/// (Left NavigationRail + Conversations/Project tree on Desktop, right Inspector pane on Desktop,
/// compact rail on Tablet, and bottom NavigationBar on Mobile) so screenshots show real left/right context.
Widget _buildResponsiveAppShell({
  required BuildContext context,
  required int selectedNavIndex,
  required String activeTitle,
  required Widget centerBody,
  Widget? rightInspector,
}) {
  final ThemeData theme = Theme.of(context);
  return LayoutBuilder(
    builder: (BuildContext context, BoxConstraints constraints) {
      final bool isDesktop = constraints.maxWidth >= 1040;
      final bool isTablet =
          constraints.maxWidth >= 600 && constraints.maxWidth < 1040;
      final bool isMobile = constraints.maxWidth < 600;

      final Widget navRail = NavigationRail(
        selectedIndex: selectedNavIndex,
        backgroundColor: theme.colorScheme.surfaceContainerLowest,
        labelType: NavigationRailLabelType.all,
        minWidth: 64,
        destinations: const <NavigationRailDestination>[
          NavigationRailDestination(
            icon: Icon(Icons.chat_bubble_outline_rounded, size: 19),
            selectedIcon: Icon(Icons.chat_bubble_rounded, size: 19),
            label: Text('Chat', style: TextStyle(fontSize: 10.5)),
          ),
          NavigationRailDestination(
            icon: Icon(Icons.folder_outlined, size: 19),
            selectedIcon: Icon(Icons.folder_rounded, size: 19),
            label: Text('Files', style: TextStyle(fontSize: 10.5)),
          ),
          NavigationRailDestination(
            icon: Icon(Icons.smart_toy_outlined, size: 19),
            selectedIcon: Icon(Icons.smart_toy_rounded, size: 19),
            label: Text('Agents', style: TextStyle(fontSize: 10.5)),
          ),
          NavigationRailDestination(
            icon: Icon(Icons.memory_rounded, size: 19),
            label: Text('Models', style: TextStyle(fontSize: 10.5)),
          ),
        ],
      );

      final bool isChatTab = selectedNavIndex == 0;

      final Widget leftSidebar = Container(
        width: 215,
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.65),
          border: Border(
            right: BorderSide(
              color: theme.colorScheme.outlineVariant.withValues(alpha: 0.4),
            ),
          ),
        ),
        child: ListView(
          padding: const EdgeInsets.all(10),
          children: <Widget>[
            Row(
              children: <Widget>[
                Icon(
                  Icons.hub_rounded,
                  size: 15,
                  color: theme.colorScheme.primary,
                ),
                const SizedBox(width: 6),
                Text(
                  'ferrisLM · workspace',
                  style: theme.textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 10),
            Text(
              'RECENT THREADS',
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: 10,
                letterSpacing: 0.6,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: 6),
            for (final (String title, String meta, bool active)
                in const <(String, String, bool)>[
              ('KV Cache Prefix Reuse Audit', '6 context · active', true),
              ('Vulkan CoopMat FP16 Shaders', '12 turns · 2m ago', false),
              ('Monty VFS Sandbox Telemetry', '8 turns · 1h ago', false),
            ])
              Container(
                margin: const EdgeInsets.only(bottom: 5),
                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 7),
                decoration: BoxDecoration(
                  color: active
                      ? theme.colorScheme.primaryContainer.withValues(
                          alpha: 0.35,
                        )
                      : Colors.transparent,
                  borderRadius: BorderRadius.circular(8),
                  border: active
                      ? Border.all(
                          color: theme.colorScheme.primary.withValues(
                            alpha: 0.4,
                          ),
                        )
                      : null,
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    Text(
                      title,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.bodySmall?.copyWith(
                        fontWeight: active ? FontWeight.w700 : FontWeight.w500,
                        fontSize: 11.5,
                      ),
                    ),
                    Text(
                      meta,
                      style: theme.textTheme.labelSmall?.copyWith(
                        fontSize: 10,
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                  ],
                ),
              ),
          ],
        ),
      );

      final Widget defaultRightInspector = Container(
        width: 268,
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.65),
          border: Border(
            left: BorderSide(
              color: theme.colorScheme.outlineVariant.withValues(alpha: 0.4),
            ),
          ),
        ),
        child: ListView(
          padding: const EdgeInsets.all(12),
          children: <Widget>[
            Row(
              children: <Widget>[
                Icon(
                  Icons.insights_rounded,
                  size: 15,
                  color: theme.colorScheme.primary,
                ),
                const SizedBox(width: 6),
                Expanded(
                  child: Text(
                    'Session Telemetry',
                    style: theme.textTheme.labelMedium?.copyWith(
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ),
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 6,
                    vertical: 2,
                  ),
                  decoration: BoxDecoration(
                    color: theme.colorScheme.secondaryContainer,
                    borderRadius: BorderRadius.circular(999),
                  ),
                  child: Text(
                    'Live · 18 ms TTFT',
                    style: theme.textTheme.labelSmall?.copyWith(
                      fontSize: 9.5,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            Container(
              padding: const EdgeInsets.all(10),
              decoration: BoxDecoration(
                color: theme.colorScheme.surface,
                borderRadius: BorderRadius.circular(8),
                border: Border.all(
                  color: theme.colorScheme.outlineVariant.withValues(
                    alpha: 0.35,
                  ),
                ),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  Text(
                    'Context Budget: 12.8% (16.4K / 128K)',
                    style: theme.textTheme.labelSmall?.copyWith(
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                  const SizedBox(height: 4),
                  LinearProgressIndicator(
                    value: 0.128,
                    borderRadius: BorderRadius.circular(4),
                  ),
                  const SizedBox(height: 8),
                  for (final (String metric, String value)
                      in const <(String, String)>[
                    ('Tier Router', 'Tiny (0.6B) -> Large (27B)'),
                    ('Prefix Cache', '94.2% hit (15.4K tok reused)'),
                    ('Throughput', '1,480 tok/s pre · 112 tok/s dec'),
                    ('KV Cache RAM', '384 MB FP16 · 0 disk stalls'),
                    ('GPU & VRAM', 'Vulkan 1.3 · 15.8 / 24.0 GB'),
                  ])
                    Padding(
                      padding: const EdgeInsets.only(bottom: 3.5),
                      child: Row(
                        mainAxisAlignment: MainAxisAlignment.spaceBetween,
                        children: <Widget>[
                          Text(
                            metric,
                            style: theme.textTheme.labelSmall?.copyWith(
                              fontSize: 10.0,
                              color: theme.colorScheme.onSurfaceVariant,
                            ),
                          ),
                          Flexible(
                            child: Text(
                              value,
                              textAlign: TextAlign.end,
                              overflow: TextOverflow.ellipsis,
                              style: theme.textTheme.labelSmall?.copyWith(
                                fontSize: 10.0,
                                fontWeight: FontWeight.w600,
                                fontFamily: 'monospace',
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                ],
              ),
            ),
            const SizedBox(height: 12),
            Text(
              'PINNED ARTIFACTS',
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: 10,
                letterSpacing: 0.6,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: 6),
            for (final (String name, String info) in const <(String, String)>[
              ('architecture_spec.pdf', '184 KB · 420 tok'),
              ('flamegraph_gpu_prefill.png', '94 KB · 256 tok'),
              ('slots.rs:42', 'Line review comment'),
            ])
              Container(
                margin: const EdgeInsets.only(bottom: 6),
                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 6),
                decoration: BoxDecoration(
                  color: theme.colorScheme.surface,
                  borderRadius: BorderRadius.circular(7),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    Text(
                      name,
                      style: theme.textTheme.bodySmall?.copyWith(
                        fontWeight: FontWeight.w600,
                        fontSize: 11,
                      ),
                    ),
                    Text(
                      info,
                      style: theme.textTheme.labelSmall?.copyWith(
                        fontSize: 10,
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                  ],
                ),
              ),
          ],
        ),
      );

      return Scaffold(
        bottomNavigationBar: isMobile
            ? NavigationBar(
                height: 54,
                selectedIndex: selectedNavIndex,
                destinations: const <NavigationDestination>[
                  NavigationDestination(
                    icon: Icon(Icons.chat_bubble_outline_rounded, size: 18),
                    label: 'Chat',
                  ),
                  NavigationDestination(
                    icon: Icon(Icons.folder_outlined, size: 18),
                    label: 'Files',
                  ),
                  NavigationDestination(
                    icon: Icon(Icons.smart_toy_outlined, size: 18),
                    label: 'Agents',
                  ),
                  NavigationDestination(
                    icon: Icon(Icons.memory_rounded, size: 18),
                    label: 'Models',
                  ),
                ],
              )
            : null,
        body: Row(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            if (isDesktop || isTablet) navRail,
            if (isDesktop && isChatTab) leftSidebar,
            Expanded(child: centerBody),
            if (isDesktop && isChatTab)
              (rightInspector ?? defaultRightInspector),
          ],
        ),
      );
    },
  );
}

void main() {
  setUpAll(() async {
    await _loadTestFonts();
  });

  testWidgets(
      'Capture visual screenshots of all UI changes across form factors',
      (tester) async {
    tester.view.physicalSize = const Size(1280, 760);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(() {
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    });

    final GlobalKey boundaryKey = GlobalKey();
    final List<ModelCatalogueEntry> sotaCatalogue = <ModelCatalogueEntry>[
      ModelCatalogueEntry(
        id: 'qwen3.8-27b',
        hubRepo: 'mlx-community/Qwen3.8-27B-4bit',
        installState: ModelInstallState.ready,
        statusMessage: null,
        localPath: 'models/qwen3.8-27b',
        diskUsageBytes: BigInt.from(15200000000),
        appRamOverheadBytes: BigInt.zero,
        architecture: 'qwen3',
        numHiddenLayers: BigInt.from(64),
        quantization: ModelQuantization.affine4Bit(groupSize: BigInt.from(64)),
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsTools: true,
      ),
      ModelCatalogueEntry(
        id: 'qwen3.5-4b',
        hubRepo: 'mlx-community/Qwen3.5-4B-MLX-4bit',
        installState: ModelInstallState.ready,
        statusMessage: null,
        localPath: 'models/qwen3.5-4b',
        diskUsageBytes: BigInt.from(2510000000),
        appRamOverheadBytes: BigInt.zero,
        architecture: 'qwen3',
        numHiddenLayers: BigInt.from(36),
        quantization: ModelQuantization.affine4Bit(groupSize: BigInt.from(64)),
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsTools: true,
      ),
      ModelCatalogueEntry(
        id: 'gemma-4-12b',
        hubRepo: 'mlx-community/gemma-4-12B-it-4bit',
        installState: ModelInstallState.notInstalled,
        statusMessage: null,
        localPath: null,
        diskUsageBytes: BigInt.zero,
        appRamOverheadBytes: BigInt.zero,
        architecture: 'gemma4',
        numHiddenLayers: BigInt.from(48),
        quantization: ModelQuantization.affine4Bit(groupSize: BigInt.from(64)),
        supportsVision: true,
        supportsAudio: false,
        supportsThinking: true,
        supportsTools: true,
      ),
      ModelCatalogueEntry(
        id: 'minicpm5-4b',
        hubRepo: 'openbmb/MiniCPM5-4B-4bit',
        installState: ModelInstallState.notInstalled,
        statusMessage: null,
        localPath: null,
        diskUsageBytes: BigInt.zero,
        appRamOverheadBytes: BigInt.zero,
        architecture: 'minicpm5',
        numHiddenLayers: BigInt.from(36),
        quantization: ModelQuantization.affine4Bit(groupSize: BigInt.from(64)),
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: true,
        supportsTools: true,
      ),
    ];
    final ProviderContainer container = ProviderContainer(
      overrides: <Override>[
        backendServiceProvider.overrideWithValue(
          MockBackendService(
            catalogue: sotaCatalogue,
            activeExecutionPath: ExecutionPath.gpuVulkan,
          ),
        ),
        settingsConfigGatewayProvider.overrideWithValue(
          BrowserSettingsConfigGateway(),
        ),
      ],
    );
    addTearDown(container.dispose);

    // 1. Populate ChatComposer with diverse attachments & context items
    final ComposerNotifier composerNotifier =
        container.read(composerProvider.notifier);
    composerNotifier.addLineComment(
      const LineReviewComment(
        id: 'lc_demo',
        filePath: 'crates/flm-engine/src/slots.rs',
        lineNumber: 42,
        lineContent: 'pub max_slots: AtomicUsize,',
        comment: 'Verify lock-free acquire ordering',
      ),
    );
    composerNotifier.insertTrajectoryQuote(
      TrajectoryQuoteLink.fromSelection(
        messageId: 'turn-4',
        turnNumber: 4,
        roleName: 'Assistant',
        selectedText:
            'KV cache prefix slot reuse reduces prefill latency by 68%',
      ),
    );
    composerNotifier.addReference(
      TrajectoryRef.message(
        messageId: 'msg-1',
        turnNumber: 1,
        roleName: 'User',
        content: 'Benchmark the prefill router',
      ),
    );
    composerNotifier.addReference(
      TrajectoryRef.toolCall(
        toolCallId: 'call_7',
        toolName: 'run_script',
        summary: 'python3 bench_prefill.py --warmup 4',
      ),
    );
    composerNotifier.addAttachment(
      const AttachmentItem(
        id: 'att_1',
        name: 'architecture_spec.pdf',
        mimeType: 'application/pdf',
        sizeBytes: 184320,
        contentHash: 'hash_pdf_1',
        measuredTokens: 420,
      ),
    );
    composerNotifier.addAttachment(
      const AttachmentItem(
        id: 'att_2',
        name: 'flamegraph_gpu_prefill.png',
        mimeType: 'image/png',
        sizeBytes: 94200,
        contentHash: 'hash_png_2',
        measuredTokens: 256,
      ),
    );

    final String reviewBlock = LineReviewComment.formatPromptBlock(
      const <LineReviewComment>[
        LineReviewComment(
          id: 'lc_msg',
          filePath: 'crates/flm-engine/src/state_machine/record.rs',
          lineNumber: 1142,
          lineContent: 'pub use super::slots::harvest_soft_miss;',
          comment: 'Re-exported cleanly under 1200 lines',
        ),
      ],
    );
    final ChatMessage msgCollapsed = ChatMessage(
      id: 'msg_collapsed',
      role: MessageRole.user,
      content:
          '$reviewBlock\n\nChecking @turn:1 and @tool:call_5 with the attached logs.',
      attachments: const <AttachmentItem>[
        AttachmentItem(
          id: 'm_att_1',
          name: 'kernel_trace.json',
          mimeType: 'application/json',
          sizeBytes: 42000,
          contentHash: 'hash_m_att_1',
          measuredTokens: 310,
        ),
        AttachmentItem(
          id: 'm_att_2',
          name: 'bench_summary.md',
          mimeType: 'text/markdown',
          sizeBytes: 12400,
          contentHash: 'hash_m_att_2',
          measuredTokens: 140,
        ),
      ],
      createdAt: DateTime.utc(2026, 9, 24, 19, 10),
    );
    final ChatMessage msgAssistant = ChatMessage(
      id: 'msg_assistant_reply',
      role: MessageRole.assistant,
      content:
          'Verified `harvest_soft_miss` in `crates/flm-engine/src/slots.rs:42`. '
          'Lock-free slot reuse holds under 16-way concurrent prefill pressure with zero contention.\n\n'
          '- **Prefix Cache Hit Rate**: `94.2%` (`16.4k / 32k` budget)\n'
          '- **Contention Stalls**: `0` across `1,024` concurrent slot acquisitions\n'
          '- **Vulkan CoopMat Throughput**: `1,480 tok/s` prefill, `112 tok/s` decode',
      createdAt: DateTime.utc(2026, 9, 24, 19, 11),
    );

    Widget buildChatCenter() {
      return Column(
        children: <Widget>[
          Expanded(
            child: ListView(
              padding: const EdgeInsets.all(14),
              children: <Widget>[
                MessageBubble(message: msgCollapsed, promptNumber: 1),
                const SizedBox(height: 12),
                MessageBubble(message: msgAssistant, promptNumber: 1),
              ],
            ),
          ),
          ChatComposer(
            isStreaming: false,
            totalContextTokens: 2048,
            onSubmit: (_) {},
            onStop: () {},
          ),
        ],
      );
    }

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: AppTheme.dark(),
          home: RepaintBoundary(
            key: boundaryKey,
            child: Builder(
              builder: (BuildContext ctx) => _buildResponsiveAppShell(
                context: ctx,
                selectedNavIndex: 0,
                activeTitle: 'KV Cache Prefix Reuse Audit',
                centerBody: buildChatCenter(),
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    // Screenshot 1: Full App Shell + Default 1-line shrunk strip in ChatComposer
    await _capturePng(tester, boundaryKey, '01_composer_context_1line.png');

    // Tap Open (`attachment_tray_toggle_button` inside ChatComposer) to expand the strip
    final Finder composerToggle = find.descendant(
      of: find.byType(ChatComposer),
      matching: find.byKey(const Key('attachment_tray_toggle_button')),
    );
    await tester.tap(composerToggle);
    await tester.pumpAndSettle();

    // Screenshot 2: Full App Shell + Expanded multi-row view in ChatComposer (showing Minimize button!)
    await _capturePng(tester, boundaryKey, '02_composer_context_expanded.png');

    // Tap Minimize (`attachment_tray_minimize_button` inside ChatComposer) AND expand MessageBubble's strip
    final Finder composerMinimize = find.descendant(
      of: find.byType(ChatComposer),
      matching: find.byKey(const Key('attachment_tray_minimize_button')),
    );
    await tester.tap(composerMinimize);
    await tester.pumpAndSettle();

    final Finder bubbleToggle = find.descendant(
      of: find.byKey(const Key('message_context_tray_msg_collapsed')),
      matching: find.byKey(const Key('attachment_tray_toggle_button')),
    );
    await tester.tap(bubbleToggle);
    await tester.pumpAndSettle();

    // Screenshot 3: MessageBubble expanded + ChatComposer minimized to tiny badge (`6 context · Show 1-line`)
    await _capturePng(
      tester,
      boundaryKey,
      '03_message_bubble_context_1line_and_open.png',
    );

    // 4. Files (FilePreviewWorkbench) inside Full App Shell — toolbar hugs end of short file + hover `+` inline comment!
    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: AppTheme.dark(),
          home: RepaintBoundary(
            key: boundaryKey,
            child: Builder(
              builder: (BuildContext ctx) => _buildResponsiveAppShell(
                context: ctx,
                selectedNavIndex: 1,
                activeTitle: 'Files — verify_pipeline.py',
                centerBody: const Padding(
                  padding: EdgeInsets.all(12),
                  child: FilePreviewWorkbench(
                    item: ProjectFileItem(
                      path: 'scripts/verify_pipeline.py',
                      name: 'verify_pipeline.py',
                      isDirectory: false,
                      sizeBytes: 640,
                      content: '#!/usr/bin/env python3\n'
                          '"""Verify model routing, KV prefix cache reuse, and GPU slot budgets."""\n\n'
                          'def run_verification(concurrency: int = 16) -> int:\n'
                          '    print(f"Running {concurrency}-way prefix cache verification...")\n'
                          '    hit_rate = 0.942\n'
                          '    assert hit_rate >= 0.90, f"Prefix hit rate too low: {hit_rate}"\n'
                          '    print(f"[OK] KV prefix cache hit rate: {hit_rate:.1%}")\n'
                          '    return 0\n\n'
                          'if __name__ == "__main__":\n'
                          '    raise SystemExit(run_verification())\n',
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    // Click the `+` icon on line 4 (`code_line_comment_button_4`) to open the inline comment box right under line 4!
    await tester.tap(find.byKey(const Key('code_line_comment_button_4')));
    await tester.pumpAndSettle();

    await _capturePng(tester, boundaryKey, '04_files_bottom_toolbar.png');

    // 5. Agents (ScheduledTasksScreen) inside Full App Shell — Shell & Python REPL + Live Activity
    final ProviderContainer agentsContainer = ProviderContainer(
      overrides: <Override>[
        backendServiceProvider.overrideWithValue(
          MockBackendService(
            catalogue: sotaCatalogue,
            activeExecutionPath: ExecutionPath.gpuVulkan,
          ),
        ),
        scheduledTasksProvider.overrideWith(_MockScheduledTasksNotifier.new),
        scheduledScriptWakeupsProvider.overrideWithValue(
          const _MockOsWakeups(
            WakeupOsSupported(WakeupMechanism.androidWorkManager),
            nextDueAtMs: 1758761600000,
            armedCount: 1,
          ),
        ),
      ],
    );
    addTearDown(agentsContainer.dispose);

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: agentsContainer,
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: AppTheme.dark(),
          home: RepaintBoundary(
            key: boundaryKey,
            child: Builder(
              builder: (BuildContext ctx) => _buildResponsiveAppShell(
                context: ctx,
                selectedNavIndex: 2,
                activeTitle: 'Agents & Tasks',
                centerBody: const ScheduledTasksScreen(),
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();

    // Tap "Shell & Python REPL" sub-tab in AppBar
    await tester.tap(find.byKey(const Key('agents_subtab_terminal')));
    await tester.pumpAndSettle();
    await _capturePng(
      tester,
      boundaryKey,
      '05_agents_shell_and_python_repl.png',
    );

    // Tap the "Activity" sub-tab in the AppBar (`agents_subtab_activity`)
    await tester.tap(
      find.byKey(const Key('agents_subtab_activity')),
    );
    await tester.pumpAndSettle();

    // Also click `background_activity_run_button` so a live background task is active in the 2x2 grid
    final Finder runTaskBtn = find.byKey(
      const Key('background_activity_run_button'),
    );
    if (runTaskBtn.evaluate().isNotEmpty) {
      await tester.tap(runTaskBtn);
      await tester.pump(const Duration(milliseconds: 100));
    }

    await _capturePng(
      tester,
      boundaryKey,
      '06_agents_live_activity_hooked_up.png',
    );

    // Let background task timer settle and switch to Overview tab for Mobile Form Factor (390x844)
    await tester.pump(const Duration(milliseconds: 700));
    await tester.pumpAndSettle();
    await tester.tap(find.byKey(const Key('agents_subtab_overview')));
    await tester.pumpAndSettle();

    tester.view.physicalSize = const Size(390, 844);
    await tester.pumpAndSettle();

    // Expand the execution logs on the scheduled task card so the user can see the log viewer in 07_mobile_form_factor.png!
    final Finder logsToggle = find.byKey(
      const Key('scheduled_task_logs_toggle_sched_101'),
    );
    if (logsToggle.evaluate().isNotEmpty) {
      await tester.tap(logsToggle);
      await tester.pumpAndSettle();
    }

    await _capturePng(
      tester,
      boundaryKey,
      '07_mobile_form_factor.png',
    );

    // Restore desktop viewport for 08 (Models & Tier Setup) and 09 (Settings)
    tester.view.physicalSize = const Size(1440, 900);
    await tester.pumpAndSettle();

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: AppTheme.dark(),
          home: RepaintBoundary(
            key: boundaryKey,
            child: Builder(
              builder: (BuildContext ctx) => _buildResponsiveAppShell(
                context: ctx,
                selectedNavIndex: 3,
                activeTitle: 'Models & Tier Setup',
                centerBody: const ModelManagerScreen(),
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    await _capturePng(
      tester,
      boundaryKey,
      '08_model_manager_and_hub.png',
    );

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: AppTheme.dark(),
          home: RepaintBoundary(
            key: boundaryKey,
            child: Builder(
              builder: (BuildContext ctx) => _buildResponsiveAppShell(
                context: ctx,
                selectedNavIndex: 3,
                activeTitle: 'Settings',
                centerBody: const SettingsScreen(),
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    final Finder modelsBackendTab = find.text('Models & Backend');
    if (modelsBackendTab.evaluate().isNotEmpty) {
      await tester.tap(modelsBackendTab.first);
      await tester.pumpAndSettle();
    }
    await _capturePng(
      tester,
      boundaryKey,
      '09_models_backend_settings.png',
    );

    await tester.pumpWidget(const SizedBox.shrink());
    await tester.pump(const Duration(seconds: 1));
  });
}

class _MockOsWakeups implements ScheduledScriptWakeups {
  final WakeupSupport _support;
  final int nextDueAtMs;
  final int armedCount;

  const _MockOsWakeups(
    this._support, {
    required this.nextDueAtMs,
    required this.armedCount,
  });

  @override
  WakeupSupport get support => _support;

  @override
  Future<WakeupStatus> sync() async => WakeupStatus(
        support: _support,
        nextDueAtMs: BigInt.from(nextDueAtMs),
        armedCount: armedCount,
      );
}

class _MockScheduledTasksNotifier extends ScheduledTasksNotifier {
  @override
  Future<List<ScheduledScriptTask>> build() async {
    return <ScheduledScriptTask>[
      ScheduledScriptTask(
        taskId: 'sched_101',
        label: 'Nightly KV Cache & Prefix Audit',
        script: const RunScriptRequest(
          rootId: 'workspace',
          relPath: 'scripts/verify_pipeline.py',
          runner: ScriptRunner.embeddedPython,
          args: <String>['--check'],
        ),
        spec: const ScheduleSpec.cron(expr: '0 */6 * * *'),
        state: const ScheduledTaskState.armed(),
        createdAtMs: BigInt.from(1758740000000),
        fireAtUnixMs: BigInt.from(1758761600000),
        firedCount: 4,
        lastRun: ScriptRunSummary(
          startedAtMs: BigInt.from(1758740000000),
          durationMs: BigInt.from(142),
          outcome: const ScriptRunOutcome.exited(code: 0),
          stdoutTail:
              '[OK] KV prefix cache hit rate: 94.2% (15,420 tok reused, 0 stalls)',
          stderrTail: '',
        ),
      ),
    ];
  }
}

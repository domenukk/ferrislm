import 'dart:convert';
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
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_model_binding.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/runs_provider.dart';
import 'package:ferrislm_app/src/features/conversation/models/conversation_item.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_list_provider.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/layout/providers/desktop_layout_provider.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_models.dart';
import 'package:ferrislm_app/src/features/mcp/providers/mcp_traffic_provider.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_load_state.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/rust/api/config.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart'
    hide McpRpcDirection, McpRpcLogEntry;

import '../tasks/fake_script_runner_service.dart';
import '../settings/recording_config_gateway.dart';
import 'in_memory_workspace_service.dart';

String get _artifactDir =>
    Platform.environment['FLM_SCREENSHOT_DIR'] ?? Directory.systemTemp.path;
String get _fontRoot {
  final Directory cacheDir =
      File(Platform.resolvedExecutable).parent.parent.parent;
  return (Directory("${cacheDir.path}/material_fonts").existsSync()
      ? "${cacheDir.path}/material_fonts"
      : "${cacheDir.path}/artifacts/material_fonts");
}

const String _rootId = 'sandbox';
const String _pyScriptName = 'eval_pipeline.py';
const String _pyScriptSource = '''#!/usr/bin/env python3
"""FerrisLM Evaluation Pipeline."""

def run_benchmark() -> None:
    print("[eval_pipeline] Starting MMLU-Pro + HumanEval pass@1 suite...")
    print("[eval_pipeline] Pass rate: 94.2% (155/164 tasks)")

if __name__ == "__main__":
    run_benchmark()
''';
const String _rustSource = 'pub fn dispatch_kernel(tokens: usize) {}\n';
const String _mdSource = '''# FerrisLM Release Notes v0.9.4

## Highlights
- **On-Device Vulkan MoE Engine**: Top-8 routed expert execution with zero host stalls.
- **Monty Python VFS Sandbox**: Deterministic `< 2 MiB` script execution with `FileAccessLedger` SHA-256 provenance.
- **Cross-OS Background Scheduling**: Native Linux `systemd`, macOS `launchd`, Windows `schtasks`, Android `WorkManager`, and iOS `BGTaskScheduler`.
''';
const String _csvSource =
    'benchmark,model,pass_at_1,tok_per_sec,vram_mb\nMMLU-Pro,edge0-35b,84.6%,42.8,3840\nHumanEval,gemma-4-e4b,89.0%,98.4,1920\nSWE-bench-Verified,edge0-35b,64.2%,39.1,3840\n';

Future<void> _loadRealTestFonts() async {
  Future<ByteData?> readBytes(String path) async {
    final file = File(path);
    if (!file.existsSync()) {
      return null;
    }
    final Uint8List bytes = await file.readAsBytes();
    return ByteData.view(bytes.buffer);
  }

  final ByteData? regular = await readBytes('$_fontRoot/Roboto-Regular.ttf');
  final ByteData? medium = await readBytes('$_fontRoot/Roboto-Medium.ttf');
  final ByteData? bold = await readBytes('$_fontRoot/Roboto-Bold.ttf');
  final ByteData? italic = await readBytes('$_fontRoot/Roboto-Italic.ttf');
  final ByteData? icons =
      await readBytes('$_fontRoot/MaterialIcons-Regular.otf');
  final ByteData? monoRegular = await readBytes(
          'C:/Windows/Fonts/consola.ttf') ??
      await readBytes('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf') ??
      await readBytes('/System/Library/Fonts/Menlo.ttc') ??
      regular;
  final ByteData? monoBold =
      await readBytes('C:/Windows/Fonts/consolab.ttf') ?? bold;

  for (final String family in <String>[
    'FlutterTest',
    'Roboto',
    'sans-serif',
    '.SF UI Text',
    '.SF Pro Text',
  ]) {
    if (regular != null) {
      final loader = FontLoader(family)
        ..addFont(Future<ByteData>.value(regular));
      if (medium != null) loader.addFont(Future<ByteData>.value(medium));
      if (bold != null) loader.addFont(Future<ByteData>.value(bold));
      if (italic != null) loader.addFont(Future<ByteData>.value(italic));
      await loader.load();
    }
  }
  if (monoRegular != null) {
    for (final String monoFamily in <String>[
      'monospace',
      'RobotoMono',
      'Consolas',
      'Courier New',
    ]) {
      final monoLoader = FontLoader(monoFamily)
        ..addFont(Future<ByteData>.value(monoRegular));
      if (monoBold != null) {
        monoLoader.addFont(Future<ByteData>.value(monoBold));
      }
      await monoLoader.load();
    }
  }
  if (icons != null) {
    final iconLoader = FontLoader('MaterialIcons')
      ..addFont(Future<ByteData>.value(icons));
    await iconLoader.load();
  }
}

Future<void> _pumpFrames(WidgetTester tester, {int frames = 16}) async {
  await tester.pump();
  for (int i = 0; i < frames; i++) {
    await tester.pump(const Duration(milliseconds: 40));
  }
}

Future<Uint8List?> _captureScreenshot(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String filePath,
) async {
  Uint8List? pngBytes;
  await tester.runAsync(() async {
    final RenderRepaintBoundary boundary = boundaryKey.currentContext!
        .findRenderObject()! as RenderRepaintBoundary;
    final ui.Image image = await boundary.toImage(pixelRatio: 2.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData != null) {
      pngBytes = byteData.buffer.asUint8List();
      final File outFile = File(filePath);
      await outFile.parent.create(recursive: true);
      await outFile.writeAsBytes(pngBytes!, flush: true);
    }
    image.dispose();
  });
  return pngBytes;
}

InMemoryWorkspaceService _buildWorkspaceService() {
  return InMemoryWorkspaceService(
    roots: const <WorkspaceRoot>[
      WorkspaceRoot(
        id: _rootId,
        kind: WorkspaceRootKind.sandboxWorkspace,
        access: WorkspaceRootAccess.nativeFs,
        displayName: 'Sandbox Workspace',
        pathOrUri: '/workspace/ferrislm_sandbox',
        writable: true,
      ),
      WorkspaceRoot(
        id: 'sdcard',
        kind: WorkspaceRootKind.sandboxWorkspace,
        access: WorkspaceRootAccess.nativeFs,
        displayName: 'External Storage (/sdcard)',
        pathOrUri: '/storage/emulated/0/Documents/ferrislm',
        writable: true,
      ),
    ],
    files: <String, Map<String, String>>{
      _rootId: <String, String>{
        _pyScriptName: _pyScriptSource,
        'kernel_dispatch.rs': _rustSource,
        'release_notes.md': _mdSource,
        'benchmarks.csv': _csvSource,
        'roofline_plot.svg':
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 240"><rect width="640" height="240" fill="#0D1117"/></svg>',
        'model_config.json':
            '{"model_id": "gemma-3-4b-it-q4_k_m", "quantization": "Q4_K_M", "context_length": 32768, "gpu_dispatch": {"backend": "vk-compute-wgsl", "flash_attention": true}}',
      },
    },
  );
}

FakeScriptRunnerService _buildFakeScriptRunner() {
  final BigInt nextFireMs = BigInt.from(
    DateTime.now().add(const Duration(minutes: 45)).millisecondsSinceEpoch,
  );
  return FakeScriptRunnerService(
    caps: embeddedOnlyCaps,
    initialTasks: <ScheduledScriptTask>[
      ScheduledScriptTask(
        taskId: 'sst_hourly_eval_01',
        label: 'Hourly Accuracy Benchmark (MMLU-Pro + HumanEval)',
        script: const RunScriptRequest(
          rootId: _rootId,
          relPath: _pyScriptName,
          runner: ScriptRunner.embeddedPython,
          args: <String>['--suite=mmlu_pro'],
        ),
        spec: const ScheduleSpec.cron(expr: '0 * * * *'),
        fireAtUnixMs: nextFireMs,
        state: const ScheduledTaskState.armed(),
        createdAtMs: nextFireMs,
        firedCount: 14,
        lastRun: ScriptRunSummary(
          startedAtMs: nextFireMs,
          durationMs: BigInt.from(38),
          outcome: const ScriptRunOutcome.exited(code: 0),
          stdoutTail: '[eval_pipeline] Pass rate: 94.2% (155/164 tasks)',
          stderrTail: '',
        ),
      ),
    ],
    eventsFor: (request) => successfulRunEvents(
      request,
      stdoutLine: '[eval_pipeline] Pass rate: 94.2% (155/164 tasks)',
      durationMs: 38,
    ),
  );
}

String _buildFileDiffPreviewJson() {
  return jsonEncode(<String, Object?>{
    'status': 'ok',
    'visualization': <String, Object?>{
      'kind': 'file_diff',
      'path': 'eval_pipeline.py',
      'before_content':
          'def run_benchmark() -> None:\n    print("Running default suite...")\n',
      'after_content': _pyScriptSource,
      'unified_diff':
          '@@ -1,2 +1,4 @@\n def run_benchmark() -> None:\n-    print("Running default suite...")\n+    print("[eval_pipeline] Starting MMLU-Pro + HumanEval pass@1 suite...")\n+    print("[eval_pipeline] Pass rate: 94.2% (155/164 tasks)")\n',
      'lines_added': 2,
      'lines_removed': 1,
      'can_revert': true,
      'actor_badge': 'main · edit_file',
      'agent_id': 'main',
      'sha256':
          '8f4d9e2a1c3b7a90e5d4c2b1a09876543210fedcba9876543210fedcba987654',
      'ledger_seq': 4,
      'hunks': <Map<String, Object?>>[
        <String, Object?>{
          'header': '@@ -1,2 +1,4 @@ def run_benchmark()',
          'lines': <Map<String, Object?>>[
            <String, Object?>{
              'kind': 'context',
              'line_number_before': 1,
              'line_number_after': 1,
              'text': 'def run_benchmark() -> None:',
            },
            <String, Object?>{
              'kind': 'removed',
              'line_number_before': 2,
              'text': '    print("Running default suite...")',
            },
            <String, Object?>{
              'kind': 'added',
              'line_number_after': 2,
              'text':
                  '    print("[eval_pipeline] Starting MMLU-Pro + HumanEval pass@1 suite...")',
            },
            <String, Object?>{
              'kind': 'added',
              'line_number_after': 3,
              'text':
                  '    print("[eval_pipeline] Pass rate: 94.2% (155/164 tasks)")',
            },
          ],
        },
      ],
    },
  });
}

List<Override> _buildAuditOverrides(
  InMemoryWorkspaceService workspace,
  FakeScriptRunnerService runner,
) {
  final now = DateTime.utc(2026, 9, 23, 11, 30);
  final nowSecs = BigInt.from(now.millisecondsSinceEpoch ~/ 1000);
  final initialConvSummaries = <ConversationSummary>[
    ConversationSummary(
      id: const ConversationId(field0: 'conv_release_audit'),
      title: 'Eval Pipeline & OS Scheduler Audit',
      createdAt: nowSecs - BigInt.from(300),
      updatedAt: nowSecs,
      messageCount: BigInt.from(6),
      activeBranch: const BranchId(field0: 'main'),
      preset: const PresetId(field0: 'default'),
    ),
    ConversationSummary(
      id: const ConversationId(field0: 'conv_kda_kernel'),
      title: 'Vulkan KDA Recurrent State Tuning',
      createdAt: nowSecs - BigInt.from(10800),
      updatedAt: nowSecs - BigInt.from(7200),
      messageCount: BigInt.from(14),
      activeBranch: const BranchId(field0: 'main'),
      preset: const PresetId(field0: 'default'),
    ),
  ];
  final seededRuns = <RunSnapshot>[
    RunSnapshot(
      id: const RunId(field0: 'run_primary_01'),
      spec: const RunSpec(
        conversation: ConversationId(field0: 'conv_release_audit'),
        branch: BranchId(field0: 'main'),
        model: ModelRef(
          backend: 'local_vulkan',
          model: 'edge0-35b',
        ),
        priority: RunPriority.interactive,
        mode: SessionExecutionMode.standard,
      ),
      status: const RunStatus.running(),
      createdAt: BigInt.from(1730000000),
      updatedAt: BigInt.from(1730000012),
      promptTokens: 1840,
      completionTokens: 620,
      tokPerSec: 42.8,
    ),
    RunSnapshot(
      id: const RunId(field0: 'run_sub_verifier'),
      spec: const RunSpec(
        conversation: ConversationId(field0: 'conv_release_audit'),
        branch: BranchId(field0: 'main'),
        parent: RunId(field0: 'run_primary_01'),
        model: ModelRef(
          backend: 'local_vulkan',
          model: 'gemma-4-e4b',
        ),
        priority: RunPriority.background,
        mode: SessionExecutionMode.standard,
      ),
      status: const RunStatus.completed(),
      createdAt: BigInt.from(1730000002),
      updatedAt: BigInt.from(1730000009),
      promptTokens: 640,
      completionTokens: 310,
      tokPerSec: 98.4,
    ),
  ];
  final mockBackend = MockBackendService.instant(
    activeExecutionPath: ExecutionPath.gpuVulkan,
    initialConversations: initialConvSummaries,
  )..seedRuns(seededRuns);

  final artifact = ArtifactRecord.initial(
    id: 'art_eval_report',
    kind: ArtifactKind.document,
    title: 'MoE Kernel Benchmark & Telemetry Report',
    content: _mdSource,
    createdAt: now,
  );

  final userMsg = ChatMessage(
    id: 'msg_1',
    role: MessageRole.user,
    content:
        'Run `eval_pipeline.py` in the workspace, patch the pass@1 summary output, and verify OS background scheduling.',
    createdAt: now.subtract(const Duration(minutes: 2)),
  );

  final assistantMsg = ChatMessage(
    id: 'msg_2',
    role: MessageRole.assistant,
    content:
        'I executed `eval_pipeline.py` inside the Monty Python VFS sandbox (`94.2%` pass@1 across 164 tasks), updated the benchmark reporter with optimistic SHA-256 concurrency (`ledger_seq #4`), and verified `systemd --user` + `WorkManager` background sync.',
    reasoning: const ReasoningState(
      text:
          '1. Read `eval_pipeline.py` from the sandbox workspace and verify SHA-256 digest.\n'
          '2. Patch `run_benchmark()` via `edit_file` and execute inside Monty VFS (`< 2 MiB` RAM).\n'
          '3. Emit structured benchmark report artifact for interactive Studio review.',
      isGenerating: false,
      isCollapsed: false,
      elapsedDuration: Duration(milliseconds: 1420),
      tokenCount: 184,
    ),
    tools: <ToolExecution>[
      ToolExecution(
        id: 'tool_edit_1',
        name: 'edit_file',
        rawArgs: '{"path":"eval_pipeline.py","expected_sha256":"8f4d9e2a"}',
        lifecycle: ToolLifecycleState.done,
        duration: const Duration(milliseconds: 42),
        isCollapsed: false,
        resultPreview: _buildFileDiffPreviewJson(),
      ),
      const ToolExecution(
        id: 'tool_py_2',
        name: 'execute_python',
        rawArgs: '{"script":"eval_pipeline.py"}',
        lifecycle: ToolLifecycleState.done,
        duration: Duration(milliseconds: 318),
        isCollapsed: false,
        resultPreview:
            '[eval_pipeline] Starting MMLU-Pro + HumanEval pass@1 suite...\n[eval_pipeline] Pass rate: 94.2% (155/164 tasks)',
      ),
    ],
    artifacts: <ArtifactRecord>[artifact],
    stats: const MessageStats(
      promptTokens: 412,
      completionTokens: 286,
      totalTokens: 698,
      ttftMs: 110.0,
      totalDuration: Duration(milliseconds: 2890),
      tokensPerSecond: 98.4,
      modelId: 'gemma-4-e4b',
      weightsFormat: 'int4_kda',
    ),
    modelBinding: const MessageModelBinding(
      modelId: 'gemma-4-e4b',
      backend: 'Vulkan GPU (int4)',
      reason: 'interactive_fast',
      resolvedAtMs: 1730000000000,
    ),
    createdAt: now,
  );

  final readySettingsNotifier = SettingsLoadStateNotifier()
    ..markReady(
      copyDto(
        baseConfigDto,
        tomlText: '[model]\nactive = "mock-35b-multimodal"\n',
        mcpJsonText: '{"mcpServers":{}}',
        persistedPath: '~/.config/flm/agent.toml',
        storeKind: 'native_file',
        storeDescription: 'Native TOML config store (~/.config/flm/agent.toml)',
        themeMode: 'dark',
        onboardingCompleted: true,
        settingsLastCategory: 'appearance',
        defaultSessionMode: ConfigSessionMode.standard,
        ttsResponseMode: 'off',
        defaultBackend: 'local_vulkan',
        remoteEndpoint: 'http://127.0.0.1:8080',
        maxContextLength: 32768,
        allowedModels: <String>['mock-35b-multimodal', 'mock-8b-text'],
        allowAgentConfigEdit: true,
        autoresumePolicy: 'prompt',
        temperature: 0.7,
        topP: 0.95,
        maxOutputTokens: 4096,
        activePreset: 'default',
        microphonePermissionGranted: true,
        backgroundServicePermissionGranted: true,
      ),
    );

  return <Override>[
    backendServiceProvider.overrideWithValue(mockBackend),
    workspaceServiceProvider.overrideWithValue(workspace),
    scriptRunnerServiceProvider.overrideWithValue(runner),
    settingsLoadStateProvider.overrideWith((ref) => readySettingsNotifier),
    desktopLayoutProvider.overrideWith(
      (ref) => DesktopLayoutNotifier()..expandRight(),
    ),
    chatProvider.overrideWith(
      (ref) => ChatNotifier(mockBackend)
        ..state = ChatState(
          conversationId: 'conv_release_audit',
          activeBranch: 'main',
          messages: <ChatMessage>[userMsg, assistantMsg],
        ),
    ),
    conversationListProvider.overrideWith(
      (ref) => ConversationListNotifier(mockBackend)
        ..state = ConversationListState(
          conversations: <ConversationItem>[
            ConversationItem(
              id: 'conv_release_audit',
              title: 'Eval Pipeline & OS Scheduler Audit',
              createdAt: now.subtract(const Duration(minutes: 5)),
              updatedAt: now,
              messageCount: 6,
              activeBranch: 'main',
              preset: 'default',
              isPinned: true,
              lastMessagePreview:
                  'I executed eval_pipeline.py inside the Monty Python VFS...',
            ),
            ConversationItem(
              id: 'conv_kda_kernel',
              title: 'Vulkan KDA Recurrent State Tuning',
              createdAt: now.subtract(const Duration(hours: 3)),
              updatedAt: now.subtract(const Duration(hours: 2)),
              messageCount: 14,
              activeBranch: 'main',
              preset: 'default',
              lastMessagePreview:
                  'Cooperative workgroup shared memory reduces VRAM loads by 128x',
            ),
          ],
        ),
    ),
    runsProvider.overrideWith(
      (ref) => RunsNotifier(mockBackend)
        ..state = RunsState(
          runs: seededRuns,
        ),
    ),
    mcpTrafficLogsProvider.overrideWith(
      (ref) async => <McpRpcLogEntry>[
        McpRpcLogEntry(
          serverId: 'ghidra-mcp',
          direction: McpRpcDirection.outbound,
          method: 'tools/call (decompile_function)',
          timestamp: DateTime.utc(2026, 9, 23, 11, 29, 50),
          latencyMs: 18,
          jsonPayload:
              '{"name":"decompile_function","arguments":{"addr":"0x401000"}}',
        ),
        McpRpcLogEntry(
          serverId: 'ghidra-mcp',
          direction: McpRpcDirection.inbound,
          method: 'tools/call (decompile_function)',
          timestamp: DateTime.utc(2026, 9, 23, 11, 29, 51),
          latencyMs: 18,
          jsonPayload: '{"status":"ok","lines":64,"symbol":"dispatch_kernel"}',
        ),
      ],
    ),
  ];
}

void main() {
  setUpAll(() async {
    await _loadRealTestFonts();
  });

  group('All Features Multi-Round Visual Screenshot Audit', () {
    testWidgets(
      'Round 1A: Desktop Agentic Turn, Diffs, Timeline, Swarm, Telemetry & Studio',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(2880, 1800);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final workspace = _buildWorkspaceService();
        final runner = _buildFakeScriptRunner();
        final boundaryKey = GlobalKey();

        await tester.pumpWidget(
          ProviderScope(
            overrides: _buildAuditOverrides(workspace, runner),
            child: RepaintBoundary(
              key: boundaryKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const AdaptiveScaffold(),
              ),
            ),
          ),
        );
        await _pumpFrames(tester);

        // 1. Capture Rich Agentic Turn (ReasoningCard + DiffViewerCard + FileProvenanceBadge + ArtifactMiniCard + Sortable File Manager)
        final Finder sortSelector =
            find.byKey(const Key('workspace_sort_field_selector'));
        expect(sortSelector, findsOneWidget);
        await tester.tap(sortSelector);
        await _pumpFrames(tester);
        expect(
          find.byKey(const Key('workspace_sort_chip_lastModified')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('workspace_sort_chip_size')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('workspace_sort_chip_createdTime')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('workspace_sort_chip_history')),
          findsOneWidget,
        );
        await tester.tap(
          find.byKey(const Key('workspace_sort_chip_lastModified')),
        );
        await _pumpFrames(tester);
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/feature_01_desktop_agentic_turn.png',
        );

        // 1b. Verify clicking `eval_pipeline.py` inline file pill opens FilePreviewWorkbench in the right panel
        final pyPill = find.byKey(
          const Key('inline_code_file_pill_eval_pipeline.py'),
        );
        expect(pyPill, findsWidgets);
        await tester.tap(pyPill.first);
        await _pumpFrames(tester);
        expect(
          find.byKey(const Key('mobile_file_preview_back_button')),
          findsOneWidget,
        );
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/feature_01b_desktop_clicked_file_pill.png',
        );
        await tester.tap(
          find.byKey(const Key('mobile_file_preview_back_button')),
        );
        await _pumpFrames(tester);

        // 1c. Verify clicking `v2 · 2 rev` history badge on `eval_pipeline.py` in the File Manager opens FileHistoryAndInfoPanel
        final historyBadge = find.byKey(
          const Key('file_history_badge_eval_pipeline.py'),
        );
        expect(historyBadge, findsOneWidget);
        await tester.tap(historyBadge);
        await _pumpFrames(tester);
        expect(
          find.byKey(const Key('file_history_and_info_panel')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('file_metadata_summary_card')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('file_revision_history_list')),
          findsOneWidget,
        );
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/feature_01c_desktop_file_history_inspector.png',
        );
        await tester.tap(
          find.byKey(const Key('mobile_file_preview_back_button')),
        );
        await _pumpFrames(tester);

        final container = ProviderScope.containerOf(
          tester.element(find.byType(AdaptiveScaffold)),
        );

        // 2. Switch Workbench to Diffs tab (RecentChangesView)
        container
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.diffReview);
        await _pumpFrames(tester);
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/feature_02_desktop_workbench_diffs.png',
        );

        // Click into the diff to inspect unified DiffView
        final reviewBtn = find.text('Review Diff');
        if (reviewBtn.evaluate().isNotEmpty) {
          await tester.tap(reviewBtn.first);
          await _pumpFrames(tester);
        }
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/feature_02b_desktop_workbench_diff_detail.png',
        );

        // 3. Switch Workbench to Timeline tab (BranchGraphView + Turn Checkpoints)
        container
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.timeline);
        await _pumpFrames(tester);
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/feature_03_desktop_workbench_timeline.png',
        );

        // 4. Switch Workbench to Swarm Supervision tab (RunTreeSheet)
        container
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.swarm);
        await _pumpFrames(tester);
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/feature_04_desktop_workbench_swarm.png',
        );

        // 5. Switch Workbench to Telemetry tab (Engine & MoE NerdStatsPanel)
        container
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.telemetry);
        await _pumpFrames(tester);
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/feature_05_desktop_workbench_telemetry.png',
        );

        // Switch Telemetry segmented button to MCP Traffic
        final mcpSegment = find.text('MCP Traffic');
        if (mcpSegment.evaluate().isNotEmpty) {
          await tester.tap(mcpSegment.first);
          await _pumpFrames(tester);
          await _captureScreenshot(
            tester,
            boundaryKey,
            '$_artifactDir/feature_05b_desktop_workbench_mcp_traffic.png',
          );
        }

        // 6. Open Artifact in Studio Workbench
        final artifact = ArtifactRecord.initial(
          id: 'art_eval_report',
          kind: ArtifactKind.document,
          title: 'MoE Kernel Benchmark & Telemetry Report',
          content: _mdSource,
        );
        container.read(studioProvider.notifier).openArtifact(artifact);
        container
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.studio);
        await _pumpFrames(tester);
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/feature_06_desktop_workbench_studio.png',
        );
      },
    );

    testWidgets(
      'Round 1B: Desktop Markdown/CSV Preview, Models Screen & Settings Screen',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(2880, 1800);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final workspace = _buildWorkspaceService();
        final runner = _buildFakeScriptRunner();
        final boundaryKey = GlobalKey();

        await tester.pumpWidget(
          ProviderScope(
            overrides: _buildAuditOverrides(workspace, runner),
            child: RepaintBoundary(
              key: boundaryKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const AdaptiveScaffold(),
              ),
            ),
          ),
        );
        await _pumpFrames(tester);

        final container = ProviderScope.containerOf(
          tester.element(find.byType(AdaptiveScaffold)),
        );

        // 7. Navigate to Files route and preview Markdown & CSV
        container.read(routerProvider.notifier).navigateTo(AppRoute.files);
        await _pumpFrames(tester);
        final mdEntry = find.byKey(
          const Key('workspace_file_entry_release_notes.md'),
        );
        if (mdEntry.evaluate().isNotEmpty) {
          await tester.tap(mdEntry.first);
          await _pumpFrames(tester);
        }
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/feature_07_desktop_file_markdown_and_edit.png',
        );

        // 7b. Switch to Edit mode with Line Numbers & Find/Replace bar
        final editTab = find.byKey(const Key('file_preview_mode_tab_edit'));
        if (editTab.evaluate().isNotEmpty) {
          await tester.tap(editTab.first);
          await _pumpFrames(tester);
          final findToggle =
              find.byKey(const Key('editor_find_replace_toggle'));
          if (findToggle.evaluate().isNotEmpty) {
            await tester.tap(findToggle.first);
            await _pumpFrames(tester);
          }
          await _captureScreenshot(
            tester,
            boundaryKey,
            '$_artifactDir/desktop_06_rich_code_editor_and_find_replace.png',
          );
        }

        // 7c. Select roofline_plot.svg for Inline Image & SVG Vector Canvas preview
        final svgEntry = find.byKey(
          const Key('workspace_file_entry_roofline_plot.svg'),
        );
        if (svgEntry.evaluate().isNotEmpty) {
          await tester.tap(svgEntry.first);
          await _pumpFrames(tester);
          final previewTab =
              find.byKey(const Key('file_preview_mode_tab_preview'));
          if (previewTab.evaluate().isNotEmpty) {
            await tester.tap(previewTab.first);
            await _pumpFrames(tester);
          }
          await _captureScreenshot(
            tester,
            boundaryKey,
            '$_artifactDir/desktop_07_inline_image_and_svg_preview.png',
          );
        }

        // 8. Navigate to Models route (ModelManagerScreen)
        container.read(routerProvider.notifier).navigateTo(AppRoute.models);
        await _pumpFrames(tester);
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/feature_08_desktop_models_screen.png',
        );

        // 10. Navigate to Settings route (SettingsScreen)
        container.read(routerProvider.notifier).navigateTo(AppRoute.settings);
        await _pumpFrames(tester);
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/feature_10_desktop_settings_screen.png',
        );
      },
    );

    testWidgets(
      'Round 1C: Mobile Agentic Turn, Drawer, Models Screen & Settings Screen (390x844)',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(780, 1688);
        tester.view.devicePixelRatio = 2.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final workspace = _buildWorkspaceService();
        final runner = _buildFakeScriptRunner();
        final boundaryKey = GlobalKey();

        await tester.pumpWidget(
          ProviderScope(
            overrides: _buildAuditOverrides(workspace, runner),
            child: RepaintBoundary(
              key: boundaryKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: const AdaptiveScaffold(),
              ),
            ),
          ),
        );
        await _pumpFrames(tester);

        // 12. Mobile Rich Agentic Turn
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/feature_12_mobile_agentic_turn.png',
        );

        // 12b. Verify clicking `eval_pipeline.py` file pill on Mobile opens FilePreviewWorkbench
        final mobilePyPill = find.byKey(
          const Key('inline_code_file_pill_eval_pipeline.py'),
        );
        expect(mobilePyPill, findsWidgets);
        await tester.tap(mobilePyPill.first);
        await _pumpFrames(tester);
        expect(
          find.byKey(const Key('mobile_file_preview_back_button')),
          findsOneWidget,
        );

        final container = ProviderScope.containerOf(
          tester.element(find.byType(AdaptiveScaffold)),
        );

        // 9. Mobile Models Screen
        container.read(routerProvider.notifier).navigateTo(AppRoute.models);
        await _pumpFrames(tester);
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/feature_09_mobile_models_screen.png',
        );

        // 11. Mobile Settings Screen
        container.read(routerProvider.notifier).navigateTo(AppRoute.settings);
        await _pumpFrames(tester);
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/feature_11_mobile_settings_screen.png',
        );

        // 13. Mobile Models & Backend Settings -> LoRA Adapters, Training Studio & TPS Benchmark (390x844)
        await tester.tap(find.text('Models & Backend'));
        await _pumpFrames(tester);

        // 13a. Open LoRA Adapters Screen on Mobile (390x844)
        await tester.tap(
          find.byKey(const Key('settings_open_lora_adapters_entry')),
        );
        await _pumpFrames(tester);
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/mobile_lora_adapters_screen.png',
        );
        await tester.pageBack();
        await _pumpFrames(tester);

        // 13b. Open On-Device Training & Distillation Studio Sheet on Mobile (390x844)
        await tester.tap(
          find.byKey(const Key('settings_open_training_studio_entry')),
        );
        await _pumpFrames(tester);
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/mobile_model_training_studio_sheet.png',
        );
        Navigator.of(tester.element(find.byType(Scaffold).last)).pop();
        await _pumpFrames(tester);

        // 13c. Open On-Device Speed & TPS Benchmark Sheet on Mobile (390x844)
        await tester.tap(
          find.byKey(const Key('settings_open_model_benchmark_entry')),
        );
        await _pumpFrames(tester);
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/mobile_model_benchmark_sheet.png',
        );
        Navigator.of(tester.element(find.byType(Scaffold).last)).pop();
        await _pumpFrames(tester);

        // Back to Settings root category list on mobile
        await tester.pageBack();
        await _pumpFrames(tester);

        // 14. Open Tools & Agents -> MCP Registry Screen on Mobile (390x844)
        await tester.tap(find.text('Tools & Agents'));
        await _pumpFrames(tester);
        final Finder mcpRegistryBtn = find.byKey(
          const Key('settings_open_mcp_registry_button'),
        );
        await tester.ensureVisible(mcpRegistryBtn);
        await _pumpFrames(tester);
        await tester.tap(mcpRegistryBtn);
        await _pumpFrames(tester);
        await _captureScreenshot(
          tester,
          boundaryKey,
          '$_artifactDir/mobile_mcp_registry_screen.png',
        );
      },
    );
  });
}

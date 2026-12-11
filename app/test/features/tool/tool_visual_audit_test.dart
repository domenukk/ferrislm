import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_approval_request.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_visualization.dart';
import 'package:ferrislm_app/src/features/tool/presentation/approval_bar.dart';
import 'package:ferrislm_app/src/features/tool/presentation/code_file_preview_card.dart';
import 'package:ferrislm_app/src/features/tool/presentation/shell_command_card.dart';
import 'package:ferrislm_app/src/features/tool/presentation/subagent_tree_card.dart';
import 'package:ferrislm_app/src/features/tool/presentation/trajectory_step_group_card.dart';
import 'package:ferrislm_app/src/features/tool/presentation/widgets/compact_shrunken_file_pill.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _auditDir = '/tmp/ferrislm_visual_audit';

enum _ViewportSpec {
  desktop('desktop', Size(1280, 900)),
  tablet('tablet', Size(800, 900)),
  phone('phone', Size(390, 844)),
  ultraNarrow('ultra_narrow', Size(320, 800));

  const _ViewportSpec(this.slug, this.size);
  final String slug;
  final Size size;
}

Future<void> _captureMultiViewport(
  WidgetTester tester, {
  required String baseName,
  required Widget Function() builder,
}) async {
  for (final _ViewportSpec vp in _ViewportSpec.values) {
    final GlobalKey boundaryKey =
        GlobalKey(debugLabel: '${baseName}_${vp.slug}');
    tester.view.physicalSize = vp.size;
    tester.view.devicePixelRatio = 1.0;
    addTearDown(() {
      tester.view.resetPhysicalSize();
      tester.view.resetDevicePixelRatio();
    });

    await tester.pumpWidget(
      ProviderScope(
        child: MaterialApp(
          debugShowCheckedModeBanner: false,
          theme: AppTheme.dark(),
          home: RepaintBoundary(
            key: boundaryKey,
            child: Scaffold(
              body: SafeArea(
                child: SingleChildScrollView(
                  padding: const EdgeInsets.all(12),
                  child: builder(),
                ),
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pump(const Duration(milliseconds: 250));
    await tester.pump(const Duration(milliseconds: 250));
    expect(tester.takeException(), isNull);

    await tester.runAsync(() async {
      final RenderObject? ro = boundaryKey.currentContext?.findRenderObject();
      expect(ro, isNotNull);
      final ui.Image image =
          await (ro! as dynamic).toImage(pixelRatio: 1.0) as ui.Image;
      final byteData = await image.toByteData(format: ui.ImageByteFormat.png);
      image.dispose();
      expect(byteData, isNotNull);
      Directory(_auditDir).createSync(recursive: true);
      final File outFile = File('$_auditDir/${baseName}_${vp.slug}.png');
      await outFile.writeAsBytes(byteData!.buffer.asUint8List(), flush: true);
    });
  }
}

void main() {
  testWidgets('1. ApprovalBar multi-viewport visual audit', (
    WidgetTester tester,
  ) async {
    await _captureMultiViewport(
      tester,
      baseName: 'tool_approval_bar',
      builder: () => ApprovalBar(
        request: const ToolApprovalRequest(
          id: 'req-shell-01',
          toolName: 'run_command',
          formattedArgs:
              '{"command": "cargo test --workspace -- --test-threads=2", "cwd": "/workspace/edge0-rs"}',
          provenanceTurnId: 'turn-42',
        ),
        similarCount: 3,
        onDecision: (_) {},
        onApproveAllSimilar: () {},
      ),
    );
  });

  testWidgets('2. ShellCommandCard multi-viewport visual audit', (
    WidgetTester tester,
  ) async {
    await _captureMultiViewport(
      tester,
      baseName: 'tool_shell_command_card',
      builder: () => const Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          ShellCommandCard(
            result: ShellCommandVisualization(
              command: 'cargo test -p flm-agent -- --test-threads=2',
              cwd: '/workspace/edge0-rs',
              exitCode: 0,
              stdout:
                  'running 14 tests\ntest tools::fs::ledger::tests::tracks_sha256_provenance ... ok\ntest result: ok. 14 passed; 0 failed',
              stderr: '',
              durationMs: 840,
              truncated: false,
            ),
          ),
          SizedBox(height: 12),
          ShellCommandCard(
            result: ShellCommandVisualization(
              command: 'python3 scripts/lint_hygiene.py --strict',
              cwd: '/workspace/edge0-rs',
              exitCode: 1,
              stdout: 'Scanning 182 files across workspace...',
              stderr:
                  'ERROR: Found magic string literal in crates/flm-common/src/config.rs:88',
              durationMs: 310,
              truncated: false,
            ),
          ),
        ],
      ),
    );
  });

  testWidgets('3. CodeFilePreviewCard & CompactShrunkenFilePill visual audit', (
    WidgetTester tester,
  ) async {
    await _captureMultiViewport(
      tester,
      baseName: 'tool_code_file_preview_card',
      builder: () => Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          CodeFilePreviewCard(
            filePath: 'crates/flm-agent/src/tools/fs/ledger.rs',
            startLine: 40,
            totalLines: 180,
            language: 'rust',
            provenance: const FileAccessProvenance(
              actorBadge: 'main · view_file',
              agentId: 'main',
              scriptEntrypoint: null,
              // FIXTURE-DIGEST: visual audit test fixture
              sha256: '7d865e959b2466918c9863afca942d0f',
              ledgerSeq: 12,
            ),
            onOpenInWorkbench: () {},
            lines: const <String>[
              'pub struct FileAccessEntry {',
              '    pub path: PathBuf,',
              '    pub sha256: String,',
              '    pub ledger_seq: u64,',
              '}',
            ],
          ),
          const SizedBox(height: 12),
          CompactShrunkenFilePill(
            tool: const ToolExecution(
              id: 'tool-edit-1',
              name: 'replace_file_content',
              rawArgs:
                  '{"path": "crates/flm-agent/src/tools/fs/ledger.rs", "StartLine": 40, "EndLine": 45}',
              lifecycle: ToolLifecycleState.done,
              duration: Duration(milliseconds: 42),
              resultPreview:
                  '{"visualization":{"kind":"file_diff","path":"crates/flm-agent/src/tools/fs/ledger.rs","before_content":"pub sha256: String,\\n","after_content":"pub sha256: String,\\npub ledger_seq: u64,\\n","unified_diff":"@@ -1 +1,2 @@\\n pub sha256: String,\\n+pub ledger_seq: u64,\\n","lines_added":3,"lines_removed":1,"can_revert":true,"hunks":[{"header":"@@ -42,1 +42,2 @@","lines":[{"kind":"context","line_number_before":42,"line_number_after":42,"text":"pub sha256: String,"},{"kind":"added","line_number_before":null,"line_number_after":43,"text":"pub ledger_seq: u64,"}]}]}}',
            ),
            onToggle: () {},
          ),
        ],
      ),
    );
  });

  testWidgets('4. SubagentTreeCard multi-viewport visual audit', (
    WidgetTester tester,
  ) async {
    await _captureMultiViewport(
      tester,
      baseName: 'tool_subagent_tree_card',
      builder: () => SubagentTreeCard(
        parentRunId: 'swarm-run-09',
        onStopSubagent: (_) {},
        nodes: const <SubagentTreeNodeItem>[
          SubagentTreeNodeItem(
            subagentId: 'sub-verifier-01',
            role: 'Red-Before-Green Gate Verifier',
            statusBadge: 'RUNNING',
            tokensPerSec: 68.4,
            modelTier: 'pro',
            stepLogs: <String>[
              'Inspecting crates/flm-agent/src/tools/fs/ledger.rs',
              'Running cargo test --package flm-agent -- --test-threads=2',
            ],
            canStop: true,
          ),
          SubagentTreeNodeItem(
            subagentId: 'sub-auditor-02',
            role: 'Code Hygiene & Modularity Auditor',
            statusBadge: 'COMPLETED',
            tokensPerSec: 81.2,
            modelTier: 'flash',
            stepLogs: <String>[
              'Verified 0 files >= 1200 lines and 0 functions > 100 lines',
            ],
            canStop: false,
          ),
        ],
      ),
    );
  });

  testWidgets('5. TrajectoryStepGroupCard multi-viewport visual audit', (
    WidgetTester tester,
  ) async {
    await _captureMultiViewport(
      tester,
      baseName: 'tool_trajectory_step_group_card',
      builder: () => TrajectoryStepGroupCard(
        initiallyExpanded: true,
        alwaysShowHeader: true,
        tools: const <ToolExecution>[
          ToolExecution(
            id: 't-1',
            name: 'view_file',
            rawArgs: '{"path": "crates/flm-agent/src/orchestrator.rs"}',
            lifecycle: ToolLifecycleState.done,
            duration: Duration(milliseconds: 18),
            resultPreview: 'Read 120 lines',
          ),
          ToolExecution(
            id: 't-2',
            name: 'replace_file_content',
            rawArgs: '{"path": "crates/flm-agent/src/orchestrator.rs"}',
            lifecycle: ToolLifecycleState.done,
            duration: Duration(milliseconds: 35),
            resultPreview: 'Updated orchestrator.rs (+12 / -4)',
          ),
          ToolExecution(
            id: 't-3',
            name: 'run_command',
            rawArgs: '{"command": "cargo check --workspace"}',
            lifecycle: ToolLifecycleState.done,
            duration: Duration(milliseconds: 620),
            resultPreview: 'Finished dev profile in 0.62s',
          ),
        ],
      ),
    );
  });
}

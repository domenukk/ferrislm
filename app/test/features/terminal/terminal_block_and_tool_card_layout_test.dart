import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/terminal/widgets/terminal_command_block_card.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_card.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _kScreenshotEnvVar = 'FLM_SCREENSHOT_DIR';

Future<void> _loadAppFonts(WidgetTester tester) async {
  await tester.runAsync(() async {
    final String home = Platform.environment['HOME'] ??
        Platform.environment['USERPROFILE'] ??
        '';
    final List<String> candidates = <String>[
      '$home/.local/share/flutter/bin/cache/artifacts/material_fonts',
      '$home/toolchains/flutter/bin/cache/artifacts/material_fonts',
    ];
    Directory? dir;
    for (final String c in candidates) {
      final Directory d = Directory(c);
      if (d.existsSync()) {
        dir = d;
        break;
      }
    }
    if (dir == null) return;

    final Map<String, String> filesByLower = <String, String>{
      for (final FileSystemEntity e in dir.listSync())
        if (e is File) e.uri.pathSegments.last.toLowerCase(): e.path,
    };
    Future<ByteData> readFont(String filename) async {
      final String? resolved = filesByLower[filename.toLowerCase()];
      final Uint8List bytes =
          await File(resolved ?? '${dir!.path}/$filename').readAsBytes();
      return ByteData.view(bytes.buffer);
    }

    for (final String family in <String>[
      'Inter',
      'Roboto',
      '.SF Pro Text',
      '.SF UI Text',
      'Segoe UI',
      'JetBrains Mono',
      'JetBrainsMono',
      'RobotoMono',
      'monospace',
      'Consolas',
      'FlutterTest',
    ]) {
      final FontLoader loader = FontLoader(family)
        ..addFont(readFont('Roboto-Regular.ttf'))
        ..addFont(readFont('Roboto-Medium.ttf'))
        ..addFont(readFont('Roboto-Bold.ttf'))
        ..addFont(readFont('Roboto-Light.ttf'));
      await loader.load();
    }

    if (filesByLower.containsKey('materialicons-regular.otf')) {
      final FontLoader materialIcons = FontLoader('MaterialIcons')
        ..addFont(readFont('MaterialIcons-Regular.otf'));
      await materialIcons.load();
    }
  });
}

Future<void> _capturePng(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  final String outDir = Platform.environment[_kScreenshotEnvVar] ?? '';
  if (outDir.isEmpty) return;

  final RenderObject? ro = repaintKey.currentContext?.findRenderObject();
  if (ro is! RenderRepaintBoundary) return;

  await tester.runAsync(() async {
    final ui.Image image = await ro.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    image.dispose();
    if (byteData == null) return;
    final File outFile = File('$outDir/$filename');
    await outFile.parent.create(recursive: true);
    await outFile.writeAsBytes(byteData.buffer.asUint8List(), flush: true);
  });
}

void main() {
  for (final ({String name, Size size}) vp in <({String name, Size size})>[
    (name: 'desktop', size: const Size(1440, 900)),
    (name: 'tablet', size: const Size(834, 1194)),
    (name: 'phone', size: const Size(390, 844)),
  ]) {
    testWidgets(
      'TerminalCommandBlockCard, ToolCard, and ToolResultView layout across ${vp.name}',
      (WidgetTester tester) async {
        await _loadAppFonts(tester);
        tester.view.physicalSize = vp.size;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final GlobalKey repaintKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            key: UniqueKey(),
            child: RepaintBoundary(
              key: repaintKey,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: Scaffold(
                  appBar: AppBar(
                    title: const Text('Terminal Blocks & Tool Cards'),
                  ),
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(12.0),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: <Widget>[
                        const TerminalCommandBlockCard(
                          block: TerminalCommandBlock(
                            id: 1,
                            command:
                                'flm.exe run qwen3.5-0.8b --prompt "Give 2 rules for safe terminal command execution" --max-tokens 36',
                            stdout:
                                'ExecutionPlan: class=D (Dense) | tier=T3 | kv_budget_bytes=94371840\nPrefill completed successfully elapsed=620.8ms\n1. Use explicit command-line syntax\n2. Validate paths before execution',
                            durationMs: 621,
                            exitCode: 0,
                            engine: TerminalEngineKind.sandboxedShell,
                            origin: TerminalExecutionOrigin.agentShell,
                            diagnostics: <DiagnosticSlice>[
                              DiagnosticSlice(
                                filePath: 'crates/flm-engine/src/prerouter.rs',
                                line: 42,
                                column: 9,
                                message: 'Verified CPU prefill path',
                              ),
                            ],
                          ),
                          initiallyCollapsed: false,
                        ),
                        const SizedBox(height: 8.0),
                        const TerminalCommandBlockCard(
                          block: TerminalCommandBlock(
                            id: 2,
                            command:
                                'python3 scripts/check_file_lengths.py && python3 scripts/check_no_abs_paths.py',
                            stdout: 'All files <= 1200 lines\nOK',
                            durationMs: 184,
                            exitCode: 0,
                            engine: TerminalEngineKind.montyRepl,
                            origin: TerminalExecutionOrigin.agentPython,
                          ),
                          initiallyCollapsed: true,
                        ),
                        const SizedBox(height: 12.0),
                        ToolCard(
                          tool: const ToolExecution(
                            id: 'tool-edit-1',
                            name: 'edit_file',
                            rawArgs:
                                '{"path": "app/lib/src/features/settings/presentation/widgets/embedded_server_card.dart", "old_str": "Expanded", "new_str": "SizedBox(width: 112.0)"}',
                            lifecycle: ToolLifecycleState.done,
                            duration: Duration(milliseconds: 142),
                            isCollapsed: false,
                            resultPreview:
                                '{"status": "applied", "file": "embedded_server_card.dart", "lines_added": 18, "lines_removed": 6}',
                            streamLines: <ToolStreamLine>[
                              ToolStreamLine.stdout(
                                'Applied diff to embedded_server_card.dart (+18 / -6)',
                              ),
                            ],
                          ),
                          onToggleCollapse: () {},
                          onReference: () {},
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.textContaining('621ms'), findsOneWidget);
        // Per-entry actions are compact icon buttons (Load / Copy / Ask AI).
        expect(
            find.byKey(const Key('comment_with_ai_button_1')), findsOneWidget);
        expect(
            find.byKey(const Key('comment_with_ai_button_2')), findsOneWidget);
        expect(find.byKey(const Key('copy_block_button_1')), findsOneWidget);
        await _capturePng(
          tester,
          repaintKey,
          'terminal_and_tool_cards_${vp.name}.png',
        );
      },
    );
  }
}

import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/settings/models/agent_config.dart';
import 'package:ferrislm_app/src/features/settings/presentation/adapters_screen.dart';
import 'package:ferrislm_app/src/features/settings/presentation/security_permissions_screen.dart';
import 'package:ferrislm_app/src/features/settings/providers/agent_config_provider.dart';
import 'package:ferrislm_app/src/features/swarm/budget_grant_dialog.dart';
import 'package:ferrislm_app/src/features/swarm/collapsible_swarm_transcript_card.dart';
import 'package:ferrislm_app/src/features/tasks/presentation/schedule_script_dialog.dart';
import 'package:ferrislm_app/src/features/timeline/presentation/history_and_timeline_screen.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_approval_request.dart';
import 'package:ferrislm_app/src/features/tool/presentation/permission_approval_popup.dart';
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

class _SeededAgentConfigNotifier extends AgentConfigNotifier {
  _SeededAgentConfigNotifier()
      : super(
          onPersistDefaultMode: (_) async => null,
        ) {
    state = const AgentConfigState(
      isSaved: false,
      config: AgentConfig(
        allowlistFiles: <String>[
          '/workspace/ferrislm/DESIGN.md',
          '/workspace/ferrislm/crates/flm-engine/src/prerouter.rs',
        ],
        allowlistDirectories: <String>[
          '/workspace/ferrislm/crates',
          '/workspace/ferrislm/scripts',
        ],
        shellEnabledOnDesktop: true,
        shellCommandPatterns: <String>[
          'cargo test -j 4 *',
          'python3 scripts/check_file_lengths.py',
        ],
        allowLanAccess: false,
        denylistPaths: <String>[
          '~/.ssh',
          '~/.aws',
          '~/.gnupg',
          '/etc/shadow',
        ],
      ),
    );
  }
}

class _SeededChatNotifier extends ChatNotifier {
  _SeededChatNotifier(Ref ref) : super(ref.read(backendServiceProvider)) {
    state = ChatState(
      messages: <ChatMessage>[
        ChatMessage(
          id: 'msg-user-1',
          role: MessageRole.user,
          content:
              'Audit security permission scopes for Qwen3.5-0.8B-MLX-4bit.',
          createdAt: DateTime.utc(2026, 9, 24, 22, 10),
        ),
        ChatMessage(
          id: 'msg-asst-1',
          role: MessageRole.assistant,
          content:
              'Verified 3 security permission scopes: Read-Only Workspace, Scoped Shell Prefix, and Denylist Guardrails.',
          createdAt: DateTime.utc(2026, 9, 24, 22, 11),
          stats: const MessageStats(
            promptTokens: 24,
            completionTokens: 32,
            totalTokens: 56,
            tokensPerSecond: 38.7,
            ttftMs: 620.7,
            modelId: 'Qwen3.5-0.8B-MLX-4bit',
          ),
        ),
        ChatMessage(
          id: 'msg-user-2',
          role: MessageRole.user,
          content: 'Verify QLoRA rank=16 ResourcePlan admission on T3 CPU.',
          createdAt: DateTime.utc(2026, 9, 24, 22, 14),
        ),
      ],
    );
  }
}

void main() {
  for (final ({String name, Size size}) vp in <({String name, Size size})>[
    (name: 'desktop', size: const Size(1440, 900)),
    (name: 'tablet', size: const Size(834, 1194)),
    (name: 'phone', size: const Size(390, 844)),
  ]) {
    testWidgets(
      'PermissionApprovalPopup, CollapsibleSwarmTranscriptCard, SecurityPermissionsScreen, AdaptersScreen, ScheduleScriptDialog, and HistoryAndTimelineScreen layout & honesty across ${vp.name}',
      (WidgetTester tester) async {
        await _loadAppFonts(tester);
        tester.view.physicalSize = vp.size;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        // 1. PermissionApprovalPopup JSON command & cwd extraction
        {
          const ToolApprovalRequest req = ToolApprovalRequest(
            id: 'req-shell-01',
            toolName: 'run_shell_command',
            formattedArgs:
                '{"command": "python3 scripts/check_file_lengths.py", "cwd": "/workspace/ferrislm"}',
            provenanceTurnId: 'turn-qwen-30',
          );
          await tester.pumpWidget(
            ProviderScope(
              key: UniqueKey(),
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: AppTheme.dark(),
                home: Scaffold(
                  body: PermissionApprovalPopup(
                    request: req,
                    onScopeSelected: (_) {},
                  ),
                ),
              ),
            ),
          );
          await tester.pump(const Duration(milliseconds: 200));
          expect(
            find.textContaining('Always Allow Prefix ("python3 *")'),
            findsOneWidget,
          );
          expect(find.text('cwd: /workspace/ferrislm'), findsOneWidget);
        }

        // 2. SecurityPermissionsScreen
        {
          final GlobalKey repaintKey = GlobalKey();
          await tester.pumpWidget(
            ProviderScope(
              key: UniqueKey(),
              overrides: <Override>[
                agentConfigProvider.overrideWith(
                  (_) => _SeededAgentConfigNotifier(),
                ),
              ],
              child: RepaintBoundary(
                key: repaintKey,
                child: MaterialApp(
                  debugShowCheckedModeBanner: false,
                  theme: AppTheme.dark(),
                  home: const SecurityPermissionsScreen(),
                ),
              ),
            ),
          );
          await tester.pump(const Duration(milliseconds: 250));
          expect(find.text('Filesystem Path Allowlists'), findsOneWidget);
          await _capturePng(
            tester,
            repaintKey,
            'security_permissions_screen_${vp.name}.png',
          );
        }

        // 3. AdaptersScreen
        {
          final GlobalKey repaintKey = GlobalKey();
          await tester.pumpWidget(
            ProviderScope(
              key: UniqueKey(),
              child: RepaintBoundary(
                key: repaintKey,
                child: MaterialApp(
                  debugShowCheckedModeBanner: false,
                  theme: AppTheme.dark(),
                  home: const AdaptersScreen(
                    initialAdapters: <AdapterItemViewModel>[
                      AdapterItemViewModel(
                        name: 'qwen35-security-audit-lora',
                        path:
                            'adapters/qwen35_sec_r16/adapter_model.safetensors',
                        rank: 16,
                        scale: 2.0,
                        sha256HexPrefix: '8f3c2a19d04b',
                        isActiveForConversation: true,
                      ),
                      AdapterItemViewModel(
                        name: 'qwen25-rust-coder-lora',
                        path:
                            'adapters/qwen25_rust_r8/adapter_model.safetensors',
                        rank: 8,
                        scale: 1.5,
                        sha256HexPrefix: '41e90b77c23a',
                        isActiveForConversation: false,
                      ),
                    ],
                  ),
                ),
              ),
            ),
          );
          await tester.pump(const Duration(milliseconds: 250));
          expect(
            find.textContaining('qwen35-security-audit-lora'),
            findsOneWidget,
          );
          await _capturePng(
            tester,
            repaintKey,
            'adapters_screen_${vp.name}.png',
          );
        }

        // 4. ScheduleScriptDialog (Cron mode)
        {
          final GlobalKey repaintKey = GlobalKey();
          await tester.pumpWidget(
            ProviderScope(
              key: UniqueKey(),
              child: RepaintBoundary(
                key: repaintKey,
                child: MaterialApp(
                  debugShowCheckedModeBanner: false,
                  theme: AppTheme.dark(),
                  home: const Scaffold(
                    body: Center(
                      child: ScheduleScriptDialog(
                        script: RunScriptRequest(
                          rootId: 'workspace',
                          relPath: 'benchmark_moe.py',
                          runner: ScriptRunner.embeddedPython,
                          args: <String>[],
                        ),
                        allowEditingScriptPath: true,
                      ),
                    ),
                  ),
                ),
              ),
            ),
          );
          await tester.pump(const Duration(milliseconds: 250));
          final Finder cronSegment = find.byIcon(Icons.repeat_rounded);
          if (cronSegment.evaluate().isNotEmpty) {
            await tester.tap(cronSegment.first);
            await tester.pump(const Duration(milliseconds: 200));
          }
          expect(
            find.byKey(const Key('schedule_script_dialog')),
            findsOneWidget,
          );
          await _capturePng(
            tester,
            repaintKey,
            'schedule_script_dialog_${vp.name}.png',
          );
        }

        // 5. CollapsibleSwarmTranscriptCard & BudgetGrantDialog (no horizontal overflow on 390px phone)
        {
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
                      title: const Text('Swarm Sub-Agent & Budget Controls'),
                    ),
                    body: SingleChildScrollView(
                      padding: const EdgeInsets.all(16),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: const <Widget>[
                          CollapsibleSwarmTranscriptCard(
                            role: 'Security Policy Auditor',
                            summary:
                                'Completed Qwen3.5-0.8B-MLX-4bit prefill in 620.7ms (38.7 tok/s) and verified 3 permission scopes against agent.toml.',
                            artifactRefs: <String>[
                              'docs/security_audit.md',
                              'crates/flm-engine/src/prerouter.rs',
                            ],
                            totalCostTokens: 1840,
                            tokensPerSecond: 38.7,
                          ),
                          SizedBox(height: 12),
                          BudgetGrantDialog(
                            role: 'MoE Kernel Verifier',
                            partialOutput:
                                '[INFO] Verified 18/24 layers on Lavapipe CPU adapter\n[WARN] Remaining 6 layers need +512 token budget',
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            ),
          );
          await tester.pump(const Duration(milliseconds: 200));
          await tester.tap(find.byType(ExpansionTile).first);
          await tester.pumpAndSettle();
          expect(
            find.textContaining('Security Policy Auditor'),
            findsOneWidget,
          );
          await _capturePng(
            tester,
            repaintKey,
            'swarm_transcript_and_budget_${vp.name}.png',
          );
        }

        // 6. HistoryAndTimelineScreen (Checkpoints sub-tab reports measured tokens or StringConstants.statUnmeasured)
        {
          final GlobalKey repaintKey = GlobalKey();
          await tester.pumpWidget(
            ProviderScope(
              key: UniqueKey(),
              overrides: <Override>[
                chatProvider.overrideWith((ref) => _SeededChatNotifier(ref)),
              ],
              child: RepaintBoundary(
                key: repaintKey,
                child: MaterialApp(
                  debugShowCheckedModeBanner: false,
                  theme: AppTheme.dark(),
                  home: const HistoryAndTimelineScreen(
                    initialTab: HistorySubTab.checkpoints,
                  ),
                ),
              ),
            ),
          );
          await tester.pump(const Duration(milliseconds: 250));
          expect(find.textContaining('56 tok'), findsOneWidget);
          expect(find.textContaining(StringConstants.statUnmeasured),
              findsWidgets);
          await _capturePng(
            tester,
            repaintKey,
            'history_and_timeline_checkpoints_${vp.name}.png',
          );
        }
      },
    );
  }
}

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/slash_command_evaluator.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_conversation_store.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_slash_executor.dart';
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/models/slash_command.dart';
import 'package:ferrislm_app/src/features/composer/presentation/context_budget_bar.dart';
import 'package:ferrislm_app/src/features/composer/presentation/multimodal_attachment_sheet.dart';
import 'package:ferrislm_app/src/features/composer/presentation/slash_command_autocomplete.dart';
import 'package:ferrislm_app/src/features/layout/presentation/desktop_status_bar.dart';
import 'package:ferrislm_app/src/features/layout/presentation/shortcuts_help_dialog.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/permissions_sandbox_sections.dart';

void main() {
  group('Pass-3 Flutter UX & Visual Polish Regressions', () {
    test(
        'DesktopStatusBar formats TTFT >= 1000ms as seconds and < 1000ms as ms',
        () {
      expect(DesktopStatusBar.formatTtftLabel(142.0), equals('142ms'));
      expect(DesktopStatusBar.formatTtftLabel(999.4), equals('999ms'));
      expect(DesktopStatusBar.formatTtftLabel(1000.0), equals('1.0s'));
      expect(DesktopStatusBar.formatTtftLabel(29387.0), equals('29.4s'));
    });

    test(
        'WebGpuWorkerSlashExecutor groups /tools without android_*/ios_* and reports /stats tokens',
        () async {
      final WebGpuWorkerConversationStore store =
          WebGpuWorkerConversationStore(<String, Object?>{});
      store.history['conv-web'] = <Map<String, String>>[
        <String, String>{
          'role': 'user',
          'content': 'Explain zero-copy tensor residency on WebGPU.',
        },
        <String, String>{
          'role': 'assistant',
          'content': 'Expert pages stream on demand into GPU buffers.',
        },
      ];

      final SlashCommandOutcome toolsOutcome =
          await WebGpuWorkerSlashExecutor.execute(
        convId: 'conv-web',
        cmd: '/tools',
        convStore: store,
        onSelectModel: (_) {},
        setBranch: (_, __) async {},
        forkConversation: ({required String id, String? title}) async => id,
      );
      expect(toolsOutcome, isA<SlashOutcomeMessage>());
      final String toolsText = (toolsOutcome as SlashOutcomeMessage).text;
      expect(toolsText, contains('### Built-in Agent Tools'));
      expect(toolsText, contains('**Workspace & Code'));
      expect(toolsText, isNot(contains('`android_')));
      expect(toolsText, isNot(contains('`ios_')));

      final SlashCommandOutcome statsOutcome =
          await WebGpuWorkerSlashExecutor.execute(
        convId: 'conv-web',
        cmd: '/stats',
        convStore: store,
        onSelectModel: (_) {},
        setBranch: (_, __) async {},
        forkConversation: ({required String id, String? title}) async => id,
      );
      expect(statsOutcome, isA<SlashOutcomeMessage>());
      expect(
        (statsOutcome as SlashOutcomeMessage).text,
        contains('2 messages ·'),
      );
    });

    testWidgets(
      'ShortcutsHelpDialog omits terminal REPL-only Ctrl+C / Ctrl+D exit rows',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: Scaffold(body: ShortcutsHelpDialog()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.textContaining('double-press to exit'), findsNothing);
        expect(find.textContaining('Exit session'), findsNothing);
        expect(find.text('Open Command Palette'), findsOneWidget);
      },
    );

    testWidgets(
      'MultimodalAttachmentSheet hides mobile camera capture rows on desktop platforms',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              theme: ThemeData(platform: TargetPlatform.linux),
              home: const Scaffold(body: MultimodalAttachmentSheet()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const ValueKey<String>('attach_photo_image_tile')),
          findsOneWidget,
        );
        expect(
          find.byKey(const ValueKey<String>('attach_camera_photo_tile')),
          findsNothing,
        );
        expect(
          find.byKey(const ValueKey<String>('attach_camera_video_tile')),
          findsNothing,
        );
      },
    );

    testWidgets(
      'PythonShellSandboxSection deduplicates git status chip when git status* is active and ContextBudgetBar shows em-dash while loading',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Column(
                children: <Widget>[
                  const ContextBudgetBar(
                    compact: true,
                    usedTokens: 0,
                    budget: ContextBudgetLoading(),
                  ),
                  PythonShellSandboxSection(
                    pythonVfsEnabled: true,
                    pythonRequestsEnabled: false,
                    shellGranted: true,
                    internalShellEnabled: true,
                    shellCommandPatterns: const <String>['git status*'],
                    onTogglePythonVfs: (_) {},
                    onTogglePythonRequests: (_) {},
                    onToggleShell: (_) {},
                    onToggleInternalShell: (_) {},
                    onAddShellPattern: (_) {},
                    onRemoveShellPattern: (_) {},
                  ),
                ],
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('loading'), findsNothing);
        expect(find.text('—'), findsOneWidget);
        expect(find.text('git status*'), findsOneWidget);
        expect(find.text('git status'), findsNothing);
      },
    );

    testWidgets(
      'SlashCommandAutocomplete sizes list container to exact whole-row multiples',
      (WidgetTester tester) async {
        final List<SlashCommand> sample = List<SlashCommand>.generate(
          8,
          (int i) => SlashCommand(
            command: '/cmd$i',
            description: 'Command description $i',
            usage: '/cmd$i',
            category: 'Session',
            icon: Icons.terminal_rounded,
          ),
        );
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SlashCommandAutocomplete(
                commands: sample,
                selectedIndex: 0,
                onSelect: (_) {},
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Rect listRect = tester.getRect(find.byType(ListView));
        expect(
          listRect.height,
          equals(
            SlashCommandAutocomplete.maxVisibleRows *
                    SlashCommandAutocomplete.rowExtent +
                SlashCommandAutocomplete.verticalListPadding * 2,
          ),
        );
      },
    );
  });
}

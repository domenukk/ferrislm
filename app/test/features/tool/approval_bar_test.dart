import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen_panels.dart';
import 'package:ferrislm_app/src/features/layout/providers/desktop_layout_provider.dart';
import 'package:ferrislm_app/src/features/project/presentation/workspace_browser.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_approval_request.dart';
import 'package:ferrislm_app/src/features/tool/presentation/approval_bar.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

void main() {
  group('L18.10 Tool Approval Bar Tests', () {
    testWidgets('renders approval request details with provenance', (
      tester,
    ) async {
      const request = ToolApprovalRequest(
        id: 'req_123',
        toolName: 'shell_exec',
        formattedArgs: '{"cmd": "rm -rf /tmp/test"}',
        provenanceTurnId: 'turn_abc',
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ApprovalBar(request: request, onDecision: (_) {}),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Run'), findsOneWidget);
      expect(find.textContaining('Tool Approval'), findsNothing);
      // Humanized into labelled fields, never the raw JSON object.
      expect(find.text('{"cmd": "rm -rf /tmp/test"}'), findsNothing);
      expect(find.text('Cmd'), findsOneWidget);
      expect(find.text('rm -rf /tmp/test'), findsOneWidget);
      expect(
        find.text('${StringConstants.provenanceLabel} turn_abc'),
        findsOneWidget,
      );
      expect(find.text(StringConstants.allowOnce), findsOneWidget);
      expect(find.text(StringConstants.allowConversation), findsOneWidget);
      expect(find.text(StringConstants.deny), findsOneWidget);
    });

    testWidgets(
      'shows the whole command on a narrow viewport so a grant can be judged',
      (tester) async {
        // Long enough that a one-line ellipsis would hide the tail, which is
        // exactly the part that decides whether the call is safe to allow.
        const String command =
            'cargo test -p flm-compute --all-features --release -- --ignored';
        const request = ToolApprovalRequest(
          id: 'req_narrow',
          toolName: 'run_command',
          formattedArgs: '{"command": "$command", "cwd": "/srv/ferrislm"}',
          provenanceTurnId: 'turn-1',
        );

        tester.view.physicalSize = const Size(320.0, 720.0);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.reset);

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: ApprovalBar(request: request, onDecision: (_) {}),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(ApprovalBar.payloadPreviewKey), findsOneWidget);
        expect(find.text('Command'), findsOneWidget);
        expect(find.text('Cwd'), findsOneWidget);
        expect(find.text('/srv/ferrislm'), findsOneWidget);
        expect(find.text(command), findsOneWidget);
        expect(find.textContaining('{"command":'), findsNothing);

        final Text commandText = tester.widget<Text>(find.text(command));
        expect(
          commandText.maxLines,
          isNull,
          reason: 'an approval payload must never be clipped to a line count',
        );

        // `find.text` matches the string even when it is visually clipped, so
        // compare against a value known to occupy exactly one line: the long
        // command must be taller, i.e. it actually wrapped.
        final double oneLineHeight =
            tester.getSize(find.text('/srv/ferrislm')).height;
        expect(
          tester.getSize(find.text(command)).height,
          greaterThan(oneLineHeight),
          reason: 'the command must wrap rather than be cut off',
        );
      },
    );

    testWidgets('triggers allowOnce decision on button tap', (tester) async {
      ApprovalDecision? selected;
      const request = ToolApprovalRequest(
        id: 'req_1',
        toolName: 'web_fetch',
        formattedArgs: '{"url": "https://example.com"}',
        provenanceTurnId: 'turn_1',
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ApprovalBar(
              request: request,
              onDecision: (d) => selected = d,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text(StringConstants.allowOnce));
      expect(selected, equals(ApprovalDecision.allowOnce));
    });

    testWidgets('triggers allowConversation decision on button tap', (
      tester,
    ) async {
      ApprovalDecision? selected;
      const request = ToolApprovalRequest(
        id: 'req_2',
        toolName: 'web_fetch',
        formattedArgs: '{"url": "https://example.com"}',
        provenanceTurnId: 'turn_2',
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ApprovalBar(
              request: request,
              onDecision: (d) => selected = d,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text(StringConstants.allowConversation));
      expect(selected, equals(ApprovalDecision.allowConversation));
    });

    testWidgets('triggers deny decision on button tap', (tester) async {
      ApprovalDecision? selected;
      const request = ToolApprovalRequest(
        id: 'req_3',
        toolName: 'dangerous_cmd',
        formattedArgs: '{}',
        provenanceTurnId: 'turn_3',
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ApprovalBar(
              request: request,
              onDecision: (d) => selected = d,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text(StringConstants.deny));
      expect(selected, equals(ApprovalDecision.deny));
    });

    testWidgets(
      'pins action buttons above the fold for long file_write payloads and hides raw UUID provenance',
      (tester) async {
        ApprovalDecision? selected;
        final String bigContent =
            List<String>.generate(80, (int i) => 'line $i content value')
                .join(r'\n');
        const String rawUuid = '550e8400-e29b-41d4-a716-446655440000';
        final request = ToolApprovalRequest(
          id: 'req_big',
          toolName: 'file_write',
          formattedArgs: '{"path": "app.ts", "content": "$bigContent"}',
          provenanceTurnId: rawUuid,
        );

        tester.view.physicalSize = const Size(360.0, 480.0);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.reset);

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Align(
                alignment: Alignment.bottomCenter,
                child: ConstrainedBox(
                  constraints: const BoxConstraints(maxHeight: 380.0),
                  child: ApprovalBar(
                    request: request,
                    onDecision: (d) => selected = d,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.textContaining(rawUuid), findsNothing);
        expect(
          find.text('${StringConstants.provenanceLabel} Current turn'),
          findsNothing,
        );
        expect(find.text('app.ts'), findsWidgets);
        final Finder allowFinder = find.text(StringConstants.allowOnce);
        expect(allowFinder, findsOneWidget);
        expect(tester.getBottomLeft(allowFinder).dy, lessThanOrEqualTo(480.0));
        await tester.tap(allowFinder);
        expect(selected, equals(ApprovalDecision.allowOnce));
      },
    );

    testWidgets(
      'renders clickable folder and file chips and never clips buttons at 380dp deck width',
      (tester) async {
        const request = ToolApprovalRequest(
          id: 'req_kanban',
          toolName: 'file_write',
          formattedArgs:
              '{"path": "Kanban/RELEASE.md", "content": "# Release Notes"}',
          provenanceTurnId: 'Current turn',
        );

        tester.view.physicalSize = const Size(840.0, 900.0);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.reset);

        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Center(
                  child: SizedBox(
                    width: 380.0,
                    child: ApprovalBar(
                      request: request,
                      embeddedInDeck: true,
                      onDecision: (_) {},
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(find.text('Write'), findsOneWidget);
        expect(find.text('Kanban/'), findsOneWidget);
        expect(find.text('RELEASE.md'), findsOneWidget);

        // Verify all action buttons stay strictly inside the 380dp container bounds.
        final Rect barRect = tester.getRect(find.byType(ApprovalBar));
        final Rect denyRect = tester.getRect(find.text(StringConstants.deny));
        final Rect allowChatRect =
            tester.getRect(find.text(StringConstants.allowConversation));
        expect(denyRect.left, greaterThanOrEqualTo(barRect.left));
        expect(allowChatRect.right, lessThanOrEqualTo(barRect.right));

        // Tapping the file pill opens the Right Sidebar Files workbench on 840dp tablet/foldable.
        await tester.tap(
          find.byKey(const Key('approval_bar_file_pill_Kanban/RELEASE.md')),
        );
        await tester.pumpAndSettle();
        expect(
          container.read(selectedWorkspaceFilePathProvider),
          equals('Kanban/RELEASE.md'),
        );
        expect(
          container.read(desktopLayoutProvider).activeTab,
          equals(DesktopWorkbenchTab.files),
        );
        expect(
          container
              .read(chatScreenPanelsProvider)
              .isRightInspectorExplicitlyOpened,
          isTrue,
        );

        // Tapping the folder pill clears file selection and navigates to the folder in the Right Sidebar.
        await tester.tap(
          find.byKey(const Key('approval_bar_folder_pill_Kanban')),
        );
        await tester.pumpAndSettle();
        expect(container.read(selectedWorkspaceFilePathProvider), isNull);
      },
    );
  });
}

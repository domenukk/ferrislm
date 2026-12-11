import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/tool/models/approval_grant_scope.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_approval_request.dart';
import 'package:ferrislm_app/src/features/tool/presentation/permission_approval_popup.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('L27.F Granular Permission Approval Popup Tests', () {
    testWidgets('renders shell command scopes for shell tool request', (
      tester,
    ) async {
      tester.view.physicalSize = const Size(1000, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      ApprovalGrantScope? selectedScope;

      const request = ToolApprovalRequest(
        id: 'req_shell_1',
        toolName: 'shell',
        formattedArgs: 'cargo test --workspace',
        provenanceTurnId: 'turn_42',
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Center(
              child: PermissionApprovalPopup(
                request: request,
                onScopeSelected: (scope) {
                  selectedScope = scope;
                },
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Shell Command Execution Request'), findsOneWidget);
      expect(find.textContaining('Tool: shell'), findsOneWidget);
      expect(find.text('cargo test --workspace'), findsOneWidget);
      expect(find.text('Run Once'), findsOneWidget);
      expect(find.text('Always Allow Exact Command'), findsOneWidget);
      expect(find.text('Never Allow (Denylist)'), findsOneWidget);

      // Tap on 'Always Allow Exact Command'
      await tester.tap(find.text('Always Allow Exact Command'));
      await tester.pumpAndSettle();

      expect(selectedScope, ApprovalGrantScope.allowExactCommandAlways);
    });

    testWidgets('renders filesystem scopes for read_file request', (
      tester,
    ) async {
      tester.view.physicalSize = const Size(1000, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      ApprovalGrantScope? selectedScope;

      const request = ToolApprovalRequest(
        id: 'req_file_1',
        toolName: 'read_file',
        formattedArgs: 'path: /Users/alice/projects/flm/Cargo.toml',
        provenanceTurnId: 'turn_43',
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Center(
              child: PermissionApprovalPopup(
                request: request,
                onScopeSelected: (scope) {
                  selectedScope = scope;
                },
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('External File Access Request'), findsOneWidget);
      expect(find.textContaining('Tool: read_file'), findsOneWidget);
      expect(find.text('Allow Once'), findsOneWidget);
      expect(find.text('Always Allow This Folder'), findsOneWidget);
      expect(find.text('Never Allow Path (Denylist)'), findsOneWidget);

      // Tap on 'Always Allow This Folder'
      await tester.tap(find.text('Always Allow This Folder'));
      await tester.pumpAndSettle();

      expect(selectedScope, ApprovalGrantScope.allowFolderAlways);
    });

    testWidgets('show modal dialog resolves with selected scope', (
      tester,
    ) async {
      tester.view.physicalSize = const Size(1000, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      ApprovalGrantScope? resultScope;

      const request = ToolApprovalRequest(
        id: 'req_shell_2',
        toolName: 'bash',
        formattedArgs: 'git status',
        provenanceTurnId: 'turn_44',
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (context) => ElevatedButton(
                child: const Text('Open Modal'),
                onPressed: () async {
                  resultScope = await PermissionApprovalPopup.show(
                    context,
                    request,
                  );
                },
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text('Open Modal'));
      await tester.pumpAndSettle();

      expect(find.text('git status'), findsOneWidget);

      await tester.tap(find.text('Run Once'));
      await tester.pumpAndSettle();

      // Modal is dismissed and result resolved
      expect(find.text('git status'), findsNothing);
      expect(resultScope, ApprovalGrantScope.runCommandOnce);
    });
  });
}

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/tool/models/config_change_preview.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_approval_request.dart';
import 'package:ferrislm_app/src/features/tool/presentation/approval_bar.dart';
import 'package:ferrislm_app/src/features/tool/presentation/config_approval_card.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

void main() {
  group('L69.F.2 ConfigApprovalCard Widget Tests', () {
    testWidgets(
      'renders diff card with key, before/after values, reason, and provenance badge',
      (tester) async {
        const preview = ConfigChangePreview(
          key: 'sampling.temperature',
          before: '0.7',
          after: '0.2',
          reason: 'Lower temperature for deterministic code generation',
          provenance: 'user',
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: Center(child: ConfigApprovalCard(preview: preview)),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Assert configuration key is rendered
        expect(find.text('sampling.temperature'), findsOneWidget);

        // 2. Assert Before and After labels and values are rendered
        expect(find.text(StringConstants.configDiffBefore), findsOneWidget);
        expect(find.text('0.7'), findsOneWidget);
        expect(find.text(StringConstants.configDiffAfter), findsOneWidget);
        expect(find.text('0.2'), findsOneWidget);

        // 3. Assert provenance badge is rendered
        expect(find.textContaining('user'), findsOneWidget);
        expect(
          find.text('${StringConstants.configDiffProvenance} user'),
          findsOneWidget,
        );

        // 4. Assert reason is rendered
        expect(
          find.text('Lower temperature for deterministic code generation'),
          findsOneWidget,
        );
        expect(find.text(StringConstants.configDiffReason), findsOneWidget);
      },
    );

    testWidgets('renders diff card without reason when reason is null', (
      tester,
    ) async {
      const preview = ConfigChangePreview(
        key: 'ui.theme_mode',
        before: 'system',
        after: 'dark',
        reason: null,
        provenance: 'default',
      );

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: Center(child: ConfigApprovalCard(preview: preview)),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('ui.theme_mode'), findsOneWidget);
      expect(find.text('system'), findsOneWidget);
      expect(find.text('dark'), findsOneWidget);
      expect(
        find.text('${StringConstants.configDiffProvenance} default'),
        findsOneWidget,
      );
      expect(find.text(StringConstants.configDiffReason), findsNothing);
    });

    testWidgets(
      'ApprovalBar embeds ConfigApprovalCard and responds to decisions',
      (tester) async {
        ApprovalDecision? recordedDecision;
        const request = ToolApprovalRequest(
          id: 'appr_cfg_001',
          toolName: 'config_set',
          formattedArgs: '{"key": "sampling.top_p", "value": 0.95}',
          provenanceTurnId: 'turn_101',
          configPreview: ConfigChangePreview(
            key: 'sampling.top_p',
            before: '1.0',
            after: '0.95',
            reason: 'Nucleus sampling threshold adjustment',
            provenance: 'workspace',
          ),
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: ApprovalBar(
                request: request,
                onDecision: (d) => recordedDecision = d,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Verify concise tool approval header
        expect(find.text('Approve config_set'), findsOneWidget);
        expect(find.textContaining('Tool Approval'), findsNothing);

        // Verify ConfigApprovalCard is rendered inside ApprovalBar
        expect(find.byType(ConfigApprovalCard), findsOneWidget);
        expect(find.text('sampling.top_p'), findsOneWidget);
        expect(find.text('1.0'), findsOneWidget);
        expect(find.text('0.95'), findsOneWidget);
        expect(
          find.text('${StringConstants.configDiffProvenance} workspace'),
          findsOneWidget,
        );
        expect(
          find.text('Nucleus sampling threshold adjustment'),
          findsOneWidget,
        );

        // Verify approval actions work
        expect(find.text(StringConstants.allowOnce), findsOneWidget);
        expect(find.text(StringConstants.deny), findsOneWidget);

        await tester.tap(find.text(StringConstants.allowOnce));
        expect(recordedDecision, equals(ApprovalDecision.allowOnce));
      },
    );
  });
}

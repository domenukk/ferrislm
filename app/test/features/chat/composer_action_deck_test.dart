import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/composer_and_card_action_constants.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_decision_queue.dart';
import 'package:ferrislm_app/src/features/chat/widgets/open_question_card.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_approval_request.dart';
import 'package:ferrislm_app/src/features/tool/presentation/composer_action_deck.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

void main() {
  // Peak RSS budget: < 120 MB (pure widget + immutable state unit test).
  group('L107.C.1 Ordered decisionQueue & ComposerActionDeck Tests', () {
    testWidgets(
      '(1) 3 concurrent ApprovalRequest + 2 UserQuestionRequested queue into decisionQueue (length == 5) with 0 lost IDs and 0 Dialog routes pushed; '
      '(2) paging 1 of 5 and clicking Granular Scopes expands inline without showDialog; '
      '(3) Approve All Similar resolves all matching tool approvals in one click',
      (WidgetTester tester) async {
        var state = const ChatState(conversationId: 'conv_l107_c1');

        // Enqueue 3 concurrent ApprovalRequests (2 for shell_exec, 1 for fs_write)
        // and 2 concurrent UserQuestionRequested items.
        state = state
            .enqueueApproval(
              const ToolApprovalRequest(
                id: 'apr_shell_1',
                toolName: 'shell_exec',
                formattedArgs: '{"cmd": "cargo check -p flm-chat"}',
                provenanceTurnId: 'turn_1',
              ),
            )
            .enqueueApproval(
              const ToolApprovalRequest(
                id: 'apr_shell_2',
                toolName: 'shell_exec',
                formattedArgs: '{"cmd": "cargo test -p flm-chat"}',
                provenanceTurnId: 'turn_1',
              ),
            )
            .enqueueQuestion(
              const OpenQuestionViewModel(
                questionId: 'qst_1',
                question: 'Which storage backend should be used?',
                options: <String>['(Recommended) Redb MVCC', 'SQLite WAL'],
              ),
            )
            .enqueueApproval(
              const ToolApprovalRequest(
                id: 'apr_fs_3',
                toolName: 'fs_write',
                formattedArgs: '{"path": "src/lib.rs"}',
                provenanceTurnId: 'turn_1',
              ),
            )
            .enqueueQuestion(
              const OpenQuestionViewModel(
                questionId: 'qst_2',
                question: 'Should we enable Q4_0 KV cache quantization?',
                options: <String>['(Recommended) Yes', 'No'],
              ),
            );

        expect(state.decisionQueue.length, equals(5));
        expect(
          state.decisionQueue.map((d) => d.decisionId).toList(),
          equals(<String>[
            'apr_shell_1',
            'apr_shell_2',
            'qst_1',
            'apr_fs_3',
            'qst_2',
          ]),
        );

        final resolvedApprovals = <String, ApprovalDecision>{};
        final resolvedQuestions = <String, UserQuestionAnswerPayload>{};

        await tester.pumpWidget(
          StatefulBuilder(
            builder: (BuildContext context, StateSetter setOuterState) {
              return MaterialApp(
                home: Scaffold(
                  body: Column(
                    children: <Widget>[
                      const Expanded(child: SizedBox()),
                      ComposerActionDeck(
                        decisions: state.decisionQueue,
                        onApprovalDecision: (id, decision) {
                          resolvedApprovals[id] = decision;
                          setOuterState(() {
                            state = state.removeApprovalDecision(id);
                          });
                        },
                        onApproveAllSimilar: (toolName) {
                          final matching =
                              state.similarApprovalsForTool(toolName);
                          setOuterState(() {
                            for (final req in matching) {
                              resolvedApprovals[req.id] =
                                  ApprovalDecision.allowConversation;
                              state = state.removeApprovalDecision(req.id);
                            }
                          });
                        },
                        onQuestionAnswered: (payload) {
                          resolvedQuestions[payload.questionId] = payload;
                          setOuterState(() {
                            state = state.resolveQuestionDecision(
                              payload.questionId,
                              payload,
                            );
                          });
                        },
                      ),
                    ],
                  ),
                ),
              );
            },
          ),
        );
        await tester.pumpAndSettle();

        // Verify 0 Dialog routes pushed and pager shows 1 of 5
        expect(find.byType(Dialog), findsNothing);
        expect(
          find.text('1 of 5 Pending Decisions'),
          findsOneWidget,
        );

        // (2) Click Granular Scopes and verify it expands inline without pushing a Dialog
        expect(
          find.byKey(const Key('inline_granular_scopes_drawer')),
          findsNothing,
        );
        final toggleBtn =
            find.byKey(const Key('toggle_granular_scopes_button'));
        await tester.ensureVisible(toggleBtn);
        await tester.pumpAndSettle();
        await tester.tap(toggleBtn);
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('inline_granular_scopes_drawer')),
          findsOneWidget,
        );
        expect(find.byType(Dialog), findsNothing);
        expect(find.text('Shell Execution Scope:'), findsOneWidget);

        // Page forward to item 3 of 5 (qst_1) and back to 1 of 5
        await tester
            .tap(find.byKey(const Key('composer_action_deck_next_button')));
        await tester.pumpAndSettle();
        expect(find.text('2 of 5 Pending Decisions'), findsOneWidget);

        await tester
            .tap(find.byKey(const Key('composer_action_deck_next_button')));
        await tester.pumpAndSettle();
        expect(find.text('3 of 5 Pending Decisions'), findsOneWidget);
        expect(
          find.text('Which storage backend should be used?'),
          findsOneWidget,
        );

        await tester
            .tap(find.byKey(const Key('composer_action_deck_prev_button')));
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(const Key('composer_action_deck_prev_button')));
        await tester.pumpAndSettle();
        expect(find.text('1 of 5 Pending Decisions'), findsOneWidget);

        // (3) Click 'Approve All Similar (2)' to resolve both shell_exec approvals in one click
        await tester.tap(
          find.byKey(const Key('composer_action_deck_approve_all_similar')),
        );
        await tester.pumpAndSettle();

        expect(resolvedApprovals.keys,
            containsAll(<String>['apr_shell_1', 'apr_shell_2']));
        expect(state.decisionQueue.length, equals(3));
        expect(
          state.decisionQueue.map((d) => d.decisionId).toList(),
          equals(<String>['qst_1', 'apr_fs_3', 'qst_2']),
        );
        expect(find.text('1 of 3 Pending Decisions'), findsOneWidget);
      },
    );

    testWidgets(
      'a tall file_write payload keeps Allow Once inside the deck and tappable without scrolling',
      (WidgetTester tester) async {
        const Size surfaceSize = Size(900, 700);
        const int payloadLineCount = 113;
        const String approvalId = 'apr_tall_file_write';
        await tester.binding.setSurfaceSize(surfaceSize);
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final String content = List<String>.generate(
          payloadLineCount,
          (int i) => 'line_$i = "value $i"',
        ).join('\n');
        final ChatState state =
            const ChatState(conversationId: 'conv_tall_approval')
                .enqueueApproval(
          ToolApprovalRequest(
            id: approvalId,
            toolName: 'file_write',
            formattedArgs: jsonEncode(<String, Object>{
              'content': content,
              'overwrite': true,
              'path': 'site/server.py',
            }),
            provenanceTurnId: 'turn_1',
          ),
        );
        final resolved = <String, ApprovalDecision>{};

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Column(
                children: <Widget>[
                  const Expanded(child: SizedBox()),
                  ComposerActionDeck(
                    decisions: state.decisionQueue,
                    onApprovalDecision: (id, decision) =>
                        resolved[id] = decision,
                  ),
                ],
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder deck = find.byKey(
          const Key(ComposerAndCardActionConstants.composerActionDeckKey),
        );
        final Finder allowOnce = find.byKey(
          const Key(ComposerAndCardActionConstants.approvalBarAllowOnceKey),
        );
        expect(deck, findsOneWidget);
        expect(allowOnce, findsOneWidget);
        final Rect deckRect = tester.getRect(deck);
        final Rect buttonRect = tester.getRect(allowOnce);
        expect(
          buttonRect.bottom,
          lessThanOrEqualTo(deckRect.bottom),
          reason: 'Allow Once must not be clipped below the deck',
        );
        expect(buttonRect.top, greaterThanOrEqualTo(deckRect.top));

        await tester.tap(allowOnce);
        await tester.pump();
        expect(resolved[approvalId], ApprovalDecision.allowOnce);
      },
    );
  });
}

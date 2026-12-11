import 'package:ferrislm_app/src/core/constants/composer_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/composer/models/trajectory_quote_link.dart';
import 'package:ferrislm_app/src/features/composer/models/trajectory_ref.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/presentation/trajectory_ref_chip.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('L150.G.3 TrajectoryRefChip & Quote Link Lifecycle', () {
    testWidgets(
      'switching branches or regenerating/deleting a turn updates referenced chips with inactive and obsolete indicators',
      (WidgetTester tester) async {
        final container = ProviderContainer();
        addTearDown(container.dispose);

        final notifier = container.read(composerProvider.notifier);
        notifier.addReference(
          TrajectoryRef.message(
            messageId: 'msg_turn_1',
            turnNumber: 1,
            roleName: 'User',
            content: 'Explain lock-free ring buffers.',
          ),
        );
        notifier.addReference(
          TrajectoryRef.message(
            messageId: 'msg_turn_2_branch_a',
            turnNumber: 2,
            roleName: 'Assistant',
            content: 'Use atomic acquire/release head and tail indices.',
          ),
        );
        notifier.insertTrajectoryQuote(
          TrajectoryQuoteLink.fromSelection(
            messageId: 'msg_turn_2_branch_a',
            turnNumber: 2,
            roleName: 'Assistant',
            selectedText: 'atomic acquire/release head and tail indices',
          ),
        );

        notifier.reconcileTrajectoryRefsWithMessages(
          const <String>{'msg_turn_1', 'msg_turn_2_branch_a'},
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 64,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Both references are active on branch A
        expect(find.byType(TrajectoryRefChip), findsNWidgets(2));
        expect(find.byType(TrajectoryRefStatusBadge), findsNothing);
        expect(find.byIcon(Icons.history_toggle_off_rounded), findsNothing);
        expect(find.byIcon(Icons.link_off_rounded), findsNothing);

        // Simulate branch switch / turn regeneration moving msg_turn_2_branch_a to an inactive branch
        notifier.reconcileTrajectoryRefsWithMessages(
          const <String>{'msg_turn_1', 'msg_turn_2_branch_b'},
          inactiveBranchMessageIds: const <String>{'msg_turn_2_branch_a'},
        );
        await tester.pumpAndSettle();

        final branchSwitchedState = container.read(composerProvider);
        expect(
          branchSwitchedState.references
              .firstWhere((r) => r.messageId == 'msg_turn_1')
              .effectiveResolutionStatus,
          equals(TrajectoryRefResolutionStatus.active),
        );
        expect(
          branchSwitchedState.references
              .firstWhere((r) => r.messageId == 'msg_turn_2_branch_a')
              .effectiveResolutionStatus,
          equals(TrajectoryRefResolutionStatus.branchInactive),
        );
        expect(
          branchSwitchedState.resolutionStatusForQuoteLink(
            branchSwitchedState.quoteLinks.first,
          ),
          equals(TrajectoryRefResolutionStatus.branchInactive),
        );

        expect(find.byType(TrajectoryRefStatusBadge), findsOneWidget);
        expect(find.byIcon(Icons.history_toggle_off_rounded), findsOneWidget);
        expect(find.text('Other branch'), findsOneWidget);

        // Simulate switching back to branch A -> chip returns to active
        notifier.reconcileTrajectoryRefsWithMessages(
          const <String>{'msg_turn_1', 'msg_turn_2_branch_a'},
          inactiveBranchMessageIds: const <String>{'msg_turn_2_branch_b'},
        );
        await tester.pumpAndSettle();

        expect(find.byType(TrajectoryRefStatusBadge), findsNothing);

        // Simulate deleting Turn #2 completely -> chip transitions to deletedOrObsolete
        notifier.reconcileTrajectoryRefsWithMessages(
          const <String>{'msg_turn_1'},
        );
        await tester.pumpAndSettle();

        expect(
          container
              .read(composerProvider)
              .references
              .firstWhere((r) => r.messageId == 'msg_turn_2_branch_a')
              .effectiveResolutionStatus,
          equals(TrajectoryRefResolutionStatus.deletedOrObsolete),
        );
        expect(find.byType(TrajectoryRefStatusBadge), findsOneWidget);
        expect(find.byIcon(Icons.link_off_rounded), findsOneWidget);
        expect(find.text('Obsolete'), findsOneWidget);

        // Prune obsolete references while keeping active Turn #1
        notifier.removeObsoleteTrajectoryRefs();
        await tester.pumpAndSettle();

        expect(container.read(composerProvider).references.length, equals(1));
        expect(
          container.read(composerProvider).references.single.messageId,
          equals('msg_turn_1'),
        );
        expect(container.read(composerProvider).quoteLinks, isEmpty);
        expect(find.byType(TrajectoryRefChip), findsOneWidget);
        expect(find.byType(TrajectoryRefStatusBadge), findsNothing);
      },
    );

    testWidgets(
      'clicking jump-to-message on an active ref invokes callback while an obsolete ref shows warning badge without crashing',
      (WidgetTester tester) async {
        final jumpedMessageIds = <String>[];
        final activeRef = TrajectoryRef.message(
          messageId: 'msg_active_42',
          turnNumber: 3,
          roleName: 'Assistant',
          content: 'Active trajectory turn content.',
        );
        final obsoleteRef = TrajectoryRef.message(
          messageId: 'msg_deleted_99',
          turnNumber: 4,
          roleName: 'Assistant',
          content: 'Deleted trajectory turn content.',
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Column(
                children: <Widget>[
                  TrajectoryRefChip(
                    reference: activeRef,
                    activeMessageIds: const <String>{'msg_active_42'},
                    onJumpToMessage: jumpedMessageIds.add,
                    onRemove: () {},
                  ),
                  TrajectoryRefChip(
                    reference: obsoleteRef,
                    activeMessageIds: const <String>{'msg_active_42'},
                    onJumpToMessage: jumpedMessageIds.add,
                    onRemove: () {},
                  ),
                ],
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Active chip renders jump indicator; obsolete chip renders warning badge
        expect(
          find.byKey(const Key('trajectory_ref_jump_@turn:3')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('trajectory_ref_warning_badge_@turn:4')),
          findsOneWidget,
        );
        expect(find.byIcon(Icons.link_off_rounded), findsOneWidget);

        // Tapping active chip invokes onJumpToMessage callback
        await tester.tap(
          find.byKey(const Key('trajectory_ref_chip_@turn:3')),
        );
        await tester.pumpAndSettle();
        expect(jumpedMessageIds, equals(<String>['msg_active_42']));

        // Tapping obsolete chip does NOT invoke onJumpToMessage; opens preview dialog safely
        await tester.tap(
          find.byKey(const Key('trajectory_ref_chip_@turn:4')),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(jumpedMessageIds, equals(<String>['msg_active_42']));
        expect(find.byType(TrajectoryRefPreviewDialog), findsOneWidget);
        expect(
          find.text(
            TrajectoryRefResolutionStatus.deletedOrObsolete.tooltipSummary,
          ),
          findsOneWidget,
        );

        await tester.tap(find.text(StringConstants.ok));
        await tester.pumpAndSettle();
      },
    );

    testWidgets(
      'Gate R: referencing an invalid, empty, or deleted message ID renders subtle warning badge without crashing composer',
      (WidgetTester tester) async {
        final container = ProviderContainer();
        addTearDown(container.dispose);

        final notifier = container.read(composerProvider.notifier);
        notifier.reconcileTrajectoryRefsWithMessages(
          const <String>{'msg_valid_1'},
        );

        // Add an empty-ID message ref, a malformed handle ref, and a deleted message ID ref
        notifier.addReference(
          TrajectoryRef.message(
            messageId: '   ',
            roleName: 'Assistant',
            content: 'Empty message ID reference',
          ),
        );
        notifier.addReference(
          const TrajectoryRef(
            handle: '',
            kind: TrajectoryRefKind.message,
            title: '',
            snippet: 'Blank handle reference',
          ),
        );
        notifier.addReference(
          TrajectoryRef.thought(
            messageId: 'msg_deleted_404',
            turnNumber: 7,
            reasoningText: 'Thought from a deleted turn',
          ),
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 32,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(find.byType(TrajectoryRefChip), findsNWidgets(3));
        expect(find.byType(TrajectoryRefStatusBadge), findsNWidgets(3));
        expect(find.byIcon(Icons.link_off_rounded), findsNWidgets(3));
        expect(
          find.text(TrajectoryRefChip.fallbackInvalidRefLabel),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'pasting or typing with active quote chip preserves spaces/newlines and focused composer disables vertical drag competition',
      (WidgetTester tester) async {
        final container = ProviderContainer();
        addTearDown(container.dispose);

        final notifier = container.read(composerProvider.notifier);
        notifier.insertTrajectoryQuote(
          TrajectoryQuoteLink.fromSelection(
            messageId: 'msg_quote_1',
            turnNumber: 1,
            roleName: 'Assistant',
            selectedText: 'Quoted context snippet',
          ),
        );

        late WidgetRef capturedRef;
        final controller = TextEditingController(text: 'Hello world');
        addTearDown(controller.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Consumer(
                  builder: (context, ref, _) {
                    capturedRef = ref;
                    return ChatComposer(
                      isStreaming: false,
                      totalContextTokens: 32,
                      onSubmit: (_) {},
                      onStop: () {},
                    );
                  },
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Verify stripAllFromMarkdown preserves trailing spaces and multi-line breaks
        //    even when a trajectory quote link is present in state.quoteLinks.
        notifier.updateText('Line 1\n\nLine 2 ');
        expect(
          container.read(composerProvider).displayText,
          equals('Line 1\n\nLine 2 '),
        );

        // 2. Verify ComposerClipboardPaster.insertTextAtSelection inserts at active cursor/selection
        //    rather than duplicating at the end of the text.
        controller.value = const TextEditingValue(
          text: 'Hello world',
          selection: TextSelection(baseOffset: 6, extentOffset: 11),
        );
        final paster = ComposerClipboardPaster(
          ref: capturedRef,
          controller: controller,
        );
        paster.insertTextAtSelection('ferrisLM');
        expect(controller.text, equals('Hello ferrisLM'));
        expect(
          controller.selection,
          equals(const TextSelection.collapsed(offset: 14)),
        );

        // 3. Focus the composer TextField and verify the outer swipe GestureDetector
        //    yields vertical drag ownership (onVerticalDragEnd == null) so native
        //    long-press / selection / Paste gestures are never intercepted.
        await tester.tap(find.byKey(const Key(ComposerConstants.textFieldKey)));
        await tester.pumpAndSettle();

        final GestureDetector swipeDetector = tester.widget<GestureDetector>(
          find.byKey(const Key(ComposerConstants.swipeAreaKey)),
        );
        expect(
          swipeDetector.onVerticalDragEnd,
          isNull,
          reason:
              'Focused composer must disable onVerticalDragEnd so TextField long-press/paste gestures are uncontested',
        );
      },
    );
  });
}

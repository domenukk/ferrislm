import 'dart:typed_data';

import 'package:ferrislm_app/src/core/constants/conversation_dialogs_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_control_and_handoff_ffi_bridge.dart';
import 'package:ferrislm_app/src/features/conversation/models/conversation_item.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_details_dialog.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/export_dialog.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/rename_dialog.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/widgets/conversation_rail_footer.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_list_provider.dart';
import 'package:ferrislm_app/src/features/layout/presentation/execution_path_banner.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart' as ids;
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FailingPageBackendService extends MockBackendService {
  bool failNextList = false;

  _FailingPageBackendService();

  @override
  Future<List<ConversationSummary>> listConversations(ids.Page page) async {
    if (failNextList) {
      throw StateError('Simulated pagination failure');
    }
    return super.listConversations(page);
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  setUp(ModalGate.resetForTesting);

  group('ConversationDetailsHeaderCard & Subagent FFI Map Deserialization', () {
    testWidgets(
      'ConversationDetailsHeaderCard keeps all 3 metadata pills on a single row on 390px phone',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        const ConversationDetailsModel details = ConversationDetailsModel(
          id: 'conv_phone_390',
          title:
              'Long Conversation Title For Verifying Two Line Ellipsis On Mobile',
          preset: 'cyber_security_audit',
          activeBranch: 'feature/arm64-pac',
          messageCount: 14,
          promptTokens: 2048,
          completionTokens: 1024,
          tokensPerSecond: 54,
          ttftMs: 90,
          durationMs: 4500.0,
          toolCalls: 6,
          lastReadMessageId: 'msg_14',
          unreadTurnCount: 0,
          subagents: <ConversationSubagentDetailModel>[
            ConversationSubagentDetailModel(
              runId: 'run_1',
              role: 'Deep Static Analyzer & Control Flow Graph Auditor',
              status: 'completed',
              model: 'edge0-35b-instruct-q4_k_m',
              tokensGenerated: 840,
            ),
          ],
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: ConversationDetailsDialog(
                conversationId: 'conv_phone_390',
                initialDetails: details,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);

        final Finder presetPill = find.byKey(
          Key(
            ConversationDialogsConstants.detailsPillKey(
              'Preset: cyber_security_audit',
            ),
          ),
        );
        final Finder branchPill = find.byKey(
          Key(
            ConversationDialogsConstants.detailsPillKey(
              'Branch: feature/arm64-pac',
            ),
          ),
        );
        final Finder messagesPill = find.byKey(
          Key(ConversationDialogsConstants.detailsPillKey('14 messages')),
        );

        expect(presetPill, findsOneWidget);
        expect(branchPill, findsOneWidget);
        expect(messagesPill, findsOneWidget);

        final double presetDy = tester.getCenter(presetPill).dy;
        final double branchDy = tester.getCenter(branchPill).dy;
        final double messagesDy = tester.getCenter(messagesPill).dy;

        expect((presetDy - branchDy).abs(), lessThan(1.0));
        expect((branchDy - messagesDy).abs(), lessThan(1.0));
      },
    );

    test(
      'ConversationDetailsModel.fromJson parses Map<Object?, Object?> subagent entries without dropping them',
      () {
        final Map<String, dynamic> rawJson = <String, dynamic>{
          'id': 'conv_ffi_maps',
          'title': 'FFI Map Parsing',
          'preset': 'default',
          'active_branch': 'main',
          'message_count': 4,
          'subagents': <Object?>[
            <Object?, Object?>{
              'run_id': 'sub_untyped_1',
              'role': 'Binary Auditor',
              'status': 'completed',
              'model': 'edge0-9b',
              'tokens_generated': 420,
            },
            <String, dynamic>{
              'run_id': 'sub_typed_2',
              'role': 'Fuzz Harness Builder',
              'status': 'running',
              'model_id': 'edge0-35b',
              'tokens_generated': 750,
            },
          ],
        };

        final ConversationDetailsModel parsed =
            ConversationDetailsModel.fromJson(
          rawJson,
          fallbackId: 'conv_ffi_maps',
        );

        expect(parsed.subagents, hasLength(2));
        expect(parsed.subagents[0].runId, equals('sub_untyped_1'));
        expect(parsed.subagents[0].role, equals('Binary Auditor'));
        expect(parsed.subagents[0].model, equals('edge0-9b'));
        expect(parsed.subagents[0].tokensGenerated, equals(420));
        expect(parsed.subagents[1].runId, equals('sub_typed_2'));
        expect(parsed.subagents[1].role, equals('Fuzz Harness Builder'));
        expect(parsed.subagents[1].model, equals('edge0-35b'));
        expect(parsed.subagents[1].tokensGenerated, equals(750));
      },
    );
  });

  group('ConversationPersistenceCoordinator & ConversationListNotifier', () {
    test(
      'mergeOverviews respects unpin and unarchive and enforces mutual exclusion',
      () {
        final DateTime now = DateTime.utc(2026, 10, 16, 18, 0);
        final ConversationItem previouslyPinned = ConversationItem(
          id: 'conv_unpin',
          title: 'Pinned Thread',
          createdAt: now,
          updatedAt: now,
          lastActivityAt: now,
          messageCount: 3,
          activeBranch: 'main',
          preset: 'default',
          isPinned: true,
          isArchived: false,
          liveState: const ConversationGeneratingState(
            phase: 'Generating',
            tokensGenerated: 19,
          ),
        );
        final ConversationItem previouslyArchived = ConversationItem(
          id: 'conv_unarchive',
          title: 'Archived Thread',
          createdAt: now,
          updatedAt: now,
          lastActivityAt: now,
          messageCount: 5,
          activeBranch: 'main',
          preset: 'default',
          isPinned: false,
          isArchived: true,
        );

        final List<ConversationItem> freshLoaded = <ConversationItem>[
          previouslyPinned.copyWith(
            isPinned: false,
            isArchived: false,
            liveState: const ConversationIdleState(),
          ),
          previouslyArchived.copyWith(
            isPinned: false,
            isArchived: false,
          ),
          ConversationItem(
            id: 'conv_both_flags',
            title: 'Conflicting Flags',
            createdAt: now,
            updatedAt: now,
            lastActivityAt: now,
            messageCount: 1,
            activeBranch: 'main',
            preset: 'default',
            isPinned: true,
            isArchived: true,
          ),
        ];

        final List<ConversationItem> merged =
            ConversationPersistenceCoordinator.mergeOverviews(
          loaded: freshLoaded,
          existing: <ConversationItem>[previouslyPinned, previouslyArchived],
        );

        final ConversationItem unpinned =
            merged.firstWhere((c) => c.id == 'conv_unpin');
        expect(unpinned.isPinned, isFalse);
        expect(unpinned.isArchived, isFalse);
        // Active in-memory liveState is preserved across overview refresh
        expect(unpinned.liveState, isA<ConversationGeneratingState>());

        final ConversationItem unarchived =
            merged.firstWhere((c) => c.id == 'conv_unarchive');
        expect(unarchived.isArchived, isFalse);
        expect(unarchived.isPinned, isFalse);

        final ConversationItem mutualExcl =
            merged.firstWhere((c) => c.id == 'conv_both_flags');
        expect(mutualExcl.isArchived, isTrue);
        expect(mutualExcl.isPinned, isFalse);
      },
    );

    test(
      'loadConversations merges liveState on overview refresh and loadMoreConversations clears hasMore on error',
      () async {
        final DateTime now = DateTime.utc(2026, 10, 16, 18, 30);
        TurnControlAndHandoffFfiBridge.instance.bindRustFfi(
          TurnControlAndHandoffBindings(
            pauseTurn: (_) async {},
            inspectPausedTool: (_) async => null,
            stepTurn: (_, __) async {},
            rejectPausedTool: (_, __) async {},
            steerTurn: (_, __, ___) async {},
            cancelToolCall: (_, __) async {},
            steerRun: (_, __) async {},
            grantRunBudget: (_, __) async {},
            setConversationPinned: (_, __) async {},
            listOverviewConversations: ({bool includeArchived = false}) async =>
                <Map<String, dynamic>>[
              <String, dynamic>{
                'id': 'conv_live',
                'title': 'Streaming Trajectory',
                'created_at': now.millisecondsSinceEpoch ~/ 1000,
                'updated_at': now.millisecondsSinceEpoch ~/ 1000,
                'last_activity_at_ms': now.millisecondsSinceEpoch,
                'message_count': 2,
                'active_branch': 'main',
                'preset': 'default',
                'is_pinned': false,
                'is_archived': false,
                'live_state': <String, dynamic>{'state': 'idle'},
              },
            ],
            exportConversationHandoff: (_) async => '{}',
            importConversationHandoff: (_) async => 'conv_live',
            handleComposerKeyEvent: (_, __) async => '{}',
            dispatchKeyAction: (_) async => '{}',
          ),
        );

        final _FailingPageBackendService backend = _FailingPageBackendService();
        final ConversationListNotifier notifier =
            ConversationListNotifier(backend);
        await notifier.loadConversations();

        notifier.updateConversationLiveState(
          'conv_live',
          const ConversationRunningToolsState(toolName: 'cargo_test'),
        );
        await notifier.loadConversations();

        final ConversationItem refreshed =
            notifier.state.conversations.firstWhere((c) => c.id == 'conv_live');
        expect(refreshed.liveState, isA<ConversationRunningToolsState>());

        // Verify applyConversationSummaryJson allows unpinning/unarchiving
        notifier.applyConversationSummaryJson(<String, dynamic>{
          'id': 'conv_live',
          'title': 'Streaming Trajectory',
          'created_at': now.millisecondsSinceEpoch ~/ 1000,
          'updated_at': now.millisecondsSinceEpoch ~/ 1000,
          'message_count': 3,
          'is_pinned': true,
          'is_archived': false,
        });
        expect(
          notifier.state.conversations
              .firstWhere((c) => c.id == 'conv_live')
              .isPinned,
          isTrue,
        );
        notifier.applyConversationSummaryJson(<String, dynamic>{
          'id': 'conv_live',
          'title': 'Streaming Trajectory',
          'created_at': now.millisecondsSinceEpoch ~/ 1000,
          'updated_at': now.millisecondsSinceEpoch ~/ 1000,
          'message_count': 3,
          'is_pinned': false,
          'is_archived': false,
        });
        expect(
          notifier.state.conversations
              .firstWhere((c) => c.id == 'conv_live')
              .isPinned,
          isFalse,
        );

        // Verify loadMoreConversations sets hasMore: false on error
        notifier.state = notifier.state.copyWith(hasMore: true);
        backend.failNextList = true;
        await notifier.loadMoreConversations();
        expect(notifier.state.isLoadingMore, isFalse);
        expect(notifier.state.hasMore, isFalse);
        expect(notifier.state.errorMessage, isNotNull);
      },
    );
  });

  group(
      'ExportDialog, RenameDialog, RailFooter & ExecutionPathBanner on 390px Phone',
      () {
    testWidgets(
      'ExportDialog renders all 4 action buttons on 1 single row on 390px phone',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: Builder(
                  builder: (BuildContext context) => FilledButton(
                    onPressed: () => ExportDialog.show(
                      context,
                      loadExport: (_) async => Uint8List(0),
                    ),
                    child: const Text('Open Export'),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.text('Open Export'));
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);

        final Finder cancelBtn = find.byKey(
          const Key(ConversationDialogsConstants.exportCancelButtonKey),
        );
        final Finder studioBtn = find.byKey(
          const Key(ConversationDialogsConstants.exportOpenInStudioButtonKey),
        );
        final Finder copyBtn = find.byKey(
          const Key(ConversationDialogsConstants.exportCopyClipboardButtonKey),
        );
        final Finder exportNowBtn = find.byKey(
          const Key(ConversationDialogsConstants.exportNowButtonKey),
        );

        expect(cancelBtn, findsOneWidget);
        expect(studioBtn, findsOneWidget);
        expect(copyBtn, findsOneWidget);
        expect(exportNowBtn, findsOneWidget);

        final double cancelDy = tester.getCenter(cancelBtn).dy;
        final double studioDy = tester.getCenter(studioBtn).dy;
        final double copyDy = tester.getCenter(copyBtn).dy;
        final double exportDy = tester.getCenter(exportNowBtn).dy;

        expect((cancelDy - studioDy).abs(), lessThan(1.0));
        expect((studioDy - copyDy).abs(), lessThan(1.0));
        expect((copyDy - exportDy).abs(), lessThan(1.0));
      },
    );

    testWidgets(
      'ExecutionPathBanner uses 2-row compact layout on 390px phone so headline/summary are not crushed',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: ExecutionPathBanner.error(
                probeError: StateError('Vulkan loader failed to initialize'),
                onRetry: () {},
                onDismiss: () {},
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);

        final Finder dismissBtn = find.byKey(ExecutionPathBanner.dismissKey);
        final Finder detailsBtn =
            find.byKey(ExecutionPathBanner.detailsToggleKey);
        final Finder retryBtn = find.byKey(ExecutionPathBanner.retryKey);

        expect(dismissBtn, findsOneWidget);
        expect(detailsBtn, findsOneWidget);
        expect(retryBtn, findsOneWidget);

        // Dismiss is on Row 1; Details and Retry are on Row 2 below Row 1
        final double dismissDy = tester.getCenter(dismissBtn).dy;
        final double detailsDy = tester.getCenter(detailsBtn).dy;
        final double retryDy = tester.getCenter(retryBtn).dy;

        expect(detailsDy, greaterThan(dismissDy + 12.0));
        expect((detailsDy - retryDy).abs(), lessThan(1.0));
      },
    );

    testWidgets(
      'ConversationRailFooter.showConfirmBulkDeleteDialog routes through ModalGate and RenameConversationDialog constrains width',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Builder(
                builder: (BuildContext context) => Column(
                  children: <Widget>[
                    FilledButton(
                      onPressed: () =>
                          ConversationRailFooter.showConfirmBulkDeleteDialog(
                        context,
                        onConfirm: () {},
                      ),
                      child: const Text('Bulk Delete'),
                    ),
                    FilledButton(
                      onPressed: () => RenameConversationDialog.show(
                        context,
                        currentTitle: 'Initial Name',
                        onRename: (_) {},
                      ),
                      child: const Text('Rename'),
                    ),
                  ],
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.text('Bulk Delete'));
        await tester.pumpAndSettle();
        expect(ModalGate.activeModalCount, equals(1));
        await tester.tap(find.text('Cancel'));
        await tester.pumpAndSettle();
        expect(ModalGate.activeModalCount, equals(0));

        await tester.tap(find.text('Rename'));
        await tester.pumpAndSettle();
        expect(ModalGate.activeModalCount, equals(1));
        final Finder constrained = find.ancestor(
          of: find.byKey(
            const Key(ConversationDialogsConstants.renameInputFieldKey),
          ),
          matching: find.byWidgetPredicate(
            (Widget w) =>
                w is ConstrainedBox &&
                w.constraints.maxWidth ==
                    ConversationDialogsConstants.renameDialogMaxWidth,
          ),
        );
        expect(constrained, findsOneWidget);
      },
    );
  });
}

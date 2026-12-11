import 'dart:convert';
import 'dart:typed_data';
import 'dart:ui';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/conversation_dialogs_constants.dart';
import 'package:ferrislm_app/src/core/constants/conversation_rail_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_list_item.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/export_dialog.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/rename_dialog.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_list_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

void main() {
  group('L18.13 Conversation Rail & Management Tests', () {
    final now = DateTime.now();
    List<ConversationSummary> createTestSummaries() => [
          ConversationSummary(
            id: const ConversationId(field0: 'c1'),
            title: 'Rust Architecture Discussion',
            createdAt: BigInt.from(
              now.subtract(const Duration(hours: 2)).millisecondsSinceEpoch ~/
                  1000,
            ),
            updatedAt: BigInt.from(
              now.subtract(const Duration(hours: 1)).millisecondsSinceEpoch ~/
                  1000,
            ),
            messageCount: BigInt.from(5),
            activeBranch: const BranchId(field0: 'main'),
            preset: const PresetId(field0: 'default'),
          ),
          ConversationSummary(
            id: const ConversationId(field0: 'c2'),
            title: 'Vulkan Shader Optimization',
            createdAt: BigInt.from(
              now.subtract(const Duration(hours: 1)).millisecondsSinceEpoch ~/
                  1000,
            ),
            updatedAt: BigInt.from(
              now
                      .subtract(const Duration(minutes: 30))
                      .millisecondsSinceEpoch ~/
                  1000,
            ),
            messageCount: BigInt.from(3),
            activeBranch: const BranchId(field0: 'main'),
            preset: const PresetId(field0: 'default'),
          ),
          ConversationSummary(
            id: const ConversationId(field0: 'c3'),
            title: 'Flutter UI Design',
            createdAt: BigInt.from(
              now.subtract(const Duration(hours: 3)).millisecondsSinceEpoch ~/
                  1000,
            ),
            updatedAt: BigInt.from(
              now.subtract(const Duration(hours: 2)).millisecondsSinceEpoch ~/
                  1000,
            ),
            messageCount: BigInt.from(8),
            activeBranch: const BranchId(field0: 'main'),
            preset: const PresetId(field0: 'default'),
          ),
        ];

    testWidgets('renders conversation list with loaded items', (tester) async {
      final backend = MockBackendService(
        initialConversations: createTestSummaries(),
      );
      await tester.pumpWidget(
        ProviderScope(
          overrides: [backendServiceProvider.overrideWithValue(backend)],
          child: const MaterialApp(home: Scaffold(body: ConversationRail())),
        ),
      );
      await tester.pumpAndSettle();

      final items = find.byType(ConversationListItem);
      expect(items, findsNWidgets(3));
      expect(find.text('Flutter UI Design'), findsOneWidget);
      expect(find.text('Vulkan Shader Optimization'), findsOneWidget);
      expect(find.text('Rust Architecture Discussion'), findsOneWidget);
    });

    testWidgets('search query filters conversations in real-time', (
      tester,
    ) async {
      final backend = MockBackendService(
        initialConversations: createTestSummaries(),
      );
      await tester.pumpWidget(
        ProviderScope(
          overrides: [backendServiceProvider.overrideWithValue(backend)],
          child: const MaterialApp(home: Scaffold(body: ConversationRail())),
        ),
      );
      await tester.pumpAndSettle();

      await tester.enterText(find.byType(TextField), 'Vulkan');
      await tester.pumpAndSettle();

      expect(find.text('Vulkan Shader Optimization'), findsOneWidget);
      expect(find.text('Flutter UI Design'), findsNothing);
      expect(find.text('Rust Architecture Discussion'), findsNothing);
    });

    testWidgets('Pinning a conversation sorts it to top of list', (
      tester,
    ) async {
      final container = ProviderContainer(
        overrides: [
          backendServiceProvider.overrideWithValue(
            MockBackendService(initialConversations: createTestSummaries()),
          ),
        ],
      );
      addTearDown(container.dispose);

      // Wait for initial load
      await container
          .read(conversationListProvider.notifier)
          .loadConversations();
      expect(
        container.read(conversationListProvider).conversations.length,
        equals(3),
      );

      // Pin c3 (which has oldest updatedAt)
      container.read(conversationListProvider.notifier).togglePin('c3');
      final filtered =
          container.read(conversationListProvider).filteredConversations;
      expect(filtered.first.id, equals('c3'));
      expect(filtered.first.isPinned, isTrue);
    });

    testWidgets('Rename dialog opens and updates conversation title', (
      tester,
    ) async {
      String? renamedTitle;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (ctx) => FilledButton(
                onPressed: () => RenameConversationDialog.show(
                  ctx,
                  currentTitle: 'Old Title',
                  onRename: (t) => renamedTitle = t,
                ),
                child: const Text('Open Rename'),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text('Open Rename'));
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.renameTitle), findsOneWidget);
      expect(find.text('Old Title'), findsOneWidget);

      await tester.enterText(find.byType(TextField), 'New Custom Title');
      await tester.tap(
        find.widgetWithText(FilledButton, StringConstants.renameConversation),
      );
      await tester.pumpAndSettle();

      expect(renamedTitle, equals('New Custom Title'));
    });

    testWidgets(
        'Export dialog previews and saves exactly the Rust-produced bytes', (
      tester,
    ) async {
      const trajectory =
          '{"type":"header","format":"flm.trajectory.jsonl","version":1}\n';
      const markdown = '# Rendered by Rust\n';
      final requested = <ExportFormat>[];
      String? savedName;
      Uint8List? savedBytes;

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
          child: MaterialApp(
            home: Scaffold(
              body: Builder(
                builder: (ctx) => FilledButton(
                  onPressed: () => ExportDialog.show(
                    ctx,
                    loadExport: (fmt) async {
                      requested.add(fmt);
                      return Uint8List.fromList(
                        utf8.encode(
                          fmt == ExportFormat.jsonl ? trajectory : markdown,
                        ),
                      );
                    },
                    saveExport: (name, bytes) async {
                      savedName = name;
                      savedBytes = bytes;
                    },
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

      expect(find.text(StringConstants.exportConversation), findsOneWidget);
      expect(find.text(StringConstants.exportTrajectory), findsOneWidget);
      expect(find.text(StringConstants.exportMarkdown), findsOneWidget);
      // Canonical trajectory is the default and comes straight from the loader.
      expect(requested, equals(<ExportFormat>[ExportFormat.jsonl]));

      await tester.tap(find.text(StringConstants.exportMarkdown));
      await tester.pumpAndSettle();
      expect(requested.last, equals(ExportFormat.markdown));

      await tester.tap(
        find.byKey(const Key(ConversationDialogsConstants.exportNowButtonKey)),
      );
      await tester.pumpAndSettle();

      expect(utf8.decode(savedBytes!), equals(markdown));
      expect(
        savedName,
        endsWith(ConversationDialogsConstants.markdownFileExtension),
      );

      // Re-opening and saving the default writes the .flm.jsonl bytes verbatim.
      await tester.tap(find.text('Open Export'));
      await tester.pumpAndSettle();
      await tester.tap(
        find.byKey(const Key(ConversationDialogsConstants.exportNowButtonKey)),
      );
      await tester.pumpAndSettle();
      expect(utf8.decode(savedBytes!), equals(trajectory));
      expect(
        savedName,
        endsWith(ConversationDialogsConstants.trajectoryFileExtension),
      );
    });

    testWidgets('bulk delete confirmation deletes all conversations', (
      tester,
    ) async {
      final backend = MockBackendService(
        initialConversations: createTestSummaries(),
      );
      await tester.pumpWidget(
        ProviderScope(
          overrides: [backendServiceProvider.overrideWithValue(backend)],
          child: const MaterialApp(home: Scaffold(body: ConversationRail())),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text(StringConstants.bulkDelete));
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.bulkDeleteWarning), findsOneWidget);
      await tester.tap(
        find.widgetWithText(FilledButton, StringConstants.confirm),
      );
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.noConversations), findsOneWidget);
    });

    test(
      'first user message defaults conversation title to prompt text',
      () async {
        final backend = MockBackendService.instant();
        final container = ProviderContainer(
          overrides: [backendServiceProvider.overrideWithValue(backend)],
        );
        addTearDown(container.dispose);

        final convId = await container
            .read(conversationListProvider.notifier)
            .createConversation('default');
        expect(convId, isNotNull);

        // Initially loads with default title
        final initialConv = container
            .read(conversationListProvider)
            .conversations
            .firstWhere((c) => c.id == convId);
        expect(initialConv.title, startsWith('Conversation '));

        // Load conversation in ChatNotifier and send prompt
        await container.read(chatProvider.notifier).loadConversation(convId!);
        await container
            .read(chatProvider.notifier)
            .sendMessage('What is Rust ownership?', const []);

        // Verify chat provider state conversationTitle matches first prompt
        expect(
          container.read(chatProvider).conversationTitle,
          equals('What is Rust ownership?'),
        );

        // Verify conversationListProvider state also reflects new title
        final updatedConv = container
            .read(conversationListProvider)
            .conversations
            .firstWhere((c) => c.id == convId);
        expect(updatedConv.title, equals('What is Rust ownership?'));
      },
    );

    testWidgets(
      'hides search bar and Clear All footer when only a single empty conversation exists',
      (tester) async {
        final backend = MockBackendService(
          initialConversations: [
            ConversationSummary(
              id: const ConversationId(field0: 'single-empty'),
              title: 'Conversation 1',
              createdAt: BigInt.from(now.millisecondsSinceEpoch ~/ 1000),
              updatedAt: BigInt.from(now.millisecondsSinceEpoch ~/ 1000),
              messageCount: BigInt.zero,
              activeBranch: const BranchId(field0: 'main'),
              preset: const PresetId(field0: 'default'),
            ),
          ],
        );
        await tester.pumpWidget(
          ProviderScope(
            overrides: [backendServiceProvider.overrideWithValue(backend)],
            child: const MaterialApp(home: Scaffold(body: ConversationRail())),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(ConversationListItem), findsOneWidget);
        expect(find.byType(TextField), findsNothing);
        expect(find.text(StringConstants.bulkDelete), findsNothing);
      },
    );

    testWidgets(
      'quick rename button in ConversationRail renames conversation and persists across switches and reloads',
      (tester) async {
        tester.view.physicalSize = const Size(1280, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final backend = MockBackendService.instant(
          initialConversations: createTestSummaries(),
        );
        await tester.pumpWidget(
          ProviderScope(
            overrides: [backendServiceProvider.overrideWithValue(backend)],
            child: const MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  width: 360,
                  height: 700,
                  child: ConversationRail(width: 360),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final quickRenameBtn = find.byKey(
          Key(ConversationRailConstants.quickRenameKey('c1')),
        );
        expect(quickRenameBtn, findsNothing);

        final hoverGesture = await tester.createGesture(
          kind: PointerDeviceKind.mouse,
        );
        await hoverGesture.addPointer(location: Offset.zero);
        addTearDown(hoverGesture.removePointer);
        await hoverGesture.moveTo(
          tester.getCenter(
              find.byKey(Key(ConversationRailConstants.itemKey('c1')))),
        );
        await tester.pump();

        expect(quickRenameBtn, findsOneWidget);

        await tester.tap(quickRenameBtn);
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key(ConversationDialogsConstants.renameDialogKey)),
          findsOneWidget,
        );
        await tester.enterText(
          find.byKey(
            const Key(ConversationDialogsConstants.renameInputFieldKey),
          ),
          'Renamed Rust Architecture Deep-Dive',
        );
        await tester.tap(
          find.byKey(
            const Key(ConversationDialogsConstants.renameConfirmButtonKey),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.text('Renamed Rust Architecture Deep-Dive'),
          findsOneWidget,
        );
        expect(find.text('Rust Architecture Discussion'), findsNothing);

        // Verify backend summary was updated and survives switching between c2 and c1.
        final container = ProviderScope.containerOf(
          tester.element(find.byType(ConversationRail)),
        );
        await container.read(chatProvider.notifier).loadConversation('c2');
        await container.read(chatProvider.notifier).loadConversation('c1');
        expect(
          container.read(chatProvider).conversationTitle,
          equals('Renamed Rust Architecture Deep-Dive'),
        );

        await container
            .read(conversationListProvider.notifier)
            .loadConversations();
        final reloaded = container
            .read(conversationListProvider)
            .conversations
            .firstWhere((c) => c.id == 'c1');
        expect(reloaded.title, equals('Renamed Rust Architecture Deep-Dive'));
      },
    );
  });
}

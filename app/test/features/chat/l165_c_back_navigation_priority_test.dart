import 'dart:async' show unawaited;

import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_mounted_workbench_section.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_actions_bar.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/swarm_card.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/nerd_stats/state/nerd_stats_providers.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/providers/project_provider.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('L165.C.1 Deterministic 5-Level Back-Button Priority Hierarchy', () {
    testWidgets(
      'Level 1 -> Level 2 -> Level 3 -> Level 4 -> Level 5 stacked back-button priority unwinds deterministically',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(
              MockBackendService(seedConversations: true),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const FlmApp(),
          ),
        );
        await tester.pumpAndSettle();

        // Set up Level 4: active conversation sub-route on Chat
        container.read(routerProvider.notifier).openConversation('conv_seed_0');
        await tester.pumpAndSettle();
        expect(
          container.read(routerProvider).selectedConversationId,
          equals('conv_seed_0'),
        );

        // Set up Level 3: open Context Inspector panel and Swarm workbench drawer
        container
            .read(chatScreenPanelsProvider.notifier)
            .openContextInspector();
        container
            .read(chatScreenPanelsProvider.notifier)
            .setWorkbenchDrawerMode(WorkbenchDrawerMode.subagentFocus);
        await tester.pumpAndSettle();
        expect(find.byKey(ChatContextInspectorPanel.panelKey), findsOneWidget);

        // Set up Level 2: open the left Scaffold drawer on ChatScreen
        final ScaffoldState chatScaffold = tester.state<ScaffoldState>(
          find.descendant(
            of: find.byType(ChatScreen),
            matching: find.byType(Scaffold),
          ),
        );
        chatScaffold.openDrawer();
        await tester.pumpAndSettle();
        expect(chatScaffold.isDrawerOpen, isTrue);

        // Set up Level 1: open inline search bar and composer attachment preview
        container
            .read(chatScreenPanelsProvider.notifier)
            .setInlineSearchOpen(true, query: 'rust');
        container.read(composerProvider.notifier).addAttachment(
              const AttachmentItem(
                id: 'att_1',
                name: 'diagram.png',
                mimeType: 'image/png',
                sizeBytes: 2048,
                contentHash: 'hash_att_1',
              ),
            );
        await tester.pumpAndSettle();
        expect(
            find.byKey(const Key('chat_inline_search_field')), findsOneWidget);
        expect(container.read(composerProvider).attachments, isNotEmpty);

        // Back #1a (Level 1): dismisses composer attachment preview first while search bar & drawer remain open
        final bool didPop1a = await tester.binding.handlePopRoute();
        expect(didPop1a, isTrue);
        await tester.pumpAndSettle();
        expect(container.read(composerProvider).attachments, isEmpty);
        expect(
          container.read(chatScreenPanelsProvider).lastHandledPriorityLevel,
          equals(BackNavigationPriorityLevel.composerOverlay),
        );
        expect(
            find.byKey(const Key('chat_inline_search_field')), findsOneWidget);
        expect(chatScaffold.isDrawerOpen, isTrue);

        // Back #1b (Level 1): dismisses inline search bar while drawer & panels remain open
        final bool didPop1b = await tester.binding.handlePopRoute();
        expect(didPop1b, isTrue);
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('chat_inline_search_field')), findsNothing);
        expect(
          container.read(chatScreenPanelsProvider).lastHandledPriorityLevel,
          equals(BackNavigationPriorityLevel.composerOverlay),
        );
        expect(chatScaffold.isDrawerOpen, isTrue);
        expect(find.byKey(ChatContextInspectorPanel.panelKey), findsOneWidget);

        // Back #2 (Level 2): closes open Scaffold drawer while Level 3 panels remain open
        final bool didPop2 = await tester.binding.handlePopRoute();
        expect(didPop2, isTrue);
        await tester.pumpAndSettle();
        expect(chatScaffold.isDrawerOpen, isFalse);
        expect(
          container.read(chatScreenPanelsProvider).lastHandledPriorityLevel,
          equals(BackNavigationPriorityLevel.scaffoldDrawer),
        );
        expect(find.byKey(ChatContextInspectorPanel.panelKey), findsOneWidget);
        expect(
          container.read(chatScreenPanelsProvider).workbenchDrawerMode,
          equals(WorkbenchDrawerMode.subagentFocus),
        );

        // Back #3a (Level 3): closes Context Inspector panel while Swarm workbench drawer remains open
        final bool didPop3a = await tester.binding.handlePopRoute();
        expect(didPop3a, isTrue);
        await tester.pumpAndSettle();
        expect(find.byKey(ChatContextInspectorPanel.panelKey), findsNothing);
        expect(
          container.read(chatScreenPanelsProvider).lastHandledPriorityLevel,
          equals(BackNavigationPriorityLevel.sideOrBottomPanel),
        );
        expect(
          container.read(chatScreenPanelsProvider).workbenchDrawerMode,
          equals(WorkbenchDrawerMode.subagentFocus),
        );

        // Back #3b (Level 3): closes Swarm workbench drawer while Level 4 conversation remains active
        final bool didPop3b = await tester.binding.handlePopRoute();
        expect(didPop3b, isTrue);
        await tester.pumpAndSettle();
        expect(
          container.read(chatScreenPanelsProvider).workbenchDrawerMode,
          equals(WorkbenchDrawerMode.closed),
        );
        expect(
          container.read(routerProvider).selectedConversationId,
          equals('conv_seed_0'),
        );

        // Back #4 (Level 4): pops active conversation sub-route back to root Chat
        final bool didPop4 = await tester.binding.handlePopRoute();
        expect(didPop4, isTrue);
        await tester.pumpAndSettle();
        expect(container.read(routerProvider).selectedConversationId, isNull);
        expect(container.read(routerProvider).isAtRootChat, isTrue);

        // Back #5 (Level 5): at root Chat with no open overlays, drawers, or panels -> allows system app exit (returns false)
        final bool didPop5 = await tester.binding.handlePopRoute();
        expect(didPop5, isFalse);

        // Drain any background timers
        await tester.pump(const Duration(seconds: 4));
      },
    );

    testWidgets(
      'Level 1 dismisses slash command palette, @mention picker, and active message selection (_showActions)',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(800, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(
              MockBackendService.instant(),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const FlmApp(),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Slash command palette (`/he`)
        final Finder composerField = find.descendant(
          of: find.byType(ChatComposer),
          matching: find.byType(TextField),
        );
        await tester.tap(composerField);
        await tester.enterText(composerField, '/he');
        await tester.pumpAndSettle();
        expect(find.byType(SlashCommandAutocomplete), findsOneWidget);

        final bool didDismissSlash = await tester.binding.handlePopRoute();
        expect(didDismissSlash, isTrue);
        await tester.pumpAndSettle();
        expect(find.byType(SlashCommandAutocomplete), findsNothing);

        // 2. @mention picker (`@co`) backed by live dynamic workspace files
        container.read(projectProvider.notifier);
        await tester.pumpAndSettle();
        container.read(projectProvider.notifier).state = const ProjectState(
          currentFiles: <ProjectFileItem>[
            ProjectFileItem(
              name: 'config.toml',
              path: 'config.toml',
              isDirectory: false,
              sizeBytes: 128,
            ),
          ],
        );
        await tester.enterText(composerField, '@co');
        await tester.pumpAndSettle();
        expect(
          find.byKey(ComposerOverlayPopups.atMentionPopupKey),
          findsOneWidget,
        );

        final bool didDismissMention = await tester.binding.handlePopRoute();
        expect(didDismissMention, isTrue);
        await tester.pumpAndSettle();
        expect(
          find.byKey(ComposerOverlayPopups.atMentionPopupKey),
          findsNothing,
        );

        // Clear composer text
        await tester.enterText(composerField, '');
        await tester.pumpAndSettle();

        // 3. Active message selection (`_showActions`) on a message bubble
        await container
            .read(chatProvider.notifier)
            .sendMessage('Hello Ferris', const <AttachmentItem>[]);
        await tester.pumpAndSettle();

        final String assistantMsgId = container
            .read(chatProvider)
            .messages
            .lastWhere((m) => !m.role.isUser)
            .id;
        final Finder toggleKeyFinder = find.byKey(
          Key(MessageBubbleConstants.toggleActionsKey(assistantMsgId)),
        );
        expect(toggleKeyFinder, findsOneWidget);
        await tester.tap(toggleKeyFinder);
        await tester.pumpAndSettle();
        expect(find.byType(MessageActionsBar), findsOneWidget);

        // System back dismisses `_showActions`
        final bool didDismissMsgSelection =
            await tester.binding.handlePopRoute();
        expect(didDismissMsgSelection, isTrue);
        await tester.pumpAndSettle();
        expect(find.byType(MessageActionsBar), findsNothing);

        await tester.pump(const Duration(seconds: 4));
      },
    );

    testWidgets(
      'Level 2 closes open endDrawer and Level 3 closes Nerd Stats HUD & Studio sheet before Level 4 FerrisGame & secondary routes',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const FlmApp(),
          ),
        );
        await tester.pumpAndSettle();

        // Open Level 3: Nerd Stats HUD and Studio sheet
        container.read(nerdStatsEnabledProvider.notifier).state = true;
        container.read(studioProvider.notifier).openArtifact(
              ArtifactRecord(
                id: 'art_1',
                title: 'Preview App',
                kind: ArtifactKind.document,
                versions: <ArtifactVersion>[
                  ArtifactVersion(
                    versionNumber: 1,
                    content: '# Note',
                    createdAt: DateTime.utc(2026, 10, 16),
                  ),
                ],
              ),
            );
        await tester.pumpAndSettle();
        expect(container.read(studioProvider).isOpen, isTrue);
        expect(container.read(nerdStatsEnabledProvider), isTrue);

        // Open Level 2: endDrawer
        final ScaffoldState chatScaffold = tester.state<ScaffoldState>(
          find.descendant(
            of: find.byType(ChatScreen),
            matching: find.byType(Scaffold),
          ),
        );
        chatScaffold.openEndDrawer();
        await tester.pumpAndSettle();
        expect(chatScaffold.isEndDrawerOpen, isTrue);
        expect(find.byType(ChatRightActivityDrawer), findsOneWidget);

        // Back #1 closes endDrawer (Level 2)
        expect(await tester.binding.handlePopRoute(), isTrue);
        await tester.pumpAndSettle();
        expect(chatScaffold.isEndDrawerOpen, isFalse);
        expect(find.byType(ChatRightActivityDrawer), findsNothing);
        expect(container.read(studioProvider).isOpen, isTrue);

        // Back #2 closes Studio sheet (Level 3)
        expect(await tester.binding.handlePopRoute(), isTrue);
        await tester.pumpAndSettle();
        expect(container.read(studioProvider).isOpen, isFalse);
        expect(container.read(nerdStatsEnabledProvider), isTrue);

        // Back #3 closes Nerd Stats panel (Level 3)
        expect(await tester.binding.handlePopRoute(), isTrue);
        await tester.pumpAndSettle();
        expect(container.read(nerdStatsEnabledProvider), isFalse);
        expect(
            find.byKey(const Key(NerdStatsConstants.hudCardKey)), findsNothing);

        // Open Level 4: FerrisGame overlay, then close via Back
        container.read(ferrisGameProvider.notifier).openFullScreenGame();
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 400));
        expect(container.read(ferrisGameProvider).isOverlayOpen, isTrue);

        expect(await tester.binding.handlePopRoute(), isTrue);
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 400));
        expect(container.read(ferrisGameProvider).isOverlayOpen, isFalse);

        // Open Level 4: Settings & Models routes, then pop back to Chat
        container.read(routerProvider.notifier).openSettings();
        await tester.pumpAndSettle();
        expect(container.read(routerProvider).currentRoute, AppRoute.settings);

        container.read(routerProvider.notifier).openModels();
        await tester.pumpAndSettle();
        expect(container.read(routerProvider).currentRoute, AppRoute.models);

        // Modal dialog over Models pops first
        final BuildContext scaffoldCtx =
            tester.element(find.byType(AdaptiveScaffold));
        unawaited(
          showDialog<void>(
            context: scaffoldCtx,
            builder: (_) => const AlertDialog(title: Text('Benchmark Modal')),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.text('Benchmark Modal'), findsOneWidget);

        expect(await tester.binding.handlePopRoute(), isTrue);
        await tester.pumpAndSettle();
        expect(find.text('Benchmark Modal'), findsNothing);
        expect(container.read(routerProvider).currentRoute, AppRoute.models);

        // Next back pops Models -> Settings
        expect(await tester.binding.handlePopRoute(), isTrue);
        await tester.pumpAndSettle();
        expect(container.read(routerProvider).currentRoute, AppRoute.settings);

        // Next back pops Settings -> Chat
        expect(await tester.binding.handlePopRoute(), isTrue);
        await tester.pumpAndSettle();
        expect(container.read(routerProvider).currentRoute, AppRoute.chat);

        // Next back at root Chat allows system app exit (returns false)
        expect(await tester.binding.handlePopRoute(), isFalse);

        await tester.pump(const Duration(seconds: 4));
      },
    );
  });
}

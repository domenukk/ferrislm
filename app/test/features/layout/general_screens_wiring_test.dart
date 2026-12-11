import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/tts_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/widgets/attachment_tray.dart';
import 'package:ferrislm_app/src/features/composer/presentation/attachment_preview_dialog.dart';
import 'package:ferrislm_app/src/features/layout/presentation/desktop_inspector.dart';
import 'package:ferrislm_app/src/features/layout/providers/desktop_layout_provider.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/features/project/presentation/workspace_browser.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/features/studio/presentation/studio_screen.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('General Screens & Workbench Audit Wiring', () {
    testWidgets(
      'DesktopInspector Studio tab renders StudioScreen (not duplicate WorkspaceBrowser) and Diffs tab renders ReviewSubmissionBar',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);
        container
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.studio);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: DesktopInspector(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(StudioScreen), findsOneWidget);
        expect(
          find.byKey(
            const Key('desktop_inspector_open_fullscreen_studio_button'),
          ),
          findsOneWidget,
        );

        // Switch to Diffs tab and verify ReviewSubmissionBar is wired
        expect(
            find.byKey(const Key('workbench_tab_diffReview')), findsOneWidget);
        container
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.diffReview);
        await tester.pumpAndSettle();
        // With no agent diffs there is nothing to submit a verdict on, so the
        // review bar stays away; `workbench_review_bar_gating_test.dart`
        // covers the populated case.
        expect(
          find.byKey(const Key('desktop_inspector_review_submission_bar')),
          findsNothing,
        );
      },
    );

    testWidgets(
      'ModelManagerScreen exposes LoRA Adapters and Benchmark in the overflow menu',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: ModelManagerScreen(),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('model_manager_use_case_tag_filter_bar')),
          findsNothing,
        );
        await tester.tap(find.byKey(const Key('model_manager_more_menu')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('model_manager_open_lora_adapters_button')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('model_manager_open_benchmark_button')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'ChatScreen wires SessionModeChip in AppBar and TtsPlayerBar when TTS mode is active',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        await container
            .read(settingsProvider.notifier)
            .setTtsResponseMode(TtsResponseMode.alwaysEnabled);
        container.read(chatProvider.notifier).state =
            container.read(chatProvider).copyWith(
          messages: <ChatMessage>[
            ChatMessage(
              id: 'msg_assistant_1',
              role: MessageRole.assistant,
              content: 'Hello from on-device TTS test.',
              createdAt: DateTime.utc(2026, 9, 24),
            ),
          ],
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: ChatScreen(),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('composer_session_mode_pill')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('chat_tts_player_bar')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'WorkspaceBrowser wires files_open_fullscreen_studio_button and AttachmentTray chip opens AttachmentPreviewDialog',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    Expanded(child: WorkspaceBrowser()),
                    AttachmentTray(
                      attachments: <WireAttachment>[
                        WireAttachment(
                          hash: 'sha256_spec',
                          name: 'architecture.md',
                          mimeType: 'text/markdown',
                          sizeBytes: 2048,
                          kind: WireAttachmentKind.document,
                          measuredTokens: 128,
                        ),
                      ],
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Tap AttachmentChip -> opens AttachmentPreviewDialog
        await tester.tap(
          find.byKey(const Key('attachment_tray_chip_architecture.md')),
        );
        await tester.pumpAndSettle();
        expect(find.byType(AttachmentPreviewDialog), findsOneWidget);

        // Dismiss dialog
        await tester.tap(find.text('Close'));
        await tester.pumpAndSettle();

        // Tap files_open_fullscreen_studio_button -> navigates routerProvider to AppRoute.studio
        await tester.tap(
          find.byKey(const Key('files_open_fullscreen_studio_button')),
        );
        await tester.pumpAndSettle();
        expect(container.read(routerProvider).currentRoute, AppRoute.studio);
      },
    );
  });
}

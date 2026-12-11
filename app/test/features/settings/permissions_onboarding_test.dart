import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_view.dart';
import 'package:ferrislm_app/src/features/model/presentation/onboarding_wizard_modal.dart';
import 'package:ferrislm_app/src/features/settings/models/builtin_tool_name.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/permissions_onboarding_panel.dart';
import 'package:ferrislm_app/src/features/settings/providers/agent_config_provider.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Permissions & Sandbox Onboarding (PermissionsOnboardingPanel & Sheet)',
      () {
    testWidgets(
      'PermissionsOnboardingPanel switches between Strict Read-Only, Recommended Balanced, and Full Developer postures and configures sandbox roots + shell allowlists',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 1080);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: PermissionsOnboardingPanel(),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Posture summary banner & posture selector are rendered
        expect(
          find.byKey(const Key('onboarding_permission_posture_summary_banner')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('onboarding_permission_posture_selector')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('onboarding_perm_camera_media_tile')),
          findsOneWidget,
        );
        await tester.tap(
          find.byKey(const Key('onboarding_perm_camera_media_button')),
        );
        await tester.pumpAndSettle();

        // 2. Tap Strict Read-Only posture chip
        await tester.tap(
          find.byKey(const Key('onboarding_posture_strictReadOnly')),
        );
        await tester.pumpAndSettle();

        expect(
          PermissionOnboardingPosture.resolve(
            container.read(settingsProvider),
            container.read(agentConfigProvider).config,
          ),
          equals(PermissionOnboardingPosture.strictReadOnly),
        );
        expect(
          container.read(settingsProvider).microphonePermissionGranted,
          isFalse,
        );
        expect(
          container.read(settingsProvider).isToolEnabled(BuiltinToolName.shell),
          isFalse,
        );

        // 3. Tap Recommended Balanced posture chip
        await tester.tap(
          find.byKey(const Key('onboarding_posture_recommendedBalanced')),
        );
        await tester.pumpAndSettle();

        expect(
          PermissionOnboardingPosture.resolve(
            container.read(settingsProvider),
            container.read(agentConfigProvider).config,
          ),
          equals(PermissionOnboardingPosture.recommendedBalanced),
        );
        expect(
          container.read(settingsProvider).microphonePermissionGranted,
          isTrue,
        );
        expect(
          container.read(settingsProvider).backgroundServicePermissionGranted,
          isTrue,
        );
        expect(
          container
              .read(settingsProvider)
              .isToolEnabled(BuiltinToolName.fileWrite),
          isTrue,
        );
        expect(
          container.read(settingsProvider).pythonToolsSandbox.pythonEnableVfs,
          isTrue,
        );
        expect(
          container
              .read(settingsProvider)
              .pythonToolsSandbox
              .pythonEnableRequests,
          isFalse,
        );
        expect(
          container.read(settingsProvider).shellUseInternalShell,
          isTrue,
        );

        // 4. Tap Full Developer posture chip
        await tester.tap(
          find.byKey(const Key('onboarding_posture_autonomousDeveloper')),
        );
        await tester.pumpAndSettle();

        expect(
          PermissionOnboardingPosture.resolve(
            container.read(settingsProvider),
            container.read(agentConfigProvider).config,
          ),
          equals(PermissionOnboardingPosture.autonomousDeveloper),
        );
        expect(
          container
              .read(settingsProvider)
              .pythonToolsSandbox
              .pythonEnableRequests,
          isTrue,
        );
        expect(
          container.read(settingsProvider).allowAgentConfigEdit,
          isTrue,
        );

        // 5. One-click quick-add workspace sandbox directory & shell command pattern
        final Finder quickDirChip =
            find.byKey(const Key('onboarding_quick_dir_./workspace'));
        await tester.ensureVisible(quickDirChip);
        await tester.pumpAndSettle();
        await tester.tap(quickDirChip);
        await tester.pumpAndSettle();

        expect(
          container
              .read(agentConfigProvider)
              .config
              .allowlistDirectories
              .contains('./workspace'),
          isTrue,
        );

        expect(
          find.byKey(const Key('onboarding_quick_cmd_git status')),
          findsNothing,
        );
        final Finder quickCmdChip =
            find.byKey(const Key('onboarding_quick_cmd_pytest'));
        await tester.ensureVisible(quickCmdChip);
        await tester.pumpAndSettle();
        await tester.tap(quickCmdChip);
        await tester.pumpAndSettle();

        expect(
          container
              .read(agentConfigProvider)
              .config
              .shellCommandPatterns
              .contains('pytest'),
          isTrue,
        );
      },
    );

    testWidgets(
      'EmptyChatView stays uncluttered while OnboardingWizardModal opens PermissionsOnboardingSheet and completes onboarding',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            backendCapsProvider.overrideWith(
              (ref) => Future<BackendCaps>.value(
                const BackendCaps(
                  supportsReasoning: true,
                  supportsTools: true,
                  maxContextLength: 4096,
                  executionPath: ExecutionPath.gpuVulkan,
                ),
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: EmptyChatView()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('empty_chat_permissions_onboarding_button')),
          findsNothing,
          reason:
              'EmptyChatView stays uncluttered without extra permissions pills',
        );

        // Verify OnboardingWizardModal surfaces onboarding_modal_configure_permissions_button and completes onboarding
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: OnboardingWizardModal(
                  onComplete: (pathway, value) {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder openPermsBtn = find.byKey(
          const Key('onboarding_modal_configure_permissions_button'),
        );
        expect(openPermsBtn, findsOneWidget);
        await tester.tap(openPermsBtn);
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('permissions_onboarding_sheet')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('onboarding_permissions_card')),
          findsOneWidget,
        );

        // Complete permissions onboarding from sheet
        await tester.tap(
          find.byKey(const Key('permissions_onboarding_complete_button')),
        );
        await tester.pumpAndSettle();

        expect(container.read(settingsProvider).hasCompletedOnboarding, isTrue);
      },
    );

    testWidgets(
      'PermissionOnboardingPosture.resolve returns custom when allowLanAccess is toggled true on recommendedBalanced and posture chips fit on 1 row on 390px phone',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  padding: EdgeInsets.all(12),
                  child: PermissionsOnboardingPanel(),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(
          find.byKey(const Key('onboarding_posture_recommendedBalanced')),
        );
        await tester.pumpAndSettle();

        expect(
          PermissionOnboardingPosture.resolve(
            container.read(settingsProvider),
            container.read(agentConfigProvider).config,
          ),
          equals(PermissionOnboardingPosture.recommendedBalanced),
        );

        final double strictY = tester
            .getCenter(
                find.byKey(const Key('onboarding_posture_strictReadOnly')))
            .dy;
        final double recY = tester
            .getCenter(
              find.byKey(const Key('onboarding_posture_recommendedBalanced')),
            )
            .dy;
        final double devY = tester
            .getCenter(
              find.byKey(const Key('onboarding_posture_autonomousDeveloper')),
            )
            .dy;
        expect(strictY, equals(recY));
        expect(recY, equals(devY));

        container.read(agentConfigProvider.notifier).toggleLanAccess(true);
        await tester.pumpAndSettle();

        expect(
          PermissionOnboardingPosture.resolve(
            container.read(settingsProvider),
            container.read(agentConfigProvider).config,
          ),
          equals(PermissionOnboardingPosture.custom),
        );
      },
    );
  });
}

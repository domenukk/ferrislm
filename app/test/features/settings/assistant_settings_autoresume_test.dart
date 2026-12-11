import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/features/settings/data/autoresume_policy.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/pages/assistant_settings_page.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/autoresume_policy_card.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';

import 'recording_config_gateway.dart';

void main() {
  late RecordingConfigGateway gateway;
  late KeystoreSecureTokenStorage tokens;

  setUp(() {
    gateway = RecordingConfigGateway(current: baseConfigDto);
    tokens = KeystoreSecureTokenStorage(forceVolatileTestMode: true);
  });

  tearDown(() async {
    await gateway.external.close();
  });

  ConfigProjectionNotifier buildNotifier() =>
      ConfigProjectionNotifier(gateway: gateway, secureTokenStorage: tokens);

  Future<ConfigProjectionNotifier> pumpAssistantSettings(
    WidgetTester tester, {
    String initialPolicyWire = 'resume_prompt',
  }) async {
    tester.view.physicalSize = const Size(1280, 2400);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    gateway = RecordingConfigGateway(
      current: copyDto(baseConfigDto, autoresumePolicy: initialPolicyWire),
    );
    final notifier = buildNotifier();
    await notifier.initialLoad;

    final container = ProviderContainer(
      overrides: <Override>[settingsProvider.overrideWith((ref) => notifier)],
    );
    addTearDown(container.dispose);

    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: const MaterialApp(home: Scaffold(body: AssistantSettingsPage())),
      ),
    );
    await tester.pumpAndSettle();
    return notifier;
  }

  group('AssistantSettingsPage › AutoresumePolicyCard (one home)', () {
    testWidgets(
      'renders all 4 policy radio options with title and descriptions',
      (tester) async {
        await pumpAssistantSettings(tester);

        expect(
          find.byKey(const Key('settings_autoresume_card')),
          findsOneWidget,
        );
        expect(find.text('Autoresume'), findsOneWidget);

        for (final policy in AutoresumePolicy.values) {
          final tileFinder = find.byKey(AutoresumePolicyCard.tileKey(policy));
          expect(tileFinder, findsOneWidget);
          expect(find.text(policy.displayName), findsOneWidget);
          expect(find.text(policy.description), findsOneWidget);
        }

        final resumePromptTile = tester.widget<RadioListTile<AutoresumePolicy>>(
          find.byKey(
            AutoresumePolicyCard.tileKey(AutoresumePolicy.resumePrompt),
          ),
        );
        expect(resumePromptTile.value, AutoresumePolicy.resumePrompt);
        expect(resumePromptTile.groupValue, AutoresumePolicy.resumePrompt);
      },
    );

    testWidgets(
      'tapping Continue output sends AutoresumePatch and updates projection',
      (tester) async {
        final notifier = await pumpAssistantSettings(tester);

        final continueOutputKey = AutoresumePolicyCard.tileKey(
          AutoresumePolicy.continueOutput,
        );
        await tester.tap(find.byKey(continueOutputKey));
        await tester.pumpAndSettle();

        expect(
          notifier.state.autoresumePolicy,
          AutoresumePolicy.continueOutput,
        );
        expect(
          gateway.applied.whereType<AutoresumePatch>().last.policy,
          AutoresumePolicy.continueOutput,
        );

        final continueTile = tester.widget<RadioListTile<AutoresumePolicy>>(
          find.byKey(continueOutputKey),
        );
        expect(continueTile.groupValue, AutoresumePolicy.continueOutput);
      },
    );

    testWidgets('tapping Off sends AutoresumePatch and updates projection', (
      tester,
    ) async {
      final notifier = await pumpAssistantSettings(tester);

      final offKey = AutoresumePolicyCard.tileKey(AutoresumePolicy.off);
      await tester.tap(find.byKey(offKey));
      await tester.pumpAndSettle();

      expect(notifier.state.autoresumePolicy, AutoresumePolicy.off);
      expect(
        gateway.applied.whereType<AutoresumePatch>().last.policy,
        AutoresumePolicy.off,
      );

      final offTile = tester.widget<RadioListTile<AutoresumePolicy>>(
        find.byKey(offKey),
      );
      expect(offTile.groupValue, AutoresumePolicy.off);
    });

    testWidgets(
      'tapping Restore view sends AutoresumePatch and updates projection',
      (tester) async {
        final notifier = await pumpAssistantSettings(tester);

        final restoreViewKey = AutoresumePolicyCard.tileKey(
          AutoresumePolicy.restoreView,
        );
        await tester.tap(find.byKey(restoreViewKey));
        await tester.pumpAndSettle();

        expect(notifier.state.autoresumePolicy, AutoresumePolicy.restoreView);
        expect(
          gateway.applied.whereType<AutoresumePatch>().last.policy,
          AutoresumePolicy.restoreView,
        );

        final restoreViewTile = tester.widget<RadioListTile<AutoresumePolicy>>(
          find.byKey(restoreViewKey),
        );
        expect(restoreViewTile.groupValue, AutoresumePolicy.restoreView);
      },
    );
  });
}

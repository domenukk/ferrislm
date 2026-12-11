import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/chat_screen_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/known_hub_aliases_generated.dart';
import 'package:ferrislm_app/src/core/services/remote_endpoint_probe.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/model/presentation/onboarding_wizard_modal.dart';

void main() {
  group('OnboardingWizardModal official models pathway', () {
    testWidgets('lists every generated hub alias and none else', (
      tester,
    ) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: OnboardingWizardModal(
                onComplete: (OnboardingPathway pathway, String value) {},
              ),
            ),
          ),
        ),
      );

      for (final KnownHubAlias alias in KnownHubAliases.all) {
        expect(
          find.byKey(Key('onboarding_official_model_${alias.widgetKeySuffix}')),
          findsOneWidget,
        );
        final String displayRepoName = alias.repoName
            .replaceAll(RegExp(r'-MLX-[48]bit$', caseSensitive: false), '')
            .replaceAll(RegExp(r'-preview$', caseSensitive: false), '');
        expect(find.text(displayRepoName), findsOneWidget);
      }
      expect(find.byType(RadioListTile), findsNothing);
      for (final slot in <String>[
        'tiny',
        'small',
        'medium',
        'large',
        'xlarge',
        'small_cloud',
        'large_cloud',
      ]) {
        expect(find.byKey(Key('onboarding_tier_slot_$slot')), findsOneWidget);
      }

      // Medium tier (edge0-8b) must appear above XLarge tier (edge0-35b).
      final double y8b = tester
          .getTopLeft(
            find.byKey(const Key('onboarding_official_model_edge0_8b')),
          )
          .dy;
      final double y35b = tester
          .getTopLeft(
            find.byKey(const Key('onboarding_official_model_edge0_35b')),
          )
          .dy;
      expect(y8b, lessThan(y35b));

      // Honest RemoteEndpointProbe checks real HTTP status instead of Uri.tryParse-only fake success.
      addTearDown(() => RemoteEndpointProbe.debugHttpProbeOverride = null);
      RemoteEndpointProbe.debugHttpProbeOverride =
          (_, __, ___) async => const EndpointProbeOutcome(
                reachable: false,
                errorMessage: 'Connection refused',
              );
      expect(
        await RemoteEndpointProbe.probeRemoteModelEndpoint(
          'http://127.0.0.1:59999/v1',
          '',
        ),
        isFalse,
      );
      RemoteEndpointProbe.debugHttpProbeOverride =
          (_, __, ___) async => const EndpointProbeOutcome(
                reachable: true,
                statusCode: 200,
                latencyMs: 12,
              );
      expect(
        await RemoteEndpointProbe.probeRemoteModelEndpoint(
          'http://127.0.0.1:8080/v1',
          'tok_ok',
        ),
        isTrue,
      );

      // Verify singular/plural subtitle formatting.
      expect(
        ChatScreenConstants.messagesSubtitle(1, 33, isNarrow: false),
        equals('1 message · 33 tokens'),
      );
      expect(
        ChatScreenConstants.messagesSubtitle(1, 33, isNarrow: true),
        equals('1 msg · 33 tok'),
      );
      expect(
        ChatScreenConstants.messagesSubtitle(2, 33, isNarrow: false),
        equals('2 messages · 33 tokens'),
      );
    });

    testWidgets(
        'requires downloading an official model before it can be selected or Start Chatting can complete',
        (tester) async {
      String? chosen;
      final List<String> downloaded = <String>[];
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: OnboardingWizardModal(
                onDownloadModel: downloaded.add,
                onComplete: (OnboardingPathway pathway, String value) {
                  chosen = value;
                },
              ),
            ),
          ),
        ),
      );

      // Before downloading, Start Chatting must be disabled and cannot complete.
      final startButton = find.text(
        StringConstants.onboardingStartChattingButton,
      );
      await tester.ensureVisible(startButton);
      await tester.pumpAndSettle();
      await tester.tap(startButton);
      await tester.pump();
      expect(
        chosen,
        isNull,
        reason: 'Cannot finish onboarding before downloading a model',
      );

      // Download the default first-party edge0-8b model first.
      final downloadDefaultBtn = find.byKey(
        const Key('onboarding_download_edge0_8b'),
      );
      await tester.ensureVisible(downloadDefaultBtn);
      await tester.pumpAndSettle();
      await tester.tap(downloadDefaultBtn);
      await tester.pumpAndSettle();

      expect(downloaded, equals(<String>['edge0-8b']));

      await tester.ensureVisible(startButton);
      await tester.pumpAndSettle();
      await tester.tap(startButton);
      await tester.pump();

      expect(chosen, equals('edge0-8b'));
    });

    testWidgets(
        'cannot select another official model radio until that model is downloaded',
        (tester) async {
      final KnownHubAlias target = KnownHubAliases.all.last;
      String? chosen;
      final List<String> downloaded = <String>[];
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: OnboardingWizardModal(
                onDownloadModel: downloaded.add,
                onComplete: (OnboardingPathway pathway, String value) {
                  chosen = value;
                },
              ),
            ),
          ),
        ),
      );

      // Tapping an un-downloaded radio tile must not select it or allow completion.
      final radioFinder = find.byKey(
        Key('onboarding_official_model_${target.widgetKeySuffix}'),
      );
      await tester.ensureVisible(radioFinder);
      await tester.pumpAndSettle();
      await tester.tap(radioFinder);
      await tester.pump();

      final startButton = find.text(
        StringConstants.onboardingStartChattingButton,
      );
      await tester.ensureVisible(startButton);
      await tester.pumpAndSettle();
      await tester.tap(startButton);
      await tester.pump();
      expect(chosen, isNull);

      // Now download the target model via its download button.
      final downloadTargetBtn = find.byKey(
        Key('onboarding_download_${target.widgetKeySuffix}'),
      );
      await tester.ensureVisible(downloadTargetBtn);
      await tester.pumpAndSettle();
      await tester.tap(downloadTargetBtn);
      await tester.pumpAndSettle();

      expect(downloaded, contains(target.alias));

      await tester.ensureVisible(startButton);
      await tester.pumpAndSettle();
      await tester.tap(startButton);
      await tester.pump();

      expect(chosen, equals(target.alias));
    });

    testWidgets(
        'syncs downloaded local models and configured cloud presets into ActiveTierRoster',
        (tester) async {
      final ProviderContainer container = ProviderContainer();
      addTearDown(container.dispose);

      String? chosen;
      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: OnboardingWizardModal(
                  onConfiguredTierModels: (readyLocals, cloudEntries) {
                    container
                        .read(unifiedTierCatalogueProvider.notifier)
                        .syncOnboardingTierSelections(
                          readyLocalModelIds: readyLocals,
                          configuredCloudModels: cloudEntries,
                        );
                  },
                  onComplete: (OnboardingPathway pathway, String value) {
                    chosen = value;
                  },
                ),
              ),
            ),
          ),
        ),
      );

      // Download XLarge (edge0-35b) and Medium (edge0-8b), plus configure Cloud S.
      final downloadXLargeBtn = find.byKey(
        const Key('onboarding_download_edge0_35b'),
      );
      await tester.ensureVisible(downloadXLargeBtn);
      await tester.tap(downloadXLargeBtn);
      await tester.pumpAndSettle();

      final downloadMediumBtn = find.byKey(
        const Key('onboarding_download_edge0_8b'),
      );
      await tester.ensureVisible(downloadMediumBtn);
      await tester.tap(downloadMediumBtn);
      await tester.pumpAndSettle();

      // Before expanding, Cloud S shows its default bestFor summary.
      expect(
        find.text(ModelTierSlotOption.smallCloud.bestFor),
        findsWidgets,
      );

      // Expand Cloud S and save an API key.
      final cloudSmallRow = find.byKey(
        const Key('onboarding_cloud_tier_small_cloud'),
      );
      await tester.ensureVisible(cloudSmallRow);
      await tester.tap(cloudSmallRow);
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('onboarding_cloud_preset_small_cloud_google')),
        findsOneWidget,
      );
      final modelIdField = find.byKey(
        const Key('onboarding_cloud_model_id_small_cloud'),
      );
      expect(modelIdField, findsOneWidget);

      final apiKeyField = find.byKey(
        const Key('onboarding_cloud_api_key_small_cloud'),
      );
      expect(apiKeyField, findsOneWidget);
      await tester.enterText(apiKeyField, 'env:GEMINI_API_KEY');
      await tester.pump();
      final saveButton = find.byKey(
        const Key('onboarding_cloud_save_small_cloud'),
      );
      await tester.ensureVisible(saveButton);
      await tester.pumpAndSettle();

      // Saving without an explicit model ID must show a visible validation error (never a silent no-op)
      // and must NOT fabricate a default cloud model.
      await tester.tap(saveButton);
      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('onboarding_cloud_error_small_cloud')),
        findsOneWidget,
      );
      expect(
        container
            .read(unifiedTierCatalogueProvider)
            .activeTierRoster[ModelTierSlotOption.smallCloud],
        isNull,
      );

      // Supplying an explicit model ID registers via addRemoteCatalogueModel and clears the error.
      await tester.enterText(modelIdField, 'custom-gemini-model');
      await tester.pump();
      await tester.tap(saveButton);
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('onboarding_cloud_error_small_cloud')),
        findsNothing,
      );
      final tierState = container.read(unifiedTierCatalogueProvider);
      expect(
        tierState.cloudCatalogueModels
            .containsKey('cloud:google/custom-gemini-model'),
        isTrue,
      );
      expect(
        tierState.activeTierRoster[ModelTierSlotOption.xlarge],
        equals('edge0-35b'),
      );
      expect(
        tierState.activeTierRoster[ModelTierSlotOption.medium],
        equals('edge0-8b'),
      );
      expect(
        tierState.activeTierRoster[ModelTierSlotOption.smallCloud],
        equals('cloud:google/custom-gemini-model'),
      );

      final startButton = find.text(
        StringConstants.onboardingStartChattingButton,
      );
      await tester.ensureVisible(startButton);
      await tester.tap(startButton);
      await tester.pump();
      expect(chosen, equals('edge0-8b'));
    });

    testWidgets(
        'fits pathway chips on a single row on 390px phone and preserves downloading official model across rebuilds',
        (tester) async {
      tester.view.physicalSize = const Size(390, 844);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      final Set<String> downloading = <String>{};
      final Set<String> ready = <String>{'edge0-35b'};
      await tester.pumpWidget(
        StatefulBuilder(
          builder: (context, setModalState) => MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: OnboardingWizardModal(
                  isModelDownloaded: ready.contains,
                  isModelDownloading: downloading.contains,
                  onDownloadModel: (id) {
                    setModalState(() {
                      downloading.add(id);
                    });
                  },
                  onComplete: (_, __) {},
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Pathway chips must all sit on the same vertical row on a 390px phone.
      final List<double> chipYs = OnboardingPathway.values
          .map((p) => tester.getCenter(find.text(p.shortLabel)).dy)
          .toList();
      for (final double y in chipYs) {
        expect((y - chipYs.first).abs(), lessThan(4.0));
      }

      // Start downloading edge0-8b while edge0-35b is already ready; rebuild must not overwrite selection.
      final downloadMediumBtn = find.byKey(
        const Key('onboarding_download_edge0_8b'),
      );
      await tester.ensureVisible(downloadMediumBtn);
      await tester.tap(downloadMediumBtn);
      await tester.pump();
      expect(downloading, contains('edge0-8b'));
    });
  });
}

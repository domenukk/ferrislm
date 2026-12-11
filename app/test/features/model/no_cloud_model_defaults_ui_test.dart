import 'package:ferrislm_app/src/core/constants/embedded_server_constants.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_protocol.dart';
import 'package:ferrislm_app/src/features/composer/presentation/widgets/turn_schedule_trace_badge.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_routing_override_provider.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/settings/presentation/backend_picker.dart';
import 'package:ferrislm_app/src/rust/api/catalogue.dart'
    show TurnCloudPolicy, TurnRoutingSmartSchedule;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Zero Cloud Model Defaults across Dart UI & Providers', () {
    test(
        'CloudProviderPresetOption fallbackDisplayName, flmServe HTTP endpoint, mistral keyHint, and SubagentRoleOption local defaults',
        () {
      expect(
        CloudProviderPresetOption.google.fallbackDisplayName('', ''),
        equals('generativelanguage.googleapis.com'),
      );
      expect(
        CloudProviderPresetOption.openai.fallbackDisplayName(
          'https://api.openai.com/v1',
          'user-supplied-model',
        ),
        equals('api.openai.com/user-supplied-model'),
      );
      expect(
        CloudProviderPresetOption.custom.fallbackDisplayName('', 'my-model'),
        equals('my-model'),
      );
      expect(
        CloudProviderPresetOption.custom.defaultEndpointUrl,
        isEmpty,
      );
      expect(
        CloudProviderPresetOption.google.backendPickerEndpoint,
        equals('https://generativelanguage.googleapis.com/v1beta'),
      );
      expect(
        CloudProviderPresetOption.flmServe.backendPickerEndpoint,
        equals('http://127.0.0.1:8080'),
      );
      expect(
        CloudProviderPresetOption.mistral.keyHint,
        isNot(equals(CloudProviderPresetOption.mistral.defaultApiKeyRef)),
      );
      expect(
        SubagentRoleOption.defaultTierMatrix['verifier'],
        equals(ModelTierSlotOption.small),
      );
      expect(
        SubagentRoleOption.defaultTierMatrix['reviewer'],
        equals(ModelTierSlotOption.large),
      );
      for (final ModelTierSlotOption tier
          in SubagentRoleOption.defaultTierMatrix.values) {
        expect(tier.isCloud, isFalse);
      }
      expect(EmbeddedServerConstants.defaultModelId, equals('<model-id>'));
    });

    test(
        'UnifiedTierCatalogueNotifier fails loudly on FFI errors, preserves smallCloud when assignActiveTier is null, and omits fake context windows',
        () async {
      final failingNotifier = UnifiedTierCatalogueNotifier(
        probeRemoteEndpointFfi: ({
          required String preset,
          required String endpointUrl,
          required String remoteModelId,
          String? apiKey,
          String? customDisplayName,
        }) async {
          throw StateError('401 Unauthorized from upstream provider');
        },
        registerRemoteModelFfi: (_) async {
          throw StateError('FFI registration rejected');
        },
      );

      await expectLater(
        () => failingNotifier.probeRemoteModelEndpoint(
          preset: CloudProviderPresetOption.openai,
          endpointUrl: 'https://api.openai.com/v1',
          remoteModelId: 'explicit-model',
          apiKey: 'bad_key',
        ),
        throwsStateError,
      );
      expect(
        failingNotifier.state.lastProbeSummary,
        contains('Probe failed:'),
      );

      await expectLater(
        () => failingNotifier.addRemoteCatalogueModel(
          preset: CloudProviderPresetOption.openai,
          remoteModelId: 'explicit-model',
          endpointUrl: 'https://api.openai.com/v1',
          assignActiveTier: ModelTierSlotOption.smallCloud,
        ),
        throwsStateError,
      );
      expect(failingNotifier.state.cloudCatalogueModels, isEmpty);
      expect(
        failingNotifier.state.activeTierRoster[ModelTierSlotOption.smallCloud],
        isNull,
      );

      final notifier = UnifiedTierCatalogueNotifier();
      await expectLater(
        () => notifier.addRemoteCatalogueModel(
          preset: CloudProviderPresetOption.google,
          remoteModelId: '   ',
          endpointUrl: '',
        ),
        throwsArgumentError,
      );

      await notifier.setActiveTierModel(
        ModelTierSlotOption.smallCloud,
        'cloud:google/existing-small-model',
      );
      final String addedUnassigned = await notifier.addRemoteCatalogueModel(
        preset: CloudProviderPresetOption.anthropic,
        remoteModelId: 'unassigned-cloud-model',
        endpointUrl: 'https://api.anthropic.com/v1',
        assignActiveTier: null,
      );
      expect(addedUnassigned, equals('cloud:anthropic/unassigned-cloud-model'));
      expect(
        notifier.state.activeTierRoster[ModelTierSlotOption.smallCloud],
        equals('cloud:google/existing-small-model'),
      );
      expect(
        notifier.state.modelContextLengths.containsKey(addedUnassigned),
        isFalse,
      );
    });

    testWidgets(
        'AddCloudModelDialog starts empty, blocks submit without model ID, and requires valid http(s) endpointUrl for Custom preset',
        (tester) async {
      final container = ProviderContainer();
      addTearDown(container.dispose);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(
            home: Scaffold(
              body: AddCloudModelDialog(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final modelField = tester.widget<TextField>(
        find.byKey(const Key('add_cloud_model_id_field')),
      );
      expect(modelField.controller?.text, isEmpty);

      expect(
        tester
            .widget<FilledButton>(
              find.byKey(const Key('add_cloud_model_submit_button')),
            )
            .onPressed,
        isNull,
      );
      expect(
        tester
            .widget<TextButton>(
              find.byKey(const Key('add_cloud_model_probe_button')),
            )
            .onPressed,
        isNull,
      );

      await tester.enterText(
        find.byKey(const Key('add_cloud_model_id_field')),
        'explicit-user-model',
      );
      await tester.pump();

      expect(
        tester
            .widget<FilledButton>(
              find.byKey(const Key('add_cloud_model_submit_button')),
            )
            .onPressed,
        isNotNull,
      );

      // Switch preset dropdown to CloudProviderPresetOption.custom -> endpoint clears to ''.
      await tester
          .tap(find.byKey(const Key('add_cloud_model_preset_dropdown')));
      await tester.pumpAndSettle();
      await tester.tap(
        find.text(CloudProviderPresetOption.custom.label).last,
      );
      await tester.pumpAndSettle();

      // With empty endpoint on Custom preset, both Probe and Add Model MUST be disabled.
      expect(
        tester
            .widget<TextButton>(
              find.byKey(const Key('add_cloud_model_probe_button')),
            )
            .onPressed,
        isNull,
      );
      expect(
        tester
            .widget<FilledButton>(
              find.byKey(const Key('add_cloud_model_submit_button')),
            )
            .onPressed,
        isNull,
      );

      // Invalid non-http(s) endpoint must also remain disabled.
      await tester.enterText(
        find.byKey(const Key('add_cloud_model_endpoint_field')),
        'ftp://invalid.example.com/v1',
      );
      await tester.pump();
      expect(
        tester
            .widget<TextButton>(
              find.byKey(const Key('add_cloud_model_probe_button')),
            )
            .onPressed,
        isNull,
      );
      expect(
        tester
            .widget<FilledButton>(
              find.byKey(const Key('add_cloud_model_submit_button')),
            )
            .onPressed,
        isNull,
      );

      // Valid https:// endpoint enables both Probe and Add Model.
      await tester.enterText(
        find.byKey(const Key('add_cloud_model_endpoint_field')),
        'https://custom-gateway.example.com/v1',
      );
      await tester.pump();
      expect(
        tester
            .widget<TextButton>(
              find.byKey(const Key('add_cloud_model_probe_button')),
            )
            .onPressed,
        isNotNull,
      );
      expect(
        tester
            .widget<FilledButton>(
              find.byKey(const Key('add_cloud_model_submit_button')),
            )
            .onPressed,
        isNotNull,
      );
    });

    testWidgets(
        'BackendPicker starts with empty model, forwards onProviderChanged wire slug, and never overwrites user model when clicking presets or typing API key',
        (tester) async {
      String? lastModelCallback;
      String? lastProviderCallback;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: BackendPicker(
                isRemote: true,
                selectedMode: InferenceBackendMode.remoteServer,
                remoteUrl: '',
                bearerToken: '',
                remoteProvider: 'gemini',
                onUrlChanged: (_) {},
                onTokenChanged: (_) {},
                onModelChanged: (m) => lastModelCallback = m,
                onProviderChanged: (p) => lastProviderCallback = p,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final modelField = tester.widget<TextField>(
        find.byKey(BackendPicker.remoteModelFieldKey),
      );
      expect(modelField.controller?.text, isEmpty);

      await tester.tap(
        find.byKey(
            BackendPicker.presetChipKey(CloudProviderPresetOption.openai)),
      );
      await tester.pump();
      expect(modelField.controller?.text, isEmpty);
      expect(lastModelCallback, isNull);
      expect(lastProviderCallback, equals('openai'));

      await tester.enterText(
        find.byKey(BackendPicker.remoteModelFieldKey),
        'my-custom-model',
      );
      await tester.pump();
      expect(lastModelCallback, equals('my-custom-model'));

      await tester.enterText(
        find.byKey(BackendPicker.remoteTokenFieldKey),
        'AIzaSyTestKey123456',
      );
      await tester.pump();
      expect(modelField.controller?.text, equals('my-custom-model'));
    });

    test(
        'ComposerRoutingOverrideNotifier and TurnScheduleTraceProvenance never fabricate local or cloud model IDs when unassigned',
        () async {
      debugOverrideParseTurnRoutingDirective = ({
        String? cloudPolicy,
        String? pinModelId,
        String? pinTier,
      }) =>
          const TurnRoutingSmartSchedule(
            cloudPolicy: TurnCloudPolicy.forceCloudWithPreAgent,
          );
      addTearDown(() {
        debugOverrideParseTurnRoutingDirective = null;
      });

      final notifier = ComposerRoutingOverrideNotifier();
      expect(notifier.state.latestTrace?.initialModelId, isEmpty);
      expect(notifier.state.latestTrace?.finalModelId, isEmpty);

      notifier.setPolicy(ComposerRoutingPolicy.auto);
      expect(notifier.state.latestTrace?.initialModelId, isEmpty);
      expect(notifier.state.latestTrace?.finalModelId, isEmpty);

      notifier.setPolicy(ComposerRoutingPolicy.forceCloudWithPreAgent);
      expect(notifier.state.latestTrace?.finalModelId, isEmpty);

      final trace = await notifier.scheduleTurnWithPreAgent(
        userRequest: 'Solve a complex multi-step engineering problem',
        estimatedPromptTokens: 512,
      );
      expect(trace.finalTier, equals('small_cloud'));
      expect(trace.initialModelId, isEmpty);
      expect(trace.finalModelId, isEmpty);

      final parsedJson = TurnScheduleTraceProvenance.fromJson(
        const <String, dynamic>{'final_tier': 'small'},
      );
      expect(parsedJson.initialModelId, isEmpty);
      expect(parsedJson.finalModelId, isEmpty);
    });

    testWidgets(
      'Gate R (Finding 4b & 4c): RemoteBackendProtocol strips cloud:<preset>/ wire prefix and TurnScheduleTraceBadge displays tier/unassigned instead of blank arrow',
      (WidgetTester tester) async {
        final Map<String, dynamic> openaiPayload =
            RemoteBackendProtocol.buildChatCompletionsPayload(
          history: const <RemoteHistoryMessage>[
            RemoteHistoryMessage(
              role: RemoteHistoryRole.user,
              content: 'Hello',
            ),
          ],
          modelOverride: 'cloud:openai/gpt-4.1',
        );
        expect(openaiPayload['model'], equals('gpt-4.1'));

        final Map<String, dynamic> openrouterPayload =
            RemoteBackendProtocol.buildChatCompletionsPayload(
          history: const <RemoteHistoryMessage>[
            RemoteHistoryMessage(
              role: RemoteHistoryRole.user,
              content: 'Hello',
            ),
          ],
          modelOverride: 'cloud:openrouter/anthropic/claude-sonnet-4',
        );
        expect(
          openrouterPayload['model'],
          equals('anthropic/claude-sonnet-4'),
        );

        final ProviderContainer container = ProviderContainer();
        container
            .read(composerRoutingOverrideProvider.notifier)
            .setPolicy(ComposerRoutingPolicy.forceCloudWithPreAgent);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: TurnScheduleTraceBadge(),
              ),
            ),
          ),
        );
        await tester.pump();

        final Tooltip tooltip = tester.widget<Tooltip>(find.byType(Tooltip));
        expect(
          tooltip.message,
          equals('TurnScheduleTrace: tiny → small_cloud (thinking: normal)'),
        );
        expect(tooltip.message, isNot(contains(' -> ')));
        await tester.pumpWidget(const SizedBox.shrink());
        container.dispose();
        await tester.pumpAndSettle();
      },
    );

    test(
      'Gate R (Round-2 Area 4): normalizeWireModelId returns null for trailing-slash cloud:openai/ and strips leading slash in cloud:/gpt-4.1',
      () {
        expect(RemoteBackendProtocol.normalizeWireModelId('cloud:openai/'),
            isNull);
        expect(
          RemoteBackendProtocol.normalizeWireModelId('cloud:openai/   '),
          isNull,
        );
        expect(RemoteBackendProtocol.normalizeWireModelId('cloud:'), isNull);
        expect(RemoteBackendProtocol.normalizeWireModelId('cloud:/'), isNull);
        expect(
          RemoteBackendProtocol.normalizeWireModelId('cloud:/gpt-4.1'),
          equals('gpt-4.1'),
        );
        expect(
          RemoteBackendProtocol.normalizeWireModelId('cloud:openai/gpt-4.1'),
          equals('gpt-4.1'),
        );
      },
    );
  });
}

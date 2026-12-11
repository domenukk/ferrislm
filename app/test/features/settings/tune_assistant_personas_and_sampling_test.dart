import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/assistant_settings_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/presentation/tune_assistant_sheet.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

import '../../helpers/mock_backend_service.dart';

class _FixedModelManagerNotifier extends ModelManagerNotifier {
  _FixedModelManagerNotifier(super.service, ModelManagerState initial) {
    state = initial;
  }

  @override
  Future<void> refreshCatalogue() async {}
}

const ModelItem _testActiveModel = ModelItem(
  id: 'Qwen/Qwen3.5-9B',
  name: 'Qwen3.5-9B',
  description: 'Test local model',
  sizeBytes: 5000000000,
  status: ModelStatus.ready,
  capabilities: ModelModalityCapabilities(
    supportsVision: false,
    supportsAudio: false,
    supportsTools: true,
    supportsThinking: true,
  ),
);

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('TuneAssistantTomlCodec unit tests', () {
    test(
        'upserts, parses, exports, and deletes custom [agents.<slug>] profiles',
        () {
      const CustomPersonaProfile reviewer = CustomPersonaProfile(
        slug: 'security_reviewer',
        name: 'Security Reviewer',
        description: 'Audits patches for memory safety',
        systemPrompt: 'Check bounds.\nVerify invariants.',
        temperature: 0.25,
        topP: 0.85,
      );

      final String toml = TuneAssistantTomlCodec.upsertCustomPersona(
        'schema_version = 1\n\n[sampling]\ntemperature = 0.70\n',
        reviewer,
      );
      expect(toml, contains('[agents.security_reviewer]'));
      expect(toml, contains('name = "Security Reviewer"'));
      expect(toml, contains('temperature = 0.25'));

      final List<CustomPersonaProfile> parsed =
          TuneAssistantTomlCodec.parseCustomPersonas(toml);
      expect(parsed, hasLength(1));
      expect(parsed.single, equals(reviewer));

      final String exported = TuneAssistantTomlCodec.exportPersonasToml(parsed);
      final PersonaImportResult reimported =
          TuneAssistantTomlCodec.parseImportedPersonas(exported);
      expect(reimported, isA<PersonaImportSuccess>());
      expect(
        (reimported as PersonaImportSuccess).profiles.single,
        equals(reviewer),
      );

      final String deleted = TuneAssistantTomlCodec.deleteCustomPersona(
        toml,
        'security_reviewer',
      );
      expect(deleted, isNot(contains('[agents.security_reviewer]')));
      expect(deleted, contains('[sampling]'));
    });

    test('imports JSON personas and rejects invalid inputs with clear errors',
        () {
      final PersonaImportResult jsonRes =
          TuneAssistantTomlCodec.parseImportedPersonas(
        jsonEncode(<String, Object?>{
          'name': 'Rust Mentor',
          'description': 'Explains lifetimes clearly',
          'system_prompt': 'Be concise and idiomatic.',
          'temperature': 0.4,
          'top_p': 0.9,
        }),
      );
      expect(jsonRes, isA<PersonaImportSuccess>());
      final CustomPersonaProfile profile =
          (jsonRes as PersonaImportSuccess).profiles.single;
      expect(profile.slug, equals('rust_mentor'));
      expect(profile.name, equals('Rust Mentor'));
      expect(profile.temperature, equals(0.4));

      final PersonaImportResult badRange =
          TuneAssistantTomlCodec.parseImportedPersonas(
        '[agents.bad]\nname = "Bad"\ntemperature = 5.0\n',
      );
      expect(badRange, isA<PersonaImportFailure>());

      final PersonaImportResult emptyRes =
          TuneAssistantTomlCodec.parseImportedPersonas('   ');
      expect(emptyRes, isA<PersonaImportFailure>());
    });

    test(
      'reads, upserts, and removes [sampling.per_model."<modelId>"] cleanly',
      () {
        const String modelId = 'Qwen/Qwen3.5-9B';
        final String withTemp = TuneAssistantTomlCodec.upsertPerModelSampling(
          'schema_version = 1\n',
          modelId,
          temperature: 0.35,
        );
        expect(withTemp, contains('[sampling.per_model."Qwen/Qwen3.5-9B"]'));
        expect(withTemp, contains('temperature = 0.35'));

        final String withSeed = TuneAssistantTomlCodec.upsertPerModelSampling(
          withTemp,
          modelId,
          topP: 0.80,
          maxOutputTokens: 2048,
          seed: 42,
        );
        final ModelSamplingOverride parsed =
            TuneAssistantTomlCodec.parsePerModelSampling(withSeed, modelId);
        expect(parsed.hasAnyOverride, isTrue);
        expect(parsed.temperature, equals(0.35));
        expect(parsed.topP, equals(0.80));
        expect(parsed.maxOutputTokens, equals(2048));
        expect(parsed.seed, equals(42));

        final String removed =
            TuneAssistantTomlCodec.removePerModelSampling(withSeed, modelId);
        expect(removed, isNot(contains('sampling.per_model')));
        expect(
          TuneAssistantTomlCodec.parsePerModelSampling(removed, modelId)
              .hasAnyOverride,
          isFalse,
        );
      },
    );

    test(
      'PresetPersonaInfo exposes only assistant built-in, resolves legacy slugs gracefully as non-custom, and respects custom profile defaults',
      () {
        expect(PresetPersonaInfo.builtInPersonas, hasLength(1));
        expect(
          PresetPersonaInfo.builtInPersonas.single.id,
          equals(PresetPersonaInfo.defaultAssistantId),
        );

        final PresetPersonaInfo assistant =
            PresetPersonaInfo.resolveForId('assistant');
        expect(assistant.isCustom, isFalse);
        expect(assistant.defaultTemperature, equals(0.30));
        expect(assistant.defaultTopP, equals(0.90));
        expect(assistant.defaultMaxTokens, equals(4096));

        // Legacy removed slugs resolve without showing broken custom edit/delete actions.
        for (final String legacyId in const <String>[
          'rust_ace',
          'code_architect',
          'coder',
          'concise',
          'thinking_on',
        ]) {
          final PresetPersonaInfo legacy =
              PresetPersonaInfo.resolveForId(legacyId);
          expect(legacy.isCustom, isFalse,
              reason: '$legacyId without customProfile must not be isCustom');
          expect(legacy.defaultTemperature, equals(0.30));
          expect(legacy.defaultTopP, equals(0.90));
          expect(legacy.defaultMaxTokens, equals(4096));
        }

        final PresetPersonaInfo customExplicit = PresetPersonaInfo.resolveForId(
          'auditor',
          customProfile: const CustomPersonaProfile(
            slug: 'auditor',
            name: 'Auditor',
            description: 'Strict audit',
            systemPrompt: 'Audit code.',
            temperature: 0.15,
            topP: 0.85,
          ),
        );
        expect(customExplicit.isCustom, isTrue);
        expect(customExplicit.defaultTemperature, equals(0.15));
        expect(customExplicit.defaultTopP, equals(0.85));
        expect(customExplicit.defaultMaxTokens, equals(4096));

        final PresetPersonaInfo customFallback = PresetPersonaInfo.resolveForId(
          'plain_custom',
          customProfile: const CustomPersonaProfile(
            slug: 'plain_custom',
            name: 'Plain Custom',
            description: 'Fallback test',
            systemPrompt: 'Be helpful.',
          ),
        );
        expect(customFallback.isCustom, isTrue);
        expect(customFallback.defaultTemperature, equals(0.30));
        expect(customFallback.defaultTopP, equals(0.90));
        expect(customFallback.defaultMaxTokens, equals(4096));
      },
    );
  });

  group('TuneAssistantSheet custom personas & per-model sampling scope', () {
    testWidgets(
      'creates, edits, exports, imports, and deletes custom personas and edits/resets per-model sampling scope',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(900, 1400);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        String? copiedClipboardText;
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(SystemChannels.platform,
                (MethodCall call) async {
          if (call.method == 'Clipboard.setData') {
            final Map<Object?, Object?> args =
                call.arguments as Map<Object?, Object?>;
            copiedClipboardText = args['text'] as String?;
          }
          return null;
        });
        addTearDown(() {
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
              .setMockMethodCallHandler(SystemChannels.platform, null);
        });

        final BrowserSettingsConfigGateway gateway =
            BrowserSettingsConfigGateway();
        addTearDown(gateway.dispose);
        final MockBackendService mockBackend = MockBackendService.instant();
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(gateway),
            backendServiceProvider.overrideWithValue(mockBackend),
            modelManagerProvider.overrideWith(
              (Ref ref) => _FixedModelManagerNotifier(
                mockBackend,
                const ModelManagerState(
                  models: <ModelItem>[_testActiveModel],
                  activeModelId: 'Qwen/Qwen3.5-9B',
                  catalogueState: ModelCatalogueLoadState.loaded,
                ),
              ),
            ),
          ],
        );
        addTearDown(container.dispose);
        await container.read(settingsProvider.notifier).initialLoad;

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: TuneAssistantSheet()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Create a custom persona via "+ New".
        await tester.tap(
          find.byKey(
            const Key(AssistantSettingsConstants.tunePersonaNewButtonKey),
          ),
        );
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(
            const Key(AssistantSettingsConstants.tunePersonaNameFieldKey),
          ),
          'Kernel Auditor',
        );
        await tester.enterText(
          find.byKey(
            const Key(
              AssistantSettingsConstants.tunePersonaDescriptionFieldKey,
            ),
          ),
          'Reviews unsafe blocks and FFI contracts',
        );
        await tester.enterText(
          find.byKey(
            const Key(AssistantSettingsConstants.tunePersonaPromptFieldKey),
          ),
          'Inspect every unsafe invariant carefully.',
        );
        await tester.enterText(
          find.byKey(
            const Key(
              AssistantSettingsConstants.tunePersonaTemperatureFieldKey,
            ),
          ),
          '0.30',
        );
        await tester.tap(
          find.byKey(
            const Key(AssistantSettingsConstants.tunePersonaSaveButtonKey),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Kernel Auditor'), findsOneWidget);
        expect(
          container.read(settingsProvider).rustConfigToml,
          contains('[agents.kernel_auditor]'),
        );
        expect(
          container.read(settingsProvider).activePreset,
          equals('kernel_auditor'),
        );

        // 1b. Edit the custom persona's description and verify update persists.
        await tester.tap(
          find.byKey(
            const Key(
              '${AssistantSettingsConstants.tunePersonaEditKeyPrefix}kernel_auditor',
            ),
          ),
        );
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(
            const Key(
              AssistantSettingsConstants.tunePersonaDescriptionFieldKey,
            ),
          ),
          'Audits unsafe blocks and zero-copy layouts',
        );
        await tester.tap(
          find.byKey(
            const Key(AssistantSettingsConstants.tunePersonaSaveButtonKey),
          ),
        );
        await tester.pumpAndSettle();
        expect(
          find.text('Audits unsafe blocks and zero-copy layouts'),
          findsOneWidget,
        );

        // 2. Export custom personas to clipboard.
        await tester.tap(
          find.byKey(
            const Key(AssistantSettingsConstants.tunePersonaExportButtonKey),
          ),
        );
        await tester.pumpAndSettle();
        expect(copiedClipboardText, contains('[agents.kernel_auditor]'));
        expect(copiedClipboardText, contains('name = "Kernel Auditor"'));

        // 3. Import a JSON custom persona.
        await tester.tap(
          find.byKey(
            const Key(AssistantSettingsConstants.tunePersonaImportButtonKey),
          ),
        );
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(
            const Key(AssistantSettingsConstants.tunePersonaImportTextFieldKey),
          ),
          '{"name":"Shader Ninja","description":"WGSL expert","system_prompt":"Optimize workgroups."}',
        );
        await tester.tap(
          find.byKey(
            const Key(
              AssistantSettingsConstants.tunePersonaImportConfirmButtonKey,
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.text('Shader Ninja'), findsOneWidget);
        expect(
          container.read(settingsProvider).rustConfigToml,
          contains('[agents.shader_ninja]'),
        );

        // 4. Delete imported custom persona.
        await tester.tap(
          find.byKey(
            const Key(
              '${AssistantSettingsConstants.tunePersonaDeleteKeyPrefix}shader_ninja',
            ),
          ),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(
            const Key(
              AssistantSettingsConstants.tunePersonaDeleteConfirmButtonKey,
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.text('Shader Ninja'), findsNothing);
        expect(
          container.read(settingsProvider).rustConfigToml,
          isNot(contains('[agents.shader_ninja]')),
        );

        // 5. Switch sampling scope to active model ("Qwen3.5-9B") and verify override + reset.
        expect(
          find.byKey(
            const Key(AssistantSettingsConstants.tuneScopeAllModelsKey),
          ),
          findsOneWidget,
        );
        final Finder modelScopeBtn = find.byKey(
          const Key(AssistantSettingsConstants.tuneScopeActiveModelKey),
        );
        expect(modelScopeBtn, findsOneWidget);
        expect(find.text('Qwen3.5-9B'), findsOneWidget);

        await tester.tap(modelScopeBtn);
        await tester.pumpAndSettle();
        expect(
          find.text(
            AssistantSettingsConstants.presetDefaultCueFor('Helpful Assistant'),
          ),
          findsOneWidget,
        );

        // Randomize seed inside per-model scope -> writes [sampling.per_model."Qwen/Qwen3.5-9B"]
        await tester.tap(
          find.byKey(
            const Key(ToolActionConstants.tuneAssistantRandomizeSeedButtonKey),
          ),
        );
        await tester.pumpAndSettle();
        expect(
          container.read(settingsProvider).rustConfigToml,
          contains('[sampling.per_model."Qwen/Qwen3.5-9B"]'),
        );
        expect(
          find.text(
            AssistantSettingsConstants.customOverrideCueFor(
              isPerModel: true,
              modelShortName: 'Qwen3.5-9B',
            ),
          ),
          findsOneWidget,
        );

        // Reset removes [sampling.per_model."Qwen/Qwen3.5-9B"] cleanly.
        await tester.tap(
          find.byKey(
            const Key(AssistantSettingsConstants.tuneResetSamplingButtonKey),
          ),
        );
        await tester.pumpAndSettle();
        expect(
          container.read(settingsProvider).rustConfigToml,
          isNot(contains('sampling.per_model')),
        );
        expect(
          find.text(
            AssistantSettingsConstants.presetDefaultCueFor('Helpful Assistant'),
          ),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'displays true active preset sampling defaults when unoverridden, persists slider drag, and resets back to preset default',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(900, 1400);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final BrowserSettingsConfigGateway gateway =
            BrowserSettingsConfigGateway();
        addTearDown(gateway.dispose);
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(gateway),
          ],
        );
        addTearDown(container.dispose);
        await container.read(settingsProvider.notifier).initialLoad;

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: TuneAssistantSheet()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder tempSliderFinder = find.byKey(
          const Key(ToolActionConstants.tuneAssistantTemperatureSliderKey),
        );
        final Finder topPSliderFinder = find.byKey(
          const Key(ToolActionConstants.tuneAssistantTopPSliderKey),
        );
        final Finder maxTokSliderFinder = find.byKey(
          const Key(ToolActionConstants.tuneAssistantMaxTokensSliderKey),
        );

        // Default 'assistant' shows 0.30 / 0.90 / 4096 (not misleading 0.70).
        expect(find.text('Preset default · Helpful Assistant'), findsOneWidget);
        expect(
            tester.widget<Slider>(tempSliderFinder).value, closeTo(0.30, 1e-3));
        expect(
            tester.widget<Slider>(topPSliderFinder).value, closeTo(0.90, 1e-3));
        expect(tester.widget<Slider>(maxTokSliderFinder).value.round(),
            equals(4096));
        expect(find.text('0.30'), findsOneWidget);

        // Add and switch to a custom [agents.precision_reviewer] profile -> 0.15 / 0.85.
        final String withCustom = TuneAssistantTomlCodec.upsertCustomPersona(
          container.read(settingsProvider).rustConfigToml,
          const CustomPersonaProfile(
            slug: 'precision_reviewer',
            name: 'Precision Reviewer',
            description: 'Low-temperature code reviewer',
            systemPrompt: 'Review diffs carefully.',
            temperature: 0.15,
            topP: 0.85,
          ),
        );
        await container
            .read(settingsProvider.notifier)
            .applyRawToml(withCustom);
        await tester.pumpAndSettle();

        await tester.tap(find.text('Precision Reviewer'));
        await tester.pumpAndSettle();
        expect(
          find.text('Preset default · Precision Reviewer'),
          findsOneWidget,
        );
        expect(
            tester.widget<Slider>(tempSliderFinder).value, closeTo(0.15, 1e-3));
        expect(
            tester.widget<Slider>(topPSliderFinder).value, closeTo(0.85, 1e-3));
        expect(find.text('0.15'), findsOneWidget);

        // Adjust temperature slider -> persists [sampling] override and shows 'Custom override'.
        tester.widget<Slider>(tempSliderFinder).onChanged!(0.85);
        await tester.pumpAndSettle();
        expect(find.text(AssistantSettingsConstants.customOverrideCue),
            findsOneWidget);
        expect(
            tester.widget<Slider>(tempSliderFinder).value, closeTo(0.85, 1e-3));
        expect(
          container.read(settingsProvider).rustConfigToml,
          contains('temperature = 0.85'),
        );

        // Tap Reset -> removes override and returns to 'Preset default · Precision Reviewer' (0.15).
        await tester.tap(
          find.byKey(
            const Key(AssistantSettingsConstants.tuneResetSamplingButtonKey),
          ),
        );
        await tester.pumpAndSettle();
        expect(
          find.text('Preset default · Precision Reviewer'),
          findsOneWidget,
        );
        expect(
            tester.widget<Slider>(tempSliderFinder).value, closeTo(0.15, 1e-3));
        expect(
          TuneAssistantTomlCodec.parseGlobalSampling(
            container.read(settingsProvider).rustConfigToml,
          ).hasAnyOverride,
          isFalse,
        );
      },
    );
  });
}

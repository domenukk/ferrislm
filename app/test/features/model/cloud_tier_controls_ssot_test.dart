import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ferrislm_app/src/core/constants/models_backend_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/theme/app_theme_mode.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/browser_config_storage.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/presentation/pages/models_backend_settings_page.dart';
import '../settings/recording_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/rust/frb_generated.dart';
import '../../support/test_vault_delegate.dart';

/// Test double that records all configuration patches received by the gateway.
final class FakeModelTiersConfigGateway
    implements SettingsConfigGateway, SettingsTierPatchReceiver {
  final List<dynamic> appliedPatches = <dynamic>[];
  final StreamController<frb_config.ConfigOverviewDto> updatesController =
      StreamController<frb_config.ConfigOverviewDto>.broadcast();
  List<frb_config.ConfigSubagentRoleTierDto> snapshotSubagentRoleTiers =
      const <frb_config.ConfigSubagentRoleTierDto>[];
  List<frb_config.ConfigRemoteModelEntryDto> snapshotRemoteModels =
      const <frb_config.ConfigRemoteModelEntryDto>[];
  String? throwOnSubagentRole;

  @override
  Future<frb_config.ConfigOverviewDto> apply(SettingsPatch patch) async {
    appliedPatches.add(patch);
    return snapshot();
  }

  @override
  Future<frb_config.ConfigOverviewDto> handleTierPatch(dynamic patch) async {
    if (patch is SubagentRoleTierPatch &&
        throwOnSubagentRole != null &&
        patch.role == throwOnSubagentRole) {
      throw StateError('Simulated rejection for role ${patch.role}');
    }
    appliedPatches.add(patch);
    return snapshot();
  }

  @override
  Future<frb_config.ConfigOverviewDto> snapshot() async {
    return copyDto(
      baseConfigDto,
      tomlText: '[model_tiers]\n',
      mcpJsonText: '{}',
      persistedPath: '/fake/path/agent.toml',
      storeKind: 'memory',
      storeDescription: 'Memory',
      onboardingCompleted: true,
      defaultSessionMode: frb_config.ConfigSessionMode.standard,
      ttsResponseMode: 'when_input_was_stt',
      defaultBackend: 'local',
      allowedModels: <String>[],
      allowAgentConfigEdit: false,
      enabledTools: <frb_config.ConfigToolEntryDto>[],
      mcpServers: <frb_config.ConfigMcpServerEntryDto>[],
      autoresumePolicy: 'off',
      temperature: 0.7,
      topP: 0.9,
      maxOutputTokens: 2048,
      activePreset: 'assistant',
      microphonePermissionGranted: false,
      backgroundServicePermissionGranted: false,
      subagentRoleTiers: snapshotSubagentRoleTiers,
      remoteModels: snapshotRemoteModels,
      provenance: <frb_config.ConfigProvenanceItemDto>[],
      extEntries: <frb_config.ConfigExtEntryDto>[],
    );
  }

  @override
  Stream<frb_config.ConfigOverviewDto> updates() {
    return updatesController.stream;
  }
}

final class _PartialMockRustLibApi implements RustLibApi {
  @override
  dynamic noSuchMethod(Invocation invocation) =>
      throw UnimplementedError('Unmocked FRB call: ${invocation.memberName}');
}

final class _RecordingDeleteModelManagerNotifier extends ModelManagerNotifier {
  _RecordingDeleteModelManagerNotifier(
    super.backend,
    List<ModelItem> initialModels,
  ) {
    state = state.copyWith(
      models: initialModels,
      catalogueState: ModelCatalogueLoadState.loaded,
    );
  }

  final List<String> deletedIds = <String>[];

  @override
  Future<void> refreshCatalogue() async {}

  @override
  Future<void> checkCapabilities() async {}

  @override
  Future<void> deleteModel(String id) async {
    deletedIds.add(id);
  }
}

final class _NoopBackendService implements BackendService {
  @override
  dynamic noSuchMethod(Invocation invocation) => throw UnimplementedError(
      'Unmocked BackendService: ${invocation.memberName}');
}

void main() {
  group('L150.A.3 UnifiedTierCatalogueNotifier SSOT & Typed Patches Tests', () {
    late FakeModelTiersConfigGateway fakeGateway;
    late UnifiedTierCatalogueNotifier notifier;

    setUp(() {
      fakeGateway = FakeModelTiersConfigGateway();
      notifier = UnifiedTierCatalogueNotifier(gateway: fakeGateway);
    });

    test(
      'setActiveTierModel dispatches typed ModelTierSlotActivePatch without touching raw TOML',
      () async {
        // Change active model for SmallCloud
        await notifier.setActiveTierModel(
          ModelTierSlotOption.smallCloud,
          'cloud:openrouter/anthropic/claude-3-5-sonnet',
        );

        // Allow unawaited async persistence microtasks to complete
        await Future<void>.delayed(const Duration(milliseconds: 50));

        // Verify state was updated
        expect(
          notifier.state.activeTierRoster[ModelTierSlotOption.smallCloud],
          'cloud:openrouter/anthropic/claude-3-5-sonnet',
        );

        // Verify typed patch was recorded
        final activePatches = fakeGateway.appliedPatches
            .whereType<ModelTierSlotActivePatch>()
            .toList();
        expect(activePatches, isNotEmpty);

        final smallCloudPatch = activePatches.lastWhere(
          (p) => p.slot == ModelTierSlotOption.smallCloud.slug,
        );
        expect(
          smallCloudPatch.modelId,
          'openrouter/anthropic/claude-3-5-sonnet',
        );

        // Verify zero RawTomlPatch was used
        final rawTomlPatches =
            fakeGateway.appliedPatches.whereType<RawTomlPatch>().toList();
        expect(rawTomlPatches, isEmpty);
      },
    );

    test('setActiveTierModel clears slot with null modelId', () async {
      await notifier.setActiveTierModel(ModelTierSlotOption.smallCloud, null);

      await Future<void>.delayed(const Duration(milliseconds: 50));

      expect(
        notifier.state.activeTierRoster[ModelTierSlotOption.smallCloud],
        isNull,
      );

      final activePatches = fakeGateway.appliedPatches
          .whereType<ModelTierSlotActivePatch>()
          .toList();
      expect(activePatches, isNotEmpty);

      final clearedPatch = activePatches.lastWhere(
        (p) => p.slot == ModelTierSlotOption.smallCloud.slug,
      );
      expect(clearedPatch.modelId, isNull);
    });

    test('setSubagentRoleTier dispatches typed SubagentRoleTierPatch',
        () async {
      notifier.setSubagentRoleTier(
        'Coder',
        ModelTierSlotOption.largeCloud,
      );

      await Future<void>.delayed(const Duration(milliseconds: 50));

      expect(
        notifier.state.subagentTierMatrix['coder'],
        ModelTierSlotOption.largeCloud,
      );

      final rolePatches = fakeGateway.appliedPatches
          .whereType<SubagentRoleTierPatch>()
          .toList();
      expect(rolePatches, isNotEmpty);

      final coderPatch = rolePatches.lastWhere((p) => p.role == 'coder');
      expect(coderPatch.slot, ModelTierSlotOption.largeCloud.slug);

      // Verify zero RawTomlPatch was used
      final rawTomlPatches =
          fakeGateway.appliedPatches.whereType<RawTomlPatch>().toList();
      expect(rawTomlPatches, isEmpty);
    });

    test(
      'default subagentTierMatrix only contains canonical roles and never sends critic or architect',
      () async {
        expect(
          notifier.state.subagentTierMatrix.keys.toList(),
          equals(kCanonicalSubagentRoles),
        );
        expect(
            notifier.state.subagentTierMatrix.containsKey('critic'), isFalse);
        expect(
            notifier.state.subagentTierMatrix.containsKey('Critic'), isFalse);
        expect(
          notifier.state.subagentTierMatrix.containsKey('architect'),
          isFalse,
        );

        await notifier.setActiveTierModel(
          ModelTierSlotOption.smallCloud,
          'cloud:openai/gpt-4o-mini',
        );
        await Future<void>.delayed(const Duration(milliseconds: 50));

        final rolePatches = fakeGateway.appliedPatches
            .whereType<SubagentRoleTierPatch>()
            .map((p) => p.role)
            .toSet();
        expect(rolePatches, equals(kCanonicalSubagentRoles.toSet()));
        expect(rolePatches.contains('critic'), isFalse);
        expect(rolePatches.contains('architect'), isFalse);
      },
    );

    test(
      'setSubagentRoleTier canonicalizes aliases and ignores unknown roles like critic',
      () async {
        notifier.setSubagentRoleTier('Architect', ModelTierSlotOption.medium);
        notifier.setSubagentRoleTier('Critic', ModelTierSlotOption.xlarge);
        await Future<void>.delayed(const Duration(milliseconds: 50));

        expect(
          notifier.state.subagentTierMatrix['plan'],
          ModelTierSlotOption.medium,
        );
        expect(
            notifier.state.subagentTierMatrix.containsKey('critic'), isFalse);
        expect(
            notifier.state.subagentTierMatrix.containsKey('Critic'), isFalse);

        final rolePatches = fakeGateway.appliedPatches
            .whereType<SubagentRoleTierPatch>()
            .toList();
        expect(rolePatches.any((p) => p.role == 'critic'), isFalse);
        expect(
          rolePatches.lastWhere((p) => p.role == 'plan').slot,
          ModelTierSlotOption.medium.slug,
        );
      },
    );

    test(
      'hydrates subagentRoleTiers from Rust snapshot and isolates patch failures per role',
      () async {
        final gateway = FakeModelTiersConfigGateway()
          ..snapshotSubagentRoleTiers = <frb_config.ConfigSubagentRoleTierDto>[
            const frb_config.ConfigSubagentRoleTierDto(
              role: 'verifier',
              slot: 'large',
            ),
            const frb_config.ConfigSubagentRoleTierDto(
              role: 'architect',
              slot: 'medium',
            ),
            const frb_config.ConfigSubagentRoleTierDto(
              role: 'critic',
              slot: 'xlarge',
            ),
          ]
          ..throwOnSubagentRole = 'plan';

        final hydrated = UnifiedTierCatalogueNotifier(gateway: gateway);
        await Future<void>.delayed(const Duration(milliseconds: 50));

        expect(
          hydrated.state.subagentTierMatrix['verifier'],
          ModelTierSlotOption.large,
        );
        expect(
          hydrated.state.subagentTierMatrix['plan'],
          ModelTierSlotOption.medium,
        );
        expect(
            hydrated.state.subagentTierMatrix.containsKey('critic'), isFalse);

        hydrated.setSubagentRoleTier(
            'reviewer', ModelTierSlotOption.smallCloud);
        await Future<void>.delayed(const Duration(milliseconds: 50));

        // Even though 'plan' threw, 'verifier' and 'reviewer' still get persisted!
        final rolePatches =
            gateway.appliedPatches.whereType<SubagentRoleTierPatch>().toList();
        expect(
          rolePatches.any(
            (p) => p.role == 'verifier' && p.slot == 'large',
          ),
          isTrue,
        );
        expect(
          rolePatches.any(
            (p) => p.role == 'reviewer' && p.slot == 'small_cloud',
          ),
          isTrue,
        );
      },
    );

    test('SettingsTierPatch factory normalizes slugs and roles', () {
      final activePatch = SettingsTierPatch.modelTierSlotActive(
        ModelTierSlotOption.tiny,
        'local/qwen-0.5b',
      );
      expect(activePatch.slot, 'tiny');
      expect(activePatch.modelId, 'local/qwen-0.5b');

      final rolePatch = SettingsTierPatch.subagentRoleTier(
        'Explorer',
        ModelTierSlotOption.small,
      );
      expect(rolePatch.role, 'Explorer');
      expect(rolePatch.slot, 'small');
    });

    test(
      'hydrates [[model_tiers.remote_models]] from ConfigOverviewDto.remoteModels on startup and wires removeRemoteCatalogueModel FFI',
      () async {
        final List<String> removedInFfi = <String>[];
        final FakeModelTiersConfigGateway gateway =
            FakeModelTiersConfigGateway()
              ..snapshotRemoteModels = <frb_config.ConfigRemoteModelEntryDto>[
                const frb_config.ConfigRemoteModelEntryDto(
                  id: 'anthropic/claude-sonnet-4-5',
                  displayName: 'Claude Sonnet 4.5',
                  preset: 'anthropic',
                  endpointUrl: 'https://api.anthropic.com/v1',
                  remoteModelId: 'claude-sonnet-4-5',
                  hasApiKey: true,
                  contextWindow: 200000,
                  candidateTiers: <String>['large_cloud'],
                  useCaseTags: <String>['coding'],
                ),
              ];

        final UnifiedTierCatalogueNotifier hydrated =
            UnifiedTierCatalogueNotifier(
          gateway: gateway,
          removeRemoteModelFfi: (String id) async {
            removedInFfi.add(id);
            return true;
          },
        );
        addTearDown(hydrated.dispose);
        await Future<void>.delayed(const Duration(milliseconds: 50));

        expect(
          hydrated.state.cloudCatalogueModels,
          containsPair(
            'cloud:anthropic/claude-sonnet-4-5',
            'Claude Sonnet 4.5',
          ),
        );
        expect(
          hydrated
              .state.modelContextLengths['cloud:anthropic/claude-sonnet-4-5'],
          200000,
        );
        expect(
          hydrated.state.modelSizeTierTags['cloud:anthropic/claude-sonnet-4-5'],
          ModelTierSlotOption.largeCloud,
        );

        final bool removed = await hydrated.removeRemoteCatalogueModel(
          'cloud:anthropic/claude-sonnet-4-5',
        );
        expect(removed, isTrue);
        expect(removedInFfi, <String>['anthropic/claude-sonnet-4-5']);
        expect(
          hydrated.state.cloudCatalogueModels
              .containsKey('cloud:anthropic/claude-sonnet-4-5'),
          isFalse,
        );
      },
    );

    test(
      'Gate R Finding 5.2: _syncRemoteModelsFromDto prunes trailing and last externally removed remoteModels',
      () async {
        const entryA = frb_config.ConfigRemoteModelEntryDto(
          id: 'google/gemini-2.5-pro',
          displayName: 'Gemini 2.5 Pro',
          preset: 'google',
          endpointUrl: 'https://generativelanguage.googleapis.com/v1beta',
          remoteModelId: 'gemini-2.5-pro',
          hasApiKey: true,
          contextWindow: 1048576,
          candidateTiers: <String>['large_cloud'],
          useCaseTags: <String>['coding'],
        );
        const entryB = frb_config.ConfigRemoteModelEntryDto(
          id: 'openai/gpt-4.1',
          displayName: 'GPT-4.1',
          preset: 'openai',
          endpointUrl: 'https://api.openai.com/v1',
          remoteModelId: 'gpt-4.1',
          hasApiKey: true,
          contextWindow: 128000,
          candidateTiers: <String>['small_cloud'],
          useCaseTags: <String>['general_chat'],
        );

        final gateway = FakeModelTiersConfigGateway()
          ..snapshotRemoteModels = <frb_config.ConfigRemoteModelEntryDto>[
            entryA,
            entryB,
          ];
        addTearDown(gateway.updatesController.close);

        final syncedNotifier = UnifiedTierCatalogueNotifier(gateway: gateway);
        addTearDown(syncedNotifier.dispose);
        await Future<void>.delayed(const Duration(milliseconds: 30));

        expect(syncedNotifier.state.cloudCatalogueModels, hasLength(2));

        // Externally remove trailing entryB -> only entryA remains
        gateway.snapshotRemoteModels = <frb_config.ConfigRemoteModelEntryDto>[
          entryA,
        ];
        gateway.updatesController.add(await gateway.snapshot());
        await Future<void>.delayed(const Duration(milliseconds: 20));
        expect(
          syncedNotifier.state.cloudCatalogueModels.keys.toList(),
          equals(<String>['cloud:google/gemini-2.5-pro']),
        );

        // Externally remove last entryA -> snapshot.remoteModels.isEmpty must prune to empty!
        gateway.snapshotRemoteModels =
            const <frb_config.ConfigRemoteModelEntryDto>[];
        gateway.updatesController.add(await gateway.snapshot());
        await Future<void>.delayed(const Duration(milliseconds: 20));
        expect(syncedNotifier.state.cloudCatalogueModels, isEmpty);
      },
    );

    test(
      'Gate R Finding 5.3: addRemoteCatalogueModel uses canonical ID returned by FFI and ignores partial RustLib.initMock',
      () async {
        final canonicalNotifier = UnifiedTierCatalogueNotifier(
          registerRemoteModelFfi: (dto) async {
            expect(dto.remoteModelId, equals('models/gemini-2.5-pro'));
            return 'google/gemini-2.5-pro';
          },
        );
        addTearDown(canonicalNotifier.dispose);

        final String returnedId =
            await canonicalNotifier.addRemoteCatalogueModel(
          preset: CloudProviderPresetOption.google,
          remoteModelId: 'models/gemini-2.5-pro',
          endpointUrl: 'https://generativelanguage.googleapis.com/v1beta',
          assignActiveTier: ModelTierSlotOption.largeCloud,
        );
        expect(returnedId, equals('cloud:google/gemini-2.5-pro'));
        expect(
          canonicalNotifier.state.cloudCatalogueModels
              .containsKey('cloud:google/gemini-2.5-pro'),
          isTrue,
        );
        expect(
          canonicalNotifier.state.cloudCatalogueModels
              .containsKey('cloud:google/models/gemini-2.5-pro'),
          isFalse,
        );
        expect(
          canonicalNotifier
              .state.activeTierRoster[ModelTierSlotOption.largeCloud],
          equals('cloud:google/gemini-2.5-pro'),
        );

        // Verify partial RustLib.initMock does NOT trigger unimplemented FRB calls
        RustLib.initMock(api: _PartialMockRustLibApi());
        try {
          await canonicalNotifier.setActiveTierModel(
            ModelTierSlotOption.smallCloud,
            'cloud:google/gemini-2.5-pro',
          );
          expect(
            canonicalNotifier
                .state.activeTierRoster[ModelTierSlotOption.smallCloud],
            equals('cloud:google/gemini-2.5-pro'),
          );
        } finally {
          RustLib.dispose();
        }

        // Verify setActiveTierModel rolls back optimistic state when FFI throws
        bool rejectTierAssign = false;
        final rollbackNotifier = UnifiedTierCatalogueNotifier(
          registerRemoteModelFfi: (dto) async => 'google/gemini-2.5-pro',
          setActiveTierModelFfi: (
              {required String tier, String? modelId}) async {
            if (rejectTierAssign) {
              throw StateError('FFI tier assignment rejected for $tier');
            }
            throw UnimplementedError('unused success return');
          },
        );
        addTearDown(rollbackNotifier.dispose);
        await rollbackNotifier.addRemoteCatalogueModel(
          preset: CloudProviderPresetOption.google,
          remoteModelId: 'gemini-2.5-pro',
          endpointUrl: 'https://generativelanguage.googleapis.com/v1beta',
          assignActiveTier: ModelTierSlotOption.largeCloud,
        );
        expect(
          rollbackNotifier
              .state.activeTierRoster[ModelTierSlotOption.largeCloud],
          equals('cloud:google/gemini-2.5-pro'),
        );
        expect(
          rollbackNotifier
              .state.activeTierRoster[ModelTierSlotOption.smallCloud],
          isNull,
        );

        rejectTierAssign = true;
        await expectLater(
          () => rollbackNotifier.setActiveTierModel(
            ModelTierSlotOption.smallCloud,
            'cloud:google/gemini-2.5-pro',
          ),
          throwsStateError,
        );
        expect(
          rollbackNotifier
              .state.activeTierRoster[ModelTierSlotOption.largeCloud],
          equals('cloud:google/gemini-2.5-pro'),
          reason:
              'Failed setActiveTierModel must restore prior largeCloud slot',
        );
        expect(
          rollbackNotifier
              .state.activeTierRoster[ModelTierSlotOption.smallCloud],
          isNull,
          reason:
              'Failed setActiveTierModel must roll back optimistic smallCloud slot',
        );
      },
    );

    test(
      'Gate R Finding 5.4: BrowserSettingsConfigGateway persists and round-trips remoteModels across BrowserConfigStorage',
      () async {
        const BrowserConfigStorage storage = BrowserConfigStorage();
        storage.write(
          'flm_browser_config_v1',
          jsonEncode(<String, dynamic>{
            'themeMode': 'dark',
            'remoteModels': <Map<String, dynamic>>[
              <String, dynamic>{
                'id': 'google/gemini-2.5-pro',
                'displayName': 'Gemini 2.5 Pro',
                'preset': 'google',
                'endpointUrl':
                    'https://generativelanguage.googleapis.com/v1beta',
                'remoteModelId': 'gemini-2.5-pro',
                'hasApiKey': true,
                'contextWindow': 1048576,
                'supportsVision': true,
                'supportsTools': true,
                'supportsThinking': true,
                'candidateTiers': <String>['large_cloud'],
                'useCaseTags': <String>['coding'],
              },
            ],
          }),
        );

        final BrowserSettingsConfigGateway writerGateway =
            BrowserSettingsConfigGateway(storage: storage);
        addTearDown(writerGateway.dispose);
        final beforePatch = await writerGateway.snapshot();
        expect(beforePatch.remoteModels, hasLength(1));

        // Applying an unrelated patch triggers _saveDto()
        await writerGateway.apply(const ThemeModePatch(AppThemeMode.light));

        final BrowserSettingsConfigGateway readerGateway =
            BrowserSettingsConfigGateway(storage: storage);
        addTearDown(readerGateway.dispose);
        final reloaded = await readerGateway.snapshot();
        expect(
          reloaded.remoteModels,
          hasLength(1),
          reason: '_saveDto must persist remoteModels to BrowserConfigStorage',
        );
        expect(
            reloaded.remoteModels.single.id, equals('google/gemini-2.5-pro'));
        expect(reloaded.remoteModels.single.contextWindow, equals(1048576));
        expect(
          reloaded.remoteModels.single.candidateTiers,
          equals(<String>['large_cloud']),
        );
      },
    );

    testWidgets(
      'Gate R Finding 5.1: ModelsBackendSettingsPage awaits removeRemoteCatalogueModel before deleteModel and surfaces errors cleanly',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 1024);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        const String cloudId = 'cloud:google/gemini-2.5-pro';
        bool shouldFailRemove = true;
        final FakeModelTiersConfigGateway gateway =
            FakeModelTiersConfigGateway()
              ..snapshotRemoteModels = <frb_config.ConfigRemoteModelEntryDto>[
                const frb_config.ConfigRemoteModelEntryDto(
                  id: 'google/gemini-2.5-pro',
                  displayName: 'Gemini 2.5 Pro',
                  preset: 'google',
                  endpointUrl:
                      'https://generativelanguage.googleapis.com/v1beta',
                  remoteModelId: 'gemini-2.5-pro',
                  hasApiKey: true,
                  contextWindow: 1048576,
                  candidateTiers: <String>['large_cloud'],
                  useCaseTags: <String>['coding'],
                ),
              ];
        addTearDown(gateway.updatesController.close);

        final _RecordingDeleteModelManagerNotifier fakeModelManager =
            _RecordingDeleteModelManagerNotifier(
          _NoopBackendService(),
          <ModelItem>[
            const ModelItem(
              id: cloudId,
              name: 'Gemini 2.5 Pro',
              description: 'Cloud model',
              sizeBytes: 0,
              capabilities: ModelModalityCapabilities(
                supportsVision: true,
                supportsAudio: false,
                supportsThinking: true,
                supportsTools: true,
              ),
              status: ModelStatus.ready,
            ),
          ],
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(gateway),
            secureTokenStorageProvider.overrideWithValue(
              KeystoreSecureTokenStorage(
                forceVolatileTestMode: true,
                customMasterKey: Uint8List.fromList(List<int>.filled(32, 0x33)),
                testVaultDelegate: InMemoryTestVaultDelegate(),
              ),
            ),
            modelManagerProvider.overrideWith((ref) => fakeModelManager),
            unifiedTierCatalogueProvider.overrideWith(
              (ref) => UnifiedTierCatalogueNotifier(
                gateway: gateway,
                removeRemoteModelFfi: (String id) async {
                  if (shouldFailRemove) {
                    throw StateError('Disk permission denied removing $id');
                  }
                  return true;
                },
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: ModelsBackendSettingsPage()),
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 50));

        final Finder removeButton = find.byKey(
          Key(ModelsBackendConstants.removeRemoteModelKey(cloudId)),
        );
        expect(removeButton, findsOneWidget);

        // 1. Failing removeRemoteCatalogueModel prompts confirmation, must NOT call local deleteModel, and surfaces SnackBar without unhandled exception
        await tester.tap(removeButton);
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('model_delete_confirm_button')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 50));
        expect(tester.takeException(), isNull);
        expect(
          fakeModelManager.deletedIds,
          isEmpty,
          reason:
              'deleteModel must NOT run when removeRemoteCatalogueModel throws',
        );
        expect(
          container.read(unifiedTierCatalogueProvider).cloudCatalogueModels,
          contains(cloudId),
        );
        expect(find.byType(SnackBar), findsOneWidget);

        // 2. Subsequent successful removeRemoteCatalogueModel removes cloud config WITHOUT calling local-weight deleteModel
        ScaffoldMessenger.of(
          tester.element(find.byType(ModelsBackendSettingsPage)),
        ).clearSnackBars();
        await tester.pump();
        shouldFailRemove = false;
        await tester.tap(removeButton);
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('model_delete_confirm_button')));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 50));
        expect(tester.takeException(), isNull);
        expect(fakeModelManager.deletedIds, isEmpty);
        expect(
          container.read(unifiedTierCatalogueProvider).cloudCatalogueModels,
          isNot(contains(cloudId)),
        );
      },
    );

    testWidgets(
      'Gate R Finding 5.3b: ActiveTierAssignmentBar catches setActiveTierModel FFI errors, rolls back chip state, and surfaces SnackBar',
      (WidgetTester tester) async {
        const String cloudId = 'cloud:google/gemini-2.5-pro';
        final UnifiedTierCatalogueNotifier tierNotifier =
            UnifiedTierCatalogueNotifier(
          registerRemoteModelFfi: (_) async => 'google/gemini-2.5-pro',
          setActiveTierModelFfi: (
              {required String tier, String? modelId}) async {
            throw StateError('Simulated FFI failure for $tier');
          },
        );
        await tierNotifier.addRemoteCatalogueModel(
          preset: CloudProviderPresetOption.google,
          remoteModelId: 'gemini-2.5-pro',
          endpointUrl: 'https://generativelanguage.googleapis.com/v1beta',
          assignActiveTier: ModelTierSlotOption.largeCloud,
        );

        final _RecordingDeleteModelManagerNotifier fakeModelManager =
            _RecordingDeleteModelManagerNotifier(
          _NoopBackendService(),
          const <ModelItem>[],
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            unifiedTierCatalogueProvider.overrideWith((ref) => tierNotifier),
            modelManagerProvider.overrideWith((ref) => fakeModelManager),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: ActiveTierAssignmentBar()),
            ),
          ),
        );
        await tester.pump();

        await tester.tap(
          find.byKey(const Key('active_tier_slot_selector_small_cloud')),
        );
        await tester.pumpAndSettle();
        await tester.tap(
            find.text('generativelanguage.googleapis.com/gemini-2.5-pro').last);
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(find.byType(SnackBar), findsOneWidget);
        expect(
          tierNotifier.state.activeTierRoster[ModelTierSlotOption.smallCloud],
          isNull,
        );
        expect(
          tierNotifier.state.activeTierRoster[ModelTierSlotOption.largeCloud],
          equals(cloudId),
        );
      },
    );

    testWidgets(
      'ActiveTierAssignmentBar resolves Auto Large slot to installed XLarge edge0-35b when no 10B-22B model exists',
      (WidgetTester tester) async {
        final UnifiedTierCatalogueNotifier tierNotifier =
            UnifiedTierCatalogueNotifier();
        final _RecordingDeleteModelManagerNotifier fakeModelManager =
            _RecordingDeleteModelManagerNotifier(
          _NoopBackendService(),
          const <ModelItem>[
            ModelItem(
              id: 'edge0-35b',
              name: 'edge0-35b',
              description: '35B local workhorse',
              sizeBytes: 20 * 1024 * 1024 * 1024,
              capabilities: ModelModalityCapabilities(
                supportsVision: false,
                supportsAudio: false,
                supportsThinking: true,
                supportsTools: true,
              ),
              status: ModelStatus.ready,
            ),
          ],
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            unifiedTierCatalogueProvider.overrideWith((ref) => tierNotifier),
            modelManagerProvider.overrideWith((ref) => fakeModelManager),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: ActiveTierAssignmentBar()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder largeChip =
            find.byKey(const Key('active_tier_slot_selector_large'));
        expect(largeChip, findsOneWidget);
        expect(
          find.descendant(
              of: largeChip, matching: find.textContaining('edge0-35b')),
          findsOneWidget,
        );
        expect(
          find.descendant(
              of: largeChip, matching: find.textContaining('Not set')),
          findsNothing,
        );
      },
    );

    testWidgets(
      'ActiveTierAssignmentBar assigns runner-up XLarge edge0-35b to Auto Large when edge0-145b occupies XLarge',
      (WidgetTester tester) async {
        final UnifiedTierCatalogueNotifier tierNotifier =
            UnifiedTierCatalogueNotifier();
        final _RecordingDeleteModelManagerNotifier fakeModelManager =
            _RecordingDeleteModelManagerNotifier(
          _NoopBackendService(),
          const <ModelItem>[
            ModelItem(
              id: 'edge0-145b',
              name: 'edge0-145b',
              description: '145B flagship MoE',
              sizeBytes: 94 * 1024 * 1024 * 1024,
              capabilities: ModelModalityCapabilities(
                supportsVision: false,
                supportsAudio: false,
                supportsThinking: true,
                supportsTools: true,
              ),
              status: ModelStatus.ready,
            ),
            ModelItem(
              id: 'edge0-35b',
              name: 'edge0-35b',
              description: '35B local workhorse',
              sizeBytes: 20 * 1024 * 1024 * 1024,
              capabilities: ModelModalityCapabilities(
                supportsVision: false,
                supportsAudio: false,
                supportsThinking: true,
                supportsTools: true,
              ),
              status: ModelStatus.ready,
            ),
          ],
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            unifiedTierCatalogueProvider.overrideWith((ref) => tierNotifier),
            modelManagerProvider.overrideWith((ref) => fakeModelManager),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: ActiveTierAssignmentBar()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder largeChip =
            find.byKey(const Key('active_tier_slot_selector_large'));
        final Finder xlargeChip =
            find.byKey(const Key('active_tier_slot_selector_xlarge'));
        expect(
          find.descendant(
              of: xlargeChip, matching: find.textContaining('edge0-145b')),
          findsOneWidget,
        );
        expect(
          find.descendant(
              of: largeChip, matching: find.textContaining('edge0-35b')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'ActiveTierAssignmentBar ranks XLarge by size descending even when edge0-35b precedes edge0-145b and respects pinned XLarge',
      (WidgetTester tester) async {
        const List<ModelItem> reversedModels = <ModelItem>[
          ModelItem(
            id: 'edge0-35b',
            name: 'edge0-35b',
            description: '35B local workhorse',
            sizeBytes: 20 * 1024 * 1024 * 1024,
            capabilities: ModelModalityCapabilities(
              supportsVision: false,
              supportsAudio: false,
              supportsThinking: true,
              supportsTools: true,
            ),
            status: ModelStatus.ready,
          ),
          ModelItem(
            id: 'edge0-145b',
            name: 'edge0-145b',
            description: '145B flagship MoE',
            sizeBytes: 94 * 1024 * 1024 * 1024,
            capabilities: ModelModalityCapabilities(
              supportsVision: false,
              supportsAudio: false,
              supportsThinking: true,
              supportsTools: true,
            ),
            status: ModelStatus.ready,
          ),
        ];

        final UnifiedTierCatalogueNotifier tierNotifier =
            UnifiedTierCatalogueNotifier();
        final _RecordingDeleteModelManagerNotifier fakeModelManager =
            _RecordingDeleteModelManagerNotifier(
          _NoopBackendService(),
          reversedModels,
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            unifiedTierCatalogueProvider.overrideWith((ref) => tierNotifier),
            modelManagerProvider.overrideWith((ref) => fakeModelManager),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: ActiveTierAssignmentBar()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder largeChip =
            find.byKey(const Key('active_tier_slot_selector_large'));
        final Finder xlargeChip =
            find.byKey(const Key('active_tier_slot_selector_xlarge'));
        expect(
          find.descendant(
              of: xlargeChip, matching: find.textContaining('edge0-145b')),
          findsOneWidget,
        );
        expect(
          find.descendant(
              of: largeChip, matching: find.textContaining('edge0-35b')),
          findsOneWidget,
        );

        // Explicitly pin XLarge to edge0-35b -> Auto Large must avoid duplicating edge0-35b.
        await tierNotifier.setActiveTierModel(
          ModelTierSlotOption.xlarge,
          'edge0-35b',
        );
        await tester.pumpAndSettle();
        expect(
          find.descendant(
              of: xlargeChip, matching: find.textContaining('edge0-35b')),
          findsOneWidget,
        );
        expect(
          find.descendant(
              of: largeChip, matching: find.textContaining('edge0-145b')),
          findsOneWidget,
        );
      },
    );
  });
}

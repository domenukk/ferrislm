import 'dart:async';

import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/startup/app_startup_controller.dart';
import 'package:ferrislm_app/src/core/theme/app_theme_mode.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/settings/data/browser_config_storage.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_error.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/hub_config_card.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_load_state.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/catalogue.dart' as frb_catalogue;
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:ferrislm_app/src/rust/frb_generated.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';
import '../../support/test_vault_delegate.dart';
import 'recording_config_gateway.dart';

const String _kBrowserConfigStorageKey = 'flm_browser_config_v1';

final class _DummyActiveTierRoster implements frb_catalogue.ActiveTierRoster {
  const _DummyActiveTierRoster();
  @override
  dynamic noSuchMethod(Invocation invocation) => null;
}

final class _DummyProbedCapabilities
    implements frb_catalogue.ProbedRemoteModelCapabilities {
  const _DummyProbedCapabilities();
  @override
  dynamic noSuchMethod(Invocation invocation) => null;
}

final class _DummyConfigOverviewSnapshot
    implements frb_config.ConfigOverviewSnapshot {
  const _DummyConfigOverviewSnapshot();
  @override
  dynamic noSuchMethod(Invocation invocation) => null;
}

Future<frb_catalogue.ProbedRemoteModelCapabilities> _stubProbeEndpoint({
  required String preset,
  required String endpointUrl,
  required String remoteModelId,
  String? apiKey,
  String? customDisplayName,
}) async =>
    const _DummyProbedCapabilities();

void _resetRustLibForTest() {
  final dynamic instance = RustLib.instance;
  instance.resetState();
}

final class _FakeRealBridgeRustLibApi implements RustLibApiImpl {
  _FakeRealBridgeRustLibApi({required this.currentDto});

  frb_config.ConfigOverviewDto currentDto;
  Stream<frb_config.ConfigOverviewSnapshot> configUpdates =
      const Stream<frb_config.ConfigOverviewSnapshot>.empty();
  final List<frb_catalogue.RemoteModelRegistrationDto> addedRemoteModels =
      <frb_catalogue.RemoteModelRegistrationDto>[];
  final List<String> removedRemoteModelIds = <String>[];
  int snapshotCalls = 0;

  void resetForTest(frb_config.ConfigOverviewDto dto) {
    currentDto = dto;
    configUpdates = const Stream<frb_config.ConfigOverviewSnapshot>.empty();
    addedRemoteModels.clear();
    removedRemoteModelIds.clear();
    snapshotCalls = 0;
  }

  @override
  Future<frb_config.ConfigOverviewSnapshot>
      crateApiConfigConfigSnapshot() async {
    snapshotCalls += 1;
    return const _DummyConfigOverviewSnapshot();
  }

  @override
  frb_config.ConfigOverviewDto crateApiConfigSnapshotToDto({
    required frb_config.ConfigOverviewSnapshot snapshot,
  }) =>
      currentDto;

  @override
  Stream<frb_config.ConfigOverviewSnapshot> crateApiConfigConfigStream() =>
      configUpdates;

  @override
  Future<String> crateApiCatalogueAddRemoteCatalogueModel({
    required frb_catalogue.RemoteModelRegistrationDto dto,
  }) async {
    addedRemoteModels.add(dto);
    final String id = '${dto.preset}/${dto.remoteModelId}';
    currentDto = copyDto(
      currentDto,
      remoteModels: <frb_config.ConfigRemoteModelEntryDto>[
        for (final frb_config.ConfigRemoteModelEntryDto existing
            in currentDto.remoteModels)
          if (existing.id != id) existing,
        frb_config.ConfigRemoteModelEntryDto(
          id: id,
          displayName: dto.displayName ?? id,
          preset: dto.preset,
          endpointUrl: dto.endpointUrl,
          remoteModelId: dto.remoteModelId,
          hasApiKey: dto.apiKey != null && dto.apiKey!.trim().isNotEmpty,
          contextWindow: dto.contextWindow,
          candidateTiers: const <String>[],
          useCaseTags: dto.useCaseTags,
        ),
      ],
    );
    return id;
  }

  @override
  Future<bool> crateApiCatalogueRemoveRemoteCatalogueModel({
    required String id,
  }) async {
    removedRemoteModelIds.add(id);
    final int before = currentDto.remoteModels.length;
    currentDto = copyDto(
      currentDto,
      remoteModels: <frb_config.ConfigRemoteModelEntryDto>[
        for (final frb_config.ConfigRemoteModelEntryDto existing
            in currentDto.remoteModels)
          if (existing.id != id) existing,
      ],
    );
    return currentDto.remoteModels.length < before;
  }

  @override
  dynamic noSuchMethod(Invocation invocation) =>
      throw UnimplementedError('Unexpected FRB call: ${invocation.memberName}');
}

final class _RecordingTierGateway
    implements SettingsConfigGateway, SettingsTierPatchReceiver {
  _RecordingTierGateway(this.current);

  frb_config.ConfigOverviewDto current;
  final List<dynamic> recordedPatches = <dynamic>[];
  final StreamController<frb_config.ConfigOverviewDto> updatesController =
      StreamController<frb_config.ConfigOverviewDto>.broadcast();

  @override
  Future<frb_config.ConfigOverviewDto> snapshot() async => current;

  @override
  Future<frb_config.ConfigOverviewDto> apply(SettingsPatch patch) async {
    recordedPatches.add(patch);
    current = RecordingConfigGateway.reduceCommonPatches(current, patch);
    return current;
  }

  @override
  Future<frb_config.ConfigOverviewDto> handleTierPatch(dynamic patch) async {
    recordedPatches.add(patch);
    return current;
  }

  @override
  Stream<frb_config.ConfigOverviewDto> updates() => updatesController.stream;
}

final class _ScriptedStreamGateway implements SettingsConfigGateway {
  _ScriptedStreamGateway(this.current, this._streams);

  frb_config.ConfigOverviewDto current;
  final List<Stream<frb_config.ConfigOverviewDto>> _streams;
  int updatesCallCount = 0;
  int snapshotCalls = 0;

  @override
  Future<frb_config.ConfigOverviewDto> snapshot() async {
    snapshotCalls += 1;
    return current;
  }

  @override
  Future<frb_config.ConfigOverviewDto> apply(SettingsPatch patch) async =>
      current;

  @override
  Stream<frb_config.ConfigOverviewDto> updates() {
    final int index = updatesCallCount < _streams.length
        ? updatesCallCount
        : _streams.length - 1;
    updatesCallCount += 1;
    return _streams[index];
  }
}

final class _ThrowingNonConfigErrorGateway implements SettingsConfigGateway {
  _ThrowingNonConfigErrorGateway(this.current);

  frb_config.ConfigOverviewDto current;
  Object? nextApplyError;
  Type? failPatchType;
  Completer<void>? firstApplyGate;
  final StreamController<frb_config.ConfigOverviewDto> updatesController =
      StreamController<frb_config.ConfigOverviewDto>.broadcast();

  @override
  Future<frb_config.ConfigOverviewDto> snapshot() async => current;

  @override
  Future<frb_config.ConfigOverviewDto> apply(SettingsPatch patch) async {
    final Completer<void>? gate = firstApplyGate;
    if (gate != null) {
      firstApplyGate = null;
      await gate.future;
    }
    final Object? err = nextApplyError;
    if (err != null &&
        (failPatchType == null || patch.runtimeType == failPatchType)) {
      nextApplyError = null;
      failPatchType = null;
      throw err;
    }
    current = RecordingConfigGateway.reduceCommonPatches(current, patch);
    return current;
  }

  @override
  Stream<frb_config.ConfigOverviewDto> updates() => updatesController.stream;
}

final class _RecordingWorkerTransport implements WebWorkerRpcTransport {
  final List<Map<String, dynamic>> sentRequests = <Map<String, dynamic>>[];
  final StreamController<Map<String, dynamic>> responsesController =
      StreamController<Map<String, dynamic>>.broadcast();

  @override
  Future<void> sendRequestJson(Map<String, dynamic> req) async {
    sentRequests.add(req);
  }

  @override
  Stream<Map<String, dynamic>> get responses => responsesController.stream;

  @override
  void dispose() {
    responsesController.close();
  }
}

final class _SyncThrowingMirrorTokenStorage implements SecureTokenStorage {
  @override
  StorageSecurityMode get securityMode => StorageSecurityMode.encryptedKeystore;
  @override
  List<String> get auditLog => const <String>[];
  @override
  Future<String?> readToken(SecureTokenKey key) async => null;
  @override
  Future<void> writeToken(SecureTokenKey key, String token) =>
      throw StateError('Synchronous keystore lock for ${key.wireName}');
  @override
  Future<void> saveToken(SecureTokenKey key, String token) =>
      writeToken(key, token);
  @override
  Future<void> deleteToken(SecureTokenKey key) =>
      throw StateError('Synchronous keystore delete lock for ${key.wireName}');
  @override
  Future<void> writeBearerToken(String t) =>
      writeToken(SecureTokenKey.apiBearerToken, t);
  @override
  Future<String?> readBearerToken() => readToken(SecureTokenKey.apiBearerToken);
  @override
  Future<void> deleteBearerToken() =>
      deleteToken(SecureTokenKey.apiBearerToken);
  @override
  Future<void> writeHfBearerToken(String t) =>
      writeToken(SecureTokenKey.hfBearerToken, t);
  @override
  Future<String?> readHfBearerToken() =>
      readToken(SecureTokenKey.hfBearerToken);
  @override
  Future<void> deleteHfBearerToken() =>
      deleteToken(SecureTokenKey.hfBearerToken);
  @override
  Future<void> writeHfMirrorUrl(String url) =>
      writeToken(SecureTokenKey.hfMirrorUrl, url);
  @override
  Future<String?> readHfMirrorUrl() => readToken(SecureTokenKey.hfMirrorUrl);
  @override
  Future<void> deleteHfMirrorUrl() => deleteToken(SecureTokenKey.hfMirrorUrl);
}

void main() {
  final _FakeRealBridgeRustLibApi sharedFakeRealApi =
      _FakeRealBridgeRustLibApi(currentDto: baseConfigDto);

  group('Wave 3E Part-2E Adversarial Gate R Regression Suite', () {
    test(
      'Gate R [P1-A.1]: UnifiedTierCatalogueNotifier.setActiveTierModel performs field-scoped rollback without wiping concurrent sibling mutators or persisting rolled-back values',
      () async {
        final _RecordingTierGateway gateway =
            _RecordingTierGateway(baseConfigDto);
        addTearDown(gateway.updatesController.close);
        final Completer<void> failSmallCloudGate = Completer<void>();

        final UnifiedTierCatalogueNotifier notifier =
            UnifiedTierCatalogueNotifier(
          gateway: gateway,
          probeRemoteEndpointFfi: _stubProbeEndpoint,
          setActiveTierModelFfi: ({
            required String tier,
            String? modelId,
          }) async {
            if (tier == ModelTierSlotOption.smallCloud.slug &&
                modelId == 'openai/gpt-4.1-mini') {
              await failSmallCloudGate.future;
              throw StateError('Simulated FFI failure for small_cloud');
            }
            return const _DummyActiveTierRoster();
          },
        );
        addTearDown(notifier.dispose);
        await notifier.reload();

        await notifier.setActiveTierModel(
          ModelTierSlotOption.largeCloud,
          'cloud:google/gemini-2.5-pro',
        );
        gateway.recordedPatches.clear();

        final Future<void> failingTierOp = notifier.setActiveTierModel(
          ModelTierSlotOption.smallCloud,
          'cloud:openai/gpt-4.1-mini',
        );
        await Future<void>.delayed(const Duration(milliseconds: 10));

        notifier.setForceCpuExecution(true);
        notifier.setModelSizeTierTag(
            'local/qwen3-4b', ModelTierSlotOption.small);
        notifier.setModelContextLength('local/qwen3-4b', 32768);
        final Future<void> subagentFuture = notifier.setSubagentRoleTier(
          'coder',
          ModelTierSlotOption.large,
        );
        notifier.syncOnboardingTierSelections(
          readyLocalModelIds: const <String>['local/qwen3-1.7b'],
        );
        final String probeSummary = await notifier.probeRemoteModelEndpoint(
          preset: CloudProviderPresetOption.openai,
          endpointUrl: 'https://api.openai.com/v1',
          remoteModelId: 'gpt-4.1-mini',
        );

        failSmallCloudGate.complete();
        await expectLater(failingTierOp, throwsStateError);
        await subagentFuture;
        await Future<void>.delayed(const Duration(milliseconds: 20));

        expect(
          notifier.state.activeTierRoster[ModelTierSlotOption.smallCloud],
          isNull,
        );
        expect(
          notifier.state.activeTierRoster[ModelTierSlotOption.largeCloud],
          'cloud:google/gemini-2.5-pro',
        );
        expect(notifier.state.forceCpuExecution, isTrue);
        expect(
          notifier.state.activeTierRoster[ModelTierSlotOption.small],
          'local/qwen3-4b',
        );
        expect(
          notifier.state.modelSizeTierTags['local/qwen3-4b'],
          ModelTierSlotOption.small,
        );
        expect(notifier.state.modelContextLengths['local/qwen3-4b'], 32768);
        expect(notifier.state.subagentTierMatrix['coder'],
            ModelTierSlotOption.large);
        expect(
          notifier.state.activeTierRoster[ModelTierSlotOption.tiny],
          'local/qwen3-1.7b',
        );
        expect(notifier.state.lastProbeSummary, probeSummary);

        ModelTierSlotActivePatch lastActiveFor(ModelTierSlotOption slot) =>
            gateway.recordedPatches
                .whereType<ModelTierSlotActivePatch>()
                .lastWhere((p) => p.slot == slot.slug);
        expect(lastActiveFor(ModelTierSlotOption.smallCloud).modelId, isNull);
        expect(
          lastActiveFor(ModelTierSlotOption.small).modelId,
          'local/qwen3-4b',
        );
        expect(
          lastActiveFor(ModelTierSlotOption.tiny).modelId,
          'local/qwen3-1.7b',
        );

        final SubagentRoleTierPatch lastCoderPatch = gateway.recordedPatches
            .whereType<SubagentRoleTierPatch>()
            .lastWhere((p) => p.role == 'coder');
        expect(lastCoderPatch.slot, ModelTierSlotOption.large.slug);

        gateway.current = copyDto(
          gateway.current,
          activeModelTiers: const <frb_config.ConfigActiveTierEntryDto>[
            frb_config.ConfigActiveTierEntryDto(
              slot: 'small_cloud',
              modelId: 'anthropic/claude-haiku-4-5',
            ),
            frb_config.ConfigActiveTierEntryDto(
              slot: 'small',
              modelId: 'local/stale-snapshot-model',
            ),
          ],
        );
        await notifier.reload();
        expect(
          notifier.state.activeTierRoster[ModelTierSlotOption.smallCloud],
          equals('cloud:anthropic/claude-haiku-4-5'),
        );
        expect(
          notifier.state.activeTierRoster[ModelTierSlotOption.small],
          equals('local/qwen3-4b'),
        );
      },
    );

    test(
      'Gate R [P1-A.2]: UnifiedTierCatalogueNotifier.toggleOsSystemModelEnabled performs field-scoped rollback without wiping concurrent sibling mutators or persisting rolled-back values',
      () async {
        final _RecordingTierGateway gateway =
            _RecordingTierGateway(baseConfigDto);
        addTearDown(gateway.updatesController.close);
        final Completer<void> failOsToggleGate = Completer<void>();

        final UnifiedTierCatalogueNotifier notifier =
            UnifiedTierCatalogueNotifier(
          gateway: gateway,
          probeRemoteEndpointFfi: _stubProbeEndpoint,
          setOsSystemModelEnabledFfi: ({
            required String id,
            required bool enabled,
          }) async {
            await failOsToggleGate.future;
            throw StateError('Simulated OS NPU toggle failure for $id');
          },
        );
        addTearDown(notifier.dispose);
        await notifier.reload();

        await notifier.setActiveTierModel(
          ModelTierSlotOption.tiny,
          'os/android-gemini-nano',
        );
        gateway.recordedPatches.clear();

        final Future<void> failingOsToggle =
            notifier.toggleOsSystemModelEnabled(
          'os/android-gemini-nano',
          false,
        );
        await Future<void>.delayed(const Duration(milliseconds: 10));

        notifier.setForceCpuExecution(true);
        notifier.setModelSizeTierTag(
          'local/qwen3-8b',
          ModelTierSlotOption.medium,
        );
        notifier.setModelContextLength('local/qwen3-8b', 65536);
        final Future<void> subagentFuture = notifier.setSubagentRoleTier(
          'reviewer',
          ModelTierSlotOption.xlarge,
        );
        await notifier.probeRemoteModelEndpoint(
          preset: CloudProviderPresetOption.anthropic,
          endpointUrl: 'https://api.anthropic.com/v1',
          remoteModelId: 'claude-sonnet-4-5',
        );

        failOsToggleGate.complete();
        await failingOsToggle;
        await subagentFuture;
        await Future<void>.delayed(const Duration(milliseconds: 20));

        expect(
          notifier.state.osSystemModelsEnabled['os/android-gemini-nano'],
          isTrue,
        );
        expect(
          notifier.state.activeTierRoster[ModelTierSlotOption.tiny],
          equals('os/android-gemini-nano'),
        );
        expect(notifier.state.forceCpuExecution, isTrue);
        expect(
          notifier.state.activeTierRoster[ModelTierSlotOption.medium],
          'local/qwen3-8b',
        );
        expect(notifier.state.modelContextLengths['local/qwen3-8b'], 65536);
        expect(
          notifier.state.subagentTierMatrix['reviewer'],
          ModelTierSlotOption.xlarge,
        );
        expect(notifier.state.lastProbeSummary, isNotNull);

        final SubagentRoleTierPatch lastReviewer = gateway.recordedPatches
            .whereType<SubagentRoleTierPatch>()
            .lastWhere((p) => p.role == 'reviewer');
        expect(lastReviewer.slot, ModelTierSlotOption.xlarge.slug);
        final ModelTierSlotActivePatch lastMedium = gateway.recordedPatches
            .whereType<ModelTierSlotActivePatch>()
            .lastWhere((p) => p.slot == ModelTierSlotOption.medium.slug);
        expect(lastMedium.modelId, 'local/qwen3-8b');
      },
    );

    test(
      'Gate R [P1-B.1]: UnifiedTierCatalogueNotifier._ensureGatewaySubscribed clears dead subscription on error/done and guards against stale stream onDone',
      () async {
        final StreamController<frb_config.ConfigOverviewDto> preInitStream =
            StreamController<frb_config.ConfigOverviewDto>();
        final StreamController<frb_config.ConfigOverviewDto> secondStream =
            StreamController<frb_config.ConfigOverviewDto>();
        final StreamController<frb_config.ConfigOverviewDto> thirdStream =
            StreamController<frb_config.ConfigOverviewDto>.broadcast();
        addTearDown(thirdStream.close);

        final _ScriptedStreamGateway gateway = _ScriptedStreamGateway(
          baseConfigDto,
          <Stream<frb_config.ConfigOverviewDto>>[
            preInitStream.stream,
            secondStream.stream,
            thirdStream.stream,
          ],
        );

        final UnifiedTierCatalogueNotifier notifier =
            UnifiedTierCatalogueNotifier(gateway: gateway);
        addTearDown(notifier.dispose);
        await Future<void>.delayed(const Duration(milliseconds: 20));
        expect(gateway.updatesCallCount, equals(1));

        // Pre-init stream closes cleanly (onDone only) -> must clear _gatewaySubscription
        await preInitStream.close();
        await Future<void>.delayed(const Duration(milliseconds: 10));

        await notifier.reload();
        expect(
          gateway.updatesCallCount,
          equals(2),
          reason:
              'Closed pre-init stream must clear _gatewaySubscription so reload() re-subscribes',
        );

        // Second stream emits error (clearing _gatewaySubscription), reload installs thirdStream,
        // and then secondStream closes late -> stale onDone must NOT clear thirdStream!
        secondStream.addError(StateError('Transient stream error'));
        await Future<void>.delayed(const Duration(milliseconds: 10));
        expect(secondStream.hasListener, isFalse);

        await notifier.reload();
        expect(gateway.updatesCallCount, equals(3));

        await secondStream.close();
        await Future<void>.delayed(const Duration(milliseconds: 10));

        thirdStream.add(
          copyDto(
            baseConfigDto,
            remoteModels: const <frb_config.ConfigRemoteModelEntryDto>[
              frb_config.ConfigRemoteModelEntryDto(
                id: 'openai/gpt-4.1',
                displayName: 'GPT-4.1 Live',
                preset: 'openai',
                endpointUrl: 'https://api.openai.com/v1',
                remoteModelId: 'gpt-4.1',
                hasApiKey: true,
                candidateTiers: <String>['large_cloud'],
                useCaseTags: <String>['coding'],
              ),
            ],
          ),
        );
        await Future<void>.delayed(const Duration(milliseconds: 10));
        expect(
          notifier.state.cloudCatalogueModels,
          containsPair('cloud:openai/gpt-4.1', 'GPT-4.1 Live'),
        );

        // Fresh thirdStream subscription MUST still be latched
        await notifier.reload();
        expect(
          gateway.updatesCallCount,
          equals(3),
          reason:
              'Stale prior stream close must never clear a freshly installed subscription',
        );
      },
    );

    test(
      'Gate R [P1-C]: ConfigProjectionNotifier._applyQueued rolls back optimistic state to _lastProjectedDto on non-SettingsConfigError and rethrows',
      () async {
        final _ThrowingNonConfigErrorGateway gateway =
            _ThrowingNonConfigErrorGateway(
          copyDto(
            baseConfigDto,
            themeMode: AppThemeMode.lightsOut.wireName,
            temperature: 0.3,
          ),
        );
        addTearDown(gateway.updatesController.close);

        final ConfigProjectionNotifier notifier = ConfigProjectionNotifier(
          gateway: gateway,
          secureTokenStorage: KeystoreSecureTokenStorage(
            forceVolatileTestMode: true,
            testVaultDelegate: InMemoryTestVaultDelegate(),
          ),
        );
        addTearDown(() {
          if (notifier.mounted) notifier.dispose();
        });
        await notifier.initialLoad;
        expect(notifier.state.themeMode, AppThemeMode.lightsOut);
        expect(notifier.state.temperature, closeTo(0.3, 1e-6));

        gateway.nextApplyError = StateError('Unexpected FFI StateError');
        await expectLater(
          () => notifier.setThemeMode(AppThemeMode.dark),
          throwsStateError,
        );
        expect(notifier.state.themeMode, AppThemeMode.lightsOut);

        gateway.nextApplyError = ArgumentError('Unexpected ArgumentError');
        await expectLater(
          () => notifier.setTemperature(1.4),
          throwsArgumentError,
        );
        expect(notifier.state.temperature, closeTo(0.3, 1e-6));

        final Completer<void> p1Gate = Completer<void>();
        gateway.firstApplyGate = p1Gate;
        gateway.failPatchType = SamplingTemperaturePatch;
        gateway.nextApplyError = StateError('Pipelined P2 failure');
        final Future<void> p1 = notifier.setThemeMode(AppThemeMode.dark);
        final Future<void> p2Expect =
            expectLater(notifier.setTemperature(1.4), throwsStateError);
        p1Gate.complete();
        await p1;
        await p2Expect;
        expect(notifier.state.themeMode, AppThemeMode.dark);
        expect(notifier.state.temperature, closeTo(0.3, 1e-6));

        final Completer<void> postureGate = Completer<void>();
        gateway.firstApplyGate = postureGate;
        final Future<void> postureFuture = notifier
            .applyPermissionsPosture(SettingsPermissionsPosture.strictReadOnly);
        notifier.dispose();
        postureGate.complete();
        await postureFuture;
      },
    );

    test(
      'Gate R [P1-D.1a]: Uninitialized FrbSettingsConfigGateway throws ConfigStoreUnavailable and unsupported gateways fail loudly on remote model patches',
      () async {
        const frb_config.ConfigRemoteModelEntryDto sampleEntry =
            frb_config.ConfigRemoteModelEntryDto(
          id: 'openai/gpt-4.1-mini',
          displayName: 'GPT-4.1 Mini',
          preset: 'openai',
          endpointUrl: 'https://api.openai.com/v1',
          remoteModelId: 'gpt-4.1-mini',
          hasApiKey: false,
          contextWindow: 128000,
          candidateTiers: <String>['small_cloud'],
          useCaseTags: <String>['coding'],
        );

        expect(isRealRustLibBridgeReady, isFalse);
        await expectLater(
          () => const FrbSettingsConfigGateway().applyPatch(
            SettingsTierPatch.upsertRemoteModel(sampleEntry),
          ),
          throwsA(isA<ConfigStoreUnavailable>()),
        );
        await expectLater(
          () => const FrbSettingsConfigGateway().applyPatch(
            SettingsTierPatch.removeRemoteModel('openai/gpt-4.1-mini'),
          ),
          throwsA(isA<ConfigStoreUnavailable>()),
        );

        final RecordingConfigGateway unsupportedGateway =
            RecordingConfigGateway(current: baseConfigDto);
        addTearDown(unsupportedGateway.external.close);
        await expectLater(
          () => unsupportedGateway.applyPatch(
            SettingsTierPatch.upsertRemoteModel(sampleEntry),
          ),
          throwsA(isA<UnsupportedError>()),
        );
        await expectLater(
          () => unsupportedGateway.applyPatch(
            SettingsTierPatch.removeRemoteModel('openai/gpt-4.1-mini'),
          ),
          throwsA(isA<UnsupportedError>()),
        );
        final BrowserSettingsConfigGateway browserGw =
            BrowserSettingsConfigGateway();
        addTearDown(browserGw.dispose);
        await expectLater(
          () => browserGw.handleTierPatch(Object()),
          throwsArgumentError,
        );
      },
    );

    test(
      'Gate R [P1-D.2]: BrowserSettingsConfigGateway._migrateLegacyLocalStorageToOpfs migrates remoteModels, activeModelTiers, and subagentRoleTiers alongside existing keys',
      () async {
        const BrowserConfigStorage storage = BrowserConfigStorage();
        storage.write(_kBrowserConfigStorageKey, '');
        final BrowserSettingsConfigGateway seedGateway =
            BrowserSettingsConfigGateway(storage: storage);
        await seedGateway.handleTierPatch(
          SettingsTierPatch.upsertRemoteModel(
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
          ),
        );
        await seedGateway.handleTierPatch(
          SettingsTierPatch.modelTierSlotActive(
            'large_cloud',
            'anthropic/claude-sonnet-4-5',
          ),
        );
        await seedGateway.handleTierPatch(
          SettingsTierPatch.subagentRoleTier('coder', 'large_cloud'),
        );
        await seedGateway.apply(const ThemeModePatch(AppThemeMode.dark));
        seedGateway.dispose();

        final _RecordingWorkerTransport workerTransport =
            _RecordingWorkerTransport();
        final BrowserSettingsConfigGateway migratingGateway =
            BrowserSettingsConfigGateway(
          storage: storage,
          transport: workerTransport,
        );
        addTearDown(() {
          migratingGateway.dispose();
          workerTransport.dispose();
        });

        final Map<String, dynamic> migrationReq =
            workerTransport.sentRequests.firstWhere(
          (req) => req['type'] == 'config_apply_key_values',
        );
        final List<List<dynamic>> entries =
            (migrationReq['entries'] as List<dynamic>).cast<List<dynamic>>();
        final Map<String, dynamic> migratedByKey = <String, dynamic>{
          for (final List<dynamic> pair in entries) pair[0] as String: pair[1],
        };

        expect(migratedByKey['ui.theme_mode'], equals('dark'));
        final List<List<dynamic>> remoteEntries = entries
            .where((pair) => pair[0] == 'model_tiers.upsert_remote_model')
            .toList();
        expect(remoteEntries, hasLength(1));
        expect(
          remoteEntries.single[1],
          equals(<String, dynamic>{
            'id': 'anthropic/claude-sonnet-4-5',
            'display_name': 'Claude Sonnet 4.5',
            'preset': 'anthropic',
            'endpoint_url': 'https://api.anthropic.com/v1',
            'remote_model_id': 'claude-sonnet-4-5',
            'context_window': 200000,
            'candidate_tiers': <String>['large_cloud'],
            'use_case_tags': <String>['coding'],
          }),
        );
        expect(
          migratedByKey['model_tiers.active.large_cloud'],
          equals('anthropic/claude-sonnet-4-5'),
        );
        expect(
          migratedByKey['model_tiers.subagent_role_tiers.coder'],
          equals('large_cloud'),
        );

        final List<String> logs = <String>[];
        final void Function(String?, {int? wrapWidth}) origDebugPrint =
            debugPrint;
        debugPrint = (String? msg, {int? wrapWidth}) {
          if (msg != null) logs.add(msg);
        };
        addTearDown(() => debugPrint = origDebugPrint);
        workerTransport.responsesController.add(<String, dynamic>{
          'type': 'error',
          'request_id': 999,
          'error': 'Simulated OPFS write failure',
        });
        await Future<void>.delayed(const Duration(milliseconds: 10));
        expect(
          logs.any((String m) => m.contains('Simulated OPFS write failure')),
          isTrue,
        );
      },
    );

    test(
      'Gate R [P2-A]: TomlConfigMutator.overlayJson guards rawValue.isFinite before every .toInt() and signals onFieldCorrupted on NaN/Infinity',
      () {
        final frb_config.ConfigOverviewDto base =
            TomlConfigMutator.defaultDto();
        int corruptedCount = 0;

        final frb_config.ConfigOverviewDto overlaid =
            TomlConfigMutator.overlayJson(
          base,
          <String, dynamic>{
            'maxContextLength': double.nan,
            'maxOutputTokens': double.infinity,
            'sampling': <String, dynamic>{
              'max_output_tokens': double.negativeInfinity,
            },
            'remoteModels': <Map<String, dynamic>>[
              <String, dynamic>{
                'id': 'openai/gpt-4.1',
                'contextWindow': double.nan,
              },
              <String, dynamic>{
                'id': 'anthropic/claude-sonnet-4-5',
                'contextWindow': double.infinity,
              },
              <String, dynamic>{
                'id': 'google/gemini-2.5-pro',
                'contextWindow': double.negativeInfinity,
              },
            ],
          },
          onFieldCorrupted: () {
            corruptedCount += 1;
          },
        );

        expect(overlaid.maxContextLength, equals(base.maxContextLength));
        expect(overlaid.maxOutputTokens, equals(base.maxOutputTokens));
        expect(overlaid.remoteModels, hasLength(3));
        expect(overlaid.remoteModels[0].contextWindow, isNull);
        expect(overlaid.remoteModels[1].contextWindow, isNull);
        expect(overlaid.remoteModels[2].contextWindow, isNull);
        expect(corruptedCount, greaterThanOrEqualTo(5));
      },
    );

    test(
      'Gate R [P2-B]: ConfigProjectionNotifier guards mounted after await _subscription?.cancel() and never touches loadState or snapshot post-dispose',
      () async {
        final Completer<void> cancelCompleter = Completer<void>();
        final StreamController<frb_config.ConfigOverviewDto> slowCancelStream =
            StreamController<frb_config.ConfigOverviewDto>(
          onCancel: () => cancelCompleter.future,
        );

        final _ScriptedStreamGateway gateway = _ScriptedStreamGateway(
          baseConfigDto,
          <Stream<frb_config.ConfigOverviewDto>>[slowCancelStream.stream],
        );
        final ConfigProjectionNotifier notifier = ConfigProjectionNotifier(
          gateway: gateway,
          secureTokenStorage: KeystoreSecureTokenStorage(
            forceVolatileTestMode: true,
            testVaultDelegate: InMemoryTestVaultDelegate(),
          ),
        );
        await notifier.initialLoad;
        expect(gateway.snapshotCalls, equals(1));
        expect(notifier.loadState.state, isA<SettingsReady>());

        final List<SettingsLoadState> postDisposeTransitions =
            <SettingsLoadState>[];
        bool isDisposed = false;
        final RemoveListener removeLoadListener =
            notifier.loadState.addListener((SettingsLoadState next) {
          if (isDisposed) {
            postDisposeTransitions.add(next);
          }
        }, fireImmediately: false);
        addTearDown(removeLoadListener);

        final Future<void> reloadFuture = notifier.reload();
        await Future<void>.delayed(const Duration(milliseconds: 10));

        isDisposed = true;
        notifier.dispose();
        cancelCompleter.complete();
        await reloadFuture;
        await slowCancelStream.close();

        expect(
          gateway.snapshotCalls,
          equals(1),
          reason:
              'Disposing during await _subscription?.cancel() must abort before calling snapshot()',
        );
        expect(
          postDisposeTransitions,
          isEmpty,
          reason:
              'Disposing during await _subscription?.cancel() must not mutate loadState',
        );
      },
    );

    test(
      'Gate R [P2-C]: Both _extractCanonicalEndpointHost and isValidRemoteHttpEndpointUrl reject backslashes, whitespace/control chars, @ userinfo, and multiple/leading dots',
      () {
        const List<String> invalidEndpoints = <String>[
          r'https://generativelanguage.googleapis.com\@evil.com/v1beta',
          r'https://api.openai.com\v1',
          r'https://api.openai.com/v1?x=a\b',
          'https://api.openai.com/v1 path',
          'https://api.openai.com/v1\tpath',
          'https://api.openai.com/v1\x00',
          'https://api.openai.com/v1\x7f',
          'https://generativelanguage.googleapis.com@evil.com/v1beta',
          'https://user:pass@api.openai.com/v1',
          'https://@api.openai.com/v1',
          'https://generativelanguage.googleapis.com../v1beta',
          'https://api.openai.com..',
          'https://api..openai.com/v1',
          'https://.api.openai.com/v1',
          'https://.',
          'https://api.openai.com:0/v1',
          'https://api.openai.com:65536/v1',
        ];

        for (final String url in invalidEndpoints) {
          expect(
            isValidRemoteHttpEndpointUrl(url),
            isFalse,
            reason: 'isValidRemoteHttpEndpointUrl must reject: $url',
          );
          expect(
            CloudProviderPresetOption.detectFromUrlAndToken(
              url: url,
              token: 'AIzaSyTestShouldNotFallbackWhenUrlNonEmpty',
            ),
            equals(CloudProviderPresetOption.flmServe),
            reason: '_extractCanonicalEndpointHost must reject: $url',
          );
        }

        const List<String> validEndpoints = <String>[
          'https://generativelanguage.googleapis.com./v1beta',
          'https://api.openai.com:8443/v1',
          'http://127.0.0.1:8080/v1',
          'http://[::1]:8080/v1',
        ];
        for (final String url in validEndpoints) {
          expect(
            isValidRemoteHttpEndpointUrl(url),
            isTrue,
            reason: 'isValidRemoteHttpEndpointUrl must accept: $url',
          );
        }
      },
    );

    testWidgets(
      'Gate R [P2-D]: HubConfigCard preserves synchronous _persistMirrorToSecureStorage _endpointError without _applyHubPatch wiping it',
      (WidgetTester tester) async {
        final BrowserSettingsConfigGateway gateway =
            BrowserSettingsConfigGateway();
        addTearDown(gateway.dispose);

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(gateway),
            secureTokenStorageProvider
                .overrideWithValue(_SyncThrowingMirrorTokenStorage()),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: HubConfigCard(gateway: gateway),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(HubConfigCard.presetHfMirrorKey));
        await tester.pumpAndSettle();
        expect(
          find.byKey(HubConfigCard.endpointErrorTextKey),
          findsOneWidget,
          reason:
              '_applyHubPatch must not wipe synchronous _persistMirrorToSecureStorage error on preset tap',
        );

        await tester.enterText(
          find.byKey(HubConfigCard.endpointFieldKey),
          'https://mirror.internal.example.com',
        );
        await tester.pump(HubConfigCard.persistenceDebounceDuration);
        await tester.pumpAndSettle();
        expect(
          find.byKey(HubConfigCard.endpointErrorTextKey),
          findsOneWidget,
          reason:
              '_applyHubPatch must not wipe synchronous _persistMirrorToSecureStorage error on text change',
        );
      },
    );

    testWidgets(
      'Gate R [P1-B.2]: FlmApp reloads settingsProvider when bootstrap finishes after pre-RustLib BrowserSettingsConfigGateway hydration',
      (WidgetTester tester) async {
        addTearDown(_resetRustLibForTest);
        const BrowserConfigStorage storage = BrowserConfigStorage();
        storage.write(
          _kBrowserConfigStorageKey,
          '{"activePreset":"concise","themeMode":"light"}',
        );
        final BrowserSettingsConfigGateway gateway =
            BrowserSettingsConfigGateway(storage: storage);
        addTearDown(gateway.dispose);

        final Completer<void> bootstrapCompleter = Completer<void>();
        final StreamController<frb_config.ConfigOverviewSnapshot>
            liveRustUpdates =
            StreamController<frb_config.ConfigOverviewSnapshot>.broadcast();
        addTearDown(liveRustUpdates.close);

        sharedFakeRealApi.resetForTest(
          copyDto(
            baseConfigDto,
            activePreset: 'rust_ace',
            themeMode: 'dark',
          ),
        );
        sharedFakeRealApi.configUpdates = liveRustUpdates.stream;

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            settingsConfigGatewayProvider.overrideWithValue(gateway),
            secureTokenStorageProvider.overrideWithValue(
              KeystoreSecureTokenStorage(
                forceVolatileTestMode: true,
                testVaultDelegate: InMemoryTestVaultDelegate(),
              ),
            ),
            appStartupProvider.overrideWith(
              (Ref ref) => AppStartupController.bootstrapping(
                maxSplashDuration: const Duration(milliseconds: 40),
                bootstrapTask: (_) async {
                  await bootstrapCompleter.future;
                  if (!RustLib.instance.initialized) {
                    RustLib.initMock(api: sharedFakeRealApi);
                  }
                },
              ),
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

        await tester.pump(const Duration(milliseconds: 60));
        await tester.pump(const Duration(milliseconds: 20));

        expect(isRealRustLibBridgeReady, isFalse);
        expect(container.read(settingsLoadStateProvider), isA<SettingsReady>());
        expect(
            container.read(settingsProvider).activePreset, equals('concise'));

        bootstrapCompleter.complete();
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 50));

        expect(isRealRustLibBridgeReady, isTrue);
        expect(
          sharedFakeRealApi.snapshotCalls,
          greaterThanOrEqualTo(1),
          reason:
              'reload() must call live Rust configSnapshot() once bridge is ready',
        );
        expect(
          container.read(settingsProvider).activePreset,
          equals('rust_ace'),
          reason:
              'FlmApp must reload settingsProvider after WASM RustLib.init() even when localStorage already marked SettingsReady',
        );

        sharedFakeRealApi.currentDto = copyDto(
          sharedFakeRealApi.currentDto,
          activePreset: 'code_architect',
        );
        liveRustUpdates.add(const _DummyConfigOverviewSnapshot());
        await tester.pump(const Duration(milliseconds: 20));
        expect(
          container.read(settingsProvider).activePreset,
          equals('code_architect'),
        );
      },
    );

    test(
      'Gate R [P1-D.1b]: Initialized FrbSettingsConfigGateway forwards UpsertRemoteModelPatch and RemoveRemoteModelPatch to Rust catalogue FFI',
      () async {
        addTearDown(_resetRustLibForTest);
        sharedFakeRealApi.resetForTest(baseConfigDto);
        if (!RustLib.instance.initialized) {
          RustLib.initMock(api: sharedFakeRealApi);
        }
        expect(isRealRustLibBridgeReady, isTrue);

        const frb_config.ConfigRemoteModelEntryDto sampleEntry =
            frb_config.ConfigRemoteModelEntryDto(
          id: 'openai/gpt-4.1-mini',
          displayName: 'GPT-4.1 Mini',
          preset: 'openai',
          endpointUrl: 'https://api.openai.com/v1',
          remoteModelId: 'gpt-4.1-mini',
          hasApiKey: false,
          contextWindow: 128000,
          candidateTiers: <String>['small_cloud'],
          useCaseTags: <String>['coding'],
        );

        final frb_config.ConfigOverviewDto afterUpsert =
            await const FrbSettingsConfigGateway().applyPatch(
          SettingsTierPatch.upsertRemoteModel(sampleEntry),
        );
        expect(sharedFakeRealApi.addedRemoteModels, hasLength(1));
        expect(
          sharedFakeRealApi.addedRemoteModels.single.remoteModelId,
          equals('gpt-4.1-mini'),
        );
        expect(afterUpsert.remoteModels, hasLength(1));

        final frb_config.ConfigOverviewDto afterRemove =
            await const FrbSettingsConfigGateway().applyPatch(
          SettingsTierPatch.removeRemoteModel('cloud:openai/gpt-4.1-mini'),
        );
        expect(
          sharedFakeRealApi.removedRemoteModelIds,
          equals(<String>['openai/gpt-4.1-mini']),
        );
        expect(afterRemove.remoteModels, isEmpty);
      },
    );
  });
}

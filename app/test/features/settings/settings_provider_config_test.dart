import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/tts_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme_mode.dart';
import 'package:ferrislm_app/src/features/settings/data/autoresume_policy.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_error.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_load_state.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:ferrislm_app/src/rust/api/mirror/errors.dart';
import 'package:ferrislm_app/src/features/settings/presentation/backend_picker.dart';

import '../../support/test_vault_delegate.dart';
import 'recording_config_gateway.dart';

void main() {
  late RecordingConfigGateway gateway;
  late KeystoreSecureTokenStorage tokens;

  ConfigProjectionNotifier build() =>
      ConfigProjectionNotifier(gateway: gateway, secureTokenStorage: tokens);

  setUp(() {
    gateway = RecordingConfigGateway(current: baseConfigDto);
    tokens = KeystoreSecureTokenStorage(
      forceVolatileTestMode: true,
      testVaultDelegate: InMemoryTestVaultDelegate(),
    );
  });

  tearDown(() async {
    await gateway.external.close();
  });

  group('ConfigProjectionNotifier — Rust config is the store of record', () {
    test(
      'initial state is projected from config_snapshot, not from defaults',
      () async {
        final ConfigProjectionNotifier notifier = build();
        addTearDown(notifier.dispose);

        await notifier.initialLoad;

        expect(notifier.loadState.state, isA<SettingsReady>());
        expect(notifier.state.themeMode, AppThemeMode.lightsOut);
        expect(notifier.state.autoresumePolicy, AutoresumePolicy.resumePrompt);
        expect(notifier.state.ttsResponseMode, TtsResponseMode.alwaysEnabled);
        expect(notifier.state.isRemoteBackend, isTrue);
        expect(notifier.state.remoteUrl, 'http://inference.internal:8084');
        expect(notifier.state.maxContextLength, 8192);
        expect(notifier.state.temperature, 0.3);
        expect(notifier.state.topP, 0.8);
        expect(notifier.state.maxOutputTokens, 2048);
        expect(notifier.state.seed, isNull);
        expect(notifier.state.activePreset, 'coder');
        expect(notifier.state.microphonePermissionGranted, isTrue);
        expect(notifier.state.backgroundServicePermissionGranted, isFalse);
        expect(notifier.state.enabledTools, <String, bool>{
          'calculator': true,
          'shell': true,
        });
        expect(notifier.state.mcpServers.keys, <String>['docs']);
        expect(
          notifier.state.mcpServers['docs']?.transportSummary,
          'http: https://docs.example/mcp',
        );
        expect(notifier.state.rustConfigProvenance, <String, String>{
          'routing.default': 'user',
        });
        expect(
          gateway.updatesSubscriptions,
          1,
          reason: 'config_stream must be subscribed once the snapshot is in',
        );
      },
    );

    test('a setter goes through config_apply and projects the reply', () async {
      final ConfigProjectionNotifier notifier = build();
      addTearDown(notifier.dispose);
      await notifier.initialLoad;

      await notifier.setAutoresumePolicy(AutoresumePolicy.continueOutput);

      expect(gateway.applied, hasLength(1));
      expect(
        gateway.applied.single,
        isA<AutoresumePatch>().having(
          (AutoresumePatch patch) => patch.policy,
          'policy',
          AutoresumePolicy.continueOutput,
        ),
      );
      expect(notifier.state.autoresumePolicy, AutoresumePolicy.continueOutput);
      expect(notifier.state.overviewDto?.autoresumePolicy, 'continue_output');
    });

    test('theme changes are persisted through the same store', () async {
      final ConfigProjectionNotifier notifier = build();
      addTearDown(notifier.dispose);
      await notifier.initialLoad;

      await notifier.setThemeMode(AppThemeMode.light);

      expect(gateway.applied.single, isA<ThemeModePatch>());
      expect(notifier.state.themeMode, AppThemeMode.light);
      expect(gateway.current.themeMode, 'light');
    });

    test('a rejected patch rolls back and surfaces the Rust error', () async {
      final ConfigProjectionNotifier notifier = build();
      addTearDown(notifier.dispose);
      await notifier.initialLoad;
      gateway.applyError = const ConfigStoreFailure(
        error: ChatError.config(details: 'sampling.temperature out of range'),
      );

      await notifier.setTemperature(7.5);

      expect(notifier.state.temperature, 0.3, reason: 'rolled back');
      final SettingsLoadState loadState = notifier.loadState.state;
      expect(loadState, isA<SettingsReady>());
      final SettingsConfigError? error =
          (loadState as SettingsReady).lastApplyError;
      expect(error, isA<ConfigStoreFailure>());
      expect(error?.message, contains('sampling.temperature out of range'));

      notifier.loadState.clearApplyError();
      expect(
        (notifier.loadState.state as SettingsReady).lastApplyError,
        isNull,
      );
    });

    test('an unavailable store is reported, and reload recovers', () async {
      gateway.snapshotError = const ConfigStoreUnavailable(
        reason: 'bridge not initialised',
      );
      final ConfigProjectionNotifier notifier = build();
      addTearDown(notifier.dispose);

      await notifier.initialLoad;

      expect(notifier.loadState.state, isA<SettingsLoadFailed>());
      expect(
        (notifier.loadState.state as SettingsLoadFailed).error,
        isA<ConfigStoreUnavailable>(),
      );
      expect(gateway.updatesSubscriptions, 0);

      gateway.snapshotError = null;
      await notifier.reload();

      expect(notifier.loadState.state, isA<SettingsReady>());
      expect(notifier.state.activePreset, 'coder');
      expect(gateway.updatesSubscriptions, 1);
    });

    test(
      'an unknown enum wire value in agent.toml is a typed load failure',
      () async {
        gateway.current = copyDto(baseConfigDto, ttsResponseMode: 'whisper');
        final ConfigProjectionNotifier notifier = build();
        addTearDown(notifier.dispose);

        await notifier.initialLoad;

        expect(notifier.loadState.state, isA<SettingsLoadFailed>());
        final SettingsConfigError error =
            (notifier.loadState.state as SettingsLoadFailed).error;
        expect(error, isA<ConfigSnapshotInvalid>());
        expect(error.message, contains('voice.tts_response_mode'));
        expect(error.message, contains('whisper'));
      },
    );

    test('external writers are projected through config_stream', () async {
      final ConfigProjectionNotifier notifier = build();
      addTearDown(notifier.dispose);
      await notifier.initialLoad;

      gateway.external.add(copyDto(baseConfigDto, autoresumePolicy: 'off'));
      await Future<void>.delayed(Duration.zero);

      expect(notifier.state.autoresumePolicy, AutoresumePolicy.off);
      expect(gateway.applied, isEmpty);
    });

    test(
      'bearer token lives in secure storage only, never in agent.toml',
      () async {
        const String secret = 'flm_live_secret_42';
        final ConfigProjectionNotifier notifier = build();
        addTearDown(notifier.dispose);
        await notifier.initialLoad;

        await notifier.setBearerToken(secret);

        expect(notifier.state.bearerToken, secret);
        expect(await tokens.readBearerToken(), secret);
        expect(gateway.applied, isEmpty);
        expect(gateway.current.tomlText, isNot(contains(secret)));
      },
    );

    test(
      'TrajectoryMaintenancePatch, PythonToolsSandboxPatch, ShellUseInternalShellPatch, and BrowserSettingsConfigGateway OPFS/routing/tools parity (L108.B.1 / L108.C.1)',
      () async {
        final BrowserSettingsConfigGateway browserGateway =
            BrowserSettingsConfigGateway();
        final initial = await browserGateway.snapshot();
        expect(initial.enabledTools.length, greaterThanOrEqualTo(24));
        expect(
          initial.enabledTools.any((e) => e.name == 'find_files'),
          isTrue,
        );
        expect(
          initial.enabledTools.any((e) => e.name == 'discover_tools'),
          isTrue,
        );

        final afterShell = await browserGateway.apply(
          const ShellUseInternalShellPatch(true),
        );
        expect(afterShell.shell.useInternalShell, isTrue);

        final afterPython = await browserGateway.apply(
          const PythonToolsSandboxPatch(
            PythonToolsSandboxConfig(
              pythonEnableRequests: false,
              pythonEnableVfs: true,
              pythonEnabledTools: <String, bool>{'calculator': false},
              toolTimeoutSecs: 45,
            ),
          ),
        );
        expect(afterPython.pythonSandbox.pythonEnableRequests, isFalse);
        expect(afterPython.pythonSandbox.pythonEnableVfs, isTrue);
        expect(afterPython.agentTunables.toolTimeoutSecs, BigInt.from(45));
        expect(
          afterPython.pythonSandbox.pythonEnabledTools.single.name,
          'calculator',
        );
        expect(
          afterPython.pythonSandbox.pythonEnabledTools.single.enabled,
          isFalse,
        );

        final afterTrajectory = await browserGateway.apply(
          const TrajectoryMaintenancePatch(
            TrajectoryMaintenanceConfig(
              compressionMode: TrajectoryCompressionMode.off,
              compressAfterDays: 14,
              retentionDays: 90,
              maxRetainedConversations: 50,
              artifactCleanupPolicy: ArtifactCleanupPolicy.removeOldArtifacts,
              artifactRetentionDays: 30,
              maxArtifactVersions: 5,
              pruneUnreferencedAttachments: false,
              preserveBookmarkedConversations: false,
              maintenanceBatchSize: 12,
              backgroundPythonHeapLimitMb: 128,
            ),
          ),
        );
        expect(afterTrajectory.trajectoryMaintenance.compressionMode, 'off');
        expect(afterTrajectory.trajectoryMaintenance.compressAfterDays, 14);
        expect(afterTrajectory.trajectoryMaintenance.retentionDays, 90);
        expect(
          afterTrajectory.trajectoryMaintenance.maxRetainedConversations,
          50,
        );
        expect(
          afterTrajectory.trajectoryMaintenance.artifactCleanupPolicy,
          'remove_old_artifacts',
        );
        expect(
          afterTrajectory.trajectoryMaintenance.artifactRetentionDays,
          30,
        );
        expect(afterTrajectory.trajectoryMaintenance.maxArtifactVersions, 5);
        expect(
          afterTrajectory.trajectoryMaintenance.pruneUnreferencedAttachments,
          isFalse,
        );
        expect(
          afterTrajectory.trajectoryMaintenance.preserveBookmarkedConversations,
          isFalse,
        );
        expect(
          afterTrajectory.trajectoryMaintenance.maintenanceBatchSize,
          BigInt.from(12),
        );

        final afterModels1 = await browserGateway.apply(
          const AllowedModelsPatch(<String>['gemma-4-9b']),
        );
        final afterModels2 = await browserGateway.apply(
          const AllowedModelsPatch(<String>['gemma-4-9b', 'qwen3-8b']),
        );
        expect(
          RegExp(r'\[routing\]').allMatches(afterModels1.tomlText).length,
          1,
        );
        expect(
          RegExp(r'\[routing\]').allMatches(afterModels2.tomlText).length,
          1,
        );
      },
    );

    test(
      'recognizes any configured [[backends.remote]] id, preserves remoteBackendId across toggles, and persists RemoteDefaultModelPatch / RemoteProviderPatch',
      () async {
        for (final String customId in <String>[
          'gemini',
          'openai',
          'anthropic',
          'remote',
          'corp-gateway',
        ]) {
          gateway = RecordingConfigGateway(
            current: copyDto(
              baseConfigDto,
              defaultBackend: customId,
              remoteEndpoint: '',
              remoteResolvedEndpoint: 'https://gateway.example.com/v1',
              remoteDefaultModel: 'explicit-model-$customId',
              remoteProvider: 'anthropic',
            ),
          );
          final ConfigProjectionNotifier notifier = build();
          addTearDown(notifier.dispose);
          await notifier.initialLoad;

          expect(notifier.state.isRemoteBackend, isTrue);
          expect(
            notifier.state.backendMode,
            InferenceBackendMode.remoteServer,
          );
          expect(notifier.state.remoteBackendId, customId);
          expect(
            notifier.state.remoteUrl,
            'https://gateway.example.com/v1',
          );
          expect(
            notifier.state.remoteDefaultModel,
            'explicit-model-$customId',
          );
          expect(notifier.state.remoteProvider, 'anthropic');

          // Toggling to local and back to remote preserves customId
          await notifier.setBackendMode(InferenceBackendMode.localOnDevice);
          expect(notifier.state.isRemoteBackend, isFalse);
          expect(gateway.current.defaultBackend, 'local');

          await notifier.setBackendMode(InferenceBackendMode.remoteServer);
          expect(notifier.state.isRemoteBackend, isTrue);
          expect(gateway.current.defaultBackend, customId);
        }

        final ConfigProjectionNotifier patchNotifier = build();
        addTearDown(patchNotifier.dispose);
        await patchNotifier.initialLoad;

        await patchNotifier.setRemoteDefaultModel('claude-sonnet-4-5');
        expect(gateway.applied.last, isA<RemoteDefaultModelPatch>());
        expect(patchNotifier.state.remoteDefaultModel, 'claude-sonnet-4-5');
        expect(gateway.current.remoteDefaultModel, 'claude-sonnet-4-5');

        await patchNotifier.setRemoteProvider('gemini');
        expect(gateway.applied.last, isA<RemoteProviderPatch>());
        expect(patchNotifier.state.remoteProvider, 'gemini');
        expect(gateway.current.remoteProvider, 'gemini');

        await patchNotifier.setRemoteDefaultModel('   ');
        expect(patchNotifier.state.remoteDefaultModel, isEmpty);
        expect(gateway.current.remoteDefaultModel, isNull);
        expect(frb_config.ConfigRemoteModelEntryDto, isNotNull);
      },
    );
  });
}

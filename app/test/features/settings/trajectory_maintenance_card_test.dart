import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/trajectory_maintenance_card.dart';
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
    String? initialToml,
  }) async {
    tester.view.physicalSize = const Size(1280, 2200);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);

    gateway = RecordingConfigGateway(
      current: copyDto(
        baseConfigDto,
        tomlText: initialToml ?? baseConfigDto.tomlText,
      ),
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
        child: const MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(child: TrajectoryMaintenanceCard()),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
    return notifier;
  }

  group('TrajectoryMaintenanceCard', () {
    testWidgets(
      'renders compression modes, artifact cleanup policies, and retention controls',
      (tester) async {
        await pumpAssistantSettings(tester);

        expect(
          find.byKey(TrajectoryMaintenanceCard.cardKey),
          findsOneWidget,
        );
        expect(
          find.text(TrajectoryMaintenanceCardConstants.title),
          findsOneWidget,
        );
        expect(find.text('History & Storage Retention'), findsOneWidget);
        expect(find.text('Trajectory Compression & Retention'), findsNothing);
        expect(
          find.byKey(TrajectoryMaintenanceCard.retentionAgeDropdownKey),
          findsOneWidget,
        );

        for (final mode in TrajectoryCompressionMode.values) {
          expect(
            find.byKey(TrajectoryMaintenanceCard.compressionModeTileKey(mode)),
            findsOneWidget,
          );
          expect(find.text(mode.displayName), findsOneWidget);
        }

        for (final policy in ArtifactCleanupPolicy.values) {
          expect(
            find.byKey(TrajectoryMaintenanceCard.artifactPolicyTileKey(policy)),
            findsOneWidget,
          );
          expect(find.text(policy.displayName), findsOneWidget);
        }
      },
    );

    testWidgets(
      'selecting Aggressive Compaction and Remove Old Artifacts sends TrajectoryMaintenancePatch and updates TOML projection',
      (tester) async {
        final notifier = await pumpAssistantSettings(tester);

        final aggressiveKey = TrajectoryMaintenanceCard.compressionModeTileKey(
          TrajectoryCompressionMode.aggressive,
        );
        await tester.ensureVisible(find.byKey(aggressiveKey));
        await tester.tap(find.byKey(aggressiveKey));
        await tester.pumpAndSettle();

        expect(
          notifier.state.trajectoryMaintenance.compressionMode,
          TrajectoryCompressionMode.aggressive,
        );
        expect(
          gateway.applied
              .whereType<TrajectoryMaintenancePatch>()
              .last
              .config
              .compressionMode,
          TrajectoryCompressionMode.aggressive,
        );
        expect(
          notifier.state.rustConfigToml,
          contains('compression_mode = "aggressive"'),
        );

        final removeArtifactsKey =
            TrajectoryMaintenanceCard.artifactPolicyTileKey(
          ArtifactCleanupPolicy.removeOldArtifacts,
        );
        await tester.ensureVisible(find.byKey(removeArtifactsKey));
        await tester.tap(find.byKey(removeArtifactsKey));
        await tester.pumpAndSettle();

        expect(
          notifier.state.trajectoryMaintenance.artifactCleanupPolicy,
          ArtifactCleanupPolicy.removeOldArtifacts,
        );
        expect(
          notifier.state.rustConfigToml,
          contains('artifact_cleanup_policy = "remove_old_artifacts"'),
        );
      },
    );

    testWidgets(
      'changing retention days and bookmark protection persists in [session]',
      (tester) async {
        final notifier = await pumpAssistantSettings(tester);

        await notifier.setConversationRetentionDays(90);
        await tester.pumpAndSettle();

        expect(notifier.state.trajectoryMaintenance.retentionDays, 90);
        expect(notifier.state.rustConfigToml, contains('retention_days = 90'));

        final switchFinder = find.byKey(
          TrajectoryMaintenanceCard.preserveBookmarkedSwitchKey,
        );
        await tester.ensureVisible(switchFinder);
        await tester.tap(switchFinder);
        await tester.pumpAndSettle();

        expect(
          notifier.state.trajectoryMaintenance.preserveBookmarkedConversations,
          isFalse,
        );
        expect(
          notifier.state.rustConfigToml,
          contains('preserve_bookmarked_conversations = false'),
        );
      },
    );
  });
}

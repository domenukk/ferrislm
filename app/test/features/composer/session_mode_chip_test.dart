import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_session_restore.dart';
import 'package:ferrislm_app/src/features/composer/presentation/widgets/session_mode_chip.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/models/agent_config.dart';
import 'package:ferrislm_app/src/features/settings/providers/agent_config_provider.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';

Future<ProviderContainer> _pumpChip(
  WidgetTester tester, {
  bool compact = false,
  SettingsConfigGateway? gateway,
}) async {
  final container = ProviderContainer(
    overrides: <Override>[
      if (gateway != null)
        settingsConfigGatewayProvider.overrideWithValue(gateway),
    ],
  );
  addTearDown(container.dispose);
  if (gateway != null) {
    await container.read(settingsProvider.notifier).initialLoad;
  }
  await tester.pumpWidget(
    UncontrolledProviderScope(
      container: container,
      child: MaterialApp(
        home: Scaffold(body: Center(child: SessionModeChip(compact: compact))),
      ),
    ),
  );
  await tester.pumpAndSettle();
  return container;
}

void main() {
  group('SessionModeChip — single home for the per-session safety mode', () {
    testWidgets('renders Standard by default and lists every mode', (
      tester,
    ) async {
      await _pumpChip(tester);

      expect(find.byKey(SessionModeChip.chipKey), findsOneWidget);
      expect(SessionExecutionMode.standard.displayName, equals('Standard'));
      expect(SessionExecutionMode.anonymous.displayName, equals('Anonymous'));
      expect(SessionExecutionMode.yolo.displayName, equals('Auto-Approve'));
      expect(
        find.text(SessionExecutionMode.standard.chipLabel),
        findsOneWidget,
      );

      await tester.tap(find.byKey(SessionModeChip.chipKey));
      await tester.pumpAndSettle();

      final Finder menuItems = find.byType(PopupMenuItem<SessionExecutionMode>);
      expect(find.text('PERMISSIONS'), findsOneWidget);
      expect(find.text('PRIVACY'), findsOneWidget);
      for (final mode in SessionExecutionMode.values) {
        expect(
          find.descendant(of: menuItems, matching: find.text(mode.displayName)),
          findsOneWidget,
        );
        expect(
          find.descendant(of: menuItems, matching: find.text(mode.description)),
          findsOneWidget,
        );
      }
      expect(SessionExecutionMode.standard.description,
          equals('Ask before risky tools'));
      expect(SessionExecutionMode.yolo.description,
          equals('Run tools automatically'));
      expect(SessionExecutionMode.planReadOnly.description,
          equals('Read-only, no edits'));
      expect(SessionExecutionMode.anonymous.description,
          equals("Don't save chat history"));
    });

    testWidgets('selecting Anonymous switches the mode without a dialog', (
      tester,
    ) async {
      final container = await _pumpChip(tester);

      await tester.tap(find.byKey(SessionModeChip.chipKey));
      await tester.pumpAndSettle();
      await tester.tap(find.text(SessionExecutionMode.anonymous.displayName));
      await tester.pumpAndSettle();

      expect(
        container.read(agentConfigProvider).activeExecutionMode,
        SessionExecutionMode.anonymous,
      );
      expect(
        container.read(agentConfigProvider).isEphemeralSession,
        isTrue,
      );
      expect(find.byType(AlertDialog), findsNothing);
      expect(
        find.text(SessionExecutionMode.anonymous.chipLabel),
        findsOneWidget,
      );
    });

    testWidgets(
      'orthogonally combines Standard, Plan, and Auto-Approve with Anonymous and syncs session.ephemeral',
      (tester) async {
        final BrowserSettingsConfigGateway gateway =
            BrowserSettingsConfigGateway();
        addTearDown(gateway.dispose);
        final container = await _pumpChip(
          tester,
          compact: true,
          gateway: gateway,
        );

        // 0. Compact Standard + non-ephemeral renders monochrome shield icon only.
        expect(
          container.read(agentConfigProvider).activeExecutionMode,
          SessionExecutionMode.standard,
        );
        expect(container.read(agentConfigProvider).isEphemeralSession, isFalse);
        expect(find.text('Standard'), findsNothing);
        expect(find.byKey(SessionModeChip.combinedEphemeralGlyphKey),
            findsNothing);

        // 1. Standard + Anonymous: syncs SessionExecutionMode.anonymous AND session.ephemeral = "true".
        await tester.tap(find.byKey(SessionModeChip.chipKey));
        await tester.pumpAndSettle();
        expect(find.byKey(SessionModeChip.privacyToggleKey), findsOneWidget);
        await tester.tap(find.text(SessionExecutionMode.anonymous.displayName));
        await tester.pumpAndSettle();

        expect(
          container.read(agentConfigProvider).activeExecutionMode,
          SessionExecutionMode.anonymous,
        );
        expect(container.read(agentConfigProvider).isEphemeralSession, isTrue);
        expect(
          AgentConfig.parseSessionEphemeralFromToml(
            container.read(settingsProvider).rustConfigToml,
          ),
          isTrue,
        );
        expect(
          find.text(SessionExecutionMode.anonymous.chipLabel),
          findsNothing,
        );
        expect(find.byKey(SessionModeChip.combinedEphemeralGlyphKey),
            findsNothing);

        // 2. Plan (Read-Only) + Anonymous: switches permission while preserving Anonymous.
        await tester.tap(find.byKey(SessionModeChip.chipKey));
        await tester.pumpAndSettle();
        await tester
            .tap(find.text(SessionExecutionMode.planReadOnly.displayName));
        await tester.pumpAndSettle();

        expect(
          container.read(agentConfigProvider).activeExecutionMode,
          SessionExecutionMode.planReadOnly,
        );
        expect(container.read(agentConfigProvider).isEphemeralSession, isTrue);
        expect(
          AgentConfig.parseSessionEphemeralFromToml(
            container.read(settingsProvider).rustConfigToml,
          ),
          isTrue,
        );
        expect(
          find.text(SessionExecutionMode.planReadOnly.chipLabel),
          findsNothing,
        );
        expect(
          find.byKey(SessionModeChip.combinedEphemeralGlyphKey),
          findsOneWidget,
        );
        expect(
          tester
              .widget<PopupMenuButton<SessionExecutionMode>>(
                find.byKey(SessionModeChip.chipKey),
              )
              .tooltip,
          equals('Execution Mode: Plan (Read-Only) · Anonymous'),
        );

        // 3. Toggle Anonymous OFF while keeping Plan (Read-Only).
        await tester.tap(find.byKey(SessionModeChip.chipKey));
        await tester.pumpAndSettle();
        await tester.tap(find.text(SessionExecutionMode.anonymous.displayName));
        await tester.pumpAndSettle();

        expect(
          container.read(agentConfigProvider).activeExecutionMode,
          SessionExecutionMode.planReadOnly,
        );
        expect(container.read(agentConfigProvider).isEphemeralSession, isFalse);
        expect(
          AgentConfig.parseSessionEphemeralFromToml(
            container.read(settingsProvider).rustConfigToml,
          ),
          isFalse,
        );
        expect(
          container.read(settingsProvider).extEntries.any(
                (e) => e.key == AgentConfig.sessionEphemeralExtKey,
              ),
          isFalse,
        );
        expect(
          find.text(SessionExecutionMode.planReadOnly.chipLabel),
          findsNothing,
        );
        expect(
          find.byKey(SessionModeChip.combinedEphemeralGlyphKey),
          findsNothing,
        );
        expect(
          tester
              .widget<PopupMenuButton<SessionExecutionMode>>(
                find.byKey(SessionModeChip.chipKey),
              )
              .tooltip,
          equals('Execution Mode: Plan (Read-Only)'),
        );

        // 4. Auto-Approve + Anonymous: toggle Anonymous back ON, then confirm Auto-Approve.
        await tester.tap(find.byKey(SessionModeChip.chipKey));
        await tester.pumpAndSettle();
        await tester.tap(find.text(SessionExecutionMode.anonymous.displayName));
        await tester.pumpAndSettle();
        expect(container.read(agentConfigProvider).isEphemeralSession, isTrue);

        await tester.tap(find.byKey(SessionModeChip.chipKey));
        await tester.pumpAndSettle();
        await tester.tap(find.text(SessionExecutionMode.yolo.displayName));
        await tester.pumpAndSettle();
        await tester.tap(find.text(StringConstants.yoloConfirmationButton));
        await tester.pumpAndSettle();

        expect(
          container.read(agentConfigProvider).activeExecutionMode,
          SessionExecutionMode.yolo,
        );
        expect(container.read(agentConfigProvider).isEphemeralSession, isTrue);
        expect(
          AgentConfig.parseSessionEphemeralFromToml(
            container.read(settingsProvider).rustConfigToml,
          ),
          isTrue,
        );
        expect(find.text(SessionExecutionMode.yolo.chipLabel), findsNothing);
        expect(
          find.byKey(SessionModeChip.combinedEphemeralGlyphKey),
          findsOneWidget,
        );
        expect(
          tester
              .widget<PopupMenuButton<SessionExecutionMode>>(
                find.byKey(SessionModeChip.chipKey),
              )
              .tooltip,
          equals('Execution Mode: Auto-Approve · Anonymous'),
        );
      },
    );

    testWidgets('YOLO requires explicit confirmation and can be cancelled', (
      tester,
    ) async {
      final container = await _pumpChip(tester);

      await tester.tap(find.byKey(SessionModeChip.chipKey));
      await tester.pumpAndSettle();
      await tester.tap(find.text(SessionExecutionMode.yolo.displayName));
      await tester.pumpAndSettle();

      expect(find.byType(AlertDialog), findsOneWidget);
      expect(find.text(StringConstants.enableYoloMode), findsOneWidget);
      expect(
        container.read(agentConfigProvider).activeExecutionMode,
        SessionExecutionMode.standard,
        reason: 'mode must not change before the user confirms',
      );

      await tester.tap(find.text(StringConstants.cancel));
      await tester.pumpAndSettle();
      expect(
        container.read(agentConfigProvider).activeExecutionMode,
        SessionExecutionMode.standard,
      );

      await tester.tap(find.byKey(SessionModeChip.chipKey));
      await tester.pumpAndSettle();
      await tester.tap(find.text(SessionExecutionMode.yolo.displayName));
      await tester.pumpAndSettle();
      await tester.tap(find.text(StringConstants.yoloConfirmationButton));
      await tester.pumpAndSettle();

      expect(
        container.read(agentConfigProvider).activeExecutionMode,
        SessionExecutionMode.yolo,
      );
      expect(find.text(SessionExecutionMode.yolo.chipLabel), findsOneWidget);
    });

    test('only Standard is considered baseline risk', () {
      expect(SessionExecutionMode.standard.isElevatedRisk, isFalse);
      expect(SessionExecutionMode.anonymous.isElevatedRisk, isTrue);
      expect(SessionExecutionMode.yolo.isElevatedRisk, isTrue);
      expect(SessionExecutionMode.standard.accentColor, isNull);
      expect(SessionExecutionMode.anonymous.accentColor, isNotNull);
      expect(SessionExecutionMode.yolo.accentColor, isNotNull);
    });

    test('fromBackendSessionExecutionMode round-trips every execution mode',
        () {
      for (final SessionExecutionMode mode in SessionExecutionMode.values) {
        final frbMode = toBackendSessionExecutionMode(mode);
        expect(
          ChatSessionLifecycleHelpers.fromBackendSessionExecutionMode(frbMode),
          equals(mode),
        );
      }
    });
  });
}

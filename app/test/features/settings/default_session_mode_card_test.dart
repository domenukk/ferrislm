import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_error.dart';
import 'package:ferrislm_app/src/features/settings/models/agent_config.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/default_session_mode_card.dart';
import 'package:ferrislm_app/src/features/settings/providers/agent_config_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/errors.dart';

/// Persist callback of a store that accepts every write.
Future<SettingsConfigError?> acceptEveryMode(SessionExecutionMode mode) async =>
    null;

void main() {
  Future<ProviderContainer> pumpCard(
    WidgetTester tester, {
    SessionExecutionMode? initialMode,
    AgentConfigPersistCallback onPersistDefaultMode = acceptEveryMode,
  }) async {
    final container = ProviderContainer(
      overrides: <Override>[
        agentConfigProvider.overrideWith(
          (ref) => AgentConfigNotifier(
            initialDefaultMode: initialMode,
            onPersistDefaultMode: onPersistDefaultMode,
          ),
        ),
      ],
    );
    addTearDown(container.dispose);
    await tester.pumpWidget(
      UncontrolledProviderScope(
        container: container,
        child: const MaterialApp(
          home: Scaffold(body: DefaultSessionModeCard()),
        ),
      ),
    );
    await tester.pumpAndSettle();
    return container;
  }

  group('DefaultSessionModeCard', () {
    testWidgets('renders every mode with Standard selected by default', (
      tester,
    ) async {
      final container = await pumpCard(tester);

      expect(
        find.text(StringConstants.defaultSessionModeTitle),
        findsOneWidget,
      );
      for (final mode in SessionExecutionMode.values) {
        expect(find.text(mode.displayName), findsOneWidget);
      }
      expect(
        container.read(agentConfigProvider).config.defaultMode,
        SessionExecutionMode.standard,
      );
    });

    testWidgets(
      'selecting Anonymous persists the default and applies it live',
      (tester) async {
        SessionExecutionMode? persisted;
        final container = await pumpCard(
          tester,
          onPersistDefaultMode: (mode) async {
            persisted = mode;
            return null;
          },
        );

        await tester.tap(find.text(SessionExecutionMode.anonymous.displayName));
        await tester.pumpAndSettle();

        final state = container.read(agentConfigProvider);
        expect(state.config.defaultMode, SessionExecutionMode.anonymous);
        expect(state.activeExecutionMode, SessionExecutionMode.anonymous);
        expect(persisted, SessionExecutionMode.anonymous);
      },
    );

    testWidgets('selecting YOLO requires explicit consent before persisting', (
      tester,
    ) async {
      SessionExecutionMode? persisted;
      final container = await pumpCard(
        tester,
        onPersistDefaultMode: (mode) async {
          persisted = mode;
          return null;
        },
      );

      await tester.tap(find.text(SessionExecutionMode.yolo.displayName));
      await tester.pumpAndSettle();
      expect(find.text(StringConstants.enableYoloMode), findsOneWidget);
      expect(
        container.read(agentConfigProvider).config.defaultMode,
        SessionExecutionMode.standard,
      );

      await tester.tap(find.text(StringConstants.yoloConfirmationButton));
      await tester.pumpAndSettle();

      expect(
        container.read(agentConfigProvider).config.defaultMode,
        SessionExecutionMode.yolo,
      );
      expect(persisted, SessionExecutionMode.yolo);
    });

    testWidgets('a persisted default seeds both default and active mode', (
      tester,
    ) async {
      final container = await pumpCard(
        tester,
        initialMode: SessionExecutionMode.anonymous,
      );

      final state = container.read(agentConfigProvider);
      expect(state.config.defaultMode, SessionExecutionMode.anonymous);
      expect(state.activeExecutionMode, SessionExecutionMode.anonymous);
    });

    testWidgets(
      'a rejected write rolls the default back and surfaces the error',
      (tester) async {
        const SettingsConfigError rejection = ConfigStoreFailure(
          error: ChatError.invalidArgument(reason: 'mode not permitted'),
        );
        final container = await pumpCard(
          tester,
          onPersistDefaultMode: (mode) async => rejection,
        );

        await tester.tap(find.text(SessionExecutionMode.anonymous.displayName));
        await tester.pumpAndSettle();

        final state = container.read(agentConfigProvider);
        expect(state.config.defaultMode, SessionExecutionMode.standard);
        expect(state.activeExecutionMode, SessionExecutionMode.standard);
        expect(state.errorMessage, rejection.message);
      },
    );

    testWidgets(
      'an unavailable store keeps the chosen mode live and reports it',
      (tester) async {
        const SettingsConfigError unavailable = ConfigStoreUnavailable(
          reason: 'bridge offline',
        );
        final container = await pumpCard(
          tester,
          onPersistDefaultMode: (mode) async => unavailable,
        );

        await tester.tap(find.text(SessionExecutionMode.anonymous.displayName));
        await tester.pumpAndSettle();

        final state = container.read(agentConfigProvider);
        expect(state.config.defaultMode, SessionExecutionMode.anonymous);
        expect(state.activeExecutionMode, SessionExecutionMode.anonymous);
        expect(state.errorMessage, unavailable.message);
      },
    );
  });
}

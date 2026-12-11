import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/theme/theme_provider.dart';

void main() {
  group('ThemeModeNotifier persistence', () {
    /// Records every persisted mode; the notifier must never bypass this callback.
    List<AppThemeMode> persisted = <AppThemeMode>[];
    Future<void> recordPersist(AppThemeMode mode) async {
      persisted.add(mode);
    }

    setUp(() {
      persisted = <AppThemeMode>[];
    });

    test('defaults to the unset-key theme when no initial mode is given', () {
      final notifier = ThemeModeNotifier(onPersistTheme: recordPersist);
      expect(notifier.state, AppThemeMode.unsetDefault);
      expect(notifier.state, AppThemeMode.dark);
      expect(persisted, isEmpty, reason: 'start-up must not write config');
    });

    test(
      'setThemeMode applies immediately and writes through the callback',
      () async {
        final notifier = ThemeModeNotifier(onPersistTheme: recordPersist);

        await notifier.setThemeMode(AppThemeMode.lightsOut);

        expect(notifier.state, AppThemeMode.lightsOut);
        expect(persisted, <AppThemeMode>[AppThemeMode.lightsOut]);
      },
    );

    test('toggleTheme persists the next mode in the cycle', () async {
      final notifier = ThemeModeNotifier(onPersistTheme: recordPersist);

      await notifier.toggleTheme();

      expect(notifier.state, AppThemeMode.dark.next);
      expect(persisted, <AppThemeMode>[AppThemeMode.dark.next]);
    });

    test('a stored mode is restored on start-up', () {
      final notifier = ThemeModeNotifier(
        onPersistTheme: recordPersist,
        initialMode: AppThemeMode.light,
      );
      expect(notifier.state, AppThemeMode.light);
    });

    test('syncFromConfig adopts the Rust snapshot without persisting', () {
      final notifier = ThemeModeNotifier(onPersistTheme: recordPersist);

      notifier.syncFromConfig(AppThemeMode.system);

      expect(notifier.state, AppThemeMode.system);
      expect(persisted, isEmpty);
    });

    test('the persist callback failure propagates to the caller', () async {
      final notifier = ThemeModeNotifier(
        onPersistTheme: (AppThemeMode mode) async {
          throw StateError('store rejected $mode');
        },
      );

      await expectLater(
        notifier.setThemeMode(AppThemeMode.light),
        throwsA(isA<StateError>()),
      );
    });

    test(
      'themeModeProvider restores initial mode from settings projection',
      () {
        final container = ProviderContainer(
          overrides: [
            themeModeProvider.overrideWith(
              (ref) => ThemeModeNotifier(
                onPersistTheme: recordPersist,
                initialMode: AppThemeMode.lightsOut,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        expect(container.read(themeModeProvider), AppThemeMode.lightsOut);
      },
    );

    test('AppThemeMode.tryParseWire rejects unknown identifiers', () {
      expect(AppThemeMode.tryParseWire('lights_out'), AppThemeMode.lightsOut);
      expect(AppThemeMode.tryParseWire('lightsout'), AppThemeMode.lightsOut);
      expect(AppThemeMode.tryParseWire('black'), AppThemeMode.lightsOut);
      expect(AppThemeMode.tryParseWire(' Light '), AppThemeMode.light);
      expect(AppThemeMode.tryParseWire('sepia'), isNull);
    });
  });
}

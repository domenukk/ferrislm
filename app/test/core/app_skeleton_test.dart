import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/l10n/app_localizations.dart';
import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/core/theme/theme_provider.dart';

void main() {
  group('L18.7 App Skeleton & Core Foundations', () {
    test('AppTheme creates light, dark, and lightsOut themes properly', () {
      final lightTheme = AppTheme.light();
      final darkTheme = AppTheme.dark();
      final lightsOutTheme = AppTheme.lightsOut();

      expect(lightTheme.brightness, equals(Brightness.light));
      expect(darkTheme.brightness, equals(Brightness.dark));
      expect(lightsOutTheme.brightness, equals(Brightness.dark));
      expect(
        lightsOutTheme.scaffoldBackgroundColor,
        equals(const Color(0xFF000000)),
      );
      expect(lightTheme.useMaterial3, isTrue);
      expect(darkTheme.useMaterial3, isTrue);
      expect(lightsOutTheme.useMaterial3, isTrue);
    });

    test(
      'ThemeNotifier toggles between light, dark, lights out, and system modes',
      () {
        final container = ProviderContainer();
        addTearDown(container.dispose);

        expect(container.read(themeModeProvider), equals(AppThemeMode.dark));

        container
            .read(themeModeProvider.notifier)
            .setThemeMode(AppThemeMode.dark);
        expect(container.read(themeModeProvider), equals(AppThemeMode.dark));

        container
            .read(themeModeProvider.notifier)
            .setThemeMode(AppThemeMode.light);
        expect(container.read(themeModeProvider), equals(AppThemeMode.light));

        container.read(themeModeProvider.notifier).toggleTheme();
        expect(container.read(themeModeProvider), equals(AppThemeMode.dark));

        container.read(themeModeProvider.notifier).toggleTheme();
        expect(
          container.read(themeModeProvider),
          equals(AppThemeMode.lightsOut),
        );

        container.read(themeModeProvider.notifier).toggleTheme();
        expect(container.read(themeModeProvider), equals(AppThemeMode.system));

        container.read(themeModeProvider.notifier).toggleTheme();
        expect(container.read(themeModeProvider), equals(AppThemeMode.light));
      },
    );

    test('AppRouter manages navigation routes and conversation targets', () {
      final container = ProviderContainer();
      addTearDown(container.dispose);

      expect(
        container.read(routerProvider).currentRoute,
        equals(AppRoute.chat),
      );

      container.read(routerProvider.notifier).navigateTo(AppRoute.models);
      expect(
        container.read(routerProvider).currentRoute,
        equals(AppRoute.models),
      );

      container.read(routerProvider.notifier).openSettings();
      expect(
        container.read(routerProvider).currentRoute,
        equals(AppRoute.settings),
      );

      container.read(routerProvider.notifier).openConversation('conv_test_1');
      expect(
        container.read(routerProvider).currentRoute,
        equals(AppRoute.chat),
      );
      expect(
        container.read(routerProvider).selectedConversationId,
        equals('conv_test_1'),
      );
    });

    test('AppLocalizations provides localized strings and getters', () {
      const enLoc = AppLocalizations(Locale('en'));
      expect(enLoc.appTitle, equals(StringConstants.appTitle));
      expect(enLoc.navChats, equals(StringConstants.navChats));
      expect(enLoc.navSettings, equals(StringConstants.navSettings));
      expect(enLoc.navModels, equals(StringConstants.navModels));
      expect(enLoc.send, equals(StringConstants.send));
      expect(enLoc.stop, equals(StringConstants.stop));
    });

    testWidgets('FlmApp builds root widget tree successfully', (tester) async {
      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
          child: const FlmApp(),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(MaterialApp), findsOneWidget);
    });
  });
}

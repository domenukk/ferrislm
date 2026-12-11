import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/agent_settings_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/settings/presentation/security_permissions_screen.dart';
import 'package:ferrislm_app/src/features/settings/providers/agent_config_provider.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('L27.F Security & Sandbox Permissions Screen Tests', () {
    testWidgets('renders all security configuration cards cleanly', (
      tester,
    ) async {
      tester.view.physicalSize = const Size(1200, 1600);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      final container = ProviderContainer();
      addTearDown(container.dispose);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(home: SecurityPermissionsScreen()),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Security, Sandbox & Allowlists'), findsOneWidget);
      expect(
        find.text(StringConstants.defaultSessionModeTitle),
        findsNothing,
        reason: 'default session mode has one home: Settings › Security',
      );
      expect(find.text('Filesystem Path Allowlists'), findsOneWidget);
      expect(find.text('Desktop Shell Command Allowlists'), findsOneWidget);
      expect(
        find.text(AgentSettingsConstants.networkSecurityTitle),
        findsOneWidget,
      );
      expect(find.text('Protected System Directories'), findsOneWidget);
    });

    testWidgets('adds and removes filesystem allowlist file', (tester) async {
      tester.view.physicalSize = const Size(1200, 1600);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      final container = ProviderContainer();
      addTearDown(container.dispose);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(home: SecurityPermissionsScreen()),
        ),
      );
      await tester.pumpAndSettle();

      // Tap Add Path icon in filesystem card
      final addFileBtn = find.byTooltip('Add Path to Allowlist');
      await tester.tap(addFileBtn);
      await tester.pumpAndSettle();

      expect(find.text('Add File to Allowlist'), findsOneWidget);
      await tester.enterText(
        find.byType(TextField).first,
        '/workspace/sample.rs',
      );
      await tester.pump();
      FocusManager.instance.primaryFocus?.unfocus();
      await tester.pump();
      await tester.tap(find.text('Add'));
      await tester.pumpAndSettle();

      expect(find.text('/workspace/sample.rs'), findsOneWidget);
      expect(container.read(agentConfigProvider).isSaved, isFalse);

      // Tap delete icon on the newly added file
      final deleteIcon = find.descendant(
        of: find.widgetWithText(ListTile, '/workspace/sample.rs'),
        matching: find.byIcon(Icons.delete_outline),
      );
      await tester.tap(deleteIcon);
      await tester.pumpAndSettle();

      expect(find.text('/workspace/sample.rs'), findsNothing);
    });

    testWidgets('toggles allowLanAccess and persists in state', (tester) async {
      tester.view.physicalSize = const Size(1200, 1600);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      final container = ProviderContainer();
      addTearDown(container.dispose);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(home: SecurityPermissionsScreen()),
        ),
      );
      await tester.pumpAndSettle();

      // Find the switch for Local Network (LAN) access
      expect(
        find.byKey(SecurityPermissionsScreen.lanAccessSwitchKey),
        findsOneWidget,
      );
      final lanSwitch = find.widgetWithText(
        SwitchListTile,
        StringConstants.allowPrivateLan,
      );
      expect(lanSwitch, findsOneWidget);

      await tester.tap(lanSwitch);
      await tester.pumpAndSettle();

      final config = container.read(agentConfigProvider).config;
      expect(config.allowLanAccess, isTrue);
    });
  });
}

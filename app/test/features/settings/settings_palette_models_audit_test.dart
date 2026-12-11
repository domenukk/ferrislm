import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/models/builtin_tool_name.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_state.dart';
import 'package:ferrislm_app/src/features/settings/presentation/memory_budget_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/embedded_server_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/mcp_server_form_widgets.dart';
import 'package:ferrislm_app/src/features/settings/providers/agent_config_provider.dart';
import 'package:ferrislm_app/src/features/settings/ssh_keys_settings_sheet.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  setUp(ModalGate.resetForTesting);

  test(
    'AgentConfigNotifier.toggleShellEnabled dispatches BuiltinToolName.shell.wireName ("shell")',
    () async {
      final List<SettingsPatch> dispatchedPatches = <SettingsPatch>[];
      final AgentConfigNotifier notifier = AgentConfigNotifier(
        onPersistDefaultMode: (_) async => null,
        onApplyPatch: (SettingsPatch patch) async {
          dispatchedPatches.add(patch);
          return null;
        },
      );

      notifier.toggleShellEnabled(false);

      expect(notifier.state.config.shellEnabledOnDesktop, isFalse);
      expect(dispatchedPatches, hasLength(1));
      final SettingsPatch patch = dispatchedPatches.single;
      expect(patch, isA<ToolEnabledPatch>());
      final ToolEnabledPatch toolPatch = patch as ToolEnabledPatch;
      expect(toolPatch.tool, BuiltinToolName.shell.wireName);
      expect(toolPatch.tool, 'shell');
      expect(toolPatch.enabled, isFalse);
    },
  );

  testWidgets(
    'SettingsState defaults memoryCoexistenceMode to balanced_auto and MemoryBudgetCard handles legacy foreground_first',
    (WidgetTester tester) async {
      const SettingsState defaultState = SettingsState();
      expect(defaultState.memoryCoexistenceMode, 'balanced_auto');

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: MemoryBudgetCard(
              activeMode: 'foreground_first',
              totalRamBytes: 16 * 1024 * 1024 * 1024,
              instantAvailableBytes: 8 * 1024 * 1024 * 1024,
              reclaimableCeilingBytes: 12 * 1024 * 1024 * 1024,
              maxTotalCapBytes: 12 * 1024 * 1024 * 1024,
              onModeChanged: (_) {},
              onMaxRamBytesChanged: (_) {},
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(tester.takeException(), isNull);
      expect(find.byKey(MemoryBudgetCard.cardKey), findsOneWidget);
    },
  );

  testWidgets(
    'SshKeysSettingsSheet renders Pick Key File and Paste from Clipboard on 1 row and full GitHub Personal Key on 390x844 phone',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(390, 844);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: SshKeysSettingsSheet(),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(tester.takeException(), isNull);

      final Finder pickKeyFinder = find.byKey(
        const Key(ToolActionConstants.sshPickKeyFileButtonKey),
      );
      final Finder pasteClipboardFinder = find.byKey(
        const Key(ToolActionConstants.sshPasteClipboardButtonKey),
      );
      expect(pickKeyFinder, findsOneWidget);
      expect(pasteClipboardFinder, findsOneWidget);

      final Offset pickCenter = tester.getCenter(pickKeyFinder);
      final Offset pasteCenter = tester.getCenter(pasteClipboardFinder);
      expect((pickCenter.dy - pasteCenter.dy).abs(), lessThan(4.0));
      expect(pickCenter.dx, lessThan(pasteCenter.dx));

      final Finder labelFieldFinder = find.byKey(
        const Key(ToolActionConstants.sshKeyLabelFieldKey),
      );
      final Finder hostsFieldFinder = find.byKey(
        const Key(ToolActionConstants.sshKeyHostsFieldKey),
      );
      expect(labelFieldFinder, findsOneWidget);
      expect(hostsFieldFinder, findsOneWidget);

      final Rect labelRect = tester.getRect(labelFieldFinder);
      final Rect hostsRect = tester.getRect(hostsFieldFinder);
      expect(labelRect.bottom, lessThanOrEqualTo(hostsRect.top));
      expect(labelRect.width, greaterThan(300.0));

      final TextField labelField = tester.widget<TextField>(labelFieldFinder);
      expect(labelField.controller?.text, 'GitHub Personal Key');
    },
  );

  testWidgets(
    'EmbeddedServerCard renders on 390x844 phone without truncating pairing URI to 1 line and with full-width Mint Token button',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(390, 844);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: EmbeddedServerCard(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(tester.takeException(), isNull);

      final Finder pairingTextFinder = find.byWidgetPredicate(
        (Widget w) =>
            w is SelectableText &&
            (w.data?.startsWith('flm-node://pair?') ?? false),
      );
      expect(pairingTextFinder, findsOneWidget);
      final SelectableText pairingText =
          tester.widget<SelectableText>(pairingTextFinder);
      expect(pairingText.maxLines, 3);

      final Finder mintBtnFinder = find.byKey(
        EmbeddedServerCard.mintTokenButtonKey,
      );
      expect(mintBtnFinder, findsOneWidget);
      final Rect mintRect = tester.getRect(mintBtnFinder);
      expect(mintRect.width, greaterThan(300.0));
    },
  );

  testWidgets(
    'AddMcpServerDialog renders on 390x844 phone without overflow and routes through ModalGate.show',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(390, 844);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (BuildContext context) => ElevatedButton(
                key: const Key('open_add_mcp_dialog_btn'),
                onPressed: () => AddMcpServerDialog.show(context),
                child: const Text('Open'),
              ),
            ),
          ),
        ),
      );

      await tester.tap(find.byKey(const Key('open_add_mcp_dialog_btn')));
      await tester.pumpAndSettle();

      expect(tester.takeException(), isNull);
      expect(ModalGate.activeModalCount, 1);
      expect(find.byKey(const Key('add_mcp_server_dialog')), findsOneWidget);

      final SegmentedButton<bool> segmented =
          tester.widget<SegmentedButton<bool>>(
        find.byKey(const Key('add_mcp_server_transport_selector')),
      );
      expect(segmented.showSelectedIcon, isFalse);
    },
  );
}

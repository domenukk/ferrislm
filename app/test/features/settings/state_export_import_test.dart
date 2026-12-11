import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/utils/formatting_utils.dart';
import 'package:ferrislm_app/src/features/settings/data/adapters_and_placement_config_dto.dart';
import 'package:ferrislm_app/src/features/settings/data/browser_config_storage.dart';
import 'package:ferrislm_app/src/features/settings/data/web_state_bundle_codec.dart';
import 'package:ferrislm_app/src/features/settings/models/mcp_server_ui_model.dart';
import 'package:ferrislm_app/src/features/settings/presentation/mcp_server_inspector_widgets.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/adapters_and_placement_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/ssh_key_import_card.dart';
import 'package:ferrislm_app/src/features/settings/state_export_import_modal.dart';

void main() {
  group('L73.H.3 / L73.F.2 StateExportImportModal Conformance Tests', () {
    testWidgets(
      'Export tab allows selecting trajectory window presets and toggles',
      (tester) async {
        tester.view.physicalSize = const Size(1200, 1000);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        StateExportOptions? capturedOptions;

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: StateExportImportModal(
                onExport: (options) async {
                  capturedOptions = options;
                  return [1, 2, 3, 4, 5];
                },
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Export / Import App State'), findsOneWidget);
        expect(find.byKey(const Key('tab_export_state')), findsOneWidget);
        expect(find.byKey(const Key('tab_import_state')), findsOneWidget);

        // Default is 7 days
        await tester.ensureVisible(
          find.byKey(const Key('btn_export_flmstate')),
        );
        await tester.tap(find.byKey(const Key('btn_export_flmstate')));
        await tester.pumpAndSettle();

        expect(capturedOptions, isNotNull);
        expect(capturedOptions!.trajectoryDays, 7);
        expect(capturedOptions!.includeAttachments, isTrue);
        expect(capturedOptions!.includeBoxVfsWorkspace, isTrue);
        expect(capturedOptions!.includeSecrets, isFalse);
        expect(find.byKey(const Key('export_success_banner')), findsOneWidget);
        expect(
          find.text(StateExportImportConstants.exportSuccessText(5)),
          findsOneWidget,
        );
        expect(
          find.textContaining(
            'Exported ${FormattingUtils.formatBytes(5)} successfully',
          ),
          findsOneWidget,
        );

        // Select '0 days (settings & tasks only)'
        await tester.ensureVisible(find.byKey(const Key('chip_window_0d')));
        await tester.tap(find.byKey(const Key('chip_window_0d')));
        await tester.pumpAndSettle();

        await tester.ensureVisible(
          find.byKey(const Key('btn_export_flmstate')),
        );
        await tester.tap(find.byKey(const Key('btn_export_flmstate')));
        await tester.pumpAndSettle();
        expect(capturedOptions!.trajectoryDays, 0);

        // Select 'All'
        await tester.ensureVisible(find.byKey(const Key('chip_window_all')));
        await tester.tap(find.byKey(const Key('chip_window_all')));
        await tester.pumpAndSettle();

        await tester.ensureVisible(
          find.byKey(const Key('btn_export_flmstate')),
        );
        await tester.tap(find.byKey(const Key('btn_export_flmstate')));
        await tester.pumpAndSettle();
        expect(capturedOptions!.trajectoryDays, isNull);

        // Select 'Last 1 day'
        await tester.ensureVisible(find.byKey(const Key('chip_window_1d')));
        await tester.tap(find.byKey(const Key('chip_window_1d')));
        await tester.pumpAndSettle();

        await tester.ensureVisible(
          find.byKey(const Key('btn_export_flmstate')),
        );
        await tester.tap(find.byKey(const Key('btn_export_flmstate')));
        await tester.pumpAndSettle();
        expect(capturedOptions!.trajectoryDays, 1);

        // Select '30 days'
        await tester.ensureVisible(find.byKey(const Key('chip_window_30d')));
        await tester.tap(find.byKey(const Key('chip_window_30d')));
        await tester.pumpAndSettle();

        await tester.ensureVisible(
          find.byKey(const Key('btn_export_flmstate')),
        );
        await tester.tap(find.byKey(const Key('btn_export_flmstate')));
        await tester.pumpAndSettle();
        expect(capturedOptions!.trajectoryDays, 30);

        // Select 'Custom N days' and enter 21
        await tester.ensureVisible(find.byKey(const Key('chip_window_custom')));
        await tester.tap(find.byKey(const Key('chip_window_custom')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('input_custom_days')), findsOneWidget);

        await tester.enterText(
          find.byKey(const Key('input_custom_days')),
          '21',
        );
        await tester.pumpAndSettle();

        // Toggle include secrets to true
        await tester.ensureVisible(
          find.byKey(const Key('switch_include_secrets')),
        );
        await tester.tap(find.byKey(const Key('switch_include_secrets')));
        await tester.pumpAndSettle();

        await tester.ensureVisible(
          find.byKey(const Key('btn_export_flmstate')),
        );
        await tester.tap(find.byKey(const Key('btn_export_flmstate')));
        await tester.pumpAndSettle();

        expect(capturedOptions!.trajectoryDays, 21);
        expect(capturedOptions!.includeSecrets, isTrue);
      },
    );

    testWidgets(
      'Import tab allows policy selection and renders import summary card',
      (tester) async {
        tester.view.physicalSize = const Size(1200, 1000);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        StateImportPolicy? capturedPolicy;
        List<int>? capturedBytes;

        const testSummary = StateImportSummary(
          conversationsImported: 3,
          timersRearmed: 2,
          scriptsRestored: 1,
          permissionGrantsLoaded: 4,
          checkpointsResumed: 2,
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: StateExportImportModal(
                preselectedImportBytes: [0x50, 0x4B, 0x03, 0x04],
                onImport: (bytes, policy) async {
                  capturedBytes = bytes;
                  capturedPolicy = policy;
                  return testSummary;
                },
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Switch to Import State tab
        await tester.tap(find.byKey(const Key('tab_import_state')));
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('import_selected_file_banner')),
          findsOneWidget,
        );
        expect(
          find.text(StateExportImportConstants.selectedStateBundleText(4)),
          findsOneWidget,
        );
        expect(
          find.textContaining(FormattingUtils.formatBytes(4)),
          findsOneWidget,
        );

        // Select ReplaceAll policy
        await tester.ensureVisible(
          find.byKey(const Key('radio_import_policy_replace')),
        );
        await tester.tap(find.byKey(const Key('radio_import_policy_replace')));
        await tester.pumpAndSettle();

        // Trigger import
        await tester.ensureVisible(
          find.byKey(const Key('btn_import_flmstate')),
        );
        await tester.tap(find.byKey(const Key('btn_import_flmstate')));
        await tester.pumpAndSettle();

        expect(capturedPolicy, StateImportPolicy.replaceAll);
        expect(capturedBytes, [0x50, 0x4B, 0x03, 0x04]);

        // Verify Summary Card
        expect(find.byKey(const Key('import_summary_card')), findsOneWidget);
        expect(find.text('Conversations imported: 3'), findsOneWidget);
        expect(find.text('Scheduled timers rearmed: 2'), findsOneWidget);
        expect(find.text('Scheduled scripts restored: 1'), findsOneWidget);
        expect(find.text('Permission grants loaded: 4'), findsOneWidget);
        expect(find.text('Generation checkpoints resumed: 2'), findsOneWidget);

        // Switch back to MergeKeepNewer policy and re-import
        await tester.ensureVisible(
          find.byKey(const Key('radio_import_policy_merge')),
        );
        await tester.tap(find.byKey(const Key('radio_import_policy_merge')));
        await tester.pumpAndSettle();

        await tester.ensureVisible(
          find.byKey(const Key('btn_import_flmstate')),
        );
        await tester.tap(find.byKey(const Key('btn_import_flmstate')));
        await tester.pumpAndSettle();

        expect(capturedPolicy, StateImportPolicy.mergeKeepNewer);
      },
    );

    testWidgets('Import tab displays error banner on import failure', (
      tester,
    ) async {
      tester.view.physicalSize = const Size(1200, 1000);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: StateExportImportModal(
              preselectedImportBytes: [0x00, 0x01],
              onImport: (bytes, policy) async {
                throw Exception('Corrupted archive SHA-256 digest mismatch');
              },
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('tab_import_state')));
      await tester.pumpAndSettle();

      await tester.ensureVisible(find.byKey(const Key('btn_import_flmstate')));
      await tester.tap(find.byKey(const Key('btn_import_flmstate')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('import_error_banner')), findsOneWidget);
      expect(
        find.textContaining('Corrupted archive SHA-256 digest mismatch'),
        findsOneWidget,
      );
    });

    testWidgets(
      'Recover & Repair tab triggers deep storage recovery and renders summary card',
      (tester) async {
        tester.view.physicalSize = const Size(1200, 1000);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);

        String? capturedExtraFile;

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: StateExportImportModal(
                onRecover: (extraFile) async {
                  capturedExtraFile = extraFile;
                  return const DeepStorageRecoverySummary(
                    conversationsRecovered: 4,
                    messagesRecovered: 18,
                    eventsRecovered: 42,
                    checkpointsRecovered: 2,
                    configKeysSalvaged: <String>[
                      'sampling.temperature',
                      'ui.theme_mode'
                    ],
                    inspectedFiles: <String>[
                      'trajectories.db.corrupt.1',
                      'agent.toml.corrupt'
                    ],
                  );
                },
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('tab_recover_state')), findsOneWidget);
        await tester.tap(find.byKey(const Key('tab_recover_state')));
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(const Key('input_recover_extra_file')),
          '/tmp/broken.flmstate',
        );
        await tester.pumpAndSettle();

        await tester.ensureVisible(
          find.byKey(const Key('btn_recover_storage')),
        );
        await tester.tap(find.byKey(const Key('btn_recover_storage')));
        await tester.pumpAndSettle();

        expect(capturedExtraFile, '/tmp/broken.flmstate');
        expect(find.byKey(const Key('recover_summary_card')), findsOneWidget);
        expect(find.text('Conversations recovered: 4'), findsOneWidget);
        expect(find.text('Messages recovered: 18'), findsOneWidget);
        expect(find.text('Events recovered: 42'), findsOneWidget);
        expect(find.text('Checkpoints recovered: 2'), findsOneWidget);
        expect(
          find.text(StateExportImportConstants.configKeysSalvagedText(2)),
          findsOneWidget,
        );
        expect(find.text('Config keys restored: 2'), findsOneWidget);
        expect(find.text('Config keys salvaged: 2'), findsNothing);
        expect(find.text('Files inspected: 2'), findsOneWidget);
      },
    );

    testWidgets(
      '390x844 phone layout keeps all 6 history window chips on a single row, retains tab state across switches, and updates _importBytes on re-export',
      (tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        int exportCount = 0;

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: StateExportImportModal(
                onExport: (options) async {
                  exportCount += 1;
                  return exportCount == 1
                      ? <int>[1, 2, 3]
                      : <int>[10, 20, 30, 40, 50, 60, 70, 80];
                },
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // All 6 history window chips share the exact same vertical row (dy)
        final List<String> chipKeys = <String>[
          'chip_window_all',
          'chip_window_1d',
          'chip_window_7d',
          'chip_window_30d',
          'chip_window_0d',
          'chip_window_custom',
        ];
        final double firstChipY =
            tester.getCenter(find.byKey(Key(chipKeys.first))).dy;
        for (final String key in chipKeys) {
          expect(
            tester.getCenter(find.byKey(Key(key))).dy,
            equals(firstChipY),
          );
        }

        // Select Custom N days and set to 45, then run first export (3 bytes)
        await tester.ensureVisible(find.byKey(const Key('chip_window_custom')));
        await tester.tap(find.byKey(const Key('chip_window_custom')));
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(const Key('input_custom_days')),
          '45',
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('btn_export_flmstate')));
        await tester.pumpAndSettle();
        expect(
          find.text(StateExportImportConstants.exportSuccessText(3)),
          findsOneWidget,
        );

        // Switch to Import tab -> verify 3 B selected and select ReplaceAll policy
        await tester.tap(find.byKey(const Key('tab_import_state')));
        await tester.pumpAndSettle();
        expect(
          find.text(StateExportImportConstants.selectedStateBundleText(3)),
          findsOneWidget,
        );
        await tester.tap(find.byKey(const Key('radio_import_policy_replace')));
        await tester.pumpAndSettle();

        // Switch to Recover tab -> enter extra file path
        await tester.tap(find.byKey(const Key('tab_recover_state')));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('input_recover_extra_file')),
          '/tmp/retained.flmstate',
        );
        await tester.pumpAndSettle();

        // Switch back to Export tab -> verify Custom 45 days and export banner retained, then re-export (8 B)
        await tester.tap(find.byKey(const Key('tab_export_state')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('input_custom_days')), findsOneWidget);
        expect(find.text('45'), findsOneWidget);
        expect(find.byKey(const Key('export_success_banner')), findsOneWidget);

        await tester.tap(find.byKey(const Key('btn_export_flmstate')));
        await tester.pumpAndSettle();
        expect(
          find.text(StateExportImportConstants.exportSuccessText(8)),
          findsOneWidget,
        );

        // Switch back to Import tab -> verify _importBytes updated to 8 B and ReplaceAll policy retained
        await tester.tap(find.byKey(const Key('tab_import_state')));
        await tester.pumpAndSettle();
        expect(
          find.text(StateExportImportConstants.selectedStateBundleText(8)),
          findsOneWidget,
        );
        final RadioListTile<StateImportPolicy> replaceRadio =
            tester.widget<RadioListTile<StateImportPolicy>>(
          find.byKey(const Key('radio_import_policy_replace')),
        );
        expect(replaceRadio.groupValue, equals(StateImportPolicy.replaceAll));

        // Switch back to Recover tab -> verify extra file path retained
        await tester.tap(find.byKey(const Key('tab_recover_state')));
        await tester.pumpAndSettle();
        expect(find.text('/tmp/retained.flmstate'), findsOneWidget);
      },
    );

    testWidgets(
      'SshKeyImportCard 390px layout, McpServerConnectionAndToolsTile non-fabricated RTT, McpToolInspectorDialog try/catch, and AdaptersClusterPeersSection compact stacking',
      (tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final TextEditingController labelCtrl = TextEditingController();
        final TextEditingController hostsCtrl = TextEditingController();
        final TextEditingController pemCtrl = TextEditingController();
        addTearDown(labelCtrl.dispose);
        addTearDown(hostsCtrl.dispose);
        addTearDown(pemCtrl.dispose);

        const McpServerUiModel unprobedServer = McpServerUiModel(
          id: 'filesystem',
          enabled: true,
          transportSummary: 'stdio: mcp-fs',
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                padding: const EdgeInsets.all(16),
                child: Column(
                  children: <Widget>[
                    SshKeyImportCard(
                      labelController: labelCtrl,
                      hostsController: hostsCtrl,
                      privateKeyController: pemCtrl,
                      onPickKeyFile: () {},
                      onPasteKeyFromClipboard: () {},
                      onImportPrivateKey: () {},
                      onGenerateEd25519Key: () {},
                      isCompact: true,
                    ),
                    McpServerConnectionAndToolsTile(
                      server: unprobedServer,
                      isExpanded: true,
                      onToggleExpand: () {},
                      onProbeConnection: () {},
                      onToggleServer: (_) {},
                      onRemoveServer: () {},
                      onToggleTool: (_, __) {},
                      onInspectTool: (_) {},
                    ),
                    AdaptersClusterPeersSection(
                      routingMode: ClusterRoutingModeUi.values.first,
                      clusterPeers: const <ClusterPeerEntryDto>[],
                      onRoutingModeChanged: (_) {},
                      onActivationDtypeChanged: (_) {},
                      onTopologyChanged: (_) {},
                      onPairClusterNode: (_) => true,
                      onRemoveClusterPeer: (_) {},
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // SshKeyImportCard: Key Label + Allowed SSH Hosts stack vertically on 390px phone (< 420dp breakpoint)
        expect(
          tester.getCenter(find.byKey(const Key('ssh_key_hosts_field'))).dy,
          greaterThan(
            tester.getCenter(find.byKey(const Key('ssh_key_label_field'))).dy,
          ),
        );
        // SshKeyImportCard: Import Private Key + Generate Ed25519 Key sit side-by-side on 1 row
        expect(
          tester
              .getCenter(
                find.byKey(const Key('ssh_import_private_key_button')),
              )
              .dy,
          equals(
            tester
                .getCenter(
                  find.byKey(const Key('ssh_generate_ed25519_button')),
                )
                .dy,
          ),
        );

        // McpServerConnectionAndToolsTile: no fabricated RTT 11 ms when latencyMs == null
        expect(find.textContaining('RTT'), findsNothing);

        // AdaptersClusterPeersSection: Pair button stacked below URI field on compact width
        expect(
          tester
              .getCenter(
                find.byKey(AdaptersAndPlacementCard.clusterPairNodeButtonKey),
              )
              .dy,
          greaterThan(
            tester
                .getCenter(
                  find.byKey(AdaptersAndPlacementCard.clusterPairUriFieldKey),
                )
                .dy,
          ),
        );

        // McpToolInspectorDialog: catches onCallTool exception and renders Error: ...
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: McpToolInspectorDialog(
                server: unprobedServer,
                tool: unprobedServer.effectiveTools.first,
                onCallTool: (_, __, ___) async {
                  throw StateError('Transport closed');
                },
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('mcp_tool_run_test_call_btn')));
        await tester.pumpAndSettle();
        expect(find.textContaining('Error: Bad state: Transport closed'),
            findsOneWidget);
      },
    );

    testWidgets(
      'Export tab respects cancelled file save dialog and WebStateBundleCodec round-trips browser state',
      (tester) async {
        bool saveConfirmed = false;
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: StateExportImportModal(
                onExport: (_) async => <int>[9, 8, 7, 6],
                onSaveExportedBytes: (_) async => saveConfirmed,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Custom days'), findsOneWidget);

        // Cancelled save dialog must NOT show exported success banner.
        await tester.tap(find.byKey(const Key('btn_export_flmstate')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('export_success_banner')), findsNothing);

        // Confirmed save dialog shows exported success banner.
        saveConfirmed = true;
        await tester.tap(find.byKey(const Key('btn_export_flmstate')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('export_success_banner')), findsOneWidget);

        // Verify WebStateBundleCodec export + secret scrubbing + import roundtrip.
        const BrowserConfigStorage storage = BrowserConfigStorage();
        storage.write(
          WebStateBundleCodec.browserConfigStorageKey,
          '{"toml_text":"[mcp]\\nserver_auth_token = \\"secret_123\\"\\n[ui]\\ntheme_mode = \\"dark\\""}',
        );
        final exportedBytes = WebStateBundleCodec.exportBrowserState(
          storage: storage,
          includeSecrets: false,
        );
        final String exportedJson = String.fromCharCodes(exportedBytes);
        expect(exportedJson, isNot(contains('secret_123')));
        expect(exportedJson, contains('flmstate-web-v1'));

        final StateImportSummary imported =
            WebStateBundleCodec.importBrowserState(
          bytes: exportedBytes,
          policy: StateImportPolicy.replaceAll,
          storage: storage,
        );
        expect(imported.permissionGrantsLoaded, equals(1));
      },
    );
  });
}

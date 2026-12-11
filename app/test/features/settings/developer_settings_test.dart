import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_error.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_state.dart';
import 'package:ferrislm_app/src/features/settings/presentation/pages/developer_settings_page.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/rust_config_overview_card.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart';

import 'recording_config_gateway.dart';

void main() {
  const String testStoreDesc = 'Filesystem (/custom/path/agent.toml)';
  const String testDeclaredKey = 'ui.theme_mode';
  const String testDeclaredValue = 'lights_out';
  const String testUndeclaredKey = 'custom.experimental_flag';
  const String testUndeclaredValue = 'enabled';
  const String testToml =
      'schema_version = 1\n[ext]\nui.theme_mode = "lights_out"\ncustom.experimental_flag = "enabled"\n';

  group('L69.C.3 Developer Settings & Real Store Inspection', () {
    testWidgets(
      'RustConfigOverviewCard renders store description, TOML preview, and [ext] table with undeclared badge',
      (tester) async {
        final extEntries = <ConfigExtEntryUiModel>[
          const ConfigExtEntryUiModel(
            key: testDeclaredKey,
            valueDisplay: testDeclaredValue,
            isDeclared: true,
          ),
          const ConfigExtEntryUiModel(
            key: testUndeclaredKey,
            valueDisplay: testUndeclaredValue,
            isDeclared: false,
          ),
        ];

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: RustConfigOverviewCard(
                  configPath: '/custom/path/agent.toml',
                  storeDescription: testStoreDesc,
                  provenance: const <String, String>{'routing.default': 'user'},
                  toml: testToml,
                  extEntries: extEntries,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Card title & store description appear in the widget tree
        expect(
          find.text(RustConfigOverviewCardConstants.cardTitle),
          findsOneWidget,
        );
        expect(find.text('Configuration File'), findsOneWidget);
        expect(find.textContaining(testStoreDesc), findsOneWidget);
        expect(
          find.byKey(const Key('rust_config_store_description')),
          findsOneWidget,
        );

        // 2. TOML preview block is collapsed behind 'View raw config' until expanded
        expect(
          find.text(RustConfigOverviewCardConstants.inspectTomlTitle),
          findsOneWidget,
        );
        expect(find.text('View raw config'), findsOneWidget);
        expect(find.text('Inspect agent.toml'), findsNothing);
        await tester.tap(find.byKey(RustConfigOverviewCard.inspectTomlTileKey));
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('rust_config_toml_preview')),
          findsOneWidget,
        );
        expect(
          find.textContaining('schema_version = 1', findRichText: true),
          findsOneWidget,
        );
        expect(
          find.textContaining(testDeclaredKey, findRichText: true),
          findsWidgets,
        );

        // 3. Ext table renders both declared and undeclared rows
        expect(
          find.byKey(const Key('rust_config_ext_row_ui.theme_mode')),
          findsOneWidget,
        );
        expect(find.text(testDeclaredKey), findsOneWidget);
        expect(
          find.byKey(const Key('ext_undeclared_ui.theme_mode')),
          findsNothing,
        );

        expect(
          find.byKey(const Key('rust_config_ext_row_custom.experimental_flag')),
          findsOneWidget,
        );
        expect(find.text(testUndeclaredKey), findsOneWidget);
        expect(
          find.byKey(const Key('ext_undeclared_custom.experimental_flag')),
          findsOneWidget,
        );
        expect(find.text(StringConstants.extUndeclaredBadge), findsOneWidget);
      },
    );

    testWidgets(
      'DeveloperSettingsPage projects store description and [ext] entries from settingsProvider',
      (tester) async {
        final customDto = copyDto(
          baseConfigDto,
          storeDescription: testStoreDesc,
          extEntries: <ConfigExtEntryDto>[
            const ConfigExtEntryDto(
              key: testUndeclaredKey,
              valueDisplay: testUndeclaredValue,
              isDeclared: false,
            ),
          ],
          tomlText: testToml,
        );

        final container = ProviderContainer(
          overrides: [
            settingsProvider.overrideWith(
              (ref) => ConfigProjectionNotifier(
                gateway: RecordingConfigGateway(current: customDto),
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: DeveloperSettingsPage()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.textContaining(testStoreDesc), findsOneWidget);
        expect(find.text(testUndeclaredKey), findsOneWidget);
        expect(find.text(StringConstants.extUndeclaredBadge), findsOneWidget);
        // Duplicate ConnectionSnippetsCard & duplicate Session Handoff row removed.
        expect(find.byKey(const Key('connection_snippets_card')), findsNothing);
        expect(find.textContaining('Session Handoff'), findsNothing);
      },
    );

    testWidgets(
      'DeveloperSettingsPage renders no TOML document before a Rust snapshot exists',
      (tester) async {
        final RecordingConfigGateway gateway =
            RecordingConfigGateway(current: baseConfigDto)
              ..snapshotError = const ConfigStoreUnavailable(
                reason: 'bridge offline',
              );
        final container = ProviderContainer(
          overrides: [
            settingsProvider.overrideWith(
              (ref) => ConfigProjectionNotifier(gateway: gateway),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: DeveloperSettingsPage()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(RustConfigOverviewCard), findsNothing);
        expect(
          find.byKey(const Key('rust_config_overview_pending')),
          findsOneWidget,
        );
        expect(container.read(settingsProvider).rustConfigToml, isEmpty);
      },
    );

    testWidgets(
      'RustConfigOverviewCard renders Store: Filesystem (/tmp/agent.toml) without duplicating Store: Store:',
      (tester) async {
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: RustConfigOverviewCard(
                  configPath: '/tmp/agent.toml',
                  storeDescription: 'Store: Filesystem (/tmp/agent.toml)',
                  provenance: <String, String>{'routing.default': 'user'},
                  toml: testToml,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.text('Store: Filesystem (/tmp/agent.toml)'),
          findsOneWidget,
        );
        expect(
          find.textContaining('Store: Store:'),
          findsNothing,
        );
      },
    );
  });
}

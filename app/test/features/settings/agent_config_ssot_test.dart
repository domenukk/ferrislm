import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/models/agent_config.dart';
import 'package:ferrislm_app/src/features/settings/presentation/policy_settings_screen.dart';
import 'package:ferrislm_app/src/features/settings/providers/agent_config_provider.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('L147.A.2 AgentConfig & Policy/Sandbox Single Source of Truth', () {
    test('defaultToolOverrides uses canonical Rust tool names', () {
      expect(
        AgentConfig.defaultToolOverrides.keys,
        containsAll(<String>[
          'read_file',
          'write_file',
          'shell',
          'python',
          'web_fetch',
          'web_search',
          'list_dir',
        ]),
      );
      expect(
        AgentConfig.defaultToolOverrides.containsKey('file_read'),
        isFalse,
      );
      expect(
        AgentConfig.defaultToolOverrides.containsKey('file_write'),
        isFalse,
      );
      expect(
        AgentConfig.defaultToolOverrides.containsKey('http_fetch'),
        isFalse,
      );
    });

    test(
      'AgentConfigNotifier dispatches typed SettingsPatch variants, preserves user TOML comments and non-user layers, and round-trips through ConfigOverviewDto',
      () async {
        final BrowserSettingsConfigGateway gateway =
            BrowserSettingsConfigGateway();
        addTearDown(gateway.dispose);
        // Seed user TOML with user comments and formatting
        await gateway.apply(
          const RawTomlPatch(
            '# Custom user comment at top of agent.toml\n'
            'schema_version = 1\n'
            '# Preserve this inline comment too\n'
            '[agent]\n'
            'default_session_mode = "standard"\n',
          ),
        );
        final List<SettingsPatch> recordedPatches = <SettingsPatch>[];

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(gateway),
          ],
        );
        addTearDown(container.dispose);

        await container.read(settingsProvider.notifier).initialLoad;

        final AgentConfigNotifier notifier = AgentConfigNotifier(
          initialConfig: AgentConfig.fromOverviewDto(
            container.read(settingsProvider).overviewDto!,
          ),
          onPersistDefaultMode:
              container.read(settingsProvider.notifier).setDefaultSessionMode,
          onApplyPatch: (SettingsPatch patch) {
            recordedPatches.add(patch);
            return container
                .read(settingsProvider.notifier)
                .applyPolicyOrSandboxPatch(patch);
          },
        );

        notifier.addAllowlistFile('/workspace/src/main.rs');
        notifier.addAllowlistDirectory('/workspace/crates');
        notifier.addShellCommandPattern('cargo check *');
        notifier.toggleLanAccess(true);
        notifier.setMaxToolMemoryMb(256);
        notifier.setMaxPythonSuspensions(64);
        notifier.setMaxTraversalEntries(25000);
        notifier.setClassDecision('network', PolicyDecisionOption.approve);
        notifier.setToolOverride('write_file', PolicyDecisionOption.approve);

        await notifier.saveConfig();
        expect(notifier.state.isSaved, isTrue);

        // Zero RawTomlPatch regex splices emitted by saveConfig()
        expect(recordedPatches.whereType<RawTomlPatch>(), isEmpty);

        expect(
          recordedPatches.whereType<PolicyAllowlistFilesPatch>().single.files,
          equals(<String>['/workspace/src/main.rs']),
        );
        expect(
          recordedPatches
              .whereType<PolicyAllowlistDirectoriesPatch>()
              .single
              .directories,
          equals(<String>['/workspace/crates']),
        );
        expect(
          recordedPatches
              .whereType<ShellCommandPatternsPatch>()
              .single
              .patterns,
          contains('cargo check *'),
        );
        expect(
          recordedPatches.whereType<SandboxAllowLanPatch>().single.allowLan,
          isTrue,
        );
        final SandboxLimitsPatch lastLimits =
            recordedPatches.whereType<SandboxLimitsPatch>().last;
        expect(lastLimits.maxToolMemoryMb, 256);
        expect(lastLimits.maxPythonSuspensions, 64);
        expect(lastLimits.maxTraversalEntries, 25000);
        expect(
          recordedPatches
              .whereType<PolicyClassDecisionPatch>()
              .single
              .className,
          'network',
        );
        expect(
          recordedPatches.whereType<PolicyToolOverridePatch>().single.tool,
          'write_file',
        );

        final ConfigOverviewDto snapshot = await gateway.snapshot();
        // User comments in agent.toml are preserved across saveConfig()
        expect(
          snapshot.tomlText,
          contains('# Custom user comment at top of agent.toml'),
        );
        expect(
          snapshot.tomlText,
          contains('# Preserve this inline comment too'),
        );
        // Non-user layers (cli/preset) are not flattened into user TOML
        expect(snapshot.tomlText, isNot(contains('layer = "cli"')));

        final AgentConfig roundTripped = AgentConfig.fromOverviewDto(snapshot);
        expect(roundTripped.allowlistFiles, <String>['/workspace/src/main.rs']);
        expect(
          roundTripped.allowlistDirectories,
          <String>['/workspace/crates'],
        );
        expect(roundTripped.shellCommandPatterns, contains('cargo check *'));
        expect(roundTripped.allowLanAccess, isTrue);
        expect(roundTripped.maxToolMemoryMb, 256);
        expect(roundTripped.maxPythonSuspensions, 64);
        expect(roundTripped.maxTraversalEntries, 25000);
        expect(
          roundTripped.classDecisions['network'],
          PolicyDecisionOption.approve,
        );
        expect(
          roundTripped.toolOverrides['write_file'],
          PolicyDecisionOption.approve,
        );
      },
    );

    testWidgets(
      'PolicySettingsScreen renders canonical tool override keys and persists changes via typed patches',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 1400);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final BrowserSettingsConfigGateway gateway =
            BrowserSettingsConfigGateway();
        addTearDown(gateway.dispose);
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(gateway),
          ],
        );
        addTearDown(container.dispose);

        await container.read(settingsProvider.notifier).initialLoad;

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: PolicySettingsScreen()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('policy_tool_segment_read_file')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('policy_tool_segment_write_file')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('policy_tool_segment_web_fetch')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('policy_tool_segment_file_read')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('policy_tool_segment_file_write')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('policy_tool_segment_http_fetch')),
          findsNothing,
        );
        expect(find.text('Read File'), findsOneWidget);
        expect(find.text('Write File'), findsOneWidget);
        expect(find.text('Web Fetch'), findsOneWidget);
        expect(find.text('File Reader'), findsNothing);
        expect(find.text('File Writer'), findsNothing);

        // Distinct labels across all file-touching PolicyToolId variants.
        expect(PolicyToolId.readFile.title, equals('Read File'));
        expect(PolicyToolId.fileRead.title, equals('Read File Contents'));
        expect(PolicyToolId.writeFile.title, equals('Write File'));
        expect(PolicyToolId.fileWrite.title, equals('Save File Contents'));
        expect(PolicyToolId.editFile.title, equals('Edit File'));
      },
    );
  });
}

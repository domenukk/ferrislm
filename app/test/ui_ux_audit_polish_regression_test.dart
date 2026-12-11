import 'dart:async';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/constants/command_palette_constants.dart';
import 'package:ferrislm_app/src/core/constants/composer_constants.dart';
import 'package:ferrislm_app/src/core/constants/timeline_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_mounted_workbench_section.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/chat_screen_app_bar_actions.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/swarm_activity_pill.dart';
import 'package:ferrislm_app/src/features/chat/providers/runs_provider.dart';
import 'package:ferrislm_app/src/features/composer/presentation/composer_leading_actions.dart';
import 'package:ferrislm_app/src/features/composer/presentation/composer_overlay_types.dart';
import 'package:ferrislm_app/src/features/model/presentation/hf_mirror_settings_dialog.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/onboarding_svg_icons.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/models/mcp_server_ui_model.dart';
import 'package:ferrislm_app/src/features/settings/presentation/mcp_tool_inspector_dialog.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/keybindings_settings_card.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';
import 'package:ferrislm_app/src/features/timeline/timeline_models.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'helpers/mock_backend_service.dart';
import 'support/test_vault_delegate.dart';

abstract final class _UiUxRegressionTestConstants {
  static const int expectedGlyphCount = 93;
  static const double glyphTestSize = 24.0;
  static const double glyphGridSpacing = 6.0;
  static const Size glyphSurfaceSize = Size(960.0, 960.0);
  static const Size desktopAppBarSurfaceSize = Size(1280.0, 800.0);
  static const double desktopPaneWidth = 1024.0;
  static const int masterKeyLength = 32;
  static const int masterKeyByte = 0x42;

  static const String sampleServerId = 'workspace_docs';
  static const String sampleTransport = 'http · https://example.invalid/mcp';
  static const String sampleToolName = 'read_section';
  static const String sampleToolCanonicalName = 'workspace_docs.read_section';
  static const String sampleToolDescription =
      'Fetch a single documentation section by slug.';
  static const String sampleRequiredParam = 'slug';
  static const String sampleSchemaJson =
      '{"type":"object","properties":{"slug":{"type":"string"}},"required":["slug"]}';
  static const String sampleArgsJson = '{"slug":"routing"}';
  static const String sampleLiveResponse =
      '{"content":[{"type":"text","text":"Section loaded"}]}';

  static const String customMirrorUrl = 'https://mirror.example.org';
  static const String customBearerToken = 'hf_test_token_value';
  static const String openDialogLabel = 'Open HF Mirror';
  static const String testConversationId = 'conv_regression_1';
  static const String testBranchId = 'main';
  static const String testBackendId = 'local';
  static const String testModelId = 'local-test-model';
  static const String singleRunId = 'run_interactive_1';
  static const String childSubagentRunId = 'run_subagent_2';
  static const String slashLiteralText = '/';
  static const String vimShortcutSuffix = '(Vim)';
}

final class _RecordingHubConfigGateway
    implements SettingsConfigGateway, SettingsTierPatchReceiver {
  frb_config.ConfigOverviewDto _dto = TomlConfigMutator.defaultDto();
  final List<HubSettingsPatch> recordedHubPatches = <HubSettingsPatch>[];
  final List<SettingsPatch> recordedSettingsPatches = <SettingsPatch>[];
  final StreamController<frb_config.ConfigOverviewDto> _updates =
      StreamController<frb_config.ConfigOverviewDto>.broadcast();

  @override
  Future<frb_config.ConfigOverviewDto> snapshot() async => _dto;

  @override
  Future<frb_config.ConfigOverviewDto> handleTierPatch(Object patch) async {
    if (patch is HubSettingsPatch) {
      recordedHubPatches.add(patch);
      final String updatedToml = patch.toDto().applyToTomlText(_dto.tomlText);
      _dto = TomlConfigMutator.copyDto(_dto, tomlText: updatedToml);
      _updates.add(_dto);
    } else if (patch is KeybindingsConfigPatch) {
      final String updatedToml = patch.toDto().applyToTomlText(_dto.tomlText);
      _dto = TomlConfigMutator.copyDto(_dto, tomlText: updatedToml);
      _updates.add(_dto);
    }
    return _dto;
  }

  @override
  Future<frb_config.ConfigOverviewDto> apply(SettingsPatch patch) async {
    recordedSettingsPatches.add(patch);
    if (patch is RawTomlPatch) {
      _dto = TomlConfigMutator.copyDto(_dto, tomlText: patch.toml);
      _updates.add(_dto);
    }
    return _dto;
  }

  @override
  Stream<frb_config.ConfigOverviewDto> updates() => _updates.stream;

  Future<void> dispose() => _updates.close();
}

RunSnapshot _buildRunSnapshot({
  required String id,
  required RunStatus status,
  RunPriority priority = RunPriority.interactive,
  String? parentRunId,
}) {
  return RunSnapshot(
    id: RunId(field0: id),
    spec: RunSpec(
      conversation: const ConversationId(
        field0: _UiUxRegressionTestConstants.testConversationId,
      ),
      branch: const BranchId(field0: _UiUxRegressionTestConstants.testBranchId),
      model: const ModelRef(
        backend: _UiUxRegressionTestConstants.testBackendId,
        model: _UiUxRegressionTestConstants.testModelId,
      ),
      priority: priority,
      mode: SessionExecutionMode.standard,
      parent: parentRunId != null ? RunId(field0: parentRunId) : null,
    ),
    status: status,
    createdAt: BigInt.from(1000),
    updatedAt: BigInt.from(1005),
    promptTokens: 64,
    completionTokens: 16,
  );
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('UI/UX Audit & Polish Regression Suite', () {
    testWidgets(
      '1. All OnboardingSvgGlyph values render and paint in light and dark themes with zero exceptions',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(
          _UiUxRegressionTestConstants.glyphSurfaceSize,
        );
        addTearDown(() => tester.binding.setSurfaceSize(null));

        expect(
          OnboardingSvgGlyph.values,
          hasLength(_UiUxRegressionTestConstants.expectedGlyphCount),
        );

        for (final (String themeName, ThemeData theme) in <(String, ThemeData)>[
          ('light', AppTheme.light()),
          ('dark', AppTheme.dark()),
        ]) {
          for (final bool highlighted in const <bool>[false, true]) {
            final GlobalKey boundaryKey = GlobalKey();
            await tester.pumpWidget(
              MaterialApp(
                theme: theme,
                home: Scaffold(
                  body: RepaintBoundary(
                    key: boundaryKey,
                    child: Wrap(
                      spacing: _UiUxRegressionTestConstants.glyphGridSpacing,
                      runSpacing: _UiUxRegressionTestConstants.glyphGridSpacing,
                      children: <Widget>[
                        for (final OnboardingSvgGlyph glyph
                            in OnboardingSvgGlyph.values)
                          OnboardingSvgIcon(
                            key: ValueKey<String>(
                              'glyph_${themeName}_${highlighted}_${glyph.name}',
                            ),
                            glyph: glyph,
                            size: _UiUxRegressionTestConstants.glyphTestSize,
                            isHighlighted: highlighted,
                          ),
                      ],
                    ),
                  ),
                ),
              ),
            );
            await tester.pumpAndSettle();
            expect(
              tester.takeException(),
              isNull,
              reason:
                  'Zero exceptions expected in $themeName (highlighted=$highlighted)',
            );
            expect(
              find.byType(OnboardingSvgIcon),
              findsNWidgets(OnboardingSvgGlyph.values.length),
            );

            // Force full CustomPainter canvas execution across every glyph.
            final RenderRepaintBoundary boundary = boundaryKey.currentContext!
                .findRenderObject()! as RenderRepaintBoundary;
            await tester.runAsync(() async {
              final ui.Image rasterized = await boundary.toImage(
                pixelRatio: 1.0,
              );
              expect(rasterized.width, greaterThan(0));
              expect(rasterized.height, greaterThan(0));
              rasterized.dispose();
            });
            expect(tester.takeException(), isNull);
          }
        }
      },
    );

    test(
      '2. RewindMode.slashToken and TimelineConstants.formatRewindSlashCommand emit canonical Rust tokens and accurate backward step counts',
      () {
        expect(RewindMode.continueOnly.slashToken, equals('conversation'));
        expect(RewindMode.restoreAndContinue.slashToken, equals('both'));
        expect(RewindMode.restoreOnly.slashToken, equals('code'));
        expect(
          RewindMode.values.map((RewindMode m) => m.slashToken).toSet(),
          equals(const <String>{'conversation', 'both', 'code'}),
        );

        expect(
          TimelineConstants.computeRewindStepsBack(
            turnId: 'turn_2',
            totalTurns: 5,
          ),
          equals(3),
        );
        expect(
          TimelineConstants.computeRewindStepsBack(
            turnId: 'turn_2_alt',
            totalTurns: 6,
          ),
          equals(4),
        );
        expect(
          TimelineConstants.computeRewindStepsBack(
            turnId: 'turn_5',
            totalTurns: 5,
          ),
          equals(1),
        );
        expect(
          TimelineConstants.computeRewindStepsBack(
            turnId: 'turn_1',
            totalTurns: 1,
          ),
          equals(1),
        );

        for (final (RewindMode mode, String expectedToken)
            in <(RewindMode, String)>[
          (RewindMode.continueOnly, 'conversation'),
          (RewindMode.restoreAndContinue, 'both'),
          (RewindMode.restoreOnly, 'code'),
        ]) {
          final int steps = TimelineConstants.computeRewindStepsBack(
            turnId: 'turn_3',
            totalTurns: 7,
          );
          expect(
            TimelineConstants.formatRewindSlashCommand(
              stepsBack: steps,
              slashToken: mode.slashToken,
            ),
            equals('/rewind 4 $expectedToken'),
          );
        }
      },
    );

    test(
      '3. CommandPaletteConstants.formatGoalSetSlashCommand emits --max-tokens and --timeout-mins',
      () {
        final String command =
            CommandPaletteConstants.formatGoalSetSlashCommand(
          tokens: 65536,
          mins: 45,
          stop: '  All workspace tests pass with zero warnings  ',
        );
        expect(
          command,
          equals(
            '/goal set --max-tokens 65536 --timeout-mins 45 '
            'All workspace tests pass with zero warnings',
          ),
        );
        expect(command, contains('--max-tokens 65536'));
        expect(command, contains('--timeout-mins 45'));
      },
    );

    test(
      '4. ComposerMentionCandidate.defaultCatalog is empty with zero leaked internal repo files',
      () {
        expect(ComposerMentionCandidate.defaultCatalog, isEmpty);
      },
    );

    testWidgets(
      '5. McpToolInspectorDialog with onCallTool: null displays schema honestly without fake JSON-RPC OK result, and invokes onCallTool when provided',
      (WidgetTester tester) async {
        const McpServerToolUiModel sampleTool = McpServerToolUiModel(
          name: _UiUxRegressionTestConstants.sampleToolName,
          canonicalName: _UiUxRegressionTestConstants.sampleToolCanonicalName,
          description: _UiUxRegressionTestConstants.sampleToolDescription,
          inputSchemaJson: _UiUxRegressionTestConstants.sampleSchemaJson,
          requiredParams: <String>[
            _UiUxRegressionTestConstants.sampleRequiredParam,
          ],
        );
        const McpServerUiModel sampleServer = McpServerUiModel(
          id: _UiUxRegressionTestConstants.sampleServerId,
          enabled: true,
          transportSummary: _UiUxRegressionTestConstants.sampleTransport,
          discoveredTools: <McpServerToolUiModel>[sampleTool],
        );

        // Case A: onCallTool is null -> schema & required params visible, no Run button or fake OK JSON-RPC.
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: McpToolInspectorDialog(
                server: sampleServer,
                tool: sampleTool,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.text(_UiUxRegressionTestConstants.sampleToolDescription),
          findsOneWidget,
        );
        expect(
          find.text(_UiUxRegressionTestConstants.sampleRequiredParam),
          findsOneWidget,
        );
        expect(
          find.byKey(
            const Key(McpToolInspectorDialogConstants.schemaViewerKey),
          ),
          findsOneWidget,
        );
        expect(
          find.text(_UiUxRegressionTestConstants.sampleSchemaJson),
          findsOneWidget,
        );
        expect(
          find.byKey(
            const Key(McpToolInspectorDialogConstants.runTestCallBtnKey),
          ),
          findsNothing,
        );
        expect(
          find.byKey(
            const Key(McpToolInspectorDialogConstants.testArgsFieldKey),
          ),
          findsNothing,
        );
        expect(
          find.byKey(
            const Key(McpToolInspectorDialogConstants.testResultBoxKey),
          ),
          findsNothing,
        );
        expect(find.textContaining('jsonrpc'), findsNothing);
        expect(find.textContaining('"status": "OK"'), findsNothing);

        // Case B: onCallTool provided -> invokes callback with exact args and shows real response.
        (String, String, String)? recordedCall;
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: McpToolInspectorDialog(
                server: sampleServer,
                tool: sampleTool,
                onCallTool: (
                  String serverId,
                  String toolName,
                  String argumentsJson,
                ) async {
                  recordedCall = (serverId, toolName, argumentsJson);
                  return _UiUxRegressionTestConstants.sampleLiveResponse;
                },
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder argsField = find.byKey(
          const Key(McpToolInspectorDialogConstants.testArgsFieldKey),
        );
        final Finder runBtn = find.byKey(
          const Key(McpToolInspectorDialogConstants.runTestCallBtnKey),
        );
        expect(argsField, findsOneWidget);
        expect(runBtn, findsOneWidget);

        await tester.enterText(
          argsField,
          _UiUxRegressionTestConstants.sampleArgsJson,
        );
        await tester.tap(runBtn);
        await tester.pumpAndSettle();

        expect(
          recordedCall,
          equals((
            _UiUxRegressionTestConstants.sampleServerId,
            _UiUxRegressionTestConstants.sampleToolName,
            _UiUxRegressionTestConstants.sampleArgsJson,
          )),
        );
        expect(
          find.byKey(
            const Key(McpToolInspectorDialogConstants.testResultBoxKey),
          ),
          findsOneWidget,
        );
        expect(
          find.text(_UiUxRegressionTestConstants.sampleLiveResponse),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      '6. HfMirrorSettingsDialog close button dismisses without persisting hint URL, while Save persists via SettingsHubPatch',
      (WidgetTester tester) async {
        KeystoreSecureTokenStorage.debugDefaultTestVaultDelegate =
            InMemoryTestVaultDelegate();
        addTearDown(() {
          KeystoreSecureTokenStorage.debugDefaultTestVaultDelegate = null;
        });
        final KeystoreSecureTokenStorage tokenStorage =
            KeystoreSecureTokenStorage(
          forceVolatileTestMode: true,
          customMasterKey: Uint8List.fromList(
            List<int>.filled(
              _UiUxRegressionTestConstants.masterKeyLength,
              _UiUxRegressionTestConstants.masterKeyByte,
            ),
          ),
        );
        final _RecordingHubConfigGateway gateway = _RecordingHubConfigGateway();
        addTearDown(gateway.dispose);

        int onSavedCount = 0;

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              secureTokenStorageProvider.overrideWithValue(tokenStorage),
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: Builder(
                  builder: (BuildContext context) => FilledButton(
                    onPressed: () => HfMirrorSettingsDialog.show(
                      context,
                      onSaved: () => onSavedCount += 1,
                    ),
                    child: const Text(
                      _UiUxRegressionTestConstants.openDialogLabel,
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Open dialog and tap Close (X) -> must NOT persist default hint URL or fire HubSettingsPatch.
        await tester.tap(
          find.text(_UiUxRegressionTestConstants.openDialogLabel),
        );
        await tester.pumpAndSettle();
        expect(
          find.text(ToolActionConstants.hfMirrorSettingsTitle),
          findsOneWidget,
        );

        await tester.tap(
          find.byTooltip(ToolActionConstants.hfMirrorCloseTooltip),
        );
        await tester.pumpAndSettle();

        expect(
          find.text(ToolActionConstants.hfMirrorSettingsTitle),
          findsNothing,
        );
        expect(onSavedCount, equals(0));
        expect(await tokenStorage.readHfMirrorUrl(), isNull);
        expect(await tokenStorage.readHfBearerToken(), isNull);
        expect(gateway.recordedHubPatches, isEmpty);
        expect(gateway.recordedSettingsPatches, isEmpty);

        // Re-open dialog, enter custom URL + token, tap Save -> persists via SettingsHubPatch + SecureTokenStorage.
        await tester.tap(
          find.text(_UiUxRegressionTestConstants.openDialogLabel),
        );
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(const Key(ToolActionConstants.hfMirrorUrlFieldKey)),
          _UiUxRegressionTestConstants.customMirrorUrl,
        );
        await tester.enterText(
          find.byKey(const Key(ToolActionConstants.hfMirrorTokenFieldKey)),
          _UiUxRegressionTestConstants.customBearerToken,
        );
        await tester.tap(
          find.byKey(const Key(ToolActionConstants.hfMirrorSaveButtonKey)),
        );
        await tester.pumpAndSettle();

        expect(
          find.text(ToolActionConstants.hfMirrorSettingsTitle),
          findsNothing,
        );
        expect(onSavedCount, equals(1));
        expect(
          await tokenStorage.readHfMirrorUrl(),
          equals(_UiUxRegressionTestConstants.customMirrorUrl),
        );
        expect(
          await tokenStorage.readHfBearerToken(),
          equals(_UiUxRegressionTestConstants.customBearerToken),
        );
        expect(gateway.recordedHubPatches, hasLength(1));
        final HubSettingsPatch persistedPatch =
            gateway.recordedHubPatches.single;
        expect(
          persistedPatch.endpoint,
          equals(_UiUxRegressionTestConstants.customMirrorUrl),
        );
        expect(
          persistedPatch.token,
          equals(_UiUxRegressionTestConstants.customBearerToken),
        );
        final frb_config.ConfigOverviewDto savedDto = await gateway.snapshot();
        expect(
          savedDto.hub.endpoint,
          equals(_UiUxRegressionTestConstants.customMirrorUrl),
        );
      },
    );

    testWidgets(
      '7. Chat AppBar hides SwarmActivityPill when hasSwarmActivity is false, shows it for real swarms, ComposerLeadingActions uses OnboardingSvgGlyph.slashCommand, and KeybindingsSettingsCard gates (Vim) rows',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(
          _UiUxRegressionTestConstants.desktopAppBarSurfaceSize,
        );
        addTearDown(() => tester.binding.setSurfaceSize(null));

        // Single interactive user turn -> activeRunsCount == 1, hasSwarmActivity == false.
        final RunsState singleTurnRuns = RunsState(
          runs: <RunSnapshot>[
            _buildRunSnapshot(
              id: _UiUxRegressionTestConstants.singleRunId,
              status: const RunStatus.running(),
            ),
          ],
        );
        expect(singleTurnRuns.activeRunsCount, equals(1));
        expect(singleTurnRuns.hasSwarmActivity, isFalse);

        // Parent + spawned child subagent -> activeRunsCount == 2, hasSwarmActivity == true.
        final RunsState activeSwarmRuns = RunsState(
          runs: <RunSnapshot>[
            _buildRunSnapshot(
              id: _UiUxRegressionTestConstants.singleRunId,
              status: const RunStatus.running(),
            ),
            _buildRunSnapshot(
              id: _UiUxRegressionTestConstants.childSubagentRunId,
              status: const RunStatus.running(),
              parentRunId: _UiUxRegressionTestConstants.singleRunId,
            ),
          ],
        );
        expect(activeSwarmRuns.hasSwarmActivity, isTrue);

        Widget buildChatChromeHarness(RunsState runsState) {
          final MockBackendService backend = MockBackendService();
          return ProviderScope(
            key: UniqueKey(),
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
              runsProvider.overrideWith(
                (Ref ref) => RunsNotifier(backend, runsState),
              ),
            ],
            child: MaterialApp(
              home: Consumer(
                builder: (BuildContext context, WidgetRef ref, _) {
                  final RunsState watchedRuns = ref.watch(runsProvider);
                  return Scaffold(
                    appBar: AppBar(
                      actions: buildChatScreenAppBarActions(
                        context: context,
                        ref: ref,
                        chat: const ChatState(
                          conversationId:
                              _UiUxRegressionTestConstants.testConversationId,
                        ),
                        runsState: watchedRuns,
                        studio: const StudioState(),
                        isPhone: false,
                        isDesktop: true,
                        paneWidth:
                            _UiUxRegressionTestConstants.desktopPaneWidth,
                        activeConversationId:
                            _UiUxRegressionTestConstants.testConversationId,
                        isInlineSearchOpen: false,
                        workbenchDrawerMode: WorkbenchDrawerMode.closed,
                        showLeftUncollapse: false,
                        showRightUncollapse: false,
                        onToggleInlineSearch: () {},
                        onToggleDiffReview: () {},
                        onOpenRewindConfirm: () {},
                        onShareTrajectory: () {},
                        onStartNewChat: () {},
                        onConversationAction: (_) {},
                      ),
                    ),
                    body: ComposerLeadingActions(
                      isCollapsed: false,
                      isRecordingVoice: false,
                      onUnfold: () {},
                      onFold: () {},
                      onAttachFile: () {},
                      onToggleVoice: () {},
                      onOpenSlashSheet: () {},
                    ),
                  );
                },
              ),
            ),
          );
        }

        // Single interactive run: no stale '1 agent' SwarmActivityPill; slash button uses SVG glyph.
        await tester.pumpWidget(buildChatChromeHarness(singleTurnRuns));
        await tester.pumpAndSettle();

        expect(find.byType(SwarmActivityPill), findsNothing);
        expect(find.textContaining('1 agent'), findsNothing);

        final Finder slashBtn = find.byKey(
          const ValueKey<String>(ComposerConstants.slashButtonKey),
        );
        expect(slashBtn, findsOneWidget);
        expect(
          find.descendant(
            of: slashBtn,
            matching: find.byWidgetPredicate(
              (Widget w) =>
                  w is OnboardingSvgIcon &&
                  w.glyph == OnboardingSvgGlyph.slashCommand,
            ),
          ),
          findsOneWidget,
        );
        expect(
          find.descendant(
            of: slashBtn,
            matching: find.text(_UiUxRegressionTestConstants.slashLiteralText),
          ),
          findsNothing,
        );

        // Multi-agent swarm run: SwarmActivityPill appears cleanly.
        await tester.pumpWidget(buildChatChromeHarness(activeSwarmRuns));
        await tester.pump();
        expect(find.byType(SwarmActivityPill), findsOneWidget);

        // KeybindingsSettingsCard hides (Vim) shortcut rows when Modal Vim Editing is OFF, shows when ON.
        final _RecordingHubConfigGateway kbGateway =
            _RecordingHubConfigGateway();
        addTearDown(kbGateway.dispose);
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(kbGateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: KeybindingsSettingsCard(
                    gateway: kbGateway,
                    initialConfig: const ConfigKeybindingsDto(vimMode: false),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.text(KeybindingsSettingsCardConstants.vimModeTitle),
          findsOneWidget,
        );
        expect(
          find.textContaining(_UiUxRegressionTestConstants.vimShortcutSuffix),
          findsNothing,
        );

        await tester.tap(find.byKey(KeybindingsSettingsCard.vimModeSwitchKey));
        await tester.pumpAndSettle();
        expect(
          find.textContaining(_UiUxRegressionTestConstants.vimShortcutSuffix),
          findsWidgets,
        );
      },
    );
  });
}

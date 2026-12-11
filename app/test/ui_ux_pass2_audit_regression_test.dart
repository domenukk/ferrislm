import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/platform/web_adapter.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/widgets/conversation_rail_header.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_combat_types.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/hub_model_card.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/model_manager_tab_bar.dart';
import 'package:ferrislm_app/src/features/settings/data/instructions_and_hooks_config_dto.dart';
import 'package:ferrislm_app/src/features/settings/presentation/backend_picker.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/system_diagnostics_card.dart';
import 'package:ferrislm_app/src/features/terminal/widgets/terminal_scrollback_body.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_approval_request.dart';
import 'package:ferrislm_app/src/features/tool/presentation/approval_bar.dart';
import 'package:ferrislm_app/src/features/tool/presentation/subagent_tree_card.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/system.dart';

void main() {
  group('Pass-2 UI/UX Audit Regressions', () {
    testWidgets(
      'ConversationRailHeader aligns exactly with kToolbarHeight (56dp)',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            home: Scaffold(
              body: Column(
                children: <Widget>[
                  ConversationRailHeader(
                    key: const Key('rail_header_normal'),
                    onNewChat: () {},
                    onCollapse: () {},
                    onOpenChat: () {},
                    effectiveCompact: false,
                  ),
                  ConversationRailHeader(
                    key: const Key('rail_header_compact'),
                    onNewChat: () {},
                    onCollapse: () {},
                    onOpenChat: () {},
                    effectiveCompact: true,
                  ),
                ],
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          tester.getSize(find.byKey(const Key('rail_header_normal'))).height,
          equals(kToolbarHeight),
        );
        expect(
          tester.getSize(find.byKey(const Key('rail_header_compact'))).height,
          equals(kToolbarHeight),
        );
      },
    );

    testWidgets(
      'ModelManagerTabBar allocates natural width to My models so Browse Hugging Face fits at 320px',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(320.0, 640.0);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.reset);

        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            home: Scaffold(
              body: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 12.0),
                child: ModelManagerTabBar(
                  showHubExplorer: true,
                  onTabSelected: (_) {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        final Size myModelsSize = tester.getSize(
          find.byKey(const Key('model_manager_tab_installed')),
        );
        final Size hubSize = tester.getSize(
          find.byKey(const Key('model_manager_tab_hub_explorer')),
        );
        expect(myModelsSize.width, lessThan(hubSize.width));
      },
    );

    testWidgets(
      'HubModelCard stacks actions below identity on narrow <380px viewports',
      (WidgetTester tester) async {
        final HubModelSummaryDto summary = HubModelSummaryDto(
          repoId: 'Qwen/Qwen3.5-4B-Instruct-GGUF',
          modelName: 'Qwen3.5-4B-Instruct-GGUF',
          author: 'Qwen',
          downloads: 12000,
          likes: 340,
          trendingScore: 1.0,
          formattedParams: '4B',
          estimatedDiskBytes: BigInt.from(2500000000),
          compatibilityKind: FlmCompatibilityKindDto.supported,
          compatibilityDetail: 'Supported',
          isPinnedOfficial: true,
          tags: const <String>[],
        );

        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            home: Scaffold(
              body: SizedBox(
                width: 320.0,
                child: HubModelCard(
                  item: summary,
                  onActionPressed: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        final Rect titleRect = tester.getRect(
          find.text('Qwen3.5-4B-Instruct-GGUF'),
        );
        final Rect infoRect = tester.getRect(
          find.byKey(Key('hub_model_info_button_${summary.repoId}')),
        );
        expect(titleRect.width, greaterThan(120.0));
        expect(infoRect.top, greaterThanOrEqualTo(titleRect.bottom));
      },
    );

    testWidgets(
      'BackendPicker highlights WebGPU (Browser) on Web even if selectedMode starts as localOnDevice',
      (WidgetTester tester) async {
        const WebPlatformAdapter webAdapter = WebPlatformAdapter(
          detector: DefaultPlatformDetector(
            platformOverride: TargetPlatformType.web,
          ),
        );

        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            home: Scaffold(
              body: BackendPicker(
                isRemote: false,
                selectedMode: InferenceBackendMode.localOnDevice,
                remoteUrl: '',
                bearerToken: '',
                webAdapter: webAdapter,
                onUrlChanged: (_) {},
                onTokenChanged: (_) {},
              ),
            ),
          ),
        );

        final ChoiceChip webChip = tester.widget<ChoiceChip>(
          find.byKey(
            BackendPicker.modeChipKey(InferenceBackendMode.webGpuBrowser),
          ),
        );
        expect(webChip.selected, isTrue);
      },
    );

    testWidgets(
      'SystemDiagnosticsCard omits (0 cores) and 0.0 GB when telemetry reports zeros',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            home: Scaffold(
              body: SystemDiagnosticsCard(
                telemetryOverride: () => DeviceTelemetrySnapshot(
                  cpuModel: 'Unavailable',
                  cpuCores: 0,
                  totalMemoryBytes: 0,
                  availableMemoryBytes: 0,
                  gpuOrNpuName: 'WebGPU Adapter',
                  availableVramMib: 0,
                  vulkanAvailable: false,
                  vulkanSupportStatus: VulkanSupportStatus.values.last,
                  hardwareTier: 'browser',
                  recommendedModelPreset: 'edge0-2b',
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.textContaining('0 cores'), findsNothing);
        expect(find.textContaining('0.0 GB available'), findsNothing);
        expect(find.textContaining('VRAM: 0.0 GB'), findsNothing);
      },
    );

    test(
      'ConfigInstructionsAndHooksDto does not fabricate absent instruction files',
      () {
        const ConfigInstructionsAndHooksDto emptyDefault =
            ConfigInstructionsAndHooksDto();
        final ConfigInstructionsAndHooksDto parsedEmpty =
            ConfigInstructionsAndHooksDto.fromToml('');
        expect(emptyDefault.instructions, isEmpty);
        expect(parsedEmpty.instructions, isEmpty);
      },
    );

    testWidgets(
      'ApprovalBar embeds CommandApprovalCard flat without nested Card widgets',
      (WidgetTester tester) async {
        const ToolApprovalRequest req = ToolApprovalRequest(
          id: 'req_flat',
          toolName: 'run_command',
          formattedArgs: '{"command": "echo hi", "cwd": "/workspace"}',
          provenanceTurnId: 'Current turn',
        );

        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            home: Scaffold(
              body: ApprovalBar(request: req, onDecision: (_) {}),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.descendant(
            of: find.byType(ApprovalBar),
            matching: find.byType(Card),
          ),
          findsNothing,
        );
        expect(find.text('echo hi'), findsOneWidget);
      },
    );

    test(
      'Docked bottom shell hides on AppRoute.settings and uses 320dp default height',
      () {
        expect(
          InlineTasksTerminalRegistry.isBottomShellSuppressedForRoute(
            AppRoute.settings,
          ),
          isTrue,
        );
        expect(LayoutConstants.shellPanelDefaultHeight, equals(320.0));
      },
    );

    test('MoveCategory provides distinct Material icons for all categories',
        () {
      final Set<IconData> icons =
          MoveCategory.values.map((MoveCategory c) => c.icon).toSet();
      expect(icons.length, equals(MoveCategory.values.length));
    });

    testWidgets(
      'SubagentTreeCard uses compact Stop button height (<= 32dp)',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            home: Scaffold(
              body: SubagentTreeCard(
                parentRunId: 'run_1',
                nodes: const <SubagentTreeNodeItem>[
                  SubagentTreeNodeItem(
                    subagentId: 'sub_1',
                    role: 'Researcher',
                    statusBadge: 'Running',
                    tokensPerSec: 42.0,
                    canStop: true,
                  ),
                ],
                onStopSubagent: (_) {},
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Size stopSize = tester.getSize(find.byType(OutlinedButton));
        expect(stopSize.height, lessThanOrEqualTo(32.0));
      },
    );
  });
}

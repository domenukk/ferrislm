import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/swarm_activity_pill.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/swarm_card.dart';
import 'package:ferrislm_app/src/features/chat/providers/runs_provider.dart';
import 'package:ferrislm_app/src/features/layout/presentation/desktop_inspector.dart';
import 'package:ferrislm_app/src/features/layout/providers/desktop_layout_provider.dart';
import 'package:ferrislm_app/src/features/swarm/run_tree_sheet.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

void main() {
  group('L28.32 Swarm UI & Activity Pill Tests', () {
    testWidgets(
      'SwarmActivityPill renders active agents count and throughput',
      (tester) async {
        final initialRuns = [
          RunSnapshot(
            id: const RunId(field0: 'run_root_1'),
            spec: const RunSpec(
              conversation: ConversationId(field0: 'conv_1'),
              branch: BranchId(field0: 'b_0'),
              model: ModelRef(backend: 'local', model: 'default'),
              priority: RunPriority.interactive,
              mode: SessionExecutionMode.standard,
            ),
            status: const RunStatus.running(),
            createdAt: BigInt.from(1000),
            updatedAt: BigInt.from(1001),
            promptTokens: 50,
            completionTokens: 20,
            ttftMs: 120.0,
            tokPerSec: 24.8,
          ),
          RunSnapshot(
            id: const RunId(field0: 'run_child_1'),
            spec: const RunSpec(
              conversation: ConversationId(field0: 'conv_1'),
              branch: BranchId(field0: 'b_0'),
              model: ModelRef(backend: 'local', model: 'default'),
              priority: RunPriority.background,
              mode: SessionExecutionMode.standard,
              parent: RunId(field0: 'run_root_1'),
            ),
            status: const RunStatus.running(),
            createdAt: BigInt.from(1000),
            updatedAt: BigInt.from(1001),
            promptTokens: 30,
            completionTokens: 10,
            ttftMs: 110.0,
            tokPerSec: 15.0,
          ),
        ];

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(MockBackendService()),
              runsProvider.overrideWith(
                (ref) => RunsNotifier(
                  MockBackendService(),
                  RunsState(runs: initialRuns),
                ),
              ),
            ],
            child: const MaterialApp(
              home: Scaffold(body: Center(child: SwarmActivityPill())),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(SwarmActivityPill), findsOneWidget);
        expect(find.textContaining('2 agents'), findsOneWidget);
      },
    );

    testWidgets(
      'SwarmCard renders collapsible hierarchy with runs and actions',
      (tester) async {
        final initialRuns = [
          RunSnapshot(
            id: const RunId(field0: 'run_master_001'),
            spec: const RunSpec(
              conversation: ConversationId(field0: 'conv_1'),
              branch: BranchId(field0: 'b_0'),
              model: ModelRef(backend: 'local', model: 'default'),
              priority: RunPriority.interactive,
              mode: SessionExecutionMode.standard,
            ),
            status: const RunStatus.running(),
            createdAt: BigInt.from(1000),
            updatedAt: BigInt.from(1001),
            promptTokens: 100,
            completionTokens: 45,
            ttftMs: 80.0,
            tokPerSec: 32.5,
          ),
          RunSnapshot(
            id: const RunId(field0: 'run_subagent_002'),
            spec: const RunSpec(
              conversation: ConversationId(field0: 'conv_1'),
              branch: BranchId(field0: 'b_0'),
              model: ModelRef(backend: 'local', model: 'default'),
              priority: RunPriority.background,
              mode: SessionExecutionMode.standard,
              parent: RunId(field0: 'run_master_001'),
            ),
            status: const RunStatus.queued(position: 1),
            createdAt: BigInt.from(1000),
            updatedAt: BigInt.from(1001),
            promptTokens: 20,
            completionTokens: 0,
          ),
        ];

        late RunsNotifier runsNotifier;

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(MockBackendService()),
              runsProvider.overrideWith((ref) {
                runsNotifier = RunsNotifier(
                  MockBackendService(),
                  RunsState(isSwarmCardExpanded: true, runs: initialRuns),
                );
                return runsNotifier;
              }),
            ],
            child: const MaterialApp(home: Scaffold(body: SwarmCard())),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Agent Swarm'), findsOneWidget);
        expect(find.text('2 active'), findsOneWidget);
        expect(find.text('Interactive'), findsOneWidget);
        expect(find.text('Background'), findsOneWidget);
        expect(find.text('Running'), findsOneWidget);
        expect(find.text('Queued #1'), findsOneWidget);
        expect(
          find.byIcon(Icons.subdirectory_arrow_right_rounded),
          findsOneWidget,
        );
        expect(find.byIcon(Icons.stop_circle_outlined), findsNWidgets(2));

        // Toggle card collapse
        await tester.tap(find.text('Agent Swarm'));
        await tester.pumpAndSettle();
        expect(runsNotifier.state.isSwarmCardExpanded, isFalse);
      },
    );

    testWidgets(
      'SwarmCard stays hidden during a single root interactive chat turn',
      (tester) async {
        final singleInteractiveRun = [
          RunSnapshot(
            id: const RunId(field0: 'run_single_chat'),
            spec: const RunSpec(
              conversation: ConversationId(field0: 'conv_1'),
              branch: BranchId(field0: 'b_0'),
              model: ModelRef(backend: 'local', model: 'default'),
              priority: RunPriority.interactive,
              mode: SessionExecutionMode.standard,
            ),
            status: const RunStatus.running(),
            createdAt: BigInt.from(1000),
            updatedAt: BigInt.from(1001),
            promptTokens: 50,
            completionTokens: 12,
          ),
        ];

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(MockBackendService()),
              runsProvider.overrideWith(
                (ref) => RunsNotifier(
                  MockBackendService(),
                  RunsState(
                    isSwarmCardExpanded: false,
                    runs: singleInteractiveRun,
                  ),
                ),
              ),
            ],
            child: const MaterialApp(home: Scaffold(body: SwarmCard())),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Agent Swarm'), findsNothing);
      },
    );

    testWidgets(
      'L76.D.3 SwarmActivityPill binds directly to SwarmActivitySummary.displayLabel',
      (tester) async {
        const summary = SwarmActivitySummary(
          activeRuns: 3,
          queuedRuns: 1,
          aggregateTokPerSec: 42.5,
          meanTtftMs: 95.0,
          displayLabel: '3 agents · 42.5 tok/s',
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(MockBackendService()),
              runsProvider.overrideWith(
                (ref) => RunsNotifier(
                  MockBackendService(),
                  const RunsState(summary: summary),
                ),
              ),
            ],
            child: const MaterialApp(
              home: Scaffold(body: Center(child: SwarmActivityPill())),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(SwarmActivityPill), findsOneWidget);
        expect(find.text('3 agents · 42.5 tok/s'), findsOneWidget);
      },
    );

    testWidgets(
      'L76.D.3 DesktopInspector._buildSwarmTab renders authentic RunRegistry hierarchy and no mock tool nodes',
      (tester) async {
        final initialRuns = [
          RunSnapshot(
            id: const RunId(field0: 'root_agent_alpha'),
            spec: const RunSpec(
              conversation: ConversationId(field0: 'conv_1'),
              branch: BranchId(field0: 'b_0'),
              model: ModelRef(backend: 'local', model: 'edge0-8b'),
              priority: RunPriority.interactive,
              mode: SessionExecutionMode.standard,
            ),
            status: const RunStatus.running(),
            createdAt: BigInt.from(1000),
            updatedAt: BigInt.from(1002),
            promptTokens: 128,
            completionTokens: 64,
            tokPerSec: 25.0,
          ),
          RunSnapshot(
            id: const RunId(field0: 'child_subagent_beta'),
            spec: const RunSpec(
              conversation: ConversationId(field0: 'conv_1'),
              branch: BranchId(field0: 'b_0'),
              model: ModelRef(backend: 'local', model: 'edge0-35b'),
              priority: RunPriority.background,
              mode: SessionExecutionMode.standard,
              parent: RunId(field0: 'root_agent_alpha'),
            ),
            status: const RunStatus.running(),
            createdAt: BigInt.from(1001),
            updatedAt: BigInt.from(1002),
            promptTokens: 256,
            completionTokens: 32,
            tokPerSec: 18.0,
          ),
        ];

        final container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
            runsProvider.overrideWith(
              (ref) => RunsNotifier(
                MockBackendService(),
                RunsState(runs: initialRuns),
              ),
            ),
          ],
        );
        container
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.swarm);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: DesktopInspector(width: 400)),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(RunTreeSheet), findsOneWidget);
        expect(find.text('Primary Agent (edge0-8b)'), findsOneWidget);
        expect(find.text('Subagent (edge0-35b)'), findsOneWidget);
        expect(find.textContaining('Tool Worker'), findsNothing);
      },
    );

    testWidgets(
      'L76.D.3 DesktopInspector._buildSwarmTab renders clean supervisor when runs is empty',
      (tester) async {
        final container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
            runsProvider.overrideWith(
              (ref) => RunsNotifier(
                MockBackendService(),
                const RunsState(runs: <RunSnapshot>[]),
              ),
            ),
          ],
        );
        container
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.swarm);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: DesktopInspector(width: 400)),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('inspector_agents_empty')),
          findsOneWidget,
        );
        expect(find.text(StringConstants.agentsEmptyTitle), findsOneWidget);
        expect(find.textContaining('Tool Worker'), findsNothing);
      },
    );
  });
}

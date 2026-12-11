import 'dart:async';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/presentation/widgets/model_picker_pill.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/model_delete_confirmation.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/tasks/presentation/scheduled_task_tile.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';

const ModelModalityCapabilities _kTextCapabilities = ModelModalityCapabilities(
  supportsVision: false,
  supportsAudio: false,
  supportsThinking: false,
  supportsTools: false,
);

const ModelItem _kPrimaryLocal = ModelItem(
  id: 'qwen3.5-4b',
  name: 'Qwen3.5 4B',
  description: 'Local 4B weights',
  sizeBytes: 2500000000,
  status: ModelStatus.ready,
  installState: ModelInstallState.ready,
  hubRepo: 'Qwen/Qwen3.5-4B',
  capabilities: _kTextCapabilities,
);

const ModelItem _kSpareLocal = ModelItem(
  id: 'edge0-8b',
  name: 'Edge0 8B',
  description: 'Local 8B weights',
  sizeBytes: 4360000000,
  status: ModelStatus.ready,
  installState: ModelInstallState.ready,
  hubRepo: 'Edge0/Edge0-8B',
  capabilities: _kTextCapabilities,
);

const ModelItem _kCloudModel = ModelItem(
  id: 'cloud:openai/gpt-4.1',
  name: 'OpenAI GPT-4.1',
  description: 'Cloud model',
  sizeBytes: 0,
  status: ModelStatus.ready,
  installState: ModelInstallState.ready,
  runtimeFamily: ModelRuntimeFamilyKind.cloudApi,
  capabilities: _kTextCapabilities,
);

const ModelItem _kExternalLocal = ModelItem(
  id: '/opt/models/custom.gguf',
  name: 'custom.gguf',
  description: 'custom.gguf · Local checkpoint (/opt/models/custom.gguf)',
  sizeBytes: 1200000000,
  status: ModelStatus.ready,
  installState: ModelInstallState.ready,
  localPath: '/opt/models/custom.gguf',
  capabilities: _kTextCapabilities,
);

class _TrackingStopBackend extends MockBackendService {
  final List<String> stoppedTurnIds = <String>[];

  @override
  Future<void> stop(String turn) async {
    stoppedTurnIds.add(turn);
    await super.stop(turn);
  }
}

class _TestChatNotifier extends ChatNotifier {
  _TestChatNotifier(super.backend, ChatState initial) {
    state = initial;
  }
}

class _FixedModelManagerNotifier extends ModelManagerNotifier {
  _FixedModelManagerNotifier(super.backend, ModelManagerState initial) {
    state = initial;
  }

  @override
  Future<void> refreshCatalogue() async {}

  @override
  Future<void> checkCapabilities() async {}
}

ScheduledScriptTask _buildScheduledTask({
  required String taskId,
  required ScheduledTaskState state,
}) {
  return ScheduledScriptTask(
    taskId: taskId,
    label: 'Daily Digest',
    script: const RunScriptRequest(
      rootId: 'sandbox',
      relPath: 'scripts/digest.py',
      runner: ScriptRunner.embeddedPython,
      args: <String>[],
    ),
    spec: const ScheduleSpec.cron(expr: '0 8 * * *'),
    fireAtUnixMs: BigInt.from(1790294400000),
    state: state,
    createdAtMs: BigInt.from(1790208000000),
    firedCount: 0,
    lastRun: null,
  );
}

Future<void> _openDeleteDialog(
  WidgetTester tester, {
  required ModelDeleteImpact impact,
}) async {
  await tester.pumpWidget(
    MaterialApp(
      home: Scaffold(
        body: Builder(
          builder: (BuildContext context) => ElevatedButton(
            key: const Key('open_delete_dialog_btn'),
            onPressed: () {
              unawaited(
                showModelDeleteConfirmationDialog(
                  context,
                  impact: impact,
                ),
              );
            },
            child: const Text('Open'),
          ),
        ),
      ),
    ),
  );
  await tester.tap(find.byKey(const Key('open_delete_dialog_btn')));
  await tester.pumpAndSettle();
}

void main() {
  group('computeModelDeleteImpactFromState', () {
    test('returns minimal impact for an idle spare local model', () {
      final ModelDeleteImpact impact = computeModelDeleteImpactFromState(
        targets: const <ModelItem>[_kSpareLocal],
        allModels: const <ModelItem>[_kPrimaryLocal, _kSpareLocal],
        activeModelId: _kPrimaryLocal.id,
      );

      expect(impact.hasRunningAgentOrStream, isFalse);
      expect(impact.activeRunCount, 0);
      expect(impact.includesActiveModel, isFalse);
      expect(impact.removesLastLocalModel, isFalse);
      expect(impact.affectedTierLabels, isEmpty);
      expect(impact.enabledAutomationCount, 0);
      expect(impact.includesActiveOrPausedDownload, isFalse);
      expect(impact.includesExternalPath, isFalse);
      expect(impact.isRemoteEndpointOnly, isFalse);
      expect(impact.hasAnyElevatedWarning, isFalse);
      expect(impact.hasAnyNotice, isFalse);
      expect(impact.dialogTitle, 'Delete Edge0 8B?');
      expect(impact.confirmActionLabel, 'Delete');
    });

    test(
      'flags running stream on target model and ignores stream bound to another model',
      () {
        final ModelDeleteImpact affected = computeModelDeleteImpactFromState(
          targets: const <ModelItem>[_kPrimaryLocal],
          allModels: const <ModelItem>[_kPrimaryLocal, _kSpareLocal],
          activeModelId: _kPrimaryLocal.id,
          isChatStreaming: true,
          activeStreamModelId: _kPrimaryLocal.id,
          activeAgentRunCount: 2,
        );
        expect(affected.hasRunningAgentOrStream, isTrue);
        expect(affected.activeRunCount, 2);
        expect(affected.confirmActionLabel, 'Stop & Delete');

        final ModelDeleteImpact unaffected = computeModelDeleteImpactFromState(
          targets: const <ModelItem>[_kSpareLocal],
          allModels: const <ModelItem>[_kPrimaryLocal, _kSpareLocal],
          activeModelId: _kPrimaryLocal.id,
          isChatStreaming: true,
          activeStreamModelId: _kPrimaryLocal.id,
        );
        expect(unaffected.hasRunningAgentOrStream, isFalse);
        expect(unaffected.activeRunCount, 0);
        expect(unaffected.confirmActionLabel, 'Delete');
      },
    );

    test(
      'detects last local model, cloud fallback, automations, tier pins, downloads, external paths, and remote endpoints',
      () {
        final ModelDeleteImpact lastLocalWithCloud =
            computeModelDeleteImpactFromState(
          targets: const <ModelItem>[_kPrimaryLocal],
          allModels: const <ModelItem>[_kPrimaryLocal],
          activeModelId: _kPrimaryLocal.id,
          activeTierRoster: const <ModelTierSlotOption, String?>{
            ModelTierSlotOption.small: 'qwen3.5-4b',
          },
          cloudCatalogueModels: const <String, String>{
            'cloud:openai/gpt-4.1': 'OpenAI GPT-4.1',
          },
          armedAutomationCount: 3,
        );
        expect(lastLocalWithCloud.removesLastLocalModel, isTrue);
        expect(lastLocalWithCloud.hasCloudFallback, isTrue);
        expect(lastLocalWithCloud.enabledAutomationCount, 3);
        expect(
          lastLocalWithCloud.affectedTierLabels,
          equals(<String>[ModelTierSlotOption.small.label]),
        );

        final ModelDeleteImpact externalImpact =
            computeModelDeleteImpactFromState(
          targets: const <ModelItem>[_kExternalLocal],
          allModels: const <ModelItem>[_kPrimaryLocal, _kExternalLocal],
          activeModelId: _kPrimaryLocal.id,
        );
        expect(externalImpact.includesExternalPath, isTrue);
        expect(externalImpact.dialogTitle, 'Remove custom.gguf?');

        final ModelDeleteImpact remoteImpact =
            computeModelDeleteImpactFromState(
          targets: const <ModelItem>[_kCloudModel],
          allModels: const <ModelItem>[_kPrimaryLocal, _kCloudModel],
          activeModelId: _kPrimaryLocal.id,
        );
        expect(remoteImpact.isRemoteEndpointOnly, isTrue);
        expect(remoteImpact.removesLastLocalModel, isFalse);
        expect(remoteImpact.dialogTitle, 'Remove OpenAI GPT-4.1?');
        expect(remoteImpact.confirmActionLabel, 'Remove');
      },
    );
  });

  group('showModelDeleteConfirmationDialog', () {
    testWidgets(
      'renders clean minimal dialog with Delete CTA and zero warning rows for idle spare model',
      (WidgetTester tester) async {
        const ModelDeleteImpact idleImpact = ModelDeleteImpact(
          targetNames: <String>['Edge0 8B'],
        );

        bool? result;
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Builder(
                builder: (BuildContext context) => ElevatedButton(
                  key: const Key('open_btn'),
                  onPressed: () {
                    unawaited(() async {
                      result = await showModelDeleteConfirmationDialog(
                        context,
                        impact: idleImpact,
                      );
                    }());
                  },
                  child: const Text('Open'),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('open_btn')));
        await tester.pumpAndSettle();

        expect(find.byKey(modelDeleteConfirmDialogKey), findsOneWidget);
        expect(find.text('Delete Edge0 8B?'), findsOneWidget);
        expect(find.text('Delete'), findsOneWidget);
        expect(find.byKey(modelDeleteRunningAgentWarningKey), findsNothing);
        expect(find.byKey(modelDeleteActiveModelWarningKey), findsNothing);
        expect(find.byKey(modelDeleteLastModelWarningKey), findsNothing);
        expect(find.byKey(modelDeleteAutomationWarningKey), findsNothing);
        expect(find.byKey(modelDeleteTierPinsWarningKey), findsNothing);
        expect(find.byKey(modelDeleteActiveDownloadWarningKey), findsNothing);
        expect(find.byKey(modelDeleteExternalNoticeKey), findsNothing);

        // Cancel returns false.
        await tester.tap(find.byKey(modelDeleteCancelButtonKey));
        await tester.pumpAndSettle();
        expect(result, isFalse);

        // Re-open and confirm returns true.
        await tester.tap(find.byKey(const Key('open_btn')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(modelDeleteConfirmButtonKey));
        await tester.pumpAndSettle();
        expect(result, isTrue);
      },
    );

    testWidgets(
      'renders running agent warning with Stop & Delete CTA, last local model without cloud, automations, tier pins, and active download warnings',
      (WidgetTester tester) async {
        const ModelDeleteImpact elevatedImpact = ModelDeleteImpact(
          targetNames: <String>['Qwen3.5 4B'],
          hasRunningAgentOrStream: true,
          activeRunCount: 2,
          includesActiveModel: true,
          removesLastLocalModel: true,
          hasCloudFallback: false,
          affectedTierLabels: <String>['Small', 'Medium'],
          enabledAutomationCount: 3,
          includesActiveOrPausedDownload: true,
        );

        await _openDeleteDialog(tester, impact: elevatedImpact);

        expect(find.byKey(modelDeleteRunningAgentWarningKey), findsOneWidget);
        expect(
          find.textContaining('Active response in progress (2 running)'),
          findsOneWidget,
        );
        expect(find.text('Stop & Delete'), findsOneWidget);

        expect(find.byKey(modelDeleteLastModelWarningKey), findsOneWidget);
        expect(
          find.textContaining('This is your last local model.'),
          findsOneWidget,
        );
        expect(
          find.textContaining('cloud model will remain available online'),
          findsNothing,
        );
        // Active model warning is omitted when last-local-model warning already covers it.
        expect(find.byKey(modelDeleteActiveModelWarningKey), findsNothing);

        expect(find.byKey(modelDeleteAutomationWarningKey), findsOneWidget);
        expect(
          find.textContaining('3 enabled automations rely on a local model'),
          findsOneWidget,
        );

        expect(find.byKey(modelDeleteTierPinsWarningKey), findsOneWidget);
        expect(
          find.textContaining('Clears pinned tier assignment: Small, Medium.'),
          findsOneWidget,
        );

        expect(find.byKey(modelDeleteActiveDownloadWarningKey), findsOneWidget);
        expect(
          find.textContaining('Cancels the in-progress download'),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'renders cloud fallback reassurance when removing last local model with a cloud model configured, plus external path notice',
      (WidgetTester tester) async {
        const ModelDeleteImpact impactWithCloud = ModelDeleteImpact(
          targetNames: <String>['custom.gguf'],
          removesLastLocalModel: true,
          hasCloudFallback: true,
          enabledAutomationCount: 1,
          includesExternalPath: true,
        );

        await _openDeleteDialog(tester, impact: impactWithCloud);

        expect(find.text('Remove custom.gguf?'), findsOneWidget);
        expect(find.byKey(modelDeleteLastModelWarningKey), findsOneWidget);
        expect(
          find.textContaining(
            'Your configured cloud model will remain available online.',
          ),
          findsOneWidget,
        );
        expect(
          find.textContaining('1 enabled automation relies on a local model'),
          findsOneWidget,
        );
        expect(find.byKey(modelDeleteExternalNoticeKey), findsOneWidget);
      },
    );
  });

  group('confirmSwitchModelIfStreaming', () {
    testWidgets(
      'prompts Stop & Switch while streaming, returns false on cancel, and stops turn on confirm',
      (WidgetTester tester) async {
        final _TrackingStopBackend backend = _TrackingStopBackend();
        final _TestChatNotifier chatNotifier = _TestChatNotifier(
          backend,
          const ChatState(
            conversationId: 'conv-stream',
            isStreaming: true,
            activeTurnId: 'turn-active-1',
          ),
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            chatProvider.overrideWith((Ref ref) => chatNotifier),
          ],
        );
        addTearDown(container.dispose);

        bool? switchResult;
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: Consumer(
                  builder: (BuildContext context, WidgetRef ref, Widget? _) =>
                      ElevatedButton(
                    key: const Key('switch_model_btn'),
                    onPressed: () {
                      unawaited(() async {
                        switchResult = await confirmSwitchModelIfStreaming(
                          context,
                          ref,
                          targetLabel: 'Edge0 8B',
                        );
                      }());
                    },
                    child: const Text('Switch'),
                  ),
                ),
              ),
            ),
          ),
        );

        // First tap -> Cancel leaves stream untouched.
        await tester.tap(find.byKey(const Key('switch_model_btn')));
        await tester.pumpAndSettle();
        expect(find.byKey(modelDeleteStreamingSwitchDialogKey), findsOneWidget);
        expect(find.text('Switch to Edge0 8B?'), findsOneWidget);
        expect(find.text('Stop & Switch'), findsOneWidget);

        await tester.tap(find.byKey(modelDeleteStreamingSwitchCancelButtonKey));
        await tester.pumpAndSettle();
        expect(switchResult, isFalse);
        expect(container.read(chatProvider).isStreaming, isTrue);
        expect(backend.stoppedTurnIds, isEmpty);

        // Second tap -> Stop & Switch stops active turn and returns true.
        await tester.tap(find.byKey(const Key('switch_model_btn')));
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(modelDeleteStreamingSwitchConfirmButtonKey));
        await tester.pumpAndSettle();
        expect(switchResult, isTrue);
        expect(container.read(chatProvider).isStreaming, isFalse);
        expect(backend.stoppedTurnIds, contains('turn-active-1'));
      },
    );
  });

  group('ModelPickerPill missing-model indicator & ScheduledTaskTile hint', () {
    testWidgets(
      'ModelPickerPill displays Model missing when pinned override does not match any ready model',
      (WidgetTester tester) async {
        final MockBackendService backend = MockBackendService();
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
            modelManagerProvider.overrideWith(
              (Ref ref) => _FixedModelManagerNotifier(
                backend,
                const ModelManagerState(
                  models: <ModelItem>[_kPrimaryLocal],
                  activeModelId: 'qwen3.5-4b',
                  catalogueState: ModelCatalogueLoadState.loaded,
                ),
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        container
            .read(composerProvider.notifier)
            .setModelOverride('deleted-model-14b');

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: Center(child: ModelPickerPill())),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text(ModelPickerPill.missingModelLabel), findsOneWidget);
        expect(find.byKey(ModelPickerPill.missingModelIndicatorKey),
            findsOneWidget);
        expect(find.text('Auto'), findsNothing);
      },
    );

    testWidgets(
      'ScheduledTaskTile shows subtle no-model hint for armed tasks when zero models are installed and hides it once a model is ready',
      (WidgetTester tester) async {
        final MockBackendService backend = MockBackendService();
        final ScheduledScriptTask armedTask = _buildScheduledTask(
          taskId: 'armed-1',
          state: const ScheduledTaskState.armed(),
        );
        final ScheduledScriptTask disarmedTask = _buildScheduledTask(
          taskId: 'paused-1',
          state: const ScheduledTaskState.disarmed(reason: 'paused'),
        );

        await tester.pumpWidget(
          ProviderScope(
            key: const ValueKey<String>('scope_no_models'),
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
              modelManagerProvider.overrideWith(
                (Ref ref) => _FixedModelManagerNotifier(
                  backend,
                  const ModelManagerState(
                    models: <ModelItem>[],
                    catalogueState: ModelCatalogueLoadState.loaded,
                  ),
                ),
              ),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    ScheduledTaskTile(task: armedTask),
                    ScheduledTaskTile(task: disarmedTask),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(Key(ScheduledTaskTile.noModelHintKey('armed-1'))),
          findsOneWidget,
        );
        expect(
          find.text(ScheduledTaskTile.noModelHintMessage),
          findsOneWidget,
        );
        expect(
          find.byKey(Key(ScheduledTaskTile.noModelHintKey('paused-1'))),
          findsNothing,
        );

        // When a ready model exists, the armed task hint disappears.
        await tester.pumpWidget(
          ProviderScope(
            key: const ValueKey<String>('scope_with_ready_model'),
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
              modelManagerProvider.overrideWith(
                (Ref ref) => _FixedModelManagerNotifier(
                  backend,
                  const ModelManagerState(
                    models: <ModelItem>[_kPrimaryLocal],
                    activeModelId: 'qwen3.5-4b',
                    catalogueState: ModelCatalogueLoadState.loaded,
                  ),
                ),
              ),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: ScheduledTaskTile(task: armedTask),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(Key(ScheduledTaskTile.noModelHintKey('armed-1'))),
          findsNothing,
        );
      },
    );
  });
}

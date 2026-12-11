import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/turn_control_and_handoff_ffi_bridge.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/studio/presentation/studio_screen.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/rust/api/workspace_inspect.dart';

void main() {
  const ModelModalityCapabilities textOnly = ModelModalityCapabilities(
    supportsVision: false,
    supportsAudio: false,
    supportsThinking: true,
    supportsTools: true,
  );

  group('StudioScreen.starterNoteContent', () {
    test('reports the explicit no-model state and an unprobed path', () {
      final String content = StudioScreen.starterNoteContent(
        const ModelManagerState(),
      );

      expect(
        content,
        contains(
          '- **Active Model**: ${ModelManagerState.noActiveModelName}\n',
        ),
      );
      expect(
        content,
        contains(
          '- **Execution Path**: ${StudioScreen.executionPathUnknownText}\n',
        ),
      );
    });

    test(
      'uses the active catalogue entry, architecture and execution path',
      () {
        const ModelManagerState state = ModelManagerState(
          models: <ModelItem>[
            ModelItem(
              id: 'catalogue-a',
              name: 'catalogue-a',
              description: 'catalogue-a',
              sizeBytes: 1,
              status: ModelStatus.ready,
              capabilities: textOnly,
              architecture: 'moe',
            ),
          ],
          activeModelId: 'catalogue-a',
          executionPath: ExecutionPath.gpuVulkan,
        );

        final String content = StudioScreen.starterNoteContent(state);

        expect(content, contains('- **Active Model**: `catalogue-a` (moe)\n'));
        expect(
          content,
          contains('- **Execution Path**: Vulkan GPU\n'),
        );
      },
    );

    test('omits the architecture part when the catalogue does not know it', () {
      const ModelManagerState state = ModelManagerState(
        models: <ModelItem>[
          ModelItem(
            id: 'catalogue-b',
            name: 'catalogue-b',
            description: 'catalogue-b',
            sizeBytes: 1,
            status: ModelStatus.ready,
            capabilities: textOnly,
          ),
        ],
        activeModelId: 'catalogue-b',
      );

      expect(
        StudioScreen.starterNoteContent(state),
        contains('- **Active Model**: `catalogue-b`\n'),
      );
    });

    test(
      'StudioNotifier.refreshWorkspaceSnapshot wires inspectStudioSnapshot into StudioState and starterNoteContent',
      () async {
        const StudioSnapshot expectedSnapshot = StudioSnapshot(
          workspaceRoot: '/workspace',
          activeCwd: '/workspace/ferrislm',
          terminalBlocks: <WireTerminalCommandBlock>[],
          scrollback: '',
        );
        final TurnControlAndHandoffBindings defaultBindings =
            TurnControlAndHandoffBindings.rustFfi();
        TurnControlAndHandoffFfiBridge.instance.bindRustFfi(
          TurnControlAndHandoffBindings(
            pauseTurn: defaultBindings.pauseTurn,
            inspectPausedTool: defaultBindings.inspectPausedTool,
            stepTurn: defaultBindings.stepTurn,
            rejectPausedTool: defaultBindings.rejectPausedTool,
            steerTurn: defaultBindings.steerTurn,
            cancelToolCall: defaultBindings.cancelToolCall,
            steerRun: defaultBindings.steerRun,
            grantRunBudget: defaultBindings.grantRunBudget,
            setConversationPinned: defaultBindings.setConversationPinned,
            exportConversationHandoff:
                defaultBindings.exportConversationHandoff,
            importConversationHandoff:
                defaultBindings.importConversationHandoff,
            handleComposerKeyEvent: defaultBindings.handleComposerKeyEvent,
            dispatchKeyAction: defaultBindings.dispatchKeyAction,
            inspectStudioSnapshot: () async => expectedSnapshot,
          ),
        );
        addTearDown(() {
          TurnControlAndHandoffFfiBridge.instance.bindRustFfi();
        });

        final StudioNotifier notifier = StudioNotifier();
        addTearDown(notifier.dispose);
        final StudioSnapshot? refreshed =
            await notifier.refreshWorkspaceSnapshot();

        expect(refreshed, isNotNull);
        expect(refreshed!.activeCwd, '/workspace/ferrislm');
        expect(
          notifier.state.workspaceSnapshot?.activeCwd,
          '/workspace/ferrislm',
        );
        expect(notifier.state.workspaceSnapshotError, isNull);

        final String note = StudioScreen.starterNoteContent(
          const ModelManagerState(),
          workspaceSnapshot: notifier.state.workspaceSnapshot,
        );
        expect(
          note,
          contains('- **Active Directory**: `/workspace/ferrislm`\n'),
        );
      },
    );
  });
}

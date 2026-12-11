import 'package:flutter/material.dart';

import '../../terminal/terminal_pane.dart';
import 'terminal_execution_card.dart';
import 'resource_navigation_controller.dart';
import 'source_diff_viewer.dart';

/// Studio workbench drawer pane switching between `StudioTab.source` and `StudioTab.terminal` (`L94.C.1`).
class StudioDrawerPane extends StatelessWidget {
  final ResourceNavigationController controller;
  final Map<String, List<String>> sourceFiles;
  final List<TerminalBlockId> terminalBlocks;

  const StudioDrawerPane({
    super.key,
    required this.controller,
    required this.sourceFiles,
    this.terminalBlocks = const <TerminalBlockId>[],
  });

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: controller,
      builder: (BuildContext context, _) {
        if (controller.activeTab == StudioTab.terminal) {
          return Column(
            key: const Key('studio_drawer_terminal_tab'),
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              Text(
                'Active Terminal Block: ${controller.focusedTerminalBlockId?.tag ?? "none"}',
                key: const Key('studio_drawer_focused_terminal_block'),
              ),
              Expanded(
                child: UserTerminalPane(
                  sessionId: 'studio_drawer',
                  cwd: '/workspace',
                  focusedBlockId: controller.focusedTerminalBlockId?.value,
                ),
              ),
            ],
          );
        }
        return SourceDiffViewer(
          controller: controller,
          files: sourceFiles,
        );
      },
    );
  }
}

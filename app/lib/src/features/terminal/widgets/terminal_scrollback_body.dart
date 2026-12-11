import 'dart:async' show scheduleMicrotask;

import 'package:flutter/material.dart';

import '../../../core/constants/terminal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/router/route_paths.dart';
import '../../studio/models/studio_tab.dart';
import 'terminal_command_block_card.dart';
import 'terminal_empty_session_deck.dart';

/// Tracks whether the inline `Agents & Tasks -> Terminal` pane is mounted so
/// desktop scaffolds suppress the docked bottom Shell panel (preventing double terminals).
abstract final class InlineTasksTerminalRegistry {
  static const String agentsTerminalSessionId = 'agents_terminal';
  static final Set<Object> _mounted = <Object>{};
  static final ValueNotifier<bool> isMounted = ValueNotifier<bool>(false);

  static void registerIfMatching(Object owner, String sessionId) {
    final bool changed = sessionId == agentsTerminalSessionId
        ? _mounted.add(owner)
        : _mounted.remove(owner);
    if (changed) _sync();
  }

  static void unregister(Object owner) {
    if (_mounted.remove(owner)) _sync();
  }

  static void _sync() {
    final bool next = _mounted.isNotEmpty;
    if (isMounted.value == next) return;
    scheduleMicrotask(() {
      final bool cur = _mounted.isNotEmpty;
      if (isMounted.value != cur) isMounted.value = cur;
    });
  }

  /// Whether the docked bottom shell panel is hidden on [route].
  static bool isBottomShellSuppressedForRoute(
    AppRoute route, {
    bool? inlineTasksTerminalMounted,
  }) =>
      route == AppRoute.files ||
      route == AppRoute.settings ||
      (route == AppRoute.tasks &&
          (inlineTasksTerminalMounted ?? isMounted.value));
}

/// Scrollable command-block and raw-scrollback body for [UserTerminalPane].
class TerminalScrollbackBody extends StatelessWidget {
  static const double minQuickCommandsViewportHeight = 140.0;

  final String sessionId;
  final String cwd;
  final String searchQuery;
  final TerminalEngineKind activeEngine;
  final ScrollController scrollController;
  final List<TerminalCommandBlock> filteredBlocks;
  final List<String> filteredLines;
  final Map<int, bool> blockCollapsedOverrides;
  final bool? allBlocksFoldedOverride;
  final Map<int, GlobalKey> blockKeys;
  final ValueChanged<TerminalEngineKind> onEngineChanged;
  final ValueChanged<String> onCommandSelected;
  final void Function(int blockId, bool collapsed) onBlockToggleCollapsed;
  final ValueChanged<int> onStopBlock;
  final ValueChanged<int>? onSuspendBlock;
  final void Function(DiagnosticSlice slice, StudioTab targetTab)?
      onDiagnosticTap;
  final void Function(TerminalCommandBlock block, String prefillPrompt)
      onFixWithAi;
  final ValueChanged<TerminalCommandBlock> onAttachBlock;
  final ValueChanged<TerminalCommandBlock> onLoadIntoConsole;
  final void Function(int blockId, String input) onSendStdin;
  final ValueChanged<TerminalLoopbackEndpoint>? onPreviewLoopbackUrl;

  const TerminalScrollbackBody({
    super.key,
    required this.sessionId,
    required this.cwd,
    required this.searchQuery,
    required this.activeEngine,
    required this.scrollController,
    required this.filteredBlocks,
    required this.filteredLines,
    required this.blockCollapsedOverrides,
    required this.allBlocksFoldedOverride,
    required this.blockKeys,
    required this.onEngineChanged,
    required this.onCommandSelected,
    required this.onBlockToggleCollapsed,
    required this.onStopBlock,
    required this.onSuspendBlock,
    required this.onDiagnosticTap,
    required this.onFixWithAi,
    required this.onAttachBlock,
    required this.onLoadIntoConsole,
    required this.onSendStdin,
    this.onPreviewLoopbackUrl,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints scrollConstraints) {
        final bool isEmptyDeck = filteredBlocks.isEmpty &&
            filteredLines.isEmpty &&
            searchQuery.trim().isEmpty;
        final bool showQuickCommands =
            scrollConstraints.maxHeight >= minQuickCommandsViewportHeight;
        return SingleChildScrollView(
          controller: isEmptyDeck ? null : scrollController,
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              if (filteredBlocks.isEmpty && filteredLines.isEmpty)
                if (searchQuery.trim().isNotEmpty)
                  Padding(
                    padding: const EdgeInsets.symmetric(vertical: 24),
                    child: Center(
                      child: Text(
                        TerminalConstants.emptySearchMatchMessage,
                        style: theme.textTheme.bodySmall?.copyWith(
                          color: TerminalConstants.textSecondary,
                        ),
                      ),
                    ),
                  )
                else
                  TerminalEmptySessionDeck(
                    sessionId: sessionId,
                    cwd: cwd,
                    activeEngine: activeEngine,
                    showQuickCommands: showQuickCommands,
                    onEngineChanged: onEngineChanged,
                    onCommandSelected: onCommandSelected,
                  ),
              for (final TerminalCommandBlock block in filteredBlocks)
                _buildBlockCard(block),
              for (final String line in filteredLines)
                SelectableText(
                  line,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: TerminalConstants.textPrimary,
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                ),
            ],
          ),
        );
      },
    );
  }

  Widget _buildBlockCard(TerminalCommandBlock block) {
    final bool isLastBlock =
        filteredBlocks.isNotEmpty && block.id == filteredBlocks.last.id;
    final bool isActiveStep =
        isLastBlock && block.status == TerminalBlockStatus.running;
    final bool defaultCollapsed =
        !isLastBlock && block.origin != TerminalExecutionOrigin.userInteractive;
    final bool effectiveCollapsed = blockCollapsedOverrides[block.id] ??
        allBlocksFoldedOverride ??
        (isActiveStep ? false : defaultCollapsed);
    return TerminalCommandBlockCard(
      key: blockKeys.putIfAbsent(
        block.id,
        () => GlobalKey(debugLabel: 'terminal_block_${block.id}'),
      ),
      block: block,
      isActiveStep: isActiveStep,
      initiallyCollapsed: effectiveCollapsed,
      onToggleCollapsed: (bool collapsed) =>
          onBlockToggleCollapsed(block.id, collapsed),
      onStopBlock: onStopBlock,
      onSuspendBlock: onSuspendBlock,
      onDiagnosticTap: onDiagnosticTap,
      onFixWithAi: onFixWithAi,
      onAttachBlock: onAttachBlock,
      onLoadIntoConsole: onLoadIntoConsole,
      onSendStdin: onSendStdin,
      onPreviewLoopbackUrl: onPreviewLoopbackUrl,
    );
  }
}

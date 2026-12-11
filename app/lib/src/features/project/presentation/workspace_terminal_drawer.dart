import 'package:flutter/material.dart';

import '../../../core/constants/workspace_browser_constants.dart';
import '../../terminal/terminal_pane.dart';

/// Draggable dockable in-app terminal drawer for workspace exploration (`L92.D.1`, `L92.D.2`).
class WorkspaceTerminalDrawerLayout extends StatelessWidget {
  final Widget child;
  final String currentDirectoryPath;
  final String sessionId;
  final bool showTerminal;
  final double terminalHeight;
  final bool isMaximized;
  final ValueChanged<double> onHeightChanged;
  final VoidCallback onToggleMaximize;
  final VoidCallback? onClose;

  const WorkspaceTerminalDrawerLayout({
    super.key,
    required this.child,
    required this.currentDirectoryPath,
    this.sessionId = 'workspace_cli',
    required this.showTerminal,
    required this.terminalHeight,
    required this.isMaximized,
    required this.onHeightChanged,
    required this.onToggleMaximize,
    this.onClose,
  });

  static const double _minClampedTerminalHeight = 120.0;
  static const double _maxViewportHeightRatio = 0.82;

  @override
  Widget build(BuildContext context) {
    if (!showTerminal) {
      return child;
    }

    final String cwdSuffix =
        currentDirectoryPath == '/' ? '' : currentDirectoryPath;

    final Widget terminalPane = UserTerminalPane(
      sessionId: sessionId,
      cwd: '/workspace$cwdSuffix',
    );

    final Widget splitterBar = WorkspaceTerminalSplitterBar(
      cwdSuffix: cwdSuffix,
      isMaximized: isMaximized,
      onVerticalDragDelta: (double deltaDy) {
        final double nextHeight = (terminalHeight - deltaDy).clamp(
          WorkspaceBrowserConstants.minTerminalHeight,
          WorkspaceBrowserConstants.maxTerminalHeight,
        );
        onHeightChanged(nextHeight);
      },
      onToggleMaximize: onToggleMaximize,
      onClose: onClose,
    );

    if (isMaximized) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          splitterBar,
          const Divider(height: 1.0),
          Expanded(child: terminalPane),
        ],
      );
    }

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final double effectiveHeight = constraints.hasBoundedHeight
            ? terminalHeight.clamp(
                _minClampedTerminalHeight,
                (constraints.maxHeight * _maxViewportHeightRatio).clamp(
                  _minClampedTerminalHeight,
                  WorkspaceBrowserConstants.maxTerminalHeight,
                ),
              )
            : terminalHeight;
        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            Expanded(child: child),
            const Divider(height: 1.0),
            splitterBar,
            const Divider(height: 1.0),
            SizedBox(
              height: effectiveHeight,
              child: terminalPane,
            ),
          ],
        );
      },
    );
  }
}

/// Draggable splitter handle bar indicating terminal working directory and maximize toggle.
class WorkspaceTerminalSplitterBar extends StatelessWidget {
  final String cwdSuffix;
  final bool isMaximized;
  final ValueChanged<double> onVerticalDragDelta;
  final VoidCallback onToggleMaximize;
  final VoidCallback? onClose;

  const WorkspaceTerminalSplitterBar({
    super.key,
    required this.cwdSuffix,
    required this.isMaximized,
    required this.onVerticalDragDelta,
    required this.onToggleMaximize,
    this.onClose,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);

    return MouseRegion(
      cursor:
          isMaximized ? SystemMouseCursors.basic : SystemMouseCursors.resizeRow,
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onVerticalDragUpdate: isMaximized
            ? null
            : (DragUpdateDetails details) {
                onVerticalDragDelta(details.delta.dy);
              },
        child: Container(
          height: WorkspaceBrowserConstants.terminalSplitterHeight,
          padding: const EdgeInsets.symmetric(horizontal: 10.0),
          color: theme.colorScheme.surfaceContainerLow,
          child: Row(
            children: <Widget>[
              Icon(
                Icons.terminal_rounded,
                size: 13.5,
                color: theme.colorScheme.primary,
              ),
              const SizedBox(width: 6.0),
              Expanded(
                child: Text(
                  WorkspaceBrowserConstants.terminalCwdHeader(cwdSuffix),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
              if (!isMaximized) ...<Widget>[
                Icon(
                  Icons.drag_handle_rounded,
                  size: 14.0,
                  color: theme.colorScheme.onSurfaceVariant.withValues(
                    alpha: 0.65,
                  ),
                ),
                const SizedBox(width: 6.0),
              ],
              InkWell(
                key: WorkspaceBrowserConstants.terminalMaximizeKey,
                borderRadius: BorderRadius.circular(4.0),
                onTap: onToggleMaximize,
                child: Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 5.0,
                    vertical: 2.0,
                  ),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      Icon(
                        isMaximized
                            ? Icons.close_fullscreen_rounded
                            : Icons.open_in_full_rounded,
                        size: 12.0,
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                      const SizedBox(width: 3.0),
                      Text(
                        isMaximized
                            ? WorkspaceBrowserConstants.terminalSplitLabel
                            : WorkspaceBrowserConstants.terminalMaximizeLabel,
                        style: theme.textTheme.labelSmall?.copyWith(
                          fontSize: 10.5,
                          color: theme.colorScheme.onSurfaceVariant,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
              if (onClose != null) ...<Widget>[
                const SizedBox(width: 4.0),
                Tooltip(
                  message: WorkspaceBrowserConstants.closeTerminalTooltip,
                  child: InkWell(
                    borderRadius: BorderRadius.circular(4.0),
                    onTap: onClose,
                    child: Padding(
                      padding: const EdgeInsets.all(3.0),
                      child: Icon(
                        Icons.close_rounded,
                        size: 13.0,
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

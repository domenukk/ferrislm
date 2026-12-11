import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/utils/platform_utils.dart';
import '../../project/providers/project_provider.dart';
import '../../terminal/terminal_pane.dart';
import '../providers/desktop_layout_provider.dart';

/// Dockable, vertically drag-resizable bottom terminal shell panel for Desktop & Web (`>= 1024 dp`).
class DesktopBottomShellPanel extends ConsumerWidget {
  final double height;
  final double maxAllowedHeight;
  final bool isMaximized;

  const DesktopBottomShellPanel({
    super.key,
    required this.height,
    required this.maxAllowedHeight,
    required this.isMaximized,
  });

  static const Key panelKey = Key('desktop_bottom_shell_panel');
  static const Key splitterKey = Key('desktop_bottom_shell_splitter');
  static const Key maximizeButtonKey = Key('desktop_bottom_shell_maximize');
  static const Key closeButtonKey = Key('desktop_bottom_shell_close');
  static const String sessionId = 'desktop_workspace_shell';

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final ProjectState projectState = ref.watch(projectProvider);
    final String dirPath = projectState.currentDirectoryPath;
    final String cwdSuffix = dirPath == '/' ? '' : dirPath;
    final String? rootPath = projectState.activeProject?.rootPath;
    final bool hasRealHostRoot = !kIsWeb &&
        rootPath != null &&
        rootPath.trim().isNotEmpty &&
        !rootPath.startsWith('opfs://') &&
        !rootPath.startsWith('memory://') &&
        rootPath != '/workspace';
    final String baseRoot = hasRealHostRoot
        ? rootPath.replaceAll(RegExp(r'/+$'), '')
        : '/workspace';
    final String fullCwd = '$baseRoot$cwdSuffix';

    final DesktopLayoutNotifier layoutNotifier =
        ref.read(desktopLayoutProvider.notifier);

    final Widget dragRegion = MouseRegion(
      cursor:
          isMaximized ? SystemMouseCursors.basic : SystemMouseCursors.resizeRow,
      child: GestureDetector(
        key: splitterKey,
        behavior: HitTestBehavior.opaque,
        onVerticalDragUpdate: isMaximized
            ? null
            : (DragUpdateDetails details) {
                layoutNotifier.resizeShell(details.delta.dy, maxAllowedHeight);
              },
        onVerticalDragEnd: isMaximized
            ? null
            : (_) {
                layoutNotifier.endShellResize();
              },
        onDoubleTap: isMaximized ? null : layoutNotifier.resetShellHeight,
        child: Row(
          children: <Widget>[
            const Icon(
              Icons.terminal_rounded,
              size: 13.0,
              color: ThemeConstants.primarySeedColor,
            ),
            const SizedBox(width: 6.0),
            Text(
              'Shell',
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: 11.0,
                fontWeight: FontWeight.w700,
                color: theme.colorScheme.onSurface,
              ),
            ),
            const Spacer(),
            if (!isMaximized)
              Icon(
                Icons.drag_handle_rounded,
                size: 14.0,
                color: theme.colorScheme.onSurfaceVariant.withValues(
                  alpha: 0.65,
                ),
              ),
            const Spacer(),
          ],
        ),
      ),
    );

    final Widget headerBar = Container(
      height: LayoutConstants.shellPanelSplitterHeight,
      padding: const EdgeInsets.symmetric(horizontal: 10.0),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        border: Border(
          top: BorderSide(
            color: theme.colorScheme.outlineVariant.withValues(
              alpha: ThemeConstants.borderOpacitySubtle * 2.0,
            ),
          ),
          bottom: BorderSide(
            color: theme.colorScheme.outlineVariant.withValues(
              alpha: ThemeConstants.borderOpacitySubtle,
            ),
          ),
        ),
      ),
      child: Row(
        children: <Widget>[
          Expanded(child: dragRegion),
          const SizedBox(width: 6.0),
          _ShellBarIconButton(
            buttonKey: maximizeButtonKey,
            icon: isMaximized
                ? Icons.close_fullscreen_rounded
                : Icons.open_in_full_rounded,
            tooltip: isMaximized
                ? 'Restore Split Shell Height'
                : 'Maximize Shell Panel',
            onTap: layoutNotifier.toggleShellMaximized,
          ),
          const SizedBox(width: 2.0),
          _ShellBarIconButton(
            buttonKey: closeButtonKey,
            icon: Icons.close_rounded,
            tooltip: 'Close Shell (${PlatformUtils.formatShortcut('`')})',
            onTap: layoutNotifier.closeShell,
          ),
        ],
      ),
    );

    final Widget terminalBody = UserTerminalPane(
      sessionId: sessionId,
      cwd: fullCwd,
    );

    if (isMaximized) {
      return KeyedSubtree(
        key: panelKey,
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            headerBar,
            Expanded(child: terminalBody),
          ],
        ),
      );
    }

    return SizedBox(
      key: panelKey,
      height: height,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          headerBar,
          Expanded(child: terminalBody),
        ],
      ),
    );
  }
}

class _ShellBarIconButton extends StatelessWidget {
  final Key buttonKey;
  final IconData icon;
  final String tooltip;
  final VoidCallback onTap;

  const _ShellBarIconButton({
    required this.buttonKey,
    required this.icon,
    required this.tooltip,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Tooltip(
      message: tooltip,
      child: InkWell(
        key: buttonKey,
        onTap: onTap,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        child: Padding(
          padding: const EdgeInsets.all(3.0),
          child: Icon(
            icon,
            size: 13.0,
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      ),
    );
  }
}

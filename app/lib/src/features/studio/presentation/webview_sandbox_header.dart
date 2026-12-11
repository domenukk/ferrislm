import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../models/web_sandbox_config.dart';
import 'webview_sandbox_controller.dart';

/// Top address bar and navigation header for the Web Sandbox bridge.
class WebViewSandboxHeader extends StatelessWidget {
  final String projectId;
  final String currentPath;
  final bool canGoBack;
  final bool canGoForward;
  final VoidCallback onBack;
  final VoidCallback onForward;
  final VoidCallback onReload;
  final VoidCallback onOpenExternal;
  final WebViewSandboxController controller;
  final ValueChanged<WebSandboxBackendMode> onBackendModeChanged;

  const WebViewSandboxHeader({
    super.key,
    required this.projectId,
    required this.currentPath,
    required this.canGoBack,
    required this.canGoForward,
    required this.onBack,
    required this.onForward,
    required this.onReload,
    required this.onOpenExternal,
    required this.controller,
    required this.onBackendModeChanged,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isVeryNarrow = constraints.maxWidth < 380.0;
        final double btnExtent = isVeryNarrow ? 30.0 : 36.0;

        return Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Row(
              children: <Widget>[
                ..._buildNavButtons(btnExtent),
                if (!isVeryNarrow) ...<Widget>[
                  const SizedBox(width: 4.0),
                  Icon(
                    Icons.widgets_outlined,
                    size: LayoutConstants.iconSizeSmall,
                    color: theme.colorScheme.primary,
                  ),
                ],
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: Text(
                    key: const Key('webview_address_bar'),
                    'flm-sandbox://$projectId/$currentPath',
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    ),
                  ),
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                _buildBackendModeSelector(theme),
                ..._buildTrailingActions(btnExtent),
              ],
            ),
            const Divider(height: 1.0),
            const SizedBox(height: LayoutConstants.spacingSmall),
          ],
        );
      },
    );
  }

  List<Widget> _buildNavButtons(double btnExtent) {
    return <Widget>[
      IconButton(
        key: const Key('webview_nav_back'),
        icon: const Icon(
          Icons.arrow_back_rounded,
          size: LayoutConstants.iconSizeSmall,
        ),
        tooltip: 'Back',
        constraints: BoxConstraints(
          minWidth: btnExtent,
          minHeight: btnExtent,
        ),
        padding: EdgeInsets.zero,
        onPressed: canGoBack ? onBack : null,
      ),
      IconButton(
        key: const Key('webview_nav_forward'),
        icon: const Icon(
          Icons.arrow_forward_rounded,
          size: LayoutConstants.iconSizeSmall,
        ),
        tooltip: 'Forward',
        constraints: BoxConstraints(
          minWidth: btnExtent,
          minHeight: btnExtent,
        ),
        padding: EdgeInsets.zero,
        onPressed: canGoForward ? onForward : null,
      ),
    ];
  }

  Widget _buildBackendModeSelector(ThemeData theme) {
    return PopupMenuButton<WebSandboxBackendMode>(
      key: const Key('webview_backend_mode_selector'),
      tooltip: 'Sandbox Backend (${controller.backendMode.label})',
      initialValue: controller.backendMode,
      padding: EdgeInsets.zero,
      onSelected: onBackendModeChanged,
      itemBuilder: (BuildContext context) {
        return WebSandboxBackendMode.values
            .map(
              (WebSandboxBackendMode mode) =>
                  PopupMenuItem<WebSandboxBackendMode>(
                key: Key('webview_backend_mode_${mode.wireName}'),
                value: mode,
                child: Text(mode.label),
              ),
            )
            .toList();
      },
      child: Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: 6.0,
          vertical: 2.0,
        ),
        child: Text(
          controller.backendMode.label,
          key: const Key('webview_backend_mode_label'),
          style: theme.textTheme.labelSmall?.copyWith(
            color: theme.colorScheme.primary,
          ),
        ),
      ),
    );
  }

  List<Widget> _buildTrailingActions(double btnExtent) {
    return <Widget>[
      IconButton(
        key: const Key('webview_nav_reload'),
        icon: const Icon(
          Icons.refresh,
          size: LayoutConstants.iconSizeSmall,
        ),
        tooltip: StringConstants.reloadSandbox,
        constraints: BoxConstraints(
          minWidth: btnExtent,
          minHeight: btnExtent,
        ),
        padding: EdgeInsets.zero,
        onPressed: onReload,
      ),
      IconButton(
        key: const Key('webview_open_external_browser'),
        icon: const Icon(
          Icons.open_in_browser_rounded,
          size: LayoutConstants.iconSizeSmall,
        ),
        tooltip: 'Open in System Browser',
        constraints: BoxConstraints(
          minWidth: btnExtent,
          minHeight: btnExtent,
        ),
        padding: EdgeInsets.zero,
        onPressed: onOpenExternal,
      ),
    ];
  }
}

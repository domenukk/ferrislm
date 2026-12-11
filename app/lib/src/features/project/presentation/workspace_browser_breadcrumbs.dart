import 'package:flutter/material.dart';

import '../../../core/constants/workspace_browser_constants.dart';

/// Horizontally scrollable breadcrumb navigation bar for workspace directories.
class WorkspaceBrowserBreadcrumbBar extends StatelessWidget {
  const WorkspaceBrowserBreadcrumbBar({
    super.key,
    required this.currentPath,
    required this.onNavigateToDirectory,
  });

  final String currentPath;
  final ValueChanged<String> onNavigateToDirectory;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final parts = currentPath.split('/').where((s) => s.isNotEmpty).toList();

    if (parts.isEmpty) {
      return const SizedBox.shrink();
    }

    return SingleChildScrollView(
      key: WorkspaceBrowserConstants.breadcrumbBarKey,
      scrollDirection: Axis.horizontal,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          InkWell(
            key: WorkspaceBrowserConstants.breadcrumbRootKey,
            borderRadius: BorderRadius.circular(4.0),
            onTap: () => onNavigateToDirectory('/'),
            child: Padding(
              padding: const EdgeInsets.symmetric(
                horizontal: 4.0,
                vertical: 2.0,
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Icon(
                    Icons.home_outlined,
                    size: WorkspaceBrowserConstants.breadcrumbFontSize + 1.0,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                  const SizedBox(width: 3.0),
                  Text(
                    WorkspaceBrowserConstants.rootBreadcrumbLabel,
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontSize: WorkspaceBrowserConstants.breadcrumbFontSize,
                      color: theme.colorScheme.onSurfaceVariant,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ],
              ),
            ),
          ),
          for (int i = 0; i < parts.length; i++) ...<Widget>[
            Text(
              WorkspaceBrowserConstants.breadcrumbSeparator,
              style: TextStyle(
                fontSize: WorkspaceBrowserConstants.breadcrumbFontSize,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            InkWell(
              key: WorkspaceBrowserConstants.breadcrumbSegmentKey(i),
              borderRadius: BorderRadius.circular(4.0),
              onTap: () => onNavigateToDirectory(
                '/${parts.sublist(0, i + 1).join('/')}',
              ),
              child: Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: 4.0,
                  vertical: 2.0,
                ),
                child: Text(
                  parts[i],
                  style: theme.textTheme.bodySmall?.copyWith(
                    fontSize: WorkspaceBrowserConstants.breadcrumbFontSize,
                    fontWeight: i == parts.length - 1
                        ? FontWeight.bold
                        : FontWeight.normal,
                    color: i == parts.length - 1
                        ? theme.colorScheme.onSurface
                        : theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }
}

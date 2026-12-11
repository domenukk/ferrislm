import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/tool_action_constants.dart';

/// Card widget allowing toggling default granted permissions per tool category.
class PermissionPolicyManager extends StatelessWidget {
  final Map<String, bool> permissions;
  final void Function(String tool, bool allowed) onTogglePermission;

  const PermissionPolicyManager({
    super.key,
    required this.permissions,
    required this.onTogglePermission,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);

    return Card(
      key: const Key(ToolActionConstants.permissionPolicyCardKey),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              StringConstants.permissionsSectionTitle,
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.bold,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            ...permissions.entries.map((entry) {
              return SwitchListTile(
                key: Key(
                  '${ToolActionConstants.permissionSwitchPrefix}${entry.key}',
                ),
                dense: true,
                title: Text(entry.key),
                value: entry.value,
                onChanged: (val) => onTogglePermission(entry.key, val),
              );
            }),
          ],
        ),
      ),
    );
  }
}

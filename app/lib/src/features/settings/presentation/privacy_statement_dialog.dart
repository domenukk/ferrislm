import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/notifications/modal_gate.dart';

/// Centralized constants and keys for [PrivacyStatementDialog].
abstract final class PrivacyStatementDialogConstants {
  static const String dialogKey = ToolActionConstants.privacyStatementDialogKey;
  static const String okButtonKey =
      ToolActionConstants.privacyStatementOkButtonKey;
}

/// Modal dialog displaying Flm offline-first privacy statement.
class PrivacyStatementDialog extends StatelessWidget {
  static const Key dialogKey = Key(PrivacyStatementDialogConstants.dialogKey);
  static const Key okButtonKey =
      Key(PrivacyStatementDialogConstants.okButtonKey);

  const PrivacyStatementDialog({super.key});

  /// Displays the privacy statement dialog.
  static Future<void> show(BuildContext context) {
    return ModalGate.show<void>(
      context: context,
      builder: (context) => const PrivacyStatementDialog(),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return AlertDialog(
      key: PrivacyStatementDialog.dialogKey,
      title: Row(
        children: <Widget>[
          Icon(
            Icons.shield_outlined,
            size: LayoutConstants.iconSizeMedium,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          const Expanded(
            child: Text(StringConstants.privacySectionTitle),
          ),
          IconButton(
            icon: const Icon(Icons.close, size: 18.0),
            tooltip: StringConstants.close,
            visualDensity: VisualDensity.compact,
            onPressed: () => Navigator.of(context).pop(),
          ),
        ],
      ),
      content: const Text(StringConstants.privacyBody),
      actions: <Widget>[
        FilledButton(
          key: PrivacyStatementDialog.okButtonKey,
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(StringConstants.ok),
        ),
      ],
    );
  }
}

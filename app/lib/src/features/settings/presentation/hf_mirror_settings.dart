import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/tool_action_constants.dart';

/// Configuration card for Hugging Face mirror and authentication.
class HfMirrorSettings extends StatelessWidget {
  final String mirrorUrl;
  final String bearerToken;
  final ValueChanged<String> onUrlChanged;
  final ValueChanged<String> onTokenChanged;
  final VoidCallback? onClose;
  final VoidCallback? onSave;
  final String? errorMessage;
  final Key? errorKey;

  const HfMirrorSettings({
    super.key,
    required this.mirrorUrl,
    required this.bearerToken,
    required this.onUrlChanged,
    required this.onTokenChanged,
    this.onClose,
    this.onSave,
    this.errorMessage,
    this.errorKey,
  });

  @override
  Widget build(BuildContext context) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Row(
              children: <Widget>[
                const Icon(
                  Icons.cloud_sync_outlined,
                  size: LayoutConstants.iconSizeMedium,
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: Text(
                    ToolActionConstants.hfMirrorSettingsTitle,
                    style: Theme.of(context)
                        .textTheme
                        .titleMedium
                        ?.copyWith(fontWeight: FontWeight.bold),
                  ),
                ),
                if (onClose != null)
                  IconButton(
                    icon: const Icon(
                      Icons.close_rounded,
                      size: LayoutConstants.iconSizeMedium,
                    ),
                    tooltip: ToolActionConstants.hfMirrorCloseTooltip,
                    padding: EdgeInsets.zero,
                    constraints: const BoxConstraints(
                      minWidth: LayoutConstants.minTouchTargetSize,
                      minHeight: LayoutConstants.minTouchTargetSize,
                    ),
                    onPressed: onClose,
                  ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            TextFormField(
              key: const Key(ToolActionConstants.hfMirrorUrlFieldKey),
              initialValue: mirrorUrl,
              decoration: const InputDecoration(
                labelText: ToolActionConstants.hfMirrorUrlLabel,
                hintText: ToolActionConstants.hfMirrorUrlHint,
                prefixIcon: Icon(Icons.link),
              ),
              onChanged: onUrlChanged,
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            TextFormField(
              key: const Key(ToolActionConstants.hfMirrorTokenFieldKey),
              initialValue: bearerToken,
              obscureText: true,
              decoration: const InputDecoration(
                labelText: ToolActionConstants.hfMirrorTokenLabel,
                hintText: ToolActionConstants.hfMirrorTokenHint,
                prefixIcon: Icon(Icons.key),
              ),
              onChanged: onTokenChanged,
            ),
            if (errorMessage != null &&
                errorMessage!.trim().isNotEmpty) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              Text(
                errorMessage!,
                key: errorKey,
                style: Theme.of(context).textTheme.bodySmall?.copyWith(
                      color: Theme.of(context).colorScheme.error,
                      fontWeight: FontWeight.w500,
                    ),
              ),
            ],
            if ((onSave ?? onClose) != null) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingLarge),
              Align(
                alignment: Alignment.centerRight,
                child: FilledButton(
                  key: const Key(ToolActionConstants.hfMirrorSaveButtonKey),
                  onPressed: onSave ?? onClose,
                  child: const Text(
                      ToolActionConstants.hfMirrorSaveAndCloseAction),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

import 'dart:async' show unawaited;

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/notifications/modal_gate.dart';
import '../../providers/model_manager_provider.dart';

/// Global listener widget presenting the metered-cellular download confirmation dialog
/// whenever [ModelManagerState.pendingMeteredDownloadModelId] becomes non-null, regardless
/// of whether the download was triggered from [ModelManagerScreen] or Onboarding/[EmptyChatView]
/// inside [ChatScreen].
///
/// Guarded by [_activeDialogModelId] so if both [ChatScreen] and [ModelManagerScreen]
/// are mounted simultaneously in the route stack, strictly one dialog opens.
class MeteredCellularDownloadListener extends ConsumerStatefulWidget {
  final Widget child;

  const MeteredCellularDownloadListener({
    super.key,
    required this.child,
  });

  static const Key dialogKey = Key('metered_cellular_download_confirm_dialog');
  static const Key confirmButtonKey = Key('confirm_metered_download_button');

  static String? _activeDialogModelId;

  /// Returns `true` if a metered cellular confirmation dialog is currently open.
  static bool get isDialogOpen => _activeDialogModelId != null;

  @visibleForTesting
  static void resetGuardForTesting() {
    _activeDialogModelId = null;
  }

  @override
  ConsumerState<MeteredCellularDownloadListener> createState() =>
      _MeteredCellularDownloadListenerState();
}

class _MeteredCellularDownloadListenerState
    extends ConsumerState<MeteredCellularDownloadListener> {
  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      final String? initialPending =
          ref.read(modelManagerProvider).pendingMeteredDownloadModelId;
      if (initialPending != null && initialPending.isNotEmpty) {
        unawaited(_maybePresentConfirmDialog(initialPending));
      }
    });
  }

  Future<void> _maybePresentConfirmDialog(String modelId) async {
    final String trimmed = modelId.trim();
    if (trimmed.isEmpty || !mounted) {
      return;
    }
    if (MeteredCellularDownloadListener._activeDialogModelId != null) {
      return;
    }
    MeteredCellularDownloadListener._activeDialogModelId = trimmed;
    final ModelManagerNotifier notifier =
        ref.read(modelManagerProvider.notifier);
    bool? confirmed;
    try {
      confirmed = await ModalGate.show<bool>(
        context: context,
        builder: (BuildContext dialogContext) => AlertDialog(
          key: MeteredCellularDownloadListener.dialogKey,
          title: const Text('Download over mobile data?'),
          content: Text(
            'Downloading "$trimmed" over a metered cellular connection may incur data charges.',
          ),
          actions: <Widget>[
            TextButton(
              onPressed: () => Navigator.of(dialogContext).pop(false),
              child: const Text('Cancel'),
            ),
            FilledButton(
              key: MeteredCellularDownloadListener.confirmButtonKey,
              onPressed: () => Navigator.of(dialogContext).pop(true),
              child: const Text('Download'),
            ),
          ],
        ),
      );
    } finally {
      if (MeteredCellularDownloadListener._activeDialogModelId == trimmed) {
        MeteredCellularDownloadListener._activeDialogModelId = null;
      }
    }
    if (confirmed == true) {
      notifier.confirmMeteredDownload(trimmed);
    } else {
      notifier.dismissMeteredDownloadPrompt();
    }
  }

  @override
  Widget build(BuildContext context) {
    ref.listen<String?>(
      modelManagerProvider.select(
        (ModelManagerState s) => s.pendingMeteredDownloadModelId,
      ),
      (String? prev, String? next) {
        if (next != null && next.isNotEmpty && next != prev && mounted) {
          unawaited(_maybePresentConfirmDialog(next));
        }
      },
    );
    return widget.child;
  }
}

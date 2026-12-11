import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/chat_screen_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../../core/router/app_router.dart';
import '../../../core/services/turn_control_and_handoff_ffi_bridge.dart';
import '../../chat/providers/chat_provider.dart';
import '../../settings/data/state_bundle_file_saver.dart';
import '../providers/conversation_list_provider.dart';

/// Mode selected when opening [SessionHandoffDialog].
enum SessionHandoffInitialMode {
  exportSession,
  importSession,
}

/// Modal dialog for exporting and importing portable `.flmstate` Session Handoff capsules
/// wired to `TurnControlAndHandoffFfiBridge.exportConversationHandoff` / `importConversationHandoff`.
class SessionHandoffDialog extends ConsumerStatefulWidget {
  static const String modalKey = 'session_handoff_dialog';
  static const String exportButtonKey = 'session_handoff_export_button';
  static const String importFieldKey = 'session_handoff_import_field';
  static const String importButtonKey = 'session_handoff_import_button';

  final String? conversationId;
  final SessionHandoffInitialMode initialMode;

  const SessionHandoffDialog({
    super.key,
    this.conversationId,
    this.initialMode = SessionHandoffInitialMode.exportSession,
  });

  static Future<void> show(
    BuildContext context, {
    String? conversationId,
    SessionHandoffInitialMode initialMode =
        SessionHandoffInitialMode.exportSession,
  }) {
    return ModalGate.show<void>(
      context: context,
      builder: (BuildContext ctx) => SessionHandoffDialog(
        conversationId: conversationId,
        initialMode: initialMode,
      ),
    );
  }

  @override
  ConsumerState<SessionHandoffDialog> createState() =>
      _SessionHandoffDialogState();
}

class _SessionHandoffDialogState extends ConsumerState<SessionHandoffDialog> {
  late final TextEditingController _importController;
  String? _exportedCapsuleJson;
  String? _statusMessage;
  bool _isBusy = false;

  @override
  void initState() {
    super.initState();
    _importController = TextEditingController();
  }

  @override
  void dispose() {
    _importController.dispose();
    super.dispose();
  }

  String? get _effectiveConversationId =>
      widget.conversationId ?? ref.read(chatProvider).conversationId;

  Future<void> _handleExport(BuildContext context) async {
    final String? convId = _effectiveConversationId;
    if (convId == null || convId.trim().isEmpty || _isBusy) return;
    setState(() {
      _isBusy = true;
      _statusMessage = null;
    });
    try {
      final String capsuleJson = await TurnControlAndHandoffFfiBridge.instance
          .exportConversationHandoff(convId);
      final Uint8List bytes = Uint8List.fromList(utf8.encode(capsuleJson));
      await StateBundleFileSaver.saveExportedArchive(
        bytes,
        fileName: 'handoff_$convId.flmstate',
      );
      await Clipboard.setData(ClipboardData(text: capsuleJson));
      if (mounted) {
        setState(() {
          _exportedCapsuleJson = capsuleJson;
          _statusMessage = 'Exported chat backup and copied to clipboard.';
        });
      }
      if (context.mounted) {
        NotificationCoordinator.notifyFromSnackBar(
          context,
          const SnackBar(content: Text('Exported chat backup')),
          dedupKey: 'session_handoff:export',
          severity: NoticeSeverity.success,
        );
      }
    } on Object catch (err, st) {
      debugPrint('[SessionHandoffDialog] export failed: $err\n$st');
      if (mounted) {
        setState(() {
          _statusMessage = 'Export failed: $err';
        });
      }
    } finally {
      if (mounted) {
        setState(() => _isBusy = false);
      }
    }
  }

  Future<void> _handleImport(BuildContext context) async {
    final String rawCapsule = _importController.text.trim();
    if (rawCapsule.isEmpty || _isBusy) return;
    setState(() {
      _isBusy = true;
      _statusMessage = null;
    });
    try {
      final String mergedConvId = await TurnControlAndHandoffFfiBridge.instance
          .importConversationHandoff(rawCapsule);
      await ref.read(conversationListProvider.notifier).loadConversations();
      if (mergedConvId.trim().isNotEmpty) {
        ref.read(routerProvider.notifier).openConversation(mergedConvId.trim());
        await ref.read(chatProvider.notifier).loadConversation(
              mergedConvId.trim(),
            );
      }
      if (context.mounted) {
        NotificationCoordinator.notifyFromSnackBar(
          context,
          const SnackBar(content: Text('Imported chat backup')),
          dedupKey: 'session_handoff:import',
          severity: NoticeSeverity.success,
        );
        Navigator.of(context).pop();
      }
    } on Object catch (err, st) {
      debugPrint('[SessionHandoffDialog] import failed: $err\n$st');
      if (mounted) {
        setState(() {
          _statusMessage = 'Import failed: $err';
        });
      }
    } finally {
      if (mounted) {
        setState(() => _isBusy = false);
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String? convId = _effectiveConversationId;
    final bool canExport = convId != null && convId.trim().isNotEmpty;

    return AlertDialog(
      key: const Key(SessionHandoffDialog.modalKey),
      title: const Text(ChatScreenConstants.transferChatLabel),
      content: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 460.0),
        child: SingleChildScrollView(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              Text(
                'Export or merge an encrypted chat backup across devices.',
                style: theme.textTheme.bodySmall,
              ),
              const SizedBox(height: LayoutConstants.spacingMedium),
              FilledButton.tonalIcon(
                key: const Key(SessionHandoffDialog.exportButtonKey),
                onPressed: (!_isBusy && canExport)
                    ? () => _handleExport(context)
                    : null,
                icon: const Icon(Icons.upload_file_outlined),
                label: const Text('Export Chat Backup'),
              ),
              if (_exportedCapsuleJson != null) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingSmall),
                SelectableText(
                  _exportedCapsuleJson!,
                  maxLines: 3,
                  style: theme.textTheme.bodySmall,
                ),
              ],
              const SizedBox(height: LayoutConstants.spacingLarge),
              TextField(
                key: const Key(SessionHandoffDialog.importFieldKey),
                controller: _importController,
                minLines: 2,
                maxLines: 4,
                autofocus: widget.initialMode ==
                    SessionHandoffInitialMode.importSession,
                decoration: const InputDecoration(
                  labelText: ChatScreenConstants.importChatLabel,
                  hintText: 'Paste chat backup data',
                  isDense: true,
                ),
                onChanged: (_) => setState(() {}),
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              FilledButton.icon(
                key: const Key(SessionHandoffDialog.importButtonKey),
                onPressed:
                    (!_isBusy && _importController.text.trim().isNotEmpty)
                        ? () => _handleImport(context)
                        : null,
                icon: const Icon(Icons.download_done_rounded),
                label: const Text(ChatScreenConstants.importChatLabel),
              ),
              if (_statusMessage != null) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingSmall),
                Text(
                  _statusMessage!,
                  style: theme.textTheme.bodySmall,
                ),
              ],
            ],
          ),
        ),
      ),
      actions: <Widget>[
        TextButton(
          onPressed: _isBusy ? null : () => Navigator.of(context).pop(),
          child: const Text('Close'),
        ),
      ],
    );
  }
}

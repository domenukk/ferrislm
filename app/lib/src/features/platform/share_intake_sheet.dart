import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/shortcuts_help_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:flutter/material.dart';

sealed class SharedPayload {
  const SharedPayload();
}

class SharedText extends SharedPayload {
  final String text;
  const SharedText(this.text);
}

class SharedUrl extends SharedPayload {
  final Uri url;
  const SharedUrl(this.url);
}

class SharedFiles extends SharedPayload {
  final List<String> paths;
  const SharedFiles(this.paths);
}

class SharedImages extends SharedPayload {
  final List<String> paths;
  const SharedImages(this.paths);
}

enum SharedUrlAction { fetchAndSummarize, saveToProjectContext, askAboutUrl }

enum SharedTextAction { summarize, explainFactCheck, createDocumentArtifact }

enum SharedMediaAction { importToWorkspace, analyzeInNewTurn }

class ShareIntakeSheet extends StatelessWidget {
  final SharedPayload payload;

  const ShareIntakeSheet({super.key, required this.payload});

  /// Displays [ShareIntakeSheet] via [ModalGate.show] (`max_concurrent_modals == 1`).
  static Future<T?> show<T>(
    BuildContext context, {
    required SharedPayload payload,
  }) {
    return ModalGate.show<T>(
      context: context,
      builder: (_) => Dialog(
        insetPadding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingLarge,
          vertical: LayoutConstants.spacingXLarge,
        ),
        clipBehavior: Clip.antiAlias,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
        ),
        child: ShareIntakeSheet(payload: payload),
      ),
    );
  }

  String _payloadSummary() {
    return switch (payload) {
      SharedUrl(:final url) => url.toString(),
      SharedText(:final text) => text,
      SharedFiles(:final paths) => paths.join(', '),
      SharedImages(:final paths) => paths.join(', '),
    };
  }

  Widget _buildPayloadPreview(ThemeData theme, ColorScheme colors) {
    return Container(
      key: const Key(ShortcutsHelpConstants.shareIntakePayloadPreviewKey),
      width: double.infinity,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall,
      ),
      decoration: BoxDecoration(
        color: colors.surfaceContainerHighest.withValues(alpha: 0.6),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        border: Border.all(
          color: colors.outlineVariant.withValues(alpha: 0.5),
        ),
      ),
      child: Text(
        _payloadSummary(),
        maxLines: 2,
        overflow: TextOverflow.ellipsis,
        style: theme.textTheme.bodySmall?.copyWith(
          color: colors.onSurfaceVariant,
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;
    return Material(
      key: const Key(ShortcutsHelpConstants.shareIntakeSheetKey),
      color: colors.surface,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(
          top: Radius.circular(LayoutConstants.radiusLarge),
        ),
      ),
      child: SafeArea(
        top: false,
        child: Padding(
          padding: const EdgeInsets.fromLTRB(
            LayoutConstants.spacingLarge,
            LayoutConstants.spacingCompact,
            LayoutConstants.spacingLarge,
            LayoutConstants.spacingLarge,
          ),
          child: SingleChildScrollView(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Center(
                  child: Container(
                    key: const Key(
                      ShortcutsHelpConstants.shareIntakeDragHandleKey,
                    ),
                    margin: const EdgeInsets.only(
                      bottom:
                          ShortcutsHelpConstants.sheetDragHandleMarginBottom,
                    ),
                    width: ShortcutsHelpConstants.sheetDragHandleWidth,
                    height: ShortcutsHelpConstants.sheetDragHandleHeight,
                    decoration: BoxDecoration(
                      color: colors.onSurfaceVariant.withValues(alpha: 0.4),
                      borderRadius: BorderRadius.circular(
                        ShortcutsHelpConstants.sheetDragHandleRadius,
                      ),
                    ),
                  ),
                ),
                Row(
                  children: [
                    Expanded(
                      child: Text(
                        StringConstants.incomingShare,
                        style: theme.textTheme.titleMedium?.copyWith(
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                    ),
                    IconButton(
                      key: const Key(
                        ShortcutsHelpConstants.shareIntakeCloseButtonKey,
                      ),
                      icon: const Icon(
                        Icons.close_rounded,
                        size: ShortcutsHelpConstants.sheetCloseIconSize,
                      ),
                      visualDensity: VisualDensity.compact,
                      onPressed: () => Navigator.of(context).pop(),
                    ),
                  ],
                ),
                const SizedBox(height: LayoutConstants.spacingSmall),
                _buildPayloadPreview(theme, colors),
                const SizedBox(height: LayoutConstants.spacingMedium),
                ...switch (payload) {
                  SharedUrl() => _buildUrlActions(context),
                  SharedText() => _buildTextActions(context),
                  SharedFiles() ||
                  SharedImages() =>
                    _buildMediaActions(context),
                },
              ],
            ),
          ),
        ),
      ),
    );
  }

  List<Widget> _buildUrlActions(BuildContext context) {
    return [
      ListTile(
        key: Key(
          ShortcutsHelpConstants.shareActionTileKey(
            SharedUrlAction.fetchAndSummarize.name,
          ),
        ),
        leading: const Icon(Icons.public),
        title: const Text(StringConstants.fetchSummarizeReader),
        onTap: () =>
            Navigator.of(context).pop(SharedUrlAction.fetchAndSummarize),
      ),
      ListTile(
        key: Key(
          ShortcutsHelpConstants.shareActionTileKey(
            SharedUrlAction.saveToProjectContext.name,
          ),
        ),
        leading: const Icon(Icons.push_pin),
        title: const Text(StringConstants.saveToProjectContext),
        onTap: () =>
            Navigator.of(context).pop(SharedUrlAction.saveToProjectContext),
      ),
      ListTile(
        key: Key(
          ShortcutsHelpConstants.shareActionTileKey(
            SharedUrlAction.askAboutUrl.name,
          ),
        ),
        leading: const Icon(Icons.chat),
        title: const Text(StringConstants.askAboutUrl),
        onTap: () => Navigator.of(context).pop(SharedUrlAction.askAboutUrl),
      ),
    ];
  }

  List<Widget> _buildTextActions(BuildContext context) {
    return [
      ListTile(
        key: Key(
          ShortcutsHelpConstants.shareActionTileKey(
            SharedTextAction.summarize.name,
          ),
        ),
        leading: const Icon(Icons.auto_awesome),
        title: const Text(StringConstants.summarizeShare),
        onTap: () => Navigator.of(context).pop(SharedTextAction.summarize),
      ),
      ListTile(
        key: Key(
          ShortcutsHelpConstants.shareActionTileKey(
            SharedTextAction.explainFactCheck.name,
          ),
        ),
        leading: const Icon(Icons.search),
        title: const Text(StringConstants.explainFactCheck),
        onTap: () =>
            Navigator.of(context).pop(SharedTextAction.explainFactCheck),
      ),
      ListTile(
        key: Key(
          ShortcutsHelpConstants.shareActionTileKey(
            SharedTextAction.createDocumentArtifact.name,
          ),
        ),
        leading: const Icon(Icons.description),
        title: const Text(StringConstants.createDocumentArtifact),
        onTap: () =>
            Navigator.of(context).pop(SharedTextAction.createDocumentArtifact),
      ),
    ];
  }

  List<Widget> _buildMediaActions(BuildContext context) {
    return [
      ListTile(
        key: Key(
          ShortcutsHelpConstants.shareActionTileKey(
            SharedMediaAction.importToWorkspace.name,
          ),
        ),
        leading: const Icon(Icons.snippet_folder),
        title: const Text(StringConstants.importToWorkspace),
        onTap: () =>
            Navigator.of(context).pop(SharedMediaAction.importToWorkspace),
      ),
      ListTile(
        key: Key(
          ShortcutsHelpConstants.shareActionTileKey(
            SharedMediaAction.analyzeInNewTurn.name,
          ),
        ),
        leading: const Icon(Icons.chat),
        title: const Text(StringConstants.analyzeInNewTurn),
        onTap: () =>
            Navigator.of(context).pop(SharedMediaAction.analyzeInNewTurn),
      ),
    ];
  }
}

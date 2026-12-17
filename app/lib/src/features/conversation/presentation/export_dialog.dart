import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/conversation_dialogs_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/markdown/flm_markdown_view.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/services/native_file_dialog_service.dart';
import '../../../rust/api/mirror/models.dart';
import '../../chat/providers/chat_provider.dart';
import '../../layout/providers/desktop_layout_provider.dart';
import '../../studio/models/artifact_kind.dart';
import '../../studio/models/artifact_record.dart';
import '../../studio/providers/studio_provider.dart';

/// Produces the Rust-rendered export bytes for a format (`null` on failure).
typedef ExportLoader = Future<Uint8List?> Function(ExportFormat format);

/// Persists export bytes under a suggested file name.
typedef ExportSaver = Future<void> Function(String fileName, Uint8List bytes);

/// Default [ExportSaver]: native save dialog / browser download via [NativeFileDialogService].
Future<void> saveExportWithFilePicker(String fileName, Uint8List bytes) async {
  await NativeFileDialogService.saveFile(fileName: fileName, bytes: bytes);
}

/// Export dialog. Rust is the single source of the exported bytes: the preview,
/// clipboard copy, Studio artifact and saved file are all exactly what Rust produced.
class ExportDialog extends ConsumerStatefulWidget {
  final ExportLoader loadExport;
  final ExportSaver saveExport;

  const ExportDialog({
    super.key,
    required this.loadExport,
    this.saveExport = saveExportWithFilePicker,
  });

  /// Displays the export dialog via [`ModalGate`] (`max_concurrent_modals == 1`).
  static Future<void> show(
    BuildContext context, {
    required ExportLoader loadExport,
    ExportSaver saveExport = saveExportWithFilePicker,
  }) {
    return ModalGate.show<void>(
      context: context,
      builder: (context) =>
          ExportDialog(loadExport: loadExport, saveExport: saveExport),
    );
  }

  @override
  ConsumerState<ExportDialog> createState() => _ExportDialogState();
}

class _ExportDialogState extends ConsumerState<ExportDialog> {
  ExportFormat _selectedFormat = ExportFormat.jsonl;
  final Map<ExportFormat, Future<Uint8List?>> _exports =
      <ExportFormat, Future<Uint8List?>>{};
  bool _copied = false;
  Timer? _copiedResetTimer;

  @override
  void dispose() {
    _copiedResetTimer?.cancel();
    super.dispose();
  }

  Future<Uint8List?> _load(ExportFormat format) =>
      _exports.putIfAbsent(format, () => widget.loadExport(format));

  bool get _isTrajectory => _selectedFormat == ExportFormat.jsonl;

  String _fileName() {
    final safeSlug = ref
        .read(chatProvider)
        .conversationTitle
        .toLowerCase()
        .replaceAll(RegExp(r'[^a-z0-9]+'), '_')
        .replaceAll(RegExp(r'^_+|_+$'), '');
    final stem = safeSlug.isNotEmpty
        ? safeSlug
        : ConversationDialogsConstants.exportFallbackFileStem;
    final ext = _isTrajectory
        ? ConversationDialogsConstants.trajectoryFileExtension
        : ConversationDialogsConstants.markdownFileExtension;
    return '$stem$ext';
  }

  Future<void> _copyExport(String text) async {
    try {
      await Clipboard.setData(ClipboardData(text: text));
      if (!mounted) return;
      setState(() => _copied = true);
      _copiedResetTimer?.cancel();
      _copiedResetTimer = Timer(const Duration(seconds: 2), () {
        if (mounted) {
          setState(() => _copied = false);
        }
      });
    } catch (e) {
      debugPrint('ExportDialog: Clipboard.setData failed: $e');
    }
  }

  void _openInStudio(String text) {
    final artifact = ArtifactRecord.initial(
      id: 'export_${DateTime.now().millisecondsSinceEpoch}',
      kind: _isTrajectory ? ArtifactKind.codeSnippet : ArtifactKind.document,
      title: _fileName(),
      content: text,
    );
    ref.read(studioProvider.notifier).openArtifact(artifact);
    ref
        .read(desktopLayoutProvider.notifier)
        .selectTab(DesktopWorkbenchTab.studio);
    Navigator.of(context).pop();
  }

  Future<void> _saveExport(Uint8List bytes) async {
    try {
      await widget.saveExport(_fileName(), bytes);
    } catch (e) {
      debugPrint('ExportDialog: saveExport failed: $e');
      return;
    }
    if (mounted) Navigator.of(context).pop();
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final messageCount = ref.watch(
      chatProvider.select((s) => s.messages.length),
    );
    final isCompact = MediaQuery.sizeOf(context).width <
        ConversationDialogsConstants.detailsCompactBreakpoint;

    return FutureBuilder<Uint8List?>(
      future: _load(_selectedFormat),
      builder: (context, snapshot) {
        final bytes = snapshot.data;
        final isLoading = snapshot.connectionState != ConnectionState.done;
        final text =
            bytes == null ? '' : utf8.decode(bytes, allowMalformed: true);
        return AlertDialog(
          key: const Key(ConversationDialogsConstants.exportDialogKey),
          insetPadding: EdgeInsets.symmetric(
            horizontal: isCompact ? 16 : 40,
            vertical: 24,
          ),
          actionsOverflowButtonSpacing: 8.0,
          actionsOverflowDirection: VerticalDirection.up,
          titlePadding: const EdgeInsets.fromLTRB(20, 18, 20, 8),
          contentPadding: const EdgeInsets.fromLTRB(20, 8, 20, 12),
          actionsPadding: const EdgeInsets.fromLTRB(16, 4, 16, 14),
          title: _buildDialogTitle(
            theme,
            messageCount: messageCount,
            lineCount: text.isEmpty ? 0 : '\n'.allMatches(text).length + 1,
            byteCount: bytes?.length ?? 0,
          ),
          content: _buildDialogContent(
            theme,
            text,
            isCompact: isCompact,
            isLoading: isLoading,
            failed: !isLoading && bytes == null,
          ),
          actions: _buildDialogActions(
            context,
            bytes: bytes,
            text: text,
            isCompact: isCompact,
          ),
        );
      },
    );
  }

  Widget _buildDialogTitle(
    ThemeData theme, {
    required int messageCount,
    required int lineCount,
    required int byteCount,
  }) {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Padding(
          padding: const EdgeInsets.only(top: 2),
          child: Icon(
            Icons.ios_share_rounded,
            size: 20,
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              const Text(StringConstants.exportConversation),
              const SizedBox(height: 2),
              Text(
                '$messageCount msgs · $lineCount lines · $byteCount B',
                style: theme.textTheme.labelSmall?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  color: theme.colorScheme.onSurfaceVariant,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _buildDialogContent(
    ThemeData theme,
    String text, {
    required bool isCompact,
    required bool isLoading,
    required bool failed,
  }) {
    final trajectoryCard = _buildFormatCard(
      cardKey: const Key(ConversationDialogsConstants.exportTrajectoryCardKey),
      theme: theme,
      format: ExportFormat.jsonl,
      icon: Icons.data_object_rounded,
      title: StringConstants.exportTrajectory,
      subtitle: StudioAndAttachmentStrings.exportTrajectorySubtitle,
    );
    final markdownCard = _buildFormatCard(
      cardKey: const Key(ConversationDialogsConstants.exportMarkdownCardKey),
      theme: theme,
      format: ExportFormat.markdown,
      icon: Icons.description_outlined,
      title: StringConstants.exportMarkdown,
      subtitle: StudioAndAttachmentStrings.exportMarkdownSubtitle,
    );

    final Widget preview;
    if (isLoading) {
      preview = const Center(child: CircularProgressIndicator());
    } else if (failed) {
      preview = Center(
        child: Text(
          StudioAndAttachmentStrings.exportFailed,
          style: TextStyle(color: theme.colorScheme.error),
        ),
      );
    } else {
      preview = SingleChildScrollView(
        padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
        child: FlmHighlightedCodeView(
          code: text,
          filenameOrLang: _isTrajectory
              ? ConversationDialogsConstants.trajectoryHighlightLang
              : ConversationDialogsConstants.markdownHighlightLang,
          showHeader: false,
        ),
      );
    }

    return SizedBox(
      width: ConversationDialogsConstants.exportDesktopMaxWidth,
      child: SingleChildScrollView(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            if (isCompact) ...<Widget>[
              trajectoryCard,
              const SizedBox(height: LayoutConstants.spacingSmall),
              markdownCard,
            ] else
              Row(
                children: <Widget>[
                  Expanded(child: trajectoryCard),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  Expanded(child: markdownCard),
                ],
              ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            Container(
              key: const Key(
                ConversationDialogsConstants.exportPreviewContainerKey,
              ),
              height: isCompact
                  ? ConversationDialogsConstants.exportCodePreviewHeightCompact
                  : ConversationDialogsConstants.exportCodePreviewHeightDesktop,
              decoration: BoxDecoration(
                color: theme.colorScheme.surfaceContainerLowest,
                borderRadius: BorderRadius.circular(
                  LayoutConstants.radiusMedium,
                ),
              ),
              clipBehavior: Clip.antiAlias,
              child: preview,
            ),
          ],
        ),
      ),
    );
  }

  List<Widget> _buildDialogActions(
    BuildContext context, {
    required Uint8List? bytes,
    required String text,
    required bool isCompact,
  }) {
    final bool ready = bytes != null;
    final ButtonStyle? compactOutlinedStyle = isCompact
        ? OutlinedButton.styleFrom(
            visualDensity: VisualDensity.compact,
            padding: const EdgeInsets.symmetric(horizontal: 10),
          )
        : null;
    final String copyLabel = _copied
        ? ConversationDialogsConstants.copiedLabel
        : (isCompact
            ? ConversationDialogsConstants.copyLabel
            : StudioAndAttachmentStrings.copyExportAction);

    return <Widget>[
      FittedBox(
        fit: BoxFit.scaleDown,
        alignment: Alignment.centerRight,
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            TextButton(
              key: const Key(
                ConversationDialogsConstants.exportCancelButtonKey,
              ),
              style: isCompact
                  ? TextButton.styleFrom(
                      visualDensity: VisualDensity.compact,
                      padding: const EdgeInsets.symmetric(horizontal: 8),
                    )
                  : null,
              onPressed: () => Navigator.of(context).pop(),
              child: const Text(ConversationDialogsConstants.cancelLabel),
            ),
            const SizedBox(width: LayoutConstants.spacingExtraSmall),
            if (isCompact)
              OutlinedButton(
                key: const Key(
                  ConversationDialogsConstants.exportOpenInStudioButtonKey,
                ),
                style: compactOutlinedStyle,
                onPressed: ready ? () => _openInStudio(text) : null,
                child: const Text(
                  ConversationDialogsConstants.openInStudioCompactLabel,
                ),
              )
            else
              OutlinedButton.icon(
                key: const Key(
                  ConversationDialogsConstants.exportOpenInStudioButtonKey,
                ),
                onPressed: ready ? () => _openInStudio(text) : null,
                icon: const Icon(
                  Icons.auto_awesome_motion_outlined,
                  size: LayoutConstants.iconSizeSmall,
                ),
                label: const Text(
                  ConversationDialogsConstants.openInStudioLabel,
                ),
              ),
            const SizedBox(width: LayoutConstants.spacingExtraSmall),
            if (isCompact)
              OutlinedButton(
                key: const Key(
                  ConversationDialogsConstants.exportCopyClipboardButtonKey,
                ),
                style: compactOutlinedStyle,
                onPressed: ready ? () => _copyExport(text) : null,
                child: Text(copyLabel),
              )
            else
              OutlinedButton.icon(
                key: const Key(
                  ConversationDialogsConstants.exportCopyClipboardButtonKey,
                ),
                onPressed: ready ? () => _copyExport(text) : null,
                icon: Icon(
                  _copied ? Icons.check_rounded : Icons.copy_rounded,
                  size: LayoutConstants.iconSizeSmall,
                ),
                label: Text(copyLabel),
              ),
            const SizedBox(width: LayoutConstants.spacingExtraSmall),
            FilledButton.icon(
              key: const Key(ConversationDialogsConstants.exportNowButtonKey),
              style: isCompact
                  ? FilledButton.styleFrom(
                      visualDensity: VisualDensity.compact,
                      padding: const EdgeInsets.symmetric(horizontal: 12),
                    )
                  : null,
              onPressed: ready ? () => _saveExport(bytes) : null,
              icon: const Icon(
                Icons.download_rounded,
                size: LayoutConstants.iconSizeSmall,
              ),
              label: Text(
                isCompact
                    ? ConversationDialogsConstants.exportNowCompactLabel
                    : ConversationDialogsConstants.exportNowLabel,
              ),
            ),
          ],
        ),
      ),
    ];
  }

  Widget _buildFormatCard({
    Key? cardKey,
    required ThemeData theme,
    required ExportFormat format,
    required IconData icon,
    required String title,
    required String subtitle,
  }) {
    final isSelected = _selectedFormat == format;
    return InkWell(
      key: cardKey,
      borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      onTap: () {
        _copiedResetTimer?.cancel();
        setState(() {
          _selectedFormat = format;
          _copied = false;
        });
      },
      child: Container(
        padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
        decoration: BoxDecoration(
          color: isSelected
              ? theme.colorScheme.primaryContainer.withValues(alpha: 0.40)
              : theme.colorScheme.surfaceContainerLow,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        ),
        child: Row(
          children: <Widget>[
            Icon(
              icon,
              size: 20,
              color: isSelected
                  ? theme.colorScheme.primary
                  : theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  Text(
                    title,
                    style: theme.textTheme.labelLarge?.copyWith(
                      fontWeight: FontWeight.w600,
                      color: isSelected
                          ? theme.colorScheme.primary
                          : theme.colorScheme.onSurface,
                    ),
                  ),
                  const SizedBox(height: 2),
                  Text(
                    subtitle,
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontSize: 11,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

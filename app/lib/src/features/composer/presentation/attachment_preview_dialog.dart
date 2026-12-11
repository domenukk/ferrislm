import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/services/attachment_store_service.dart';
import '../../../core/utils/formatting_utils.dart';
import '../models/attachment_item.dart';
import 'widgets/attachment_dialog_helpers.dart';

/// Modal dialog displaying a rich preview of an attached image, video clip, audio clip, or document.
class AttachmentPreviewDialog extends StatelessWidget {
  final AttachmentItem attachment;

  /// Viewport width threshold below which compact dialog insets are used.
  static const double _compactViewportBreakpoint = 600.0;

  /// Maximum width of the scrollable preview content area.
  static const double _maxDialogContentWidth = 520.0;

  /// Maximum height of the scrollable preview content area.
  static const double _maxDialogContentHeight = 420.0;

  /// Maximum height of the full text preview scroll box.
  static const double _maxFullTextPreviewHeight = 280.0;

  /// Maximum height of the inline text snippet preview box.
  static const double _maxSnippetPreviewHeight = 220.0;

  /// Minimum zoom scale for image attachment preview.
  static const double _minInteractiveViewerScale = 0.8;

  /// Maximum zoom scale for image attachment preview.
  static const double _maxInteractiveViewerScale = 4.0;

  /// Minimum width allocated to the metadata label column.
  static const double _metaLabelMinWidth = 72.0;

  /// Maximum width allocated to the metadata label column on narrow viewports.
  static const double _metaLabelMaxWidth = 104.0;

  /// Icon size inside the media summary placeholder card.
  static const double _mediaSummaryIconSize = 48.0;

  /// Icon size for dialog footer action buttons.
  static const double _actionIconSize = 16.0;

  /// Content hash length above which middle-ellipsis abbreviation is applied.
  static const int _hashAbbreviationThreshold = 16;

  /// Number of leading hex characters preserved when abbreviating a hash.
  static const int _hashPrefixLength = 12;

  /// Number of trailing hex characters preserved when abbreviating a hash.
  static const int _hashSuffixLength = 4;

  /// Maximum lines for the dialog header filename and metadata subtitle.
  static const int _headerTitleMaxLines = 1;

  /// Maximum lines for the dialog header MIME/size subtitle and meta values.
  static const int _headerSubtitleMaxLines = 2;

  /// Maximum lines for media summary card subtitles.
  static const int _mediaSummarySubtitleMaxLines = 3;

  const AttachmentPreviewDialog({super.key, required this.attachment});

  static Future<void> show(BuildContext context, AttachmentItem attachment) {
    bool completed = false;
    return ModalGate.show<void>(
      context: context,
      builder: (BuildContext ctx) => ModalGateDisposeGuard(
        isCompleted: () => completed,
        child: AttachmentPreviewDialog(attachment: attachment),
      ),
    ).whenComplete(() {
      completed = true;
    });
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isCompact =
        MediaQuery.sizeOf(context).width < _compactViewportBreakpoint;
    final Uint8List? bytes =
        AttachmentStoreService.instance.tryGetBytesFor(attachment);
    final String sizeStr = FormattingUtils.formatBytes(attachment.sizeBytes);

    return AlertDialog(
      insetPadding: EdgeInsets.symmetric(
        horizontal: isCompact
            ? LayoutConstants.spacingMedium
            : LayoutConstants.spacingXLarge,
        vertical: LayoutConstants.spacingLarge,
      ),
      actionsOverflowButtonSpacing: LayoutConstants.spacingTiny,
      title: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Padding(
            padding: const EdgeInsets.only(top: LayoutConstants.spacingMicro),
            child: Icon(
              _getIcon(attachment),
              color: theme.colorScheme.onSurfaceVariant,
              size: LayoutConstants.iconSizeMedium,
            ),
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text(
                  attachment.name,
                  maxLines: _headerTitleMaxLines,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.w600,
                  ),
                ),
                Text(
                  '${attachment.mimeType}\u00A0·\u00A0${sizeStr.replaceAll(' ', '\u00A0')}',
                  maxLines: _headerSubtitleMaxLines,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
      content: ConstrainedBox(
        constraints: const BoxConstraints(
          maxWidth: _maxDialogContentWidth,
          maxHeight: _maxDialogContentHeight,
        ),
        child: SingleChildScrollView(
          child: _buildPreviewContent(theme, sizeStr, bytes),
        ),
      ),
      actions: <Widget>[
        if (bytes != null) ...<Widget>[
          TextButton.icon(
            key: ValueKey<String>(
              'attachment_preview_download_${attachment.id}',
            ),
            icon: const Icon(Icons.download_outlined, size: _actionIconSize),
            label: const Text(StringConstants.downloadButton),
            onPressed: () async {
              await AttachmentStoreService.instance.downloadAttachment(
                context,
                attachment,
              );
            },
          ),
          TextButton.icon(
            key: ValueKey<String>(
              'attachment_preview_share_${attachment.id}',
            ),
            icon: const Icon(Icons.share_outlined, size: _actionIconSize),
            label: const Text(StudioAndAttachmentStrings.shareAction),
            onPressed: () async {
              await AttachmentStoreService.instance.shareAttachment(
                context,
                attachment,
              );
            },
          ),
        ],
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(StringConstants.close),
        ),
      ],
    );
  }

  Widget _buildImagePreviewSection(ThemeData theme, Uint8List? bytes) {
    if (bytes != null && bytes.isNotEmpty) {
      return ClipRRect(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        child: InteractiveViewer(
          minScale: _minInteractiveViewerScale,
          maxScale: _maxInteractiveViewerScale,
          child: Image.memory(
            bytes,
            key: ValueKey<String>(
              'attachment_preview_image_${attachment.id}',
            ),
            fit: BoxFit.contain,
            errorBuilder: (_, __, ___) => _buildMediaSummaryCard(
              theme: theme,
              icon: Icons.image_outlined,
              title: StudioAndAttachmentStrings.attachmentImageTitle,
              subtitle:
                  '${attachment.name} · ${FormattingUtils.formatBytes(bytes.length)}',
            ),
          ),
        ),
      );
    }
    return KeyedSubtree(
      key: ValueKey<String>('attachment_preview_image_${attachment.id}'),
      child: _buildMediaSummaryCard(
        theme: theme,
        icon: Icons.image_outlined,
        title: StudioAndAttachmentStrings.attachmentImageTitle,
        subtitle: attachment.name,
      ),
    );
  }

  Widget _buildFullTextPreviewSection(ThemeData theme, Uint8List bytes) {
    final String textContent = utf8.decode(bytes, allowMalformed: true);
    return Container(
      key: ValueKey<String>('attachment_preview_text_${attachment.id}'),
      width: double.maxFinite,
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.5),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxHeight: _maxFullTextPreviewHeight),
        child: SingleChildScrollView(
          child: SelectableText(
            textContent,
            style: theme.textTheme.bodySmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildMediaSection(
    ThemeData theme,
    String sizeStr,
    Uint8List? bytes, {
    required bool hasFullTextPreview,
  }) {
    if (attachment.isImage) {
      return _buildImagePreviewSection(theme, bytes);
    }
    if (attachment.isVideo) {
      final String videoSubtitle = attachment.measuredTokens != null
          ? '${StudioAndAttachmentStrings.readyForAnalysisTokensPrefix}${attachment.measuredTokens}${StudioAndAttachmentStrings.readyForAnalysisTokensSuffix}'
          : StudioAndAttachmentStrings.readyForAnalysis;
      return KeyedSubtree(
        key: ValueKey<String>('attachment_preview_video_${attachment.id}'),
        child: _buildMediaSummaryCard(
          theme: theme,
          icon: Icons.videocam_rounded,
          title: StudioAndAttachmentStrings.attachmentVideoClipTitle,
          subtitle: videoSubtitle,
        ),
      );
    }
    if (attachment.isAudio) {
      return KeyedSubtree(
        key: ValueKey<String>('attachment_preview_audio_${attachment.id}'),
        child: _buildMediaSummaryCard(
          theme: theme,
          icon: Icons.graphic_eq_rounded,
          title: StudioAndAttachmentStrings.attachmentAudioClipTitle,
          subtitle: attachment.name,
        ),
      );
    }
    if (hasFullTextPreview && bytes != null) {
      return _buildFullTextPreviewSection(theme, bytes);
    }
    if (attachment.isTextOrCode) {
      return KeyedSubtree(
        key: ValueKey<String>('attachment_preview_code_${attachment.id}'),
        child: _buildMediaSummaryCard(
          theme: theme,
          icon: Icons.code_rounded,
          title: StudioAndAttachmentStrings.attachmentCodeTitle,
          subtitle: '${attachment.name} · $sizeStr',
        ),
      );
    }
    return Center(
      child: Text(
        StudioAndAttachmentStrings.attachmentNoPreviewAvailable,
        style: theme.textTheme.bodyMedium?.copyWith(
          color: theme.colorScheme.onSurfaceVariant,
        ),
      ),
    );
  }

  List<Widget> _buildSnippetPreviewWidgets(ThemeData theme, String snippet) {
    return <Widget>[
      const SizedBox(height: LayoutConstants.spacingMedium),
      Text(
        StudioAndAttachmentStrings.attachmentContentPreviewLabel,
        style: theme.textTheme.labelMedium?.copyWith(
          fontWeight: FontWeight.w700,
          color: theme.colorScheme.onSurfaceVariant,
        ),
      ),
      const SizedBox(height: LayoutConstants.spacingSmall),
      Container(
        constraints: const BoxConstraints(
          maxHeight: _maxSnippetPreviewHeight,
        ),
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerLow,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        ),
        child: SingleChildScrollView(
          child: Text(
            snippet,
            style: theme.textTheme.bodySmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              height: 1.4,
            ),
          ),
        ),
      ),
    ];
  }

  Widget _buildPreviewContent(
    ThemeData theme,
    String sizeStr,
    Uint8List? bytes,
  ) {
    final String? snippet = attachment.textPreview;
    final bool hasFullTextPreview =
        attachment.isTextOrCode && bytes != null && bytes.isNotEmpty;
    final Widget mediaSection = _buildMediaSection(
      theme,
      sizeStr,
      bytes,
      hasFullTextPreview: hasFullTextPreview,
    );

    final String shortHash = attachment.contentHash.length >
            _hashAbbreviationThreshold
        ? '${attachment.contentHash.substring(0, _hashPrefixLength)}…'
            '${attachment.contentHash.substring(attachment.contentHash.length - _hashSuffixLength)}'
        : attachment.contentHash;

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        mediaSection,
        const SizedBox(height: LayoutConstants.spacingMedium),
        const Divider(height: 1),
        const SizedBox(height: LayoutConstants.spacingSmall),
        _buildMetaRow(
          theme,
          StudioAndAttachmentStrings.attachmentContentHashLabel,
          shortHash,
          monospace: true,
        ),
        if (snippet != null && snippet.trim().isNotEmpty && !hasFullTextPreview)
          ..._buildSnippetPreviewWidgets(theme, snippet),
      ],
    );
  }

  Widget _buildMetaRow(
    ThemeData theme,
    String label,
    String value, {
    bool monospace = false,
  }) {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        ConstrainedBox(
          constraints: const BoxConstraints(
            minWidth: _metaLabelMinWidth,
            maxWidth: _metaLabelMaxWidth,
          ),
          child: Text(
            label,
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
              fontWeight: FontWeight.w600,
            ),
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: Text(
            value,
            maxLines: _headerSubtitleMaxLines,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.bodySmall?.copyWith(
              fontFamily: monospace ? ThemeConstants.monospaceFontFamily : null,
              fontFamilyFallback:
                  monospace ? ThemeConstants.monospaceFontFallback : null,
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildMediaSummaryCard({
    required ThemeData theme,
    required IconData icon,
    required String title,
    required String subtitle,
  }) {
    return Container(
      padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.5),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            icon,
            size: _mediaSummaryIconSize,
            color: theme.colorScheme.primary,
          ),
          const SizedBox(height: LayoutConstants.spacingMedium),
          Text(
            title,
            textAlign: TextAlign.center,
            maxLines: _headerSubtitleMaxLines,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.w600,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingTiny),
          Text(
            subtitle,
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
            textAlign: TextAlign.center,
            maxLines: _mediaSummarySubtitleMaxLines,
            overflow: TextOverflow.ellipsis,
          ),
        ],
      ),
    );
  }

  IconData _getIcon(AttachmentItem item) {
    if (item.isImage) return Icons.image_outlined;
    if (item.isVideo) return Icons.videocam_rounded;
    if (item.isAudio) return Icons.graphic_eq_rounded;
    if (item.isTextOrCode) return Icons.description_outlined;
    return Icons.attach_file_rounded;
  }
}

part of '../file_preview_workbench.dart';

/// Rich preview and content presentation extension for [FilePreviewWorkbench].
extension _FilePreviewContentExt on _FilePreviewWorkbenchState {
  Widget _buildRichPreview(ThemeData theme, ProjectFileItem item) {
    if (isWorkspaceImageFile(item.name, mimeType: item.mimeType)) {
      return SingleChildScrollView(
        key: FilePreviewWorkbenchConstants.inlineImageScrollKey,
        child: FlmInlineImagePreviewCard(
          fileNameOrUrl: item.name,
          svgOrDataContent: item.content,
          sizeBytes: item.sizeBytes,
        ),
      );
    }
    if (isWorkspaceAudioFile(item.name, mimeType: item.mimeType)) {
      return Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: FlmAudioWaveformPreviewCard(
          fileName: item.name,
          sizeBytes: item.sizeBytes,
        ),
      );
    }
    final content = item.content;
    if (content == null) {
      return _buildPreviewUnavailable(theme, item);
    }
    if (isWorkspaceCsvFile(item.name)) {
      return FlmCsvDataPreviewCard(
        csvText: content,
        filePath: item.path,
      );
    }
    if (isWorkspaceJsonFile(item.name)) {
      return FlmInteractiveJsonTreeCard(
        fileName: item.name,
        filePath: item.path,
        jsonSource: content,
      );
    }
    if (isWorkspaceWebPreviewableFile(item.name) && _renderMarkdown) {
      final activeRoot = ref.read(projectProvider).activeProject;
      return SizedBox(
        key: FilePreviewWorkbenchConstants.htmlWebViewKey,
        height: FilePreviewWorkbenchConstants.webViewHeight,
        child: WebViewSandboxBridgeWidget(
          htmlContent: content,
          projectId: activeRoot?.id ?? 'workspace',
          artifactId: item.name,
          initialPath: item.path,
          resolvePageHtml: (rel) =>
              ref.read(projectProvider.notifier).resolveLoadedAssetContent(rel),
        ),
      );
    }
    if (_isMarkdownFile(item.name) && _renderMarkdown) {
      return Container(
        key: FilePreviewWorkbenchConstants.markdownRenderedKey,
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerHighest.withValues(
            alpha: FilePreviewWorkbenchConstants.markdownSurfaceAlpha,
          ),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
          border: Border.all(
            color: theme.colorScheme.outlineVariant.withValues(
              alpha: ThemeConstants.borderOpacitySubtle,
            ),
          ),
        ),
        child: FlmMarkdownDocumentView(
          markdown: content,
          sourceLabel: item.path,
        ),
      );
    }
    return _buildLineNumberedCodePreview(theme, item, content);
  }

  Widget _buildPreviewUnavailable(ThemeData theme, ProjectFileItem item) {
    final reason = item.previewUnavailableReason;
    final detail = reason == FilePreviewUnavailableReason.readFailed
        ? item.contentError
        : null;
    return Center(
      key: FilePreviewWorkbenchConstants.previewUnavailableKey,
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            Icons.visibility_off_outlined,
            size: LayoutConstants.iconSizeLarge,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          Text(
            reason?.description ??
                FilePreviewWorkbenchConstants.defaultNoPreviewText,
            style: theme.textTheme.bodyMedium,
            textAlign: TextAlign.center,
          ),
          if (detail != null) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              detail,
              style: theme.textTheme.bodySmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                color: theme.colorScheme.error,
              ),
              textAlign: TextAlign.center,
            ),
          ],
          if (reason == FilePreviewUnavailableReason.notLoaded) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingSmall),
            FilledButton.tonalIcon(
              key: FilePreviewWorkbenchConstants.loadPreviewButtonKey,
              icon: const Icon(Icons.download_rounded, size: 16.0),
              label: const Text(
                FilePreviewWorkbenchConstants.loadPreviewButtonLabel,
              ),
              onPressed: () =>
                  ref.read(projectProvider.notifier).loadFileContent(item.path),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildLineNumberedCodePreview(
    ThemeData theme,
    ProjectFileItem item,
    String content,
  ) {
    final allComments = ref.watch(
      composerProvider.select((state) => state.lineComments),
    );
    final Map<int, List<String>> lineCommentsByLine = <int, List<String>>{};
    for (final c in allComments) {
      if (LineReviewComment.matchesFilePath(c.filePath, item.path, item.name)) {
        lineCommentsByLine.putIfAbsent(c.lineNumber, () => <String>[]).add(
              c.comment,
            );
      }
    }
    return SingleChildScrollView(
      key: FilePreviewWorkbenchConstants.highlightedCodeKey,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          if (item.contentTruncated)
            Padding(
              padding: const EdgeInsets.only(
                bottom: LayoutConstants.spacingSmall,
              ),
              child: Text(
                FilePreviewWorkbenchConstants.truncatedNoticeText,
                key: FilePreviewWorkbenchConstants.truncatedNoticeKey,
                style: theme.textTheme.labelSmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ),
          FlmHighlightedCodeView(
            filenameOrLang: item.name,
            sourceLabel: item.path,
            code: content.trimRight(),
            showHeader: true,
            embeddedInWorkbench: true,
            maxLinesBeforeCollapse: 100000,
            wordWrap: _wordWrap,
            onWordWrapChanged: (bool next) =>
                _updateWorkbenchState(() => _wordWrap = next),
            lineCommentsByLine: lineCommentsByLine,
            onLineCommentSubmit: (int lineNumber, String commentText) {
              final List<String> rawLines = content.split('\n');
              final String lineSnippet =
                  (lineNumber >= 1 && lineNumber <= rawLines.length)
                      ? rawLines[lineNumber - 1]
                      : '';
              ref.read(composerProvider.notifier).addLineComment(
                    LineReviewComment(
                      id: 'file_comment_${DateTime.now().microsecondsSinceEpoch}',
                      filePath: item.path,
                      lineNumber: lineNumber,
                      lineContent: lineSnippet,
                      comment: commentText,
                      fullFileSource: content,
                    ),
                  );
            },
            onLineCommentTap: (int lineNumber) {
              FileLineCommentSheet.show(
                context,
                item: item,
                initialLineNumber: lineNumber,
              );
            },
          ),
        ],
      ),
    );
  }
}

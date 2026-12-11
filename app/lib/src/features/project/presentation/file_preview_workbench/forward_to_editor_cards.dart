import 'package:flutter/material.dart';

import '../../../../core/constants/forward_and_review_comment_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../models/project_workspace.dart';
import 'forward_to_editor_models.dart';

/// Card for OS-native ContentProvider export and clipboard file source copying.
class NativeShareCard extends StatelessWidget {
  final ProjectFileItem item;
  final String? materializedPath;
  final bool isMobileViewport;
  final VoidCallback onShare;
  final VoidCallback onCopy;

  const NativeShareCard({
    super.key,
    required this.item,
    required this.materializedPath,
    required this.isMobileViewport,
    required this.onShare,
    required this.onCopy,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Card(
      margin: const EdgeInsets.only(bottom: LayoutConstants.spacingFine),
      color: theme.colorScheme.surfaceContainer,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        side: BorderSide(
          color: theme.colorScheme.outlineVariant.withValues(alpha: 0.5),
        ),
      ),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Row(
              children: <Widget>[
                const Icon(
                  Icons.share_rounded,
                  size: ForwardAndReviewCommentConstants.headerIconSize,
                  color: Color(
                    ForwardAndReviewCommentConstants.shareIconColorValue,
                  ),
                ),
                const SizedBox(
                  width: ForwardAndReviewCommentConstants.buttonGap,
                ),
                Expanded(
                  child: Text(
                    isMobileViewport
                        ? ForwardAndReviewCommentConstants.mobileShareTitle(
                            item.name,
                          )
                        : ForwardAndReviewCommentConstants.desktopShareTitle,
                    style: theme.textTheme.bodyMedium?.copyWith(
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: 4.0),
            Text(
              isMobileViewport
                  ? ForwardAndReviewCommentConstants.mobilePathLabel(item.path)
                  : ForwardAndReviewCommentConstants.desktopPathLabel(
                      materializedPath ?? item.path,
                    ),
              style: theme.textTheme.bodySmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: ForwardAndReviewCommentConstants.pathFontSize,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: 8.0),
            _buildButtonsWrap(),
          ],
        ),
      ),
    );
  }

  Widget _buildButtonsWrap() {
    return Wrap(
      spacing: 8.0,
      runSpacing: 6.0,
      children: <Widget>[
        FilledButton.tonalIcon(
          key: const Key(
            ForwardAndReviewCommentConstants
                .forwardShareContentProviderButtonKey,
          ),
          style: FilledButton.styleFrom(
            minimumSize: const Size(0, 36.0),
            padding: const EdgeInsets.symmetric(horizontal: 12.0),
          ),
          icon: const Icon(
            Icons.ios_share_rounded,
            size: ForwardAndReviewCommentConstants.actionIconSize,
          ),
          label: Text(
            isMobileViewport
                ? ForwardAndReviewCommentConstants.mobileShareButtonLabel
                : ForwardAndReviewCommentConstants.desktopShareButtonLabel,
          ),
          onPressed: onShare,
        ),
        OutlinedButton.icon(
          key: const Key(
            ForwardAndReviewCommentConstants.forwardCopyFileSourceButtonKey,
          ),
          style: OutlinedButton.styleFrom(
            minimumSize: const Size(0, 36.0),
            padding: const EdgeInsets.symmetric(horizontal: 12.0),
          ),
          icon: const Icon(
            Icons.copy_all_rounded,
            size: ForwardAndReviewCommentConstants.actionIconSize,
          ),
          label: const Text(
            ForwardAndReviewCommentConstants.copyFileContentButtonLabel,
          ),
          onPressed: onCopy,
        ),
      ],
    );
  }
}

/// Target card representing a specific external editor (VS Code, Zed, Cursor, Default App).
class EditorTargetCard extends StatelessWidget {
  final ExternalEditorTarget target;
  final ProjectWorkspace root;
  final ProjectFileItem item;
  final void Function(ExternalEditorTarget target, Uri uri) onLaunch;
  final void Function(ExternalEditorTarget target, Uri uri) onCopy;

  const EditorTargetCard({
    super.key,
    required this.target,
    required this.root,
    required this.item,
    required this.onLaunch,
    required this.onCopy,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final uri = target.buildUri(root.rootPath, item.path);
    final Color iconColor = switch (target) {
      ExternalEditorTarget.vscode => const Color(
          ForwardAndReviewCommentConstants.vscodeColorValue,
        ),
      ExternalEditorTarget.cursor => const Color(
          ForwardAndReviewCommentConstants.cursorColorValue,
        ),
      ExternalEditorTarget.zed => const Color(
          ForwardAndReviewCommentConstants.zedColorValue,
        ),
      ExternalEditorTarget.systemDefault => const Color(
          ForwardAndReviewCommentConstants.systemDefaultColorValue,
        ),
    };

    return Card(
      margin: const EdgeInsets.only(bottom: LayoutConstants.spacingFine),
      child: ListTile(
        dense: true,
        leading: Icon(target.icon, color: iconColor),
        title: Text(
          target.name,
          style: theme.textTheme.bodyMedium?.copyWith(
            fontWeight: FontWeight.w600,
          ),
        ),
        subtitle: Text(
          uri.toString(),
          style: theme.textTheme.bodySmall?.copyWith(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontSize: ForwardAndReviewCommentConstants.pathFontSize,
          ),
        ),
        trailing: Wrap(
          spacing: LayoutConstants.spacingTiny,
          children: <Widget>[
            Tooltip(
              message: ForwardAndReviewCommentConstants.openInTargetTooltip(
                target.name,
              ),
              child: OutlinedButton.icon(
                key: Key(
                  ForwardAndReviewCommentConstants.forwardOpenTargetButtonKey(
                    target.name,
                  ),
                ),
                icon: const Icon(
                  Icons.open_in_new_rounded,
                  size: ForwardAndReviewCommentConstants.targetIconSize,
                ),
                label: const Text(
                  ForwardAndReviewCommentConstants.openButtonLabel,
                ),
                style: OutlinedButton.styleFrom(
                  backgroundColor: theme.colorScheme.surfaceContainerHigh,
                  foregroundColor: theme.colorScheme.onSurface,
                  side: BorderSide(
                    color:
                        theme.colorScheme.outlineVariant.withValues(alpha: 0.6),
                  ),
                ),
                onPressed: () => onLaunch(target, uri),
              ),
            ),
            IconButton(
              key: Key(
                ForwardAndReviewCommentConstants.forwardCopyTargetButtonKey(
                  target.name,
                ),
              ),
              tooltip: ForwardAndReviewCommentConstants.copyUriTooltip,
              icon: const Icon(
                Icons.copy_rounded,
                size: ForwardAndReviewCommentConstants.copyIconSize,
              ),
              onPressed: () => onCopy(target, uri),
            ),
          ],
        ),
      ),
    );
  }
}

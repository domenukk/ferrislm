import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/markdown/flm_inline_code_span_chip.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../project/presentation/workspace_browser.dart';
import 'resource_navigation_controller.dart';
import 'wire_resource_link.dart';

export '../../studio/models/studio_tab.dart';
export '../../terminal/terminal_pane.dart' show UserTerminalPane;
export 'chat_transcript_resource_view.dart';
export 'resource_navigation_controller.dart';
export 'source_diff_viewer.dart';
export 'studio_drawer_pane.dart';
export 'terminal_execution_card.dart';
export 'wire_resource_link.dart';

/// Interactive pill widget for a [WireResourceLink] (`L94.C.1`).
class ResourcePill extends StatelessWidget {
  final WireResourceLink link;
  final ResourceNavigationController? navigationController;
  final ValueChanged<WireResourceLink>? onTap;
  final ValueChanged<String>? onCopyPath;
  final ValueChanged<String>? onAttachFileToComposer;
  final ValueChanged<String>? onOpenInExternalEditor;

  const ResourcePill({
    super.key,
    required this.link,
    this.navigationController,
    this.onTap,
    this.onCopyPath,
    this.onAttachFileToComposer,
    this.onOpenInExternalEditor,
  });

  void _handleTap(BuildContext context) {
    onTap?.call(link);
    navigationController?.navigate(link);
    if (onTap == null &&
        navigationController == null &&
        (link.kind == ResourceLinkKind.file ||
            link.kind == ResourceLinkKind.symbol)) {
      final String path = link.effectivePath;
      if (FlmInlineCodeSpanChip.isDirectoryPath(path)) {
        openWorkspaceDirectoryInWorkbench(context, path);
      } else {
        openWorkspaceFileInWorkbench(context, path);
      }
    }
  }

  static OnboardingSvgGlyph _resolveGlyph(WireResourceLink link) {
    return switch (link.kind) {
      ResourceLinkKind.file => () {
          final String lower = link.rawPath.toLowerCase();
          if (lower.endsWith('/')) {
            return OnboardingSvgGlyph.localFolder;
          }
          if (FlmInlineCodeSpanChip.scriptFileExtensions.any(lower.endsWith)) {
            return OnboardingSvgGlyph.terminal;
          }
          return OnboardingSvgGlyph.fileNote;
        }(),
      ResourceLinkKind.symbol => OnboardingSvgGlyph.codeBrackets,
      ResourceLinkKind.terminalBlock ||
      ResourceLinkKind.pythonExecution =>
        OnboardingSvgGlyph.terminal,
      ResourceLinkKind.toolCall => OnboardingSvgGlyph.slidersTune,
      ResourceLinkKind.web => OnboardingSvgGlyph.globe,
      ResourceLinkKind.artifact => OnboardingSvgGlyph.splitDisplay,
    };
  }

  Future<void> _showContextMenu(
      BuildContext context, Offset globalPosition) async {
    final RenderBox overlay =
        Overlay.of(context).context.findRenderObject()! as RenderBox;
    final ResourcePillMenuAction? selected =
        await showMenu<ResourcePillMenuAction>(
      context: context,
      position: RelativeRect.fromRect(
        Rect.fromLTWH(globalPosition.dx, globalPosition.dy, 1, 1),
        Offset.zero & overlay.size,
      ),
      items: <PopupMenuEntry<ResourcePillMenuAction>>[
        for (final ResourcePillMenuAction action
            in ResourcePillMenuAction.values)
          if (action != ResourcePillMenuAction.openInExternalEditor ||
              onOpenInExternalEditor != null)
            PopupMenuItem<ResourcePillMenuAction>(
              key: Key(
                  '${ToolActionConstants.resourcePillMenuPrefix}${action.name}'),
              value: action,
              child: Text(action.label),
            ),
      ],
    );

    if (selected == null) {
      return;
    }
    final String targetPath = link.effectivePath;
    switch (selected) {
      case ResourcePillMenuAction.copyPath:
        await Clipboard.setData(ClipboardData(text: targetPath));
        onCopyPath?.call(targetPath);
        navigationController?.recordCopiedPath(targetPath);
      case ResourcePillMenuAction.attachFileToComposer:
        final String token = '@$targetPath';
        onAttachFileToComposer?.call(token);
        navigationController?.recordAttachedComposerToken(token);
      case ResourcePillMenuAction.openInExternalEditor:
        onOpenInExternalEditor?.call(targetPath);
        navigationController?.recordOpenedExternalEditor(targetPath);
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String? badge = link.accentBadge;
    final (Color pillBg, Color pillFg) =
        FlmInlineCodeSpanChip.resolveUnifiedFilePillColors(theme);

    final Widget? badgeWidget = badge == null
        ? null
        : Container(
            key: Key('${ToolActionConstants.resourcePillBadgePrefix}$badge'),
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingTiny,
              vertical: LayoutConstants.resizeDividerWidth,
            ),
            decoration: BoxDecoration(
              color: pillFg.withValues(alpha: 0.14),
              borderRadius: BorderRadius.circular(LayoutConstants.radiusTiny),
            ),
            child: Text(
              badge,
              style: theme.textTheme.labelSmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: LayoutConstants.fontSizeBadgeAction,
                fontWeight: FontWeight.w700,
                color: pillFg,
              ),
            ),
          );

    final Widget pillBody = FlmInlineCodeSpanChip.buildUnifiedPathPillBody(
      label: link.condensedPath,
      backgroundColor: pillBg,
      foregroundColor: pillFg,
      glyph: _resolveGlyph(link),
      fallbackIcon: link.iconData,
      trailingBadge: badgeWidget,
    );

    return Draggable<WireResourceLink>(
      data: link,
      feedback: Material(
        color: Colors.transparent,
        child: pillBody,
      ),
      child: GestureDetector(
        key: Key(
            '${ToolActionConstants.resourcePillPrefix}${link.kind.name}_${link.condensedPath}'),
        onTap: () => _handleTap(context),
        onSecondaryTapDown: (TapDownDetails details) {
          _showContextMenu(context, details.globalPosition);
        },
        onLongPressStart: (LongPressStartDetails details) {
          _showContextMenu(context, details.globalPosition);
        },
        child: pillBody,
      ),
    );
  }
}

/// Alias widget for file resource pills (`L94.C.1`).
class FileLinkChip extends ResourcePill {
  const FileLinkChip({
    super.key,
    required super.link,
    super.navigationController,
    super.onTap,
    super.onCopyPath,
    super.onAttachFileToComposer,
    super.onOpenInExternalEditor,
  });
}

part of 'rich_editor_widget.dart';

/// Presentation chrome widgets for [FlmRichCodeEditor]:
/// - [_EditorToolIconButton] (compact borderless tool button with vector glyph)
/// - [_EditorHeaderToolbar] (save status, indent/outdent, comment, format, hints, undo/redo, search, wrap)
/// - [_EditorFindReplaceBar] (find & replace inputs, prev/next match jump, match count, replace all)
/// - [_EditorLineGutter] (tabular line numbers synchronized with text scrolling)
/// - [_EditorFooterBar] (tabular line/col indicator, language badge, save & run action)

/// Editor toolbar actions ordered by interactive editing priority.
///
/// Higher-priority editing actions stay directly clickable on the toolbar;
/// only actions that do not fit comfortably at touch-friendly width overflow
/// into the labeled `⋮` menu.
enum _EditorToolbarAction {
  undo(
    key: RichEditorConstants.undoButtonKey,
    glyph: OnboardingSvgGlyph.undoCurve,
    fallbackIcon: Icons.undo_rounded,
    shortcutBadge: RichEditorConstants.undoShortcutBadge,
  ),
  redo(
    key: RichEditorConstants.redoButtonKey,
    glyph: OnboardingSvgGlyph.redoCurve,
    fallbackIcon: Icons.redo_rounded,
    shortcutBadge: RichEditorConstants.redoShortcutBadge,
  ),
  outdent(
    key: RichEditorConstants.outdentButtonKey,
    glyph: OnboardingSvgGlyph.outdentLines,
    fallbackIcon: Icons.format_indent_decrease_rounded,
    shortcutBadge: RichEditorConstants.outdentShortcutBadge,
  ),
  indent(
    key: RichEditorConstants.insertTabButtonKey,
    glyph: OnboardingSvgGlyph.indentLines,
    fallbackIcon: Icons.format_indent_increase_rounded,
    shortcutBadge: RichEditorConstants.indentShortcutBadge,
  ),
  toggleComment(
    key: RichEditorConstants.toggleCommentButtonKey,
    glyph: OnboardingSvgGlyph.commentSlash,
    fallbackIcon: Icons.notes_rounded,
    shortcutBadge: RichEditorConstants.toggleCommentShortcutBadge,
  ),
  findReplace(
    key: RichEditorConstants.findReplaceToggleKey,
    glyph: OnboardingSvgGlyph.searchLens,
    fallbackIcon: Icons.search_rounded,
    shortcutBadge: RichEditorConstants.findReplaceShortcutBadge,
  ),
  format(
    key: RichEditorConstants.formatButtonKey,
    glyph: OnboardingSvgGlyph.slidersTune,
    fallbackIcon: Icons.auto_fix_high_rounded,
    shortcutBadge: RichEditorConstants.formatShortcutBadge,
  ),
  completions(
    key: RichEditorConstants.completionTriggerButtonKey,
    glyph: OnboardingSvgGlyph.reasoningSpark,
    fallbackIcon: Icons.bolt_rounded,
    shortcutBadge: RichEditorConstants.completionShortcutBadge,
  ),
  wordWrap(
    key: RichEditorConstants.wordWrapToggleKey,
    glyph: OnboardingSvgGlyph.wordWrap,
    fallbackIcon: Icons.wrap_text_rounded,
  );

  final Key key;
  final OnboardingSvgGlyph glyph;
  final IconData fallbackIcon;
  final String? shortcutBadge;

  const _EditorToolbarAction({
    required this.key,
    required this.glyph,
    required this.fallbackIcon,
    this.shortcutBadge,
  });
}

class _EditorToolIconButton extends StatelessWidget {
  final Key buttonKey;
  final OnboardingSvgGlyph glyph;
  final IconData fallbackIcon;
  final String tooltip;
  final VoidCallback? onTap;
  final bool active;
  final double width;
  final double height;
  final double iconSize;

  const _EditorToolIconButton({
    required this.buttonKey,
    required this.glyph,
    required this.fallbackIcon,
    required this.tooltip,
    required this.onTap,
    this.active = false,
    this.width = RichEditorConstants.toolButtonSize,
    this.height = RichEditorConstants.toolButtonSize,
    this.iconSize = RichEditorConstants.toolButtonIconSize,
  });

  @override
  Widget build(BuildContext context) {
    final ColorScheme colors = Theme.of(context).colorScheme;
    final bool enabled = onTap != null;
    final Color iconColor = !enabled
        ? colors.onSurface
            .withValues(alpha: RichEditorConstants.disabledToolIconAlpha)
        : (active ? colors.primary : colors.onSurfaceVariant);

    return IconButton(
      key: buttonKey,
      tooltip: tooltip,
      onPressed: onTap,
      visualDensity: VisualDensity.standard,
      style: IconButton.styleFrom(
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        visualDensity: VisualDensity.standard,
        fixedSize: Size(width, height),
        minimumSize: Size(width, height),
        maximumSize: Size(width, height),
        padding: EdgeInsets.zero,
      ),
      constraints: BoxConstraints.tightFor(
        width: width,
        height: height,
      ),
      padding: EdgeInsets.zero,
      iconSize: iconSize,
      isSelected: active,
      color: iconColor,
      selectedIcon: OnboardingSvgIcon(
        glyph: glyph,
        fallbackIcon: fallbackIcon,
        size: iconSize,
        color: colors.primary,
        isHighlighted: true,
      ),
      icon: OnboardingSvgIcon(
        glyph: glyph,
        fallbackIcon: fallbackIcon,
        size: iconSize,
        color: iconColor,
      ),
    );
  }
}

class _EditorHeaderToolbar extends StatelessWidget {
  final bool isDirty;
  final String deltaLabel;
  final int latestVersion;
  final Color toolbarBg;
  final CodeLanguageProfile profile;
  final bool wordWrap;
  final bool showFindReplace;
  final bool showCompletions;
  final VoidCallback onIndent;
  final VoidCallback onOutdent;
  final VoidCallback onToggleComment;
  final VoidCallback onFormat;
  final VoidCallback onTriggerCompletions;
  final VoidCallback onUndo;
  final VoidCallback onRedo;
  final VoidCallback onToggleFindReplace;
  final ValueChanged<bool> onWordWrapChanged;

  const _EditorHeaderToolbar({
    required this.isDirty,
    required this.deltaLabel,
    required this.latestVersion,
    required this.toolbarBg,
    required this.profile,
    required this.wordWrap,
    required this.showFindReplace,
    required this.showCompletions,
    required this.onIndent,
    required this.onOutdent,
    required this.onToggleComment,
    required this.onFormat,
    required this.onTriggerCompletions,
    required this.onUndo,
    required this.onRedo,
    required this.onToggleFindReplace,
    required this.onWordWrapChanged,
  });

  String _menuLabelForAction(_EditorToolbarAction action) => switch (action) {
        _EditorToolbarAction.undo => RichEditorConstants.undoMenuLabel,
        _EditorToolbarAction.redo => RichEditorConstants.redoMenuLabel,
        _EditorToolbarAction.outdent => RichEditorConstants.outdentMenuLabel,
        _EditorToolbarAction.indent => RichEditorConstants.indentMenuLabel,
        _EditorToolbarAction.toggleComment =>
          RichEditorConstants.toggleCommentMenuLabel(profile.lineCommentPrefix),
        _EditorToolbarAction.findReplace =>
          RichEditorConstants.findReplaceMenuLabel,
        _EditorToolbarAction.format => RichEditorConstants.formatMenuLabel,
        _EditorToolbarAction.completions =>
          RichEditorConstants.completionMenuLabel,
        _EditorToolbarAction.wordWrap => RichEditorConstants.wordWrapMenuLabel,
      };

  String _tooltipForAction(_EditorToolbarAction action) => switch (action) {
        _EditorToolbarAction.undo => RichEditorConstants.undoTooltip,
        _EditorToolbarAction.redo => RichEditorConstants.redoTooltip,
        _EditorToolbarAction.outdent => RichEditorConstants.outdentTooltip,
        _EditorToolbarAction.indent => RichEditorConstants.indentTooltip,
        _EditorToolbarAction.toggleComment =>
          RichEditorConstants.toggleCommentTooltip(profile.lineCommentPrefix),
        _EditorToolbarAction.findReplace =>
          RichEditorConstants.findReplaceTooltip,
        _EditorToolbarAction.format => RichEditorConstants.formatTooltip,
        _EditorToolbarAction.completions =>
          RichEditorConstants.completionTooltip,
        _EditorToolbarAction.wordWrap => wordWrap
            ? RichEditorConstants.wordWrapOnTooltip
            : RichEditorConstants.wordWrapOffTooltip,
      };

  bool _isActionActive(_EditorToolbarAction action) => switch (action) {
        _EditorToolbarAction.findReplace => showFindReplace,
        _EditorToolbarAction.completions => showCompletions,
        _EditorToolbarAction.wordWrap => wordWrap,
        _EditorToolbarAction.undo ||
        _EditorToolbarAction.redo ||
        _EditorToolbarAction.outdent ||
        _EditorToolbarAction.indent ||
        _EditorToolbarAction.toggleComment ||
        _EditorToolbarAction.format =>
          false,
      };

  void _handleAction(_EditorToolbarAction action) {
    switch (action) {
      case _EditorToolbarAction.undo:
        onUndo();
      case _EditorToolbarAction.redo:
        onRedo();
      case _EditorToolbarAction.outdent:
        onOutdent();
      case _EditorToolbarAction.indent:
        onIndent();
      case _EditorToolbarAction.toggleComment:
        onToggleComment();
      case _EditorToolbarAction.findReplace:
        onToggleFindReplace();
      case _EditorToolbarAction.format:
        onFormat();
      case _EditorToolbarAction.completions:
        onTriggerCompletions();
      case _EditorToolbarAction.wordWrap:
        onWordWrapChanged(!wordWrap);
    }
  }

  Widget _buildDirectActionButton(
    _EditorToolbarAction action, {
    required double width,
    required double height,
    required double iconSize,
  }) =>
      _EditorToolIconButton(
        buttonKey: action.key,
        glyph: action.glyph,
        fallbackIcon: action.fallbackIcon,
        tooltip: _tooltipForAction(action),
        active: _isActionActive(action),
        width: width,
        height: height,
        iconSize: iconSize,
        onTap: () => _handleAction(action),
      );

  Widget _buildMoreToolsMenu(
    ThemeData theme, {
    required List<_EditorToolbarAction> overflowActions,
    required double buttonWidth,
    required double buttonHeight,
    required double iconSize,
  }) {
    final ColorScheme colors = theme.colorScheme;
    final bool hasHighlightedOverflow = overflowActions.any(
      (_EditorToolbarAction a) =>
          (a == _EditorToolbarAction.completions && showCompletions) ||
          (a == _EditorToolbarAction.findReplace && showFindReplace),
    );
    final Color restingIconColor =
        hasHighlightedOverflow ? colors.primary : colors.onSurfaceVariant;
    final TextStyle badgeStyle = TextStyle(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      fontSize: RichEditorConstants.moreToolsMenuBadgeFontSize,
      fontFeatures: const <FontFeature>[
        FontFeature.tabularFigures(),
      ],
      color: colors.onSurfaceVariant.withValues(
        alpha: RichEditorConstants.menuShortcutBadgeAlpha,
      ),
    );

    return SizedBox(
      width: buttonWidth,
      height: buttonHeight,
      child: PopupMenuButton<_EditorToolbarAction>(
        key: RichEditorConstants.moreToolsMenuKey,
        tooltip: RichEditorConstants.moreToolsTooltip,
        padding: EdgeInsets.zero,
        iconSize: iconSize,
        color: colors.surfaceContainerHigh,
        elevation: RichEditorConstants.moreToolsMenuElevation,
        offset: const Offset(0.0, RichEditorConstants.editorToolbarHeight),
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        ),
        constraints: const BoxConstraints(
          minWidth: RichEditorConstants.moreToolsMenuMinWidth,
        ),
        style: IconButton.styleFrom(
          tapTargetSize: MaterialTapTargetSize.shrinkWrap,
          visualDensity: VisualDensity.standard,
          fixedSize: Size(buttonWidth, buttonHeight),
          minimumSize: Size(buttonWidth, buttonHeight),
          maximumSize: Size(buttonWidth, buttonHeight),
          padding: EdgeInsets.zero,
        ),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.moreVertical,
          fallbackIcon: Icons.more_horiz_rounded,
          size: iconSize,
          color: restingIconColor,
          isHighlighted: hasHighlightedOverflow,
        ),
        onSelected: _handleAction,
        itemBuilder: (BuildContext context) =>
            <PopupMenuEntry<_EditorToolbarAction>>[
          for (final _EditorToolbarAction action in overflowActions)
            PopupMenuItem<_EditorToolbarAction>(
              key: action.key,
              value: action,
              height: RichEditorConstants.moreToolsMenuItemHeight,
              child: _buildMoreMenuItemContent(
                theme,
                action: action,
                badgeStyle: badgeStyle,
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildMoreMenuItemContent(
    ThemeData theme, {
    required _EditorToolbarAction action,
    required TextStyle badgeStyle,
  }) {
    final ColorScheme colors = theme.colorScheme;
    final bool isActiveToggle =
        (action == _EditorToolbarAction.completions && showCompletions) ||
            (action == _EditorToolbarAction.findReplace && showFindReplace);

    return Row(
      children: <Widget>[
        OnboardingSvgIcon(
          glyph: action.glyph,
          fallbackIcon: action.fallbackIcon,
          size: RichEditorConstants.moreToolsMenuIconSize,
          color: isActiveToggle ? colors.primary : colors.onSurfaceVariant,
          isHighlighted: isActiveToggle,
        ),
        const SizedBox(width: LayoutConstants.spacingCompact),
        Expanded(
          child: Text(
            _menuLabelForAction(action),
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.bodyMedium?.copyWith(
              fontSize: RichEditorConstants.moreToolsMenuLabelFontSize,
              color: colors.onSurface,
            ),
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingMedium),
        if (action == _EditorToolbarAction.wordWrap)
          Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Text(
                wordWrap
                    ? RichEditorConstants.wordWrapOnBadge
                    : RichEditorConstants.wordWrapOffBadge,
                style: badgeStyle.copyWith(
                  color: wordWrap ? colors.primary : colors.onSurfaceVariant,
                  fontWeight: wordWrap ? FontWeight.w600 : FontWeight.w400,
                ),
              ),
              if (wordWrap) ...<Widget>[
                const SizedBox(width: LayoutConstants.spacingTiny),
                OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.readyCheck,
                  fallbackIcon: Icons.check_rounded,
                  size: RichEditorConstants.moreToolsMenuCheckIconSize,
                  color: colors.primary,
                  isHighlighted: true,
                ),
              ],
            ],
          )
        else if (action.shortcutBadge != null)
          Text(action.shortcutBadge!, style: badgeStyle),
      ],
    );
  }

  List<Widget> _buildResponsiveActions(
    ThemeData theme, {
    required double toolbarWidth,
    required bool isTouchPlatform,
  }) {
    final bool isWideDesktop = !isTouchPlatform &&
        toolbarWidth >= RichEditorConstants.compactEditorToolbarBreakpoint;
    final bool useCompactTouchSlot = !isWideDesktop &&
        toolbarWidth < RichEditorConstants.touchCompactToolWidthBreakpoint;
    final double buttonWidth = isWideDesktop
        ? RichEditorConstants.toolButtonSize
        : (useCompactTouchSlot
            ? RichEditorConstants.touchCompactToolButtonWidth
            : RichEditorConstants.touchToolButtonWidth);
    final double buttonHeight = isWideDesktop
        ? RichEditorConstants.toolButtonSize
        : RichEditorConstants.touchToolButtonHeight;
    final double iconSize = isWideDesktop
        ? RichEditorConstants.toolButtonIconSize
        : RichEditorConstants.touchToolButtonIconSize;
    final double gap = isWideDesktop
        ? RichEditorConstants.toolButtonGap
        : (useCompactTouchSlot
            ? RichEditorConstants.touchCompactToolButtonGap
            : RichEditorConstants.touchToolButtonGap);

    const List<_EditorToolbarAction> allActions = _EditorToolbarAction.values;
    final double availableWidth = (toolbarWidth -
            RichEditorConstants.toolbarHorizontalPadding -
            RichEditorConstants.toolbarMinStatusWidth -
            LayoutConstants.spacingTiny)
        .clamp(0.0, double.infinity);
    final double widthForAll =
        allActions.length * buttonWidth + (allActions.length - 1) * gap;
    final int directCount;
    if (widthForAll <= availableWidth) {
      directCount = allActions.length;
    } else {
      final int totalSlots =
          ((availableWidth + gap) / (buttonWidth + gap)).floor();
      directCount = (totalSlots - 1).clamp(1, allActions.length - 1);
    }

    final List<_EditorToolbarAction> directActions =
        allActions.sublist(0, directCount);
    final List<_EditorToolbarAction> overflowActions =
        allActions.sublist(directCount);

    final List<Widget> children = <Widget>[];
    for (int i = 0; i < directActions.length; i++) {
      if (i > 0) {
        children.add(SizedBox(width: gap));
      }
      children.add(
        _buildDirectActionButton(
          directActions[i],
          width: buttonWidth,
          height: buttonHeight,
          iconSize: iconSize,
        ),
      );
    }
    if (overflowActions.isNotEmpty) {
      if (children.isNotEmpty) {
        children.add(SizedBox(width: gap));
      }
      children.add(
        _buildMoreToolsMenu(
          theme,
          overflowActions: overflowActions,
          buttonWidth: buttonWidth,
          buttonHeight: buttonHeight,
          iconSize: iconSize,
        ),
      );
    }
    return children;
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isTouchPlatform = theme.platform == TargetPlatform.android ||
        theme.platform == TargetPlatform.iOS;
    final String statusTooltip = isDirty
        ? RichEditorConstants.unsavedLabel(deltaLabel)
        : RichEditorConstants.savedLabel(latestVersion);
    final String compactStatus = isDirty
        ? RichEditorConstants.compactUnsavedLabel(deltaLabel)
        : RichEditorConstants.compactSavedLabel(latestVersion);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final double toolbarWidth = constraints.maxWidth.isFinite
            ? constraints.maxWidth
            : RichEditorConstants.compactEditorToolbarBreakpoint;
        final bool isWideDesktop = !isTouchPlatform &&
            toolbarWidth >= RichEditorConstants.compactEditorToolbarBreakpoint;

        return Container(
          key: RichEditorConstants.toolbarKey,
          height: RichEditorConstants.editorToolbarHeight,
          padding: EdgeInsets.only(
            left: LayoutConstants.spacingSmall,
            right: isWideDesktop
                ? LayoutConstants.spacingSmall
                : LayoutConstants.spacingTiny,
          ),
          decoration: BoxDecoration(
            color: toolbarBg,
            borderRadius: const BorderRadius.vertical(
              top: Radius.circular(LayoutConstants.radiusMedium),
            ),
          ),
          child: Row(
            children: <Widget>[
              Expanded(
                child: Tooltip(
                  message: statusTooltip,
                  child: Text(
                    compactStatus,
                    key: RichEditorConstants.dirtyStatusBadgeKey,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      fontSize: RichEditorConstants.statusFontSize,
                      fontWeight: FontWeight.w600,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                      color: isDirty
                          ? RichEditorConstants.unsavedColor
                          : (theme.brightness == Brightness.dark
                              ? RichEditorConstants.savedColor
                              : RichEditorConstants.lightSavedColor),
                    ),
                  ),
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingTiny),
              Flexible(
                flex: 0,
                child: SingleChildScrollView(
                  scrollDirection: Axis.horizontal,
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: _buildResponsiveActions(
                      theme,
                      toolbarWidth: toolbarWidth,
                      isTouchPlatform: isTouchPlatform,
                    ),
                  ),
                ),
              ),
            ],
          ),
        );
      },
    );
  }
}

class _EditorFindReplaceBar extends StatelessWidget {
  final TextEditingController findController;
  final TextEditingController replaceController;
  final int matchCount;
  final int? activeMatchOneBased;
  final VoidCallback? onPrevMatch;
  final VoidCallback? onNextMatch;
  final VoidCallback? onReplaceAll;

  const _EditorFindReplaceBar({
    required this.findController,
    required this.replaceController,
    required this.matchCount,
    required this.activeMatchOneBased,
    required this.onPrevMatch,
    required this.onNextMatch,
    required this.onReplaceAll,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    final InputDecoration fieldDecorationBase = InputDecoration(
      isDense: true,
      filled: true,
      fillColor: colors.surfaceContainerLow,
      border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        borderSide: BorderSide.none,
      ),
      contentPadding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: 5.0,
      ),
    );

    return Container(
      key: RichEditorConstants.findReplaceBarKey,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingFine,
      ),
      color: colors.surfaceContainerHighest,
      child: Wrap(
        spacing: LayoutConstants.spacingFine,
        runSpacing: LayoutConstants.spacingFine,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: <Widget>[
          SizedBox(
            width: RichEditorConstants.findInputWidth,
            height: RichEditorConstants.findInputHeight,
            child: TextField(
              key: RichEditorConstants.findInputKey,
              controller: findController,
              style: const TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: 11.5,
              ),
              decoration: fieldDecorationBase.copyWith(
                hintText: RichEditorConstants.findHint,
              ),
            ),
          ),
          SizedBox(
            width: RichEditorConstants.findInputWidth,
            height: RichEditorConstants.findInputHeight,
            child: TextField(
              key: RichEditorConstants.replaceInputKey,
              controller: replaceController,
              style: const TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: 11.5,
              ),
              decoration: fieldDecorationBase.copyWith(
                hintText: RichEditorConstants.replaceHint,
              ),
            ),
          ),
          _EditorToolIconButton(
            buttonKey: RichEditorConstants.findPrevButtonKey,
            glyph: OnboardingSvgGlyph.chevronUp,
            fallbackIcon: Icons.keyboard_arrow_up_rounded,
            tooltip: RichEditorConstants.findPrevTooltip,
            onTap: onPrevMatch,
          ),
          _EditorToolIconButton(
            buttonKey: RichEditorConstants.findNextButtonKey,
            glyph: OnboardingSvgGlyph.chevronDown,
            fallbackIcon: Icons.keyboard_arrow_down_rounded,
            tooltip: RichEditorConstants.findNextTooltip,
            onTap: onNextMatch,
          ),
          Text(
            RichEditorConstants.matchCountLabel(
              matchCount,
              activeOneBased: activeMatchOneBased,
            ),
            key: RichEditorConstants.findMatchCountKey,
            style: theme.textTheme.labelSmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: RichEditorConstants.statusFontSize,
              fontFeatures: const <FontFeature>[
                FontFeature.tabularFigures(),
              ],
            ),
          ),
          FilledButton.tonal(
            key: RichEditorConstants.replaceAllButtonKey,
            style: FilledButton.styleFrom(
              visualDensity: VisualDensity.compact,
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingSmall,
                vertical: LayoutConstants.spacingTiny,
              ),
            ),
            onPressed: onReplaceAll,
            child: const Text(
              RichEditorConstants.replaceAllLabel,
              style: TextStyle(fontSize: 11.0),
            ),
          ),
        ],
      ),
    );
  }
}

class _EditorLineGutter extends StatelessWidget {
  final ScrollController scrollController;
  final int lineCount;
  final double gutterWidth;
  final int activeLine;
  final bool isDark;

  const _EditorLineGutter({
    required this.scrollController,
    required this.lineCount,
    required this.gutterWidth,
    required this.activeLine,
    required this.isDark,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      key: RichEditorConstants.lineNumberGutterKey,
      width: gutterWidth,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingFine,
        vertical: RichEditorConstants.editorCanvasVerticalPadding,
      ),
      color: Colors.transparent,
      child: Builder(
        builder: (BuildContext context) {
          final double scaledLineHeight = MediaQuery.textScalerOf(context)
                  .scale(RichEditorConstants.editorFontSize) *
              RichEditorConstants.editorLineHeight;
          return ListView.builder(
            controller: scrollController,
            physics: const NeverScrollableScrollPhysics(),
            padding: EdgeInsets.zero,
            itemCount: lineCount,
            itemExtent: scaledLineHeight,
            itemBuilder: (BuildContext context, int i) {
              final bool isActiveLine = (i + 1) == activeLine;
              return Align(
                alignment: Alignment.centerRight,
                child: Text(
                  '${i + 1}',
                  maxLines: 1,
                  style: TextStyle(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: RichEditorConstants.gutterFontSize,
                    height: RichEditorConstants.editorLineHeight,
                    fontWeight:
                        isActiveLine ? FontWeight.w700 : FontWeight.w400,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                    color: isActiveLine
                        ? (isDark
                            ? RichEditorConstants.darkGutterActiveText
                            : ThemeConstants.rustAccentGlow)
                        : (isDark
                            ? RichEditorConstants.darkGutterInactiveText
                            : RichEditorConstants.lightGutterInactiveText),
                  ),
                ),
              );
            },
          );
        },
      ),
    );
  }
}

class _EditorFooterBar extends StatelessWidget {
  final bool effectiveVimMode;
  final String vimBadgeLabel;
  final String effectiveLeaderKey;
  final CodeCursorPosition cursorPos;
  final CodeLanguageProfile profile;
  final String statsLabel;
  final bool isDirty;
  final VoidCallback onRevert;
  final VoidCallback onSave;
  final VoidCallback? onSaveAndRun;

  const _EditorFooterBar({
    required this.effectiveVimMode,
    required this.vimBadgeLabel,
    required this.effectiveLeaderKey,
    required this.cursorPos,
    required this.profile,
    required this.statsLabel,
    required this.isDirty,
    required this.onRevert,
    required this.onSave,
    this.onSaveAndRun,
  });

  static ButtonStyle _compactButtonStyle(
    ThemeData theme, {
    required double horizontalPadding,
  }) =>
      ButtonStyle(
        visualDensity: VisualDensity.standard,
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        minimumSize: const WidgetStatePropertyAll<Size>(
          Size(0, RichEditorConstants.footerButtonHeight),
        ),
        maximumSize: const WidgetStatePropertyAll<Size>(
          Size(double.infinity, RichEditorConstants.footerButtonHeight),
        ),
        padding: WidgetStatePropertyAll<EdgeInsets>(
          EdgeInsets.symmetric(horizontal: horizontalPadding),
        ),
        textStyle: WidgetStatePropertyAll<TextStyle?>(
          theme.textTheme.labelLarge?.copyWith(
            fontSize: RichEditorConstants.footerButtonFontSize,
            fontWeight: FontWeight.w600,
          ),
        ),
      );

  static ButtonStyle _compactIconActionStyle({Color? backgroundColor}) =>
      IconButton.styleFrom(
        visualDensity: VisualDensity.standard,
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        fixedSize: const Size(
          RichEditorConstants.footerCompactButtonExtent,
          RichEditorConstants.footerCompactButtonExtent,
        ),
        minimumSize: const Size(
          RichEditorConstants.footerCompactButtonExtent,
          RichEditorConstants.footerCompactButtonExtent,
        ),
        maximumSize: const Size(
          RichEditorConstants.footerCompactButtonExtent,
          RichEditorConstants.footerCompactButtonExtent,
        ),
        padding: EdgeInsets.zero,
        backgroundColor: backgroundColor,
      );

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return SizedBox(
      height: RichEditorConstants.footerBarHeight,
      child: Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingTiny,
        ),
        child: LayoutBuilder(
          builder: (BuildContext context, BoxConstraints footerConstraints) {
            final bool isCompact = footerConstraints.maxWidth <
                RichEditorConstants.narrowFooterBreakpoint;
            return Row(
              children: <Widget>[
                Expanded(
                  child: SingleChildScrollView(
                    scrollDirection: Axis.horizontal,
                    child: _buildStatusRow(theme, isCompact: isCompact),
                  ),
                ),
                const SizedBox(width: LayoutConstants.spacingFine),
                _buildActionRow(theme, isCompact: isCompact),
              ],
            );
          },
        ),
      ),
    );
  }

  Widget _buildStatusRow(ThemeData theme, {required bool isCompact}) {
    final TextStyle statusStyle = TextStyle(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      fontSize: RichEditorConstants.statusFontSize,
      fontFeatures: const <FontFeature>[
        FontFeature.tabularFigures(),
      ],
      color: theme.colorScheme.onSurfaceVariant,
    );
    final Widget separator = Text(
      RichEditorConstants.compactStatusSeparator,
      style: statusStyle,
    );
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (effectiveVimMode) ...<Widget>[
          Text(
            isCompact
                ? vimBadgeLabel
                : RichEditorConstants.vimBadgeLabel(
                    vimBadgeLabel,
                    effectiveLeaderKey,
                  ),
            key: FlmRichCodeEditor.vimModeBadgeKey,
            maxLines: 1,
            style: statusStyle.copyWith(
              fontWeight: FontWeight.w700,
              color: theme.colorScheme.primary,
            ),
          ),
          separator,
        ],
        Text(
          isCompact ? cursorPos.compactLabel : cursorPos.formattedLabel,
          key: RichEditorConstants.cursorPositionLabelKey,
          maxLines: 1,
          style: statusStyle,
        ),
        separator,
        Text(
          isCompact
              ? profile.compactBadge
              : RichEditorConstants.profileBadgeLabel(
                  profile.displayBadge,
                  profile.indentSpaces,
                ),
          key: RichEditorConstants.languageProfileBadgeKey,
          maxLines: 1,
          style: statusStyle,
        ),
        if (!isCompact) ...<Widget>[
          separator,
          Text(statsLabel, maxLines: 1, style: statusStyle),
        ],
      ],
    );
  }

  Widget _buildActionRow(ThemeData theme, {required bool isCompact}) {
    final double saveHorizontalPadding = isCompact
        ? RichEditorConstants.footerSaveCompactHorizontalPadding
        : RichEditorConstants.footerSaveWideHorizontalPadding;
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (isDirty) ...<Widget>[
          IconButton(
            key: RichEditorConstants.revertButtonKey,
            tooltip: RichEditorConstants.revertLabel,
            style: _compactIconActionStyle(),
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.timelineRewind,
              fallbackIcon: Icons.restore_rounded,
              size: RichEditorConstants.footerActionIconSize,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            onPressed: onRevert,
          ),
          const SizedBox(width: LayoutConstants.spacingTiny),
        ],
        if (onSaveAndRun != null) ...<Widget>[
          if (isCompact)
            IconButton(
              key: RichEditorConstants.saveAndRunButtonKey,
              tooltip: RichEditorConstants.saveAndRunLabel,
              style: _compactIconActionStyle(
                backgroundColor: theme.colorScheme.primary.withValues(
                  alpha: RichEditorConstants.footerTonalAlpha,
                ),
              ),
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.playTriangle,
                fallbackIcon: Icons.play_arrow_rounded,
                size: RichEditorConstants.footerActionIconSize,
                color: theme.colorScheme.primary,
                isHighlighted: true,
              ),
              onPressed: onSaveAndRun,
            )
          else
            FilledButton.tonalIcon(
              key: RichEditorConstants.saveAndRunButtonKey,
              style: _compactButtonStyle(
                theme,
                horizontalPadding:
                    RichEditorConstants.footerSaveCompactHorizontalPadding,
              ).copyWith(
                foregroundColor: WidgetStateProperty.resolveWith<Color?>(
                  (Set<WidgetState> states) {
                    if (states.contains(WidgetState.disabled)) {
                      return theme.colorScheme.onSurface.withValues(
                        alpha: RichEditorConstants.disabledFooterButtonAlpha,
                      );
                    }
                    return theme.colorScheme.primary;
                  },
                ),
              ),
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.playTriangle,
                fallbackIcon: Icons.play_arrow_rounded,
                size: RichEditorConstants.footerActionIconSize,
                color: theme.colorScheme.primary,
              ),
              label: const Text(RichEditorConstants.saveAndRunLabel),
              onPressed: onSaveAndRun,
            ),
          const SizedBox(width: LayoutConstants.spacingTiny),
        ],
        FilledButton(
          key: RichEditorConstants.saveButtonKey,
          style: _compactButtonStyle(
            theme,
            horizontalPadding: saveHorizontalPadding,
          ),
          onPressed: isDirty ? onSave : null,
          child: const Text(RichEditorConstants.saveLabel),
        ),
      ],
    );
  }
}

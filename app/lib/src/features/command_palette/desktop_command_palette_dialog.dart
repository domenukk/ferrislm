import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../core/constants/command_palette_constants.dart';
import '../../core/constants/layout_constants.dart';
import '../../core/constants/string_constants.dart';
import '../../core/constants/theme_constants.dart';
import '../../core/notifications/modal_gate.dart';
import '../../core/utils/platform_utils.dart';
import 'desktop_command_items.dart';

export 'desktop_command_items.dart'
    show DesktopCommandItem, buildDesktopCommandItems;

/// Keyboard-driven Desktop Command Palette (`⌘K` / `Ctrl+K`) uniting workbench tabs,
/// slash commands, model/thinking toggles, layout controls, and conversation search.
class DesktopCommandPaletteDialog extends ConsumerStatefulWidget {
  const DesktopCommandPaletteDialog({super.key});

  static Future<void> show(BuildContext context) {
    return ModalGate.show<void>(
      context: context,
      builder: (ctx) => const DesktopCommandPaletteDialog(),
    );
  }

  @override
  ConsumerState<DesktopCommandPaletteDialog> createState() =>
      _DesktopCommandPaletteDialogState();
}

class _DesktopCommandPaletteDialogState
    extends ConsumerState<DesktopCommandPaletteDialog> {
  static const double _estimatedRowExtent = 56.0;

  final TextEditingController _searchController = TextEditingController();
  final ScrollController _listScrollController = ScrollController();
  final FocusNode _inputFocusNode = FocusNode();
  final FocusNode _keyboardListenerFocusNode = FocusNode();
  String _query = '';
  int _selectedIndex = 0;

  @override
  void initState() {
    super.initState();
    _searchController.addListener(() {
      setState(() {
        _query = _searchController.text.trim().toLowerCase();
        _selectedIndex = 0;
      });
    });
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) {
        _inputFocusNode.requestFocus();
      }
    });
  }

  @override
  void dispose() {
    _searchController.dispose();
    _listScrollController.dispose();
    _inputFocusNode.dispose();
    _keyboardListenerFocusNode.dispose();
    super.dispose();
  }

  void _handleKeyEvent(KeyEvent event, List<DesktopCommandItem> items) {
    if (event is! KeyDownEvent && event is! KeyRepeatEvent) {
      return;
    }
    if (event is KeyDownEvent &&
        event.logicalKey == LogicalKeyboardKey.escape) {
      Navigator.of(context).pop();
      return;
    }
    if (items.isEmpty) {
      return;
    }
    if (event.logicalKey == LogicalKeyboardKey.arrowDown) {
      final int nextIndex = (_selectedIndex + 1) % items.length;
      setState(() {
        _selectedIndex = nextIndex;
      });
      _scrollToSelectedIndex(nextIndex, items.length);
    } else if (event.logicalKey == LogicalKeyboardKey.arrowUp) {
      final int prevIndex = (_selectedIndex - 1 + items.length) % items.length;
      setState(() {
        _selectedIndex = prevIndex;
      });
      _scrollToSelectedIndex(prevIndex, items.length);
    }
  }

  void _scrollToSelectedIndex(int index, int totalCount) {
    if (totalCount <= 1 || !_listScrollController.hasClients) {
      return;
    }
    final ScrollPosition position = _listScrollController.position;
    final double maxExtent = position.maxScrollExtent;
    if (maxExtent <= 0) {
      return;
    }
    if (index <= 0) {
      _listScrollController.jumpTo(0.0);
      return;
    }
    if (index >= totalCount - 1) {
      _listScrollController.jumpTo(maxExtent);
      return;
    }
    final double viewport = position.viewportDimension;
    final double itemTop = index * _estimatedRowExtent;
    final double itemBottom = itemTop + _estimatedRowExtent;
    if (itemBottom > position.pixels + viewport) {
      _listScrollController.jumpTo(
        (itemBottom - viewport).clamp(0.0, maxExtent),
      );
    } else if (itemTop < position.pixels) {
      _listScrollController.jumpTo(itemTop.clamp(0.0, maxExtent));
    }
  }

  List<DesktopCommandItem> _filteredCommands(BuildContext context) {
    final allCommands = buildDesktopCommandItems(context, ref);
    return allCommands.where((cmd) {
      if (_query.isEmpty &&
          (cmd.id == CommandPaletteConstants.slashDiffCommandId ||
              cmd.id == CommandPaletteConstants.slashAgentsCommandId)) {
        return false;
      }
      return cmd.matches(_query);
    }).toList();
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final isDark = theme.brightness == Brightness.dark;
    final filtered = _filteredCommands(context);
    final effectiveIndex =
        filtered.isEmpty ? 0 : _selectedIndex.clamp(0, filtered.length - 1);

    return KeyboardListener(
      focusNode: _keyboardListenerFocusNode,
      onKeyEvent: (ev) => _handleKeyEvent(ev, filtered),
      child: Dialog(
        key: const Key(CommandPaletteConstants.desktopPaletteDialogKey),
        alignment: const Alignment(
          0.0,
          CommandPaletteConstants.dialogAlignmentY,
        ),
        insetPadding: const EdgeInsets.symmetric(
          horizontal: CommandPaletteConstants.dialogHorizontalInset,
          vertical: CommandPaletteConstants.dialogVerticalInset,
        ),
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
        ),
        backgroundColor:
            isDark ? ThemeConstants.darkCardColor : theme.colorScheme.surface,
        elevation: CommandPaletteConstants.dialogElevation,
        clipBehavior: Clip.antiAlias,
        child: ConstrainedBox(
          constraints: const BoxConstraints(
            maxWidth: CommandPaletteConstants.dialogMaxWidth,
            maxHeight: CommandPaletteConstants.dialogMaxHeight,
          ),
          child: LayoutBuilder(
            builder: (context, constraints) {
              final double effectiveWidth =
                  constraints.maxWidth < MediaQuery.sizeOf(context).width
                      ? constraints.maxWidth
                      : MediaQuery.sizeOf(context).width;
              final bool isNarrow =
                  effectiveWidth < CommandPaletteConstants.narrowBreakpoint;
              final bool isUltraNarrow = effectiveWidth <
                  CommandPaletteConstants.ultraNarrowBreakpoint;

              return Column(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  _buildHeaderBar(
                    theme: theme,
                    filtered: filtered,
                    effectiveIndex: effectiveIndex,
                    isNarrow: isNarrow,
                    isUltraNarrow: isUltraNarrow,
                  ),
                  const Divider(height: 1.0),
                  _buildCommandList(
                    theme: theme,
                    filtered: filtered,
                    effectiveIndex: effectiveIndex,
                    isNarrow: isNarrow,
                  ),
                  const Divider(height: 1.0),
                  _buildFooterBar(theme: theme, isNarrow: isNarrow),
                ],
              );
            },
          ),
        ),
      ),
    );
  }

  Widget _buildHeaderBar({
    required ThemeData theme,
    required List<DesktopCommandItem> filtered,
    required int effectiveIndex,
    required bool isNarrow,
    required bool isUltraNarrow,
  }) {
    final String hintText = isUltraNarrow
        ? CommandPaletteConstants.desktopCommandPaletteHintUltraCompact
        : (isNarrow
            ? StudioAndAttachmentStrings.desktopCommandPaletteHintCompact
            : StudioAndAttachmentStrings.desktopCommandPaletteHint);

    return Padding(
      padding: const EdgeInsets.fromLTRB(
        CommandPaletteConstants.headerHorizontalPadding,
        CommandPaletteConstants.headerTopPadding,
        CommandPaletteConstants.headerHorizontalPadding,
        CommandPaletteConstants.headerBottomPadding,
      ),
      child: Row(
        children: <Widget>[
          Icon(
            Icons.terminal_rounded,
            color: theme.colorScheme.onSurfaceVariant,
            size: CommandPaletteConstants.headerIconSize,
          ),
          const SizedBox(width: LayoutConstants.spacingMedium),
          Expanded(
            child: CallbackShortcuts(
              bindings: <ShortcutActivator, VoidCallback>{
                const SingleActivator(LogicalKeyboardKey.escape): () {
                  Navigator.of(context).pop();
                },
              },
              child: TextField(
                key: const Key(
                  CommandPaletteConstants.desktopPaletteSearchFieldKey,
                ),
                controller: _searchController,
                focusNode: _inputFocusNode,
                style: theme.textTheme.bodyLarge,
                decoration: InputDecoration(
                  filled: false,
                  contentPadding: EdgeInsets.zero,
                  hintText: hintText,
                  hintStyle: theme.textTheme.bodyMedium?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant.withValues(
                      alpha: CommandPaletteConstants.hintTextAlpha,
                    ),
                  ),
                  border: InputBorder.none,
                  enabledBorder: InputBorder.none,
                  focusedBorder: InputBorder.none,
                  isDense: true,
                ),
                onSubmitted: (_) {
                  if (filtered.isNotEmpty) {
                    filtered[effectiveIndex].onExecute();
                  }
                },
              ),
            ),
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          InkWell(
            key: const Key(CommandPaletteConstants.desktopPaletteEscButtonKey),
            borderRadius: BorderRadius.circular(
              CommandPaletteConstants.badgeRadius,
            ),
            onTap: () => Navigator.of(context).pop(),
            child: Container(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingExtraSmall,
                vertical: LayoutConstants.spacingMicro,
              ),
              decoration: BoxDecoration(
                color: theme.colorScheme.surfaceContainerHighest,
                borderRadius: BorderRadius.circular(
                  CommandPaletteConstants.badgeRadius,
                ),
              ),
              child: Text(
                CommandPaletteConstants.escLabel,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontSize: CommandPaletteConstants.escFontSize,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildCommandList({
    required ThemeData theme,
    required List<DesktopCommandItem> filtered,
    required int effectiveIndex,
    required bool isNarrow,
  }) {
    if (filtered.isEmpty) {
      return Padding(
        padding: const EdgeInsets.all(CommandPaletteConstants.emptyPadding),
        child: Text(
          StudioAndAttachmentStrings.desktopCommandNoMatches,
          style: theme.textTheme.bodyMedium?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      );
    }

    return Flexible(
      child: ClipRect(
        child: ListView.builder(
          key: const Key(CommandPaletteConstants.desktopPaletteListKey),
          controller: _listScrollController,
          shrinkWrap: true,
          padding: const EdgeInsets.fromLTRB(
            0.0,
            LayoutConstants.spacingExtraSmall,
            0.0,
            LayoutConstants.spacingSmall,
          ),
          itemCount: filtered.length,
          itemBuilder: (context, index) => _buildCommandRow(
            theme: theme,
            item: filtered[index],
            index: index,
            isSelected: index == effectiveIndex,
            isNarrow: isNarrow,
          ),
        ),
      ),
    );
  }

  Widget _buildCommandRow({
    required ThemeData theme,
    required DesktopCommandItem item,
    required int index,
    required bool isSelected,
    required bool isNarrow,
  }) {
    return InkWell(
      key: Key(CommandPaletteConstants.desktopCommandItemKey(item.id)),
      onTap: item.onExecute,
      onHover: (hovering) {
        if (hovering && _selectedIndex != index) {
          setState(() {
            _selectedIndex = index;
          });
        }
      },
      child: Container(
        padding: const EdgeInsets.symmetric(
          horizontal: CommandPaletteConstants.itemHorizontalPadding,
          vertical: CommandPaletteConstants.itemVerticalPadding,
        ),
        color: isSelected
            ? ThemeConstants.primarySeedColor.withValues(
                alpha: CommandPaletteConstants.selectedRowFillAlpha,
              )
            : Colors.transparent,
        child: Row(
          children: <Widget>[
            Icon(
              item.icon,
              size: CommandPaletteConstants.itemIconSize,
              color: isSelected
                  ? ThemeConstants.primarySeedColor
                  : theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(width: LayoutConstants.spacingMedium),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  Row(
                    children: <Widget>[
                      Flexible(
                        child: Text(
                          item.title,
                          style: theme.textTheme.bodyMedium?.copyWith(
                            fontWeight:
                                isSelected ? FontWeight.w700 : FontWeight.w500,
                          ),
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      if (!isNarrow &&
                          item.shouldShowCategoryBadge) ...<Widget>[
                        const SizedBox(width: LayoutConstants.spacingSmall),
                        _buildCategoryBadge(theme: theme, item: item),
                      ],
                      if (item.isDestructive) ...<Widget>[
                        const SizedBox(width: LayoutConstants.spacingSmall),
                        _buildDestructiveBadge(theme: theme),
                      ],
                    ],
                  ),
                  const SizedBox(height: LayoutConstants.spacingMicro),
                  Text(
                    item.subtitle,
                    maxLines: CommandPaletteConstants.itemSubtitleMaxLines,
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontSize: CommandPaletteConstants.itemSubtitleFontSize,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                    overflow: TextOverflow.ellipsis,
                  ),
                ],
              ),
            ),
            if (item.shortcutBadge != null && !isNarrow) ...<Widget>[
              const SizedBox(width: LayoutConstants.spacingSmall),
              _buildShortcutBadge(
                theme: theme,
                shortcutBadge: item.shortcutBadge!,
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildDestructiveBadge({required ThemeData theme}) {
    final Color errorColor = theme.colorScheme.error;
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingExtraSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: errorColor.withValues(
          alpha: CommandPaletteConstants.mobileDestructiveFillAlpha,
        ),
        borderRadius: BorderRadius.circular(
          CommandPaletteConstants.badgeRadius,
        ),
      ),
      child: Text(
        StringConstants.destructivePreview,
        style: theme.textTheme.labelSmall?.copyWith(
          fontSize: CommandPaletteConstants.categoryBadgeFontSize,
          color: errorColor,
        ),
      ),
    );
  }

  Widget _buildCategoryBadge({
    required ThemeData theme,
    required DesktopCommandItem item,
  }) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingExtraSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: CommandPaletteConstants.categoryBadgeFillAlpha,
        ),
        borderRadius: BorderRadius.circular(
          CommandPaletteConstants.badgeRadius,
        ),
      ),
      child: Text(
        item.category,
        style: theme.textTheme.labelSmall?.copyWith(
          fontSize: CommandPaletteConstants.categoryBadgeFontSize,
          color: theme.colorScheme.onSurfaceVariant,
        ),
      ),
    );
  }

  Widget _buildShortcutBadge({
    required ThemeData theme,
    required String shortcutBadge,
  }) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingExtraSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(
          CommandPaletteConstants.badgeRadius,
        ),
      ),
      child: Text(
        shortcutBadge,
        style: theme.textTheme.labelSmall?.copyWith(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontSize: CommandPaletteConstants.shortcutBadgeFontSize,
          fontWeight: FontWeight.w600,
        ),
      ),
    );
  }

  Widget _buildFooterBar({
    required ThemeData theme,
    required bool isNarrow,
  }) {
    final String footerText = isNarrow
        ? StudioAndAttachmentStrings.desktopCommandFooterShortcuts
        : '${StudioAndAttachmentStrings.desktopCommandFooterNavigate} · ${StudioAndAttachmentStrings.desktopCommandFooterExecute} · ${PlatformUtils.formatShortcutRange('1', '6')} ${StudioAndAttachmentStrings.desktopCommandFooterWorkbenchTabs} · ${PlatformUtils.formatShortcut('B')} / ${PlatformUtils.formatShortcut('J')} ${StudioAndAttachmentStrings.desktopCommandFooterToggleSidebars}';

    return Padding(
      padding: const EdgeInsets.symmetric(
        horizontal: CommandPaletteConstants.footerHorizontalPadding,
        vertical: CommandPaletteConstants.footerVerticalPadding,
      ),
      child: Row(
        children: <Widget>[
          Expanded(
            child: Text(
              footerText,
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: CommandPaletteConstants.footerFontSize,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ],
      ),
    );
  }
}

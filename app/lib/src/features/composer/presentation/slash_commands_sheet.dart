import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../models/slash_command.dart';
import 'widgets/attachment_dialog_helpers.dart';

/// Interactive modal bottom sheet providing 1-tap quick access to all available slash commands.
///
/// Designed for touch/mobile as well as desktop, eliminating the need to manually switch
/// keyboards to type `/`.
class SlashCommandsSheet extends StatefulWidget {
  final List<SlashCommand> commands;
  final ValueChanged<SlashCommand> onSelect;

  const SlashCommandsSheet({
    super.key,
    required this.commands,
    required this.onSelect,
  });

  /// Displays the slash commands quick-access sheet.
  static Future<void> show(
    BuildContext context, {
    required List<SlashCommand> commands,
    required ValueChanged<SlashCommand> onSelect,
  }) {
    bool completed = false;
    return ModalGate.show<void>(
      context: context,
      builder: (ctx) => ModalGateDisposeGuard(
        isCompleted: () => completed,
        child: Align(
          alignment: Alignment.bottomCenter,
          child: Material(
            type: MaterialType.transparency,
            child: SlashCommandsSheet(
              commands: commands,
              onSelect: onSelect,
            ),
          ),
        ),
      ),
    ).whenComplete(() {
      completed = true;
    });
  }

  @override
  State<SlashCommandsSheet> createState() => _SlashCommandsSheetState();
}

class _SlashCommandsSheetState extends State<SlashCommandsSheet> {
  late final TextEditingController _searchController;
  late List<String> _categories;
  late List<SlashCommand> _filtered;
  String _selectedCategory = StudioAndAttachmentStrings.categoryAll;
  String _searchQuery = '';

  @override
  void initState() {
    super.initState();
    _searchController = TextEditingController();
    _searchController.addListener(_handleSearchChanged);
    _categories = SlashCommand.extractCategories(widget.commands);
    _filtered = widget.commands;
  }

  @override
  void didUpdateWidget(covariant SlashCommandsSheet oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!identical(oldWidget.commands, widget.commands)) {
      _categories = SlashCommand.extractCategories(widget.commands);
      _recomputeFiltered();
    }
  }

  void _handleSearchChanged() {
    final query = _searchController.text.trim().toLowerCase();
    if (query != _searchQuery) {
      setState(() {
        _searchQuery = query;
        _recomputeFiltered();
      });
    }
  }

  void _recomputeFiltered() {
    if (_selectedCategory == StudioAndAttachmentStrings.categoryAll &&
        _searchQuery.isEmpty) {
      _filtered = widget.commands;
      return;
    }
    final String query =
        _searchQuery.startsWith('/') ? _searchQuery.substring(1) : _searchQuery;
    _filtered = widget.commands.where((cmd) {
      if (_selectedCategory != StudioAndAttachmentStrings.categoryAll &&
          cmd.category != _selectedCategory) {
        return false;
      }
      if (query.isEmpty) {
        return true;
      }
      return cmd.searchBlob.contains(query);
    }).toList(growable: false);
  }

  @override
  void dispose() {
    _searchController.removeListener(_handleSearchChanged);
    _searchController.dispose();
    super.dispose();
  }

  List<Widget> _buildHeaderAndSearch(BuildContext context, ThemeData theme) {
    return <Widget>[
      Center(
        child: Container(
          margin: const EdgeInsets.only(top: 8.0, bottom: 4.0),
          width: 36.0,
          height: 4.0,
          decoration: BoxDecoration(
            color: theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.35),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          ),
        ),
      ),
      Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: 6.0,
        ),
        child: Row(
          children: <Widget>[
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.slashCommand,
              fallbackIcon: Icons.terminal_rounded,
              size: 18.0,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Text(
                    StringConstants.slashCommandsQuickAccessTitle,
                    style: theme.textTheme.titleMedium?.copyWith(
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                  Text(
                    '${widget.commands.length} ${StudioAndAttachmentStrings.slashCommandsSheetSubtitleSuffix}',
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
                ],
              ),
            ),
            IconButton(
              key: const ValueKey<String>('slash_sheet_close_button'),
              icon: const Icon(Icons.close, size: 20.0),
              tooltip: StringConstants.close,
              onPressed: () => Navigator.of(context).pop(),
            ),
          ],
        ),
      ),
      const Divider(height: 1.0),
      _buildSearchField(theme),
    ];
  }

  Widget _buildSearchField(ThemeData theme) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingSmall,
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingTiny,
      ),
      child: TextField(
        key: const ValueKey<String>('slash_sheet_search_field'),
        controller: _searchController,
        autofocus: false,
        style: theme.textTheme.bodyMedium,
        decoration: InputDecoration(
          hintText: StringConstants.searchSlashCommands,
          prefixIcon: const Icon(Icons.search, size: 20.0),
          suffixIcon: _searchController.text.isNotEmpty
              ? IconButton(
                  icon: const Icon(Icons.clear, size: 18.0),
                  onPressed: () => _searchController.clear(),
                )
              : null,
          filled: true,
          fillColor:
              theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.40),
          contentPadding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall,
            vertical: 8.0,
          ),
          border: OutlineInputBorder(
            borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
            borderSide: BorderSide.none,
          ),
        ),
      ),
    );
  }

  static const double _compactCategoryBarBreakpoint = 520.0;
  static const double _desktopSheetMaxWidth = 680.0;
  static const double _subOptionsChevronGap = 4.0;
  static const double _subOptionsChevronSize = 14.0;
  static const double _subOptionsChevronAlpha = 0.62;
  static const double _argHintGap = 6.0;
  static const double _argHintFontSize = 11.0;
  static const double _argHintAlpha = 0.75;

  Widget _buildCategoryFilterBar(
    ThemeData theme,
    List<String> categories,
    bool isCompactBar,
  ) {
    final List<Widget> chips = <Widget>[
      for (int i = 0; i < categories.length; i++)
        ChoiceChip(
          key: ValueKey<String>(
            'slash_category_${categories[i].toLowerCase()}',
          ),
          showCheckmark: false,
          padding: const EdgeInsets.symmetric(
            horizontal: 6.0,
            vertical: 0.0,
          ),
          labelPadding: const EdgeInsets.symmetric(horizontal: 2.0),
          label: Text(
            categories[i],
            style: TextStyle(
              fontSize: 11.0,
              fontWeight: categories[i] == _selectedCategory
                  ? FontWeight.bold
                  : FontWeight.normal,
            ),
          ),
          selected: categories[i] == _selectedCategory,
          selectedColor:
              theme.colorScheme.primaryContainer.withValues(alpha: 0.35),
          side: BorderSide.none,
          visualDensity: const VisualDensity(horizontal: -3, vertical: -3),
          materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
          onSelected: (selected) {
            final String cat = categories[i];
            if (selected && _selectedCategory != cat) {
              setState(() {
                _selectedCategory = cat;
                _recomputeFiltered();
              });
            }
          },
        ),
    ];

    if (isCompactBar) {
      return Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: 4.0,
        ),
        child: SingleChildScrollView(
          scrollDirection: Axis.horizontal,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              for (int i = 0; i < chips.length; i++) ...<Widget>[
                if (i > 0) const SizedBox(width: 6.0),
                chips[i],
              ],
            ],
          ),
        ),
      );
    }

    return Padding(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: 4.0,
      ),
      child: Wrap(
        spacing: 6.0,
        runSpacing: 6.0,
        children: chips,
      ),
    );
  }

  Widget _buildCommandRow(
    BuildContext context,
    ThemeData theme,
    SlashCommand cmd,
    bool isNarrow,
  ) {
    return InkWell(
      key: ValueKey<String>('slash_command_item_${cmd.itemKeyName}'),
      onTap: () {
        Navigator.of(context).pop();
        widget.onSelect(cmd);
      },
      child: Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: 6.0,
        ),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.center,
          children: <Widget>[
            Icon(
              cmd.icon,
              size: 18.0,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(width: LayoutConstants.spacingSmall + 2),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisAlignment: MainAxisAlignment.center,
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  _buildCommandTitleRow(theme, cmd, isNarrow),
                  const SizedBox(height: 2.0),
                  Text(
                    cmd.description,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                      fontSize: 11.5,
                      height: 1.2,
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildCommandTitleRow(
    ThemeData theme,
    SlashCommand cmd,
    bool isNarrow,
  ) {
    final bool hasSubOptions = cmd.hasSubOptions;
    final String displayArgHint = cmd.displayArgHint;
    return Row(
      children: <Widget>[
        Expanded(
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Flexible(
                child: Text(
                  cmd.command,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.bodyMedium?.copyWith(
                    fontWeight: FontWeight.bold,
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    color: theme.colorScheme.onSurface,
                  ),
                ),
              ),
              if (hasSubOptions) ...<Widget>[
                const SizedBox(width: _subOptionsChevronGap),
                Icon(
                  Icons.chevron_right_rounded,
                  key: ValueKey<String>(
                    'slash_sheet_sub_options_${cmd.itemKeyName}',
                  ),
                  size: _subOptionsChevronSize,
                  color: theme.colorScheme.onSurfaceVariant.withValues(
                    alpha: _subOptionsChevronAlpha,
                  ),
                ),
              ] else if (displayArgHint.isNotEmpty) ...<Widget>[
                const SizedBox(width: _argHintGap),
                Flexible(
                  child: Text(
                    displayArgHint,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontSize: _argHintFontSize,
                      color: theme.colorScheme.onSurfaceVariant
                          .withValues(alpha: _argHintAlpha),
                    ),
                  ),
                ),
              ],
            ],
          ),
        ),
        if (_selectedCategory ==
            StudioAndAttachmentStrings.categoryAll) ...<Widget>[
          const SizedBox(width: 6.0),
          ConstrainedBox(
            constraints: BoxConstraints(maxWidth: isNarrow ? 96.0 : 140.0),
            child: Text(
              isNarrow ? cmd.compactCategory : cmd.category,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              textAlign: TextAlign.right,
              style: TextStyle(
                fontSize: 10.0,
                color:
                    theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.75),
              ),
            ),
          ),
        ],
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final isDark = theme.brightness == Brightness.dark;
    final categories = _categories;
    final filtered = _filtered;
    final double screenWidth = MediaQuery.sizeOf(context).width;
    final double screenHeight = MediaQuery.sizeOf(context).height;
    final bool isNarrow = screenWidth < LayoutConstants.phoneBreakpoint;
    final bool isCompactCategoryBar =
        screenWidth < _compactCategoryBarBreakpoint;

    return RepaintBoundary(
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: _desktopSheetMaxWidth),
        child: SizedBox(
          height: screenHeight * 0.75,
          child: DecoratedBox(
            decoration: BoxDecoration(
              color: isDark
                  ? theme.colorScheme.surfaceContainerHigh
                  : theme.colorScheme.surfaceContainerLow,
              borderRadius: const BorderRadius.vertical(
                top: Radius.circular(LayoutConstants.radiusLarge),
              ),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: <Widget>[
                ..._buildHeaderAndSearch(context, theme),
                _buildCategoryFilterBar(
                  theme,
                  categories,
                  isCompactCategoryBar,
                ),
                const SizedBox(height: 2.0),
                const Divider(height: 1.0),
                Expanded(
                  child: filtered.isEmpty
                      ? Center(
                          child: Padding(
                            padding: const EdgeInsets.all(
                              LayoutConstants.spacingLarge,
                            ),
                            child: Text(
                              StringConstants.noSlashCommandsFound,
                              style: theme.textTheme.bodyMedium?.copyWith(
                                color: theme.colorScheme.onSurfaceVariant,
                              ),
                            ),
                          ),
                        )
                      : ListView.builder(
                          key: const ValueKey<String>(
                            'slash_sheet_commands_list',
                          ),
                          padding: const EdgeInsets.symmetric(vertical: 2.0),
                          itemCount: filtered.length,
                          itemBuilder: (context, index) => _buildCommandRow(
                            context,
                            theme,
                            filtered[index],
                            isNarrow,
                          ),
                        ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

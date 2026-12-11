import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../features/model/presentation/widgets/onboarding_svg_icons.dart';
import '../constants/layout_constants.dart';
import '../constants/string_constants.dart';
import '../constants/theme_constants.dart';

/// Universal, strongly-typed search bar used across all screens, panels, workbenches, and sheets.
class UiSearchBar extends StatefulWidget {
  final Key searchFieldKey;
  final Key? clearButtonKey;
  final String hintText;
  final String query;
  final ValueChanged<String> onQueryChanged;
  final int? matchCount;
  final int? totalCount;
  final bool autofocus;
  final bool dense;
  final VoidCallback? onClose;
  final Widget? trailing;

  const UiSearchBar({
    super.key,
    required this.searchFieldKey,
    required this.hintText,
    required this.query,
    required this.onQueryChanged,
    this.clearButtonKey,
    this.matchCount,
    this.totalCount,
    this.autofocus = false,
    this.dense = true,
    this.onClose,
    this.trailing,
  });

  @override
  State<UiSearchBar> createState() => _UiSearchBarState();
}

class _UiSearchBarState extends State<UiSearchBar> {
  static const double _searchIconSize = 18.0;
  static const double _clearIconSize = 16.0;
  static const double _denseFontSize = 12.5;
  static const double _denseHintFontSize = 12.0;
  static const double _hintAlpha = 0.85;
  static const double _fillAlpha = 0.42;
  static const double _countBadgeAlpha = 0.14;
  static const double _countBadgeFontSize = 10.5;
  static const double _clearButtonExtent = 28.0;

  late final TextEditingController _controller;

  @override
  void initState() {
    super.initState();
    _controller = TextEditingController(text: widget.query);
  }

  @override
  void didUpdateWidget(covariant UiSearchBar oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.query != _controller.text) {
      _controller.value = TextEditingValue(
        text: widget.query,
        selection: TextSelection.collapsed(offset: widget.query.length),
      );
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  void _clear() {
    _controller.clear();
    widget.onQueryChanged('');
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final hasQuery = widget.query.trim().isNotEmpty;
    final countText = switch ((widget.matchCount, widget.totalCount)) {
      (final int matched, final int total) => '$matched / $total',
      (final int matched, null) => '$matched',
      _ => null,
    };

    return CallbackShortcuts(
      bindings: <ShortcutActivator, VoidCallback>{
        const SingleActivator(LogicalKeyboardKey.escape): () {
          if (hasQuery) {
            _clear();
          } else {
            widget.onClose?.call();
          }
        },
      },
      child: Row(
        children: <Widget>[
          Expanded(
            child: TextField(
              key: widget.searchFieldKey,
              controller: _controller,
              autofocus: widget.autofocus,
              onChanged: widget.onQueryChanged,
              style: widget.dense
                  ? theme.textTheme.bodySmall
                      ?.copyWith(fontSize: _denseFontSize)
                  : theme.textTheme.bodyMedium,
              decoration: _buildDecoration(theme, hasQuery, countText),
            ),
          ),
          if (widget.trailing != null) ...<Widget>[
            const SizedBox(width: LayoutConstants.spacingSmall),
            widget.trailing!,
          ],
          if (widget.onClose != null) ...<Widget>[
            const SizedBox(width: LayoutConstants.spacingTiny),
            IconButton(
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.chevronUp,
                fallbackIcon: Icons.keyboard_arrow_up_rounded,
                size: _searchIconSize,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              tooltip: StringConstants.close,
              visualDensity: VisualDensity.compact,
              onPressed: widget.onClose,
            ),
          ],
        ],
      ),
    );
  }

  InputDecoration _buildDecoration(
    ThemeData theme,
    bool hasQuery,
    String? countText,
  ) {
    final borderRadius = BorderRadius.circular(LayoutConstants.radiusMedium);
    return InputDecoration(
      isDense: widget.dense,
      hintText: widget.hintText,
      hintStyle: (widget.dense
              ? theme.textTheme.bodySmall
                  ?.copyWith(fontSize: _denseHintFontSize)
              : theme.textTheme.bodyMedium)
          ?.copyWith(
        color: theme.colorScheme.onSurfaceVariant.withValues(alpha: _hintAlpha),
      ),
      prefixIcon: Center(
        widthFactor: 1.0,
        heightFactor: 1.0,
        child: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.searchLens,
          fallbackIcon: Icons.search_rounded,
          size: _searchIconSize,
          color: theme.colorScheme.onSurfaceVariant,
        ),
      ),
      prefixIconConstraints: BoxConstraints(
        minWidth: widget.dense ? 36.0 : 40.0,
        minHeight: widget.dense ? 32.0 : 38.0,
      ),
      suffixIcon: (hasQuery || countText != null)
          ? _buildSuffixIcon(theme, hasQuery, countText)
          : null,
      contentPadding: EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: widget.dense ? 8.0 : 10.0,
      ),
      filled: true,
      fillColor: theme.colorScheme.surfaceContainerHighest.withValues(
        alpha: _fillAlpha,
      ),
      border: OutlineInputBorder(
        borderRadius: borderRadius,
        borderSide: BorderSide.none,
      ),
      enabledBorder: OutlineInputBorder(
        borderRadius: borderRadius,
        borderSide: BorderSide.none,
      ),
      focusedBorder: OutlineInputBorder(
        borderRadius: borderRadius,
        borderSide: BorderSide.none,
      ),
    );
  }

  Widget _buildSuffixIcon(
    ThemeData theme,
    bool hasQuery,
    String? countText,
  ) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (hasQuery && countText != null)
          Container(
            margin: const EdgeInsets.only(right: LayoutConstants.spacingTiny),
            padding: const EdgeInsets.symmetric(
              horizontal: 6.0,
              vertical: 2.0,
            ),
            decoration: BoxDecoration(
              color: ThemeConstants.primarySeedColor
                  .withValues(alpha: _countBadgeAlpha),
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            ),
            child: Text(
              countText,
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: _countBadgeFontSize,
                fontWeight: FontWeight.w700,
                color: ThemeConstants.primarySeedColor,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
            ),
          ),
        if (hasQuery)
          IconButton(
            key: widget.clearButtonKey,
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.cancel,
              fallbackIcon: Icons.close_rounded,
              size: _clearIconSize,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            tooltip: StringConstants.searchClearTooltip,
            padding: EdgeInsets.zero,
            visualDensity: VisualDensity.compact,
            constraints: const BoxConstraints(
              minWidth: _clearButtonExtent,
              minHeight: _clearButtonExtent,
            ),
            onPressed: _clear,
          ),
      ],
    );
  }
}

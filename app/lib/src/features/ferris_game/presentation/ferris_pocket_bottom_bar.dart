import 'dart:math' as math;
import 'package:flutter/material.dart';

import '../../../core/constants/theme_constants.dart';
import 'ferris_pocket_rpg_widgets.dart';

part 'ferris_pocket_dpad.dart';
part 'ferris_pocket_buttons.dart';
part 'ferris_pocket_controller_decks.dart';

/// Strongly-typed command entry for the 2x2 handheld battle / hub command grid.
@immutable
class PocketCommandItem {
  final String label;
  final VoidCallback onTap;
  final Key key;
  final IconData? leadingIcon;
  final String? typeLabel;
  final Color? typeColor;
  final Color? typeTextColor;
  final String? categorySymbol;
  final IconData? categoryIcon;
  final String? powerLabel;
  final String? badgeLabel;
  final Color? badgeBgColor;
  final Color? badgeTextColor;

  const PocketCommandItem({
    required this.label,
    required this.onTap,
    required this.key,
    this.leadingIcon,
    this.typeLabel,
    this.typeColor,
    this.typeTextColor,
    this.categorySymbol,
    this.categoryIcon,
    this.powerLabel,
    this.badgeLabel,
    this.badgeBgColor,
    this.badgeTextColor,
  });

  bool get hasRichMetadata =>
      typeLabel != null || badgeLabel != null || powerLabel != null;
}

/// Authentic 8-Bit Bottom Command Bar:
/// - **Landscape (`width >= 460`)**: Split Row (Left 42% Dialogue Box + Right 58% 2x2 Command Box).
/// - **Portrait (`width < 460`)**: Stacked Full-Width 2-Line 8-Bit Dialogue Box above Full-Width 2x2 Command Box (>= 44px touch targets!).
class PocketLcdBottomCommandBar extends StatelessWidget {
  final String battleLog;
  final String leadFerrisTypeLabel;
  final bool isSuper;
  final List<PocketCommandItem> commands;
  final int cursorIndex;
  final ValueChanged<int> onSelectCursor;
  final VoidCallback? onTapTypeChart;
  final bool showTypeChartButton;
  final bool isInputLocked;

  const PocketLcdBottomCommandBar({
    super.key,
    required this.battleLog,
    required this.leadFerrisTypeLabel,
    required this.isSuper,
    required this.commands,
    required this.cursorIndex,
    required this.onSelectCursor,
    this.onTapTypeChart,
    this.showTypeChartButton = false,
    this.isInputLocked = false,
  });

  static const Color _ink = Color(0xFF101810);
  static const Color _cream = Color(0xFFF8FCEF);
  static const double _shortScreenHeightThreshold = 640.0;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints barConstraints) {
        final bool isCompact = barConstraints.maxWidth < 460.0;
        final double gridWidth = isCompact
            ? (barConstraints.maxWidth - 10.0)
            : (barConstraints.maxWidth * 0.58 - 10.0);
        final double cellWidth = math.max(88.0, (gridWidth - 14.0) * 0.5);
        final int maxChars = commands
            .map((PocketCommandItem c) => c.label.length + 2)
            .fold<int>(10, math.max);
        final double uniformBtnFontSize =
            ((cellWidth - 10.0) / (maxChars * 0.56)).clamp(11.0, 13.5);
        final bool isShortScreen =
            MediaQuery.sizeOf(context).height < _shortScreenHeightThreshold;

        if (commands.isEmpty) {
          return _buildEmptyCommandsBar(
            isShortScreen: isShortScreen,
            isCompact: isCompact,
          );
        }
        if (isCompact) {
          return _buildPortraitLayout(
            isShortScreen: isShortScreen,
            uniformBtnFontSize: uniformBtnFontSize,
          );
        }
        return _buildLandscapeLayout(
          isShortScreen: isShortScreen,
          uniformBtnFontSize: uniformBtnFontSize,
        );
      },
    );
  }

  Widget _buildCmdBtn(int idx, double uniformBtnFontSize) {
    if (idx >= commands.length) {
      return const Expanded(child: SizedBox.shrink());
    }
    final PocketCommandItem item = commands[idx];
    final bool isSelected = (cursorIndex % commands.length) == idx;
    return Expanded(
      child: GestureDetector(
        key: item.key,
        behavior: HitTestBehavior.opaque,
        onTap: () {
          onSelectCursor(idx);
          item.onTap();
        },
        child: Container(
          decoration: BoxDecoration(
            color: isSelected ? const Color(0xFFFEF3C7) : Colors.transparent,
            borderRadius: BorderRadius.circular(2.0),
          ),
          padding: const EdgeInsets.symmetric(
            horizontal: 5.0,
            vertical: 2.0,
          ),
          child: item.hasRichMetadata
              ? _buildRichMoveContent(item, isSelected)
              : Align(
                  alignment: Alignment.centerLeft,
                  child: FittedBox(
                    fit: BoxFit.scaleDown,
                    alignment: Alignment.centerLeft,
                    child: item.leadingIcon != null
                        ? Row(
                            mainAxisSize: MainAxisSize.min,
                            children: <Widget>[
                              Text(
                                '${isSelected ? ">" : " "} ',
                                style: PocketRpgPalette.mono(
                                  size: uniformBtnFontSize,
                                  color: isSelected
                                      ? const Color(0xFFB91C1C)
                                      : _ink,
                                ),
                              ),
                              Icon(
                                item.leadingIcon,
                                size: uniformBtnFontSize,
                                color:
                                    isSelected ? const Color(0xFFB91C1C) : _ink,
                              ),
                              const SizedBox(width: 3.0),
                              Text(
                                item.label,
                                maxLines: 1,
                                softWrap: false,
                                style: PocketRpgPalette.mono(
                                  size: uniformBtnFontSize,
                                  color: isSelected
                                      ? const Color(0xFFB91C1C)
                                      : _ink,
                                  letterSpacing: 0.3,
                                ).copyWith(
                                  fontFeatures: const <FontFeature>[
                                    FontFeature.tabularFigures(),
                                  ],
                                ),
                              ),
                            ],
                          )
                        : Text(
                            '${isSelected ? ">" : " "} ${item.label}',
                            maxLines: 1,
                            softWrap: false,
                            style: PocketRpgPalette.mono(
                              size: uniformBtnFontSize,
                              color:
                                  isSelected ? const Color(0xFFB91C1C) : _ink,
                              letterSpacing: 0.3,
                            ).copyWith(
                              fontFeatures: const <FontFeature>[
                                FontFeature.tabularFigures(),
                              ],
                            ),
                          ),
                  ),
                ),
        ),
      ),
    );
  }

  Widget _buildRichMoveContent(PocketCommandItem item, bool isSelected) {
    return Column(
      mainAxisAlignment: MainAxisAlignment.center,
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        FittedBox(
          fit: BoxFit.scaleDown,
          alignment: Alignment.centerLeft,
          child: Text(
            '${isSelected ? ">" : " "} ${item.label}',
            maxLines: 1,
            softWrap: false,
            style: PocketRpgPalette.mono(
              size: 11.2,
              color: isSelected ? const Color(0xFFB91C1C) : _ink,
              weight: FontWeight.w900,
              height: 1.05,
            ),
          ),
        ),
        const SizedBox(height: 2.0),
        FittedBox(
          fit: BoxFit.scaleDown,
          alignment: Alignment.centerLeft,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              if (item.typeLabel != null) ...<Widget>[
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 4.0,
                    vertical: 1.0,
                  ),
                  decoration: BoxDecoration(
                    color: item.typeColor ?? _ink,
                    border: Border.all(color: _ink, width: 1.0),
                  ),
                  child: Text(
                    item.typeLabel!,
                    style: PocketRpgPalette.mono(
                      size: 8.0,
                      color: item.typeTextColor ?? _ink,
                      weight: FontWeight.w900,
                      height: 1.0,
                    ),
                  ),
                ),
                const SizedBox(width: 4.0),
              ],
              if (item.categoryIcon != null) ...<Widget>[
                Icon(
                  item.categoryIcon,
                  size: 9.5,
                  color: const Color(0xFF334155),
                ),
                const SizedBox(width: 2.5),
              ],
              if (item.powerLabel != null ||
                  (item.categoryIcon == null &&
                      item.categorySymbol != null)) ...<Widget>[
                Text(
                  item.categoryIcon != null
                      ? (item.powerLabel ?? '').trim()
                      : '${item.categorySymbol ?? ''}${item.powerLabel != null ? ' ${item.powerLabel}' : ''}'
                          .trim(),
                  style: PocketRpgPalette.mono(
                    size: 8.6,
                    color: const Color(0xFF334155),
                    weight: FontWeight.w800,
                    height: 1.0,
                  ).copyWith(
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                ),
                const SizedBox(width: 4.0),
              ],
              if (item.badgeLabel != null)
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 4.0,
                    vertical: 1.0,
                  ),
                  decoration: BoxDecoration(
                    color: item.badgeBgColor ?? const Color(0xFF15803D),
                    border: Border.all(color: _ink, width: 1.0),
                  ),
                  child: Text(
                    item.badgeLabel!,
                    style: PocketRpgPalette.mono(
                      size: 8.0,
                      color: item.badgeTextColor ?? Colors.white,
                      weight: FontWeight.w900,
                      height: 1.0,
                    ),
                  ),
                ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _build2x2CommandBox(double uniformBtnFontSize) {
    return IgnorePointer(
      ignoring: isInputLocked,
      child: AnimatedOpacity(
        duration: const Duration(milliseconds: 120),
        opacity: isInputLocked ? 0.45 : 1.0,
        child: PocketRpgCard(
          backgroundColor: _cream,
          borderWidth: 2.0,
          shadowOffset: 0.0,
          padding: const EdgeInsets.symmetric(
            horizontal: 5.0,
            vertical: 3.0,
          ),
          child: Column(
            children: <Widget>[
              Expanded(
                child: Row(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: <Widget>[
                    _buildCmdBtn(0, uniformBtnFontSize),
                    const SizedBox(width: 4.0),
                    _buildCmdBtn(1, uniformBtnFontSize),
                  ],
                ),
              ),
              Container(
                height: 1.5,
                color: const Color(0xFFD0E2B6),
              ),
              Expanded(
                child: Row(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: <Widget>[
                    _buildCmdBtn(2, uniformBtnFontSize),
                    const SizedBox(width: 4.0),
                    _buildCmdBtn(3, uniformBtnFontSize),
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildTypeChartChip() {
    if (!showTypeChartButton || onTapTypeChart == null) {
      return const Pocket8BitDownArrow();
    }
    return GestureDetector(
      key: const Key('pocket_type_chart_button'),
      behavior: HitTestBehavior.opaque,
      onTap: onTapTypeChart,
      child: ConstrainedBox(
        constraints: const BoxConstraints(minHeight: 36.0, minWidth: 44.0),
        child: Container(
          alignment: Alignment.center,
          padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 6.0),
          decoration: BoxDecoration(
            color: const Color(0xFF1E293B),
            border: Border.all(color: _ink, width: 1.4),
            borderRadius: BorderRadius.circular(2.0),
          ),
          child: Text(
            '? TYPES',
            style: PocketRpgPalette.mono(
              size: 9.5,
              color: const Color(0xFFFACC15),
              weight: FontWeight.w900,
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildEmptyCommandsBar({
    required bool isShortScreen,
    required bool isCompact,
  }) {
    return Container(
      height: isShortScreen ? 32.0 : 38.0,
      padding: const EdgeInsets.fromLTRB(4.0, 2.0, 4.0, 3.5),
      color: _ink,
      child: PocketRpgCard(
        backgroundColor: _cream,
        borderWidth: 2.0,
        shadowOffset: 0.0,
        padding: const EdgeInsets.symmetric(
          horizontal: 7.0,
          vertical: 2.5,
        ),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.center,
          children: <Widget>[
            Expanded(
              child: PocketScaleDownText(
                '> $battleLog',
                fontSize: isCompact ? 11.2 : 12.2,
                color: _ink,
                alignment: Alignment.centerLeft,
                height: 1.05,
              ),
            ),
            const SizedBox(width: 5.0),
            const Pocket8BitDownArrow(),
          ],
        ),
      ),
    );
  }

  Widget _buildPortraitLayout({
    required bool isShortScreen,
    required double uniformBtnFontSize,
  }) {
    return Container(
      height: isShortScreen ? 124.0 : 160.0,
      padding: const EdgeInsets.all(4.0),
      color: _ink,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          PocketRpgCard(
            backgroundColor: _cream,
            borderWidth: 2.0,
            shadowOffset: 0.0,
            padding: const EdgeInsets.symmetric(
              horizontal: 7.0,
              vertical: 2.5,
            ),
            child: SizedBox(
              height: isShortScreen ? 36.0 : 40.0,
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.center,
                children: <Widget>[
                  Expanded(
                    child: Text(
                      '> $battleLog',
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: PocketRpgPalette.mono(
                        size: 11.0,
                        color: _ink,
                        height: 1.16,
                        letterSpacing: 0.2,
                      ),
                    ),
                  ),
                  const SizedBox(width: 6.0),
                  _buildTypeChartChip(),
                ],
              ),
            ),
          ),
          const SizedBox(height: 4.0),
          Expanded(child: _build2x2CommandBox(uniformBtnFontSize)),
        ],
      ),
    );
  }

  Widget _buildLandscapeLayout({
    required bool isShortScreen,
    required double uniformBtnFontSize,
  }) {
    return Container(
      height: isShortScreen ? 96.0 : 128.0,
      padding: EdgeInsets.all(isShortScreen ? 3.5 : 5.0),
      color: _ink,
      child: Row(
        children: <Widget>[
          Expanded(
            flex: 42,
            child: PocketRpgCard(
              backgroundColor: _cream,
              borderWidth: 2.0,
              shadowOffset: 0.0,
              padding: const EdgeInsets.symmetric(
                horizontal: 8.0,
                vertical: 6.0,
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: <Widget>[
                  Expanded(
                    child: Align(
                      alignment: Alignment.topLeft,
                      child: Text(
                        '> $battleLog',
                        maxLines: 3,
                        overflow: TextOverflow.ellipsis,
                        style: PocketRpgPalette.mono(
                          size: 12.2,
                          color: _ink,
                          height: 1.22,
                        ),
                      ),
                    ),
                  ),
                  Align(
                    alignment: Alignment.bottomRight,
                    child: _buildTypeChartChip(),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(width: 5.0),
          Expanded(flex: 58, child: _build2x2CommandBox(uniformBtnFontSize)),
        ],
      ),
    );
  }
}

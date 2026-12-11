import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/reef_foundry_constants.dart';
import '../constants/ferris_game_constants.dart';
import '../providers/reef_tide_run.dart';
import 'ferris_svg_icons.dart';

abstract final class ReefDraftModalConstants {
  const ReefDraftModalConstants._();

  static const double modalMaxWidth = 640.0;
  static const double compactWidthBreakpoint = 440.0;
  static const double cardHeight = 224.0;
  static const double compactGridCardHeight = 166.0;
  static const double cardBorderRadius = 12.0;
  static const double cardPadding = 14.0;
  static const double compactCardPadding = 8.0;
  static const double standardCardGap = 10.0;
  static const double compactCardGap = 6.0;
  static const double standardIconCircleSize = 32.0;
  static const double compactIconCircleSize = 24.0;
  static const double selectedBorderWidth = 2.2;
  static const double badgeFontSize = 10.0;
  static const double compactBadgeFontSize = 8.5;
  static const double titleFontSize = 13.0;
  static const double compactTitleFontSize = 11.0;
  static const double descFontSize = 11.0;
  static const double compactDescFontSize = 10.0;
  static const Color accentBorderColor = Color(0xFFE86F4A);
}

/// D-pad & touch-friendly weekly expansion card draft modal (`L156.B.2`)
/// themed via [FerrisGameThemePalette.of] with a translucent scrim.
class ReefTideDraftModal extends StatefulWidget {
  final int week;
  final List<DraftCardKind> options;
  final int selectedIndex;
  final ValueChanged<int> onSelect;
  final VoidCallback onConfirm;

  const ReefTideDraftModal({
    super.key,
    required this.week,
    required this.options,
    required this.selectedIndex,
    required this.onSelect,
    required this.onConfirm,
  });

  @override
  State<ReefTideDraftModal> createState() => _ReefTideDraftModalState();
}

class _ReefTideDraftModalState extends State<ReefTideDraftModal> {
  final FocusNode _focusNode = FocusNode(debugLabel: 'ReefTideDraftModal');

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) {
        _focusNode.requestFocus();
      }
    });
  }

  @override
  void dispose() {
    _focusNode.dispose();
    super.dispose();
  }

  static FerrisSvgGlyph _glyphForCard(DraftCardKind card) => switch (card) {
        DraftCardKind.streams => FerrisSvgGlyph.waveTide,
        DraftCardKind.coral => FerrisSvgGlyph.spark,
        DraftCardKind.fork => FerrisSvgGlyph.rotateCw,
        DraftCardKind.guard => FerrisSvgGlyph.supernovaZoomies,
        DraftCardKind.geyser => FerrisSvgGlyph.energyBolt,
        DraftCardKind.prism => FerrisSvgGlyph.starXp,
        DraftCardKind.moe => FerrisSvgGlyph.raveDisco,
        DraftCardKind.upgrade => FerrisSvgGlyph.upgradeChevrons,
        DraftCardKind.dredge => FerrisSvgGlyph.eraseCross,
      };

  static Color _accentForCard(DraftCardKind card) => switch (card) {
        DraftCardKind.streams => const Color(0xFF4EB8B2),
        DraftCardKind.coral => const Color(0xFFF4A836),
        DraftCardKind.fork => const Color(0xFFA78BFA),
        DraftCardKind.guard => const Color(0xFFE86F4A),
        DraftCardKind.geyser => const Color(0xFF38BDF8),
        DraftCardKind.prism => const Color(0xFFF472B6),
        DraftCardKind.moe => const Color(0xFFFB923C),
        DraftCardKind.upgrade => const Color(0xFF34D399),
        DraftCardKind.dredge => const Color(0xFFF87171),
      };

  KeyEventResult _handleKeyEvent(FocusNode node, KeyEvent event) {
    if (event is! KeyDownEvent) return KeyEventResult.ignored;

    if (event.logicalKey == LogicalKeyboardKey.arrowLeft ||
        event.logicalKey == LogicalKeyboardKey.keyA) {
      if (widget.options.isNotEmpty) {
        widget.onSelect(
          (widget.selectedIndex - 1 + widget.options.length) %
              widget.options.length,
        );
        return KeyEventResult.handled;
      }
    }
    if (event.logicalKey == LogicalKeyboardKey.arrowRight ||
        event.logicalKey == LogicalKeyboardKey.keyD) {
      if (widget.options.isNotEmpty) {
        widget.onSelect((widget.selectedIndex + 1) % widget.options.length);
        return KeyEventResult.handled;
      }
    }
    if (event.logicalKey == LogicalKeyboardKey.arrowUp ||
        event.logicalKey == LogicalKeyboardKey.keyW) {
      if (widget.options.length >= 4) {
        widget.onSelect(
          (widget.selectedIndex - 2 + widget.options.length) %
              widget.options.length,
        );
        return KeyEventResult.handled;
      }
    }
    if (event.logicalKey == LogicalKeyboardKey.arrowDown ||
        event.logicalKey == LogicalKeyboardKey.keyS) {
      if (widget.options.length >= 4) {
        widget.onSelect((widget.selectedIndex + 2) % widget.options.length);
        return KeyEventResult.handled;
      }
    }
    if (event.logicalKey == LogicalKeyboardKey.enter ||
        event.logicalKey == LogicalKeyboardKey.space ||
        event.logicalKey == LogicalKeyboardKey.keyZ) {
      widget.onConfirm();
      return KeyEventResult.handled;
    }
    return KeyEventResult.ignored;
  }

  Widget _buildHeaderBanner(
    FerrisGameThemePalette palette, {
    required bool showKeyboardHints,
  }) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: <Widget>[
        Expanded(
          child: Row(
            children: <Widget>[
              Container(
                padding: const EdgeInsets.all(7.0),
                decoration: BoxDecoration(
                  color: ReefDraftModalConstants.accentBorderColor
                      .withValues(alpha: 0.18),
                  borderRadius: BorderRadius.circular(8.0),
                ),
                child: const FerrisSvgIcon(
                  glyph: FerrisSvgGlyph.waveTide,
                  size: 18.0,
                  color: ReefDraftModalConstants.accentBorderColor,
                ),
              ),
              const SizedBox(width: 10.0),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    Text(
                      'WEEK ${widget.week} TIDE SURPLUS',
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        fontFamily: 'Roboto',
                        fontSize: 16.0,
                        fontWeight: FontWeight.w900,
                        letterSpacing: 1.1,
                        color: palette.primaryText,
                      ),
                    ),
                    const SizedBox(height: 2.0),
                    Text(
                      'CHOOSE 1 REEF EXPANSION CARD',
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        fontFamily: 'Roboto',
                        fontSize: 11.0,
                        fontWeight: FontWeight.w600,
                        letterSpacing: 0.5,
                        color: palette.secondaryText,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ),
        if (showKeyboardHints) ...<Widget>[
          const SizedBox(width: 8.0),
          Container(
            key: const Key('reef_tide_draft_keyboard_hint'),
            padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 4.0),
            decoration: BoxDecoration(
              color: palette.elevatedCardBg,
              borderRadius: BorderRadius.circular(6.0),
            ),
            child: Text(
              '← → · Enter / Tap to Pick',
              style: TextStyle(
                fontFamily: 'Roboto',
                fontSize: 10.0,
                fontWeight: FontWeight.w700,
                color: palette.secondaryText,
              ),
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildDraftOptionCard(
    FerrisGameThemePalette palette,
    int index, {
    required bool isCompact,
    required bool isLastInRow,
    double? heightOverride,
  }) {
    final DraftCardKind card = widget.options[index];
    final bool isSelected = index == widget.selectedIndex;
    final Color cardAccent = _accentForCard(card);
    final double cardGap = isCompact
        ? ReefDraftModalConstants.compactCardGap
        : ReefDraftModalConstants.standardCardGap;
    final double pad = isCompact
        ? ReefDraftModalConstants.compactCardPadding
        : ReefDraftModalConstants.cardPadding;

    return Expanded(
      child: Padding(
        padding: EdgeInsets.only(right: isLastInRow ? 0.0 : cardGap),
        child: InkWell(
          key: Key('reef_tide_draft_card_$index'),
          onTap: () => widget.onSelect(index),
          borderRadius: BorderRadius.circular(
            ReefDraftModalConstants.cardBorderRadius,
          ),
          child: Container(
            height: heightOverride ?? ReefDraftModalConstants.cardHeight,
            padding: EdgeInsets.all(pad),
            decoration: BoxDecoration(
              color: isSelected
                  ? Color.alphaBlend(
                      cardAccent.withValues(
                          alpha: palette.isDark ? 0.16 : 0.12),
                      palette.elevatedCardBg,
                    )
                  : palette.elevatedCardBg.withValues(alpha: 0.72),
              borderRadius: BorderRadius.circular(
                ReefDraftModalConstants.cardBorderRadius,
              ),
              border: isSelected
                  ? Border.all(
                      color: cardAccent,
                      width: ReefDraftModalConstants.selectedBorderWidth,
                    )
                  : null,
            ),
            child: _buildDraftCardBody(
              palette,
              card,
              isSelected,
              isCompact: isCompact,
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildDraftCardsGrid(
    FerrisGameThemePalette palette, {
    required bool isCompact,
  }) {
    final bool useTwoByTwo = isCompact && widget.options.length >= 4;
    if (useTwoByTwo) {
      const double rowGap = ReefDraftModalConstants.compactCardGap;
      final List<Widget> rows = <Widget>[];
      for (int start = 0; start < widget.options.length; start += 2) {
        final int end = start + 2 < widget.options.length
            ? start + 2
            : widget.options.length;
        if (start > 0) {
          rows.add(const SizedBox(height: rowGap));
        }
        rows.add(
          Row(
            children: <Widget>[
              for (int idx = start; idx < end; idx++)
                _buildDraftOptionCard(
                  palette,
                  idx,
                  isCompact: true,
                  isLastInRow: idx == end - 1,
                  heightOverride: ReefDraftModalConstants.compactGridCardHeight,
                ),
            ],
          ),
        );
      }
      return Column(mainAxisSize: MainAxisSize.min, children: rows);
    }
    return Row(
      children: List<Widget>.generate(
        widget.options.length,
        (int index) => _buildDraftOptionCard(
          palette,
          index,
          isCompact: isCompact,
          isLastInRow: index == widget.options.length - 1,
        ),
      ),
    );
  }

  Widget _buildDraftCardBody(
    FerrisGameThemePalette palette,
    DraftCardKind card,
    bool isSelected, {
    required bool isCompact,
  }) {
    final Color cardAccent = _accentForCard(card);
    final double circleSize = isCompact
        ? ReefDraftModalConstants.compactIconCircleSize
        : ReefDraftModalConstants.standardIconCircleSize;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Wrap(
          spacing: 4.0,
          runSpacing: 4.0,
          alignment: WrapAlignment.spaceBetween,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: <Widget>[
            Container(
              width: circleSize,
              height: circleSize,
              alignment: Alignment.center,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: cardAccent.withValues(alpha: 0.18),
              ),
              child: FerrisSvgIcon(
                glyph: _glyphForCard(card),
                size: isCompact ? 13.0 : 16.0,
                color: cardAccent,
              ),
            ),
            Container(
              padding: EdgeInsets.symmetric(
                horizontal: isCompact ? 4.0 : 6.0,
                vertical: isCompact ? 2.0 : 3.0,
              ),
              decoration: BoxDecoration(
                color: isSelected ? cardAccent : palette.pillUnselectedBg,
                borderRadius: BorderRadius.circular(4.0),
              ),
              child: Text(
                card.shortTag,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontFamily: 'Roboto',
                  fontSize: isCompact
                      ? ReefDraftModalConstants.compactBadgeFontSize
                      : ReefDraftModalConstants.badgeFontSize,
                  fontWeight: FontWeight.w800,
                  color: isSelected
                      ? const Color(0xFF140B09)
                      : palette.primaryText,
                ),
              ),
            ),
          ],
        ),
        SizedBox(height: isCompact ? 6.0 : 10.0),
        Text(
          card.displayName,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            fontFamily: 'Roboto',
            fontSize: isCompact
                ? ReefDraftModalConstants.compactTitleFontSize
                : ReefDraftModalConstants.titleFontSize,
            fontWeight: FontWeight.w800,
            color: palette.primaryText,
          ),
        ),
        SizedBox(height: isCompact ? 4.0 : 6.0),
        Expanded(
          child: Text(
            card.description,
            overflow: TextOverflow.fade,
            style: TextStyle(
              fontFamily: 'Roboto',
              fontSize: isCompact
                  ? ReefDraftModalConstants.compactDescFontSize
                  : ReefDraftModalConstants.descFontSize,
              height: isCompact ? 1.24 : 1.32,
              color: palette.secondaryText,
            ),
          ),
        ),
        SizedBox(height: isCompact ? 6.0 : 8.0),
        Container(
          width: double.infinity,
          padding: const EdgeInsets.symmetric(vertical: 5.0),
          decoration: BoxDecoration(
            color: isSelected
                ? cardAccent
                : palette.pillUnselectedBg.withValues(alpha: 0.7),
            borderRadius: BorderRadius.circular(6.0),
          ),
          alignment: Alignment.center,
          child: Text(
            isSelected ? 'SELECTED' : 'SELECT',
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: TextStyle(
              fontFamily: 'Roboto',
              fontSize: 10.0,
              fontWeight: FontWeight.w800,
              color:
                  isSelected ? const Color(0xFF140B09) : palette.secondaryText,
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildConfirmButton({required bool showKeyboardHints}) {
    final int safeIdx = widget.options.isEmpty
        ? 0
        : widget.selectedIndex.clamp(0, widget.options.length - 1);
    final String label = widget.options.isNotEmpty
        ? (showKeyboardHints
            ? 'PICK ${widget.options[safeIdx].displayName.toUpperCase()} · Enter / Tap to Pick'
            : 'PICK ${widget.options[safeIdx].displayName.toUpperCase()}')
        : (showKeyboardHints ? 'Enter / Tap to Pick' : 'Tap to Pick');

    return ElevatedButton(
      key: const Key('reef_tide_draft_confirm_button'),
      onPressed: widget.onConfirm,
      style: ElevatedButton.styleFrom(
        backgroundColor: ReefDraftModalConstants.accentBorderColor,
        foregroundColor: const Color(0xFFFFFDF9),
        padding: const EdgeInsets.symmetric(vertical: 14.0, horizontal: 12.0),
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(10.0),
        ),
      ),
      child: Text(
        label,
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        style: const TextStyle(
          fontFamily: 'Roboto',
          fontSize: 12.5,
          fontWeight: FontWeight.w900,
          letterSpacing: 0.6,
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final FerrisGameThemePalette palette = FerrisGameThemePalette.of(context);
    return Focus(
      focusNode: _focusNode,
      autofocus: true,
      onKeyEvent: _handleKeyEvent,
      child: Material(
        color: Colors.black.withValues(alpha: palette.isDark ? 0.62 : 0.42),
        child: LayoutBuilder(
          builder: (BuildContext context, BoxConstraints constraints) {
            final double viewportW = MediaQuery.sizeOf(context).width;
            final bool isCompact = constraints.maxWidth <
                    ReefDraftModalConstants.compactWidthBreakpoint ||
                viewportW < ReefDraftModalConstants.compactWidthBreakpoint;
            final bool showKeyboardHints = constraints.maxWidth >=
                    ReefFoundryConstants.touchKeyboardHintBreakpoint &&
                viewportW >= ReefFoundryConstants.touchKeyboardHintBreakpoint;

            return Center(
              child: SingleChildScrollView(
                padding: EdgeInsets.symmetric(
                  horizontal: isCompact ? 8.0 : 16.0,
                  vertical: 12.0,
                ),
                child: Container(
                  constraints: const BoxConstraints(
                    maxWidth: ReefDraftModalConstants.modalMaxWidth,
                  ),
                  padding: EdgeInsets.all(isCompact ? 12.0 : 20.0),
                  decoration: BoxDecoration(
                    color: palette.cardBg.withValues(alpha: 0.96),
                    borderRadius: BorderRadius.circular(16.0),
                    boxShadow: const <BoxShadow>[
                      BoxShadow(
                        color: Color(0x66000000),
                        blurRadius: 28.0,
                        offset: Offset(0, 10),
                      ),
                    ],
                  ),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: <Widget>[
                      _buildHeaderBanner(
                        palette,
                        showKeyboardHints: showKeyboardHints,
                      ),
                      const SizedBox(height: 16.0),
                      _buildDraftCardsGrid(palette, isCompact: isCompact),
                      const SizedBox(height: 18.0),
                      _buildConfirmButton(showKeyboardHints: showKeyboardHints),
                    ],
                  ),
                ),
              ),
            );
          },
        ),
      ),
    );
  }
}

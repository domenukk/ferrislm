import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/reef_foundry_constants.dart';
import '../constants/ferris_game_constants.dart';
import '../providers/reef_tide_run.dart';
import 'ferris_svg_icons.dart';

abstract final class TideEndCardConstants {
  const TideEndCardConstants._();

  static const double maxWidth = 480.0;
  static const double borderRadius = 16.0;
  static const double borderWidth = 2.0;
  static const double padding = 24.0;
  static const double starSize = 28.0;
  static const double titleFontSize = 18.0;
  static const double scoreFontSize = 32.0;
  static const double metricFontSize = 13.0;
  static const Color starFilledColor = Color(0xFFF4A836);
  static const Color starFilledLightColor = Color(0xFFB45309);
  static const Color accentBorderColor = Color(0xFFE86F4A);
  static const Color newBestBadgeColor = Color(0xFFD95338);
  static const Color creamTextColor = Color(0xFFFDF3EE);
  static const String titleCompleted = 'TIDE RUN COMPLETED';
  static const String titleFlooded = 'TIDE RUN FLOODED';
}

/// D-pad-navigable, celebratory run-end summary dialog for Tide Runs (`L156.B.4`)
/// styled in the signature Rusty Oxblood & Amber Gold theme with custom SVG icons.
class ReefTideRunEndCard extends StatefulWidget {
  final TideRunResults results;
  final VoidCallback onPlayAgain;
  final VoidCallback onClose;

  const ReefTideRunEndCard({
    super.key,
    required this.results,
    required this.onPlayAgain,
    required this.onClose,
  });

  @override
  State<ReefTideRunEndCard> createState() => _ReefTideRunEndCardState();
}

enum _TideEndCardAction {
  close,
  playAgain,
}

class _ReefTideRunEndCardState extends State<ReefTideRunEndCard> {
  final FocusNode _focusNode = FocusNode(debugLabel: 'ReefTideRunEndCard');
  _TideEndCardAction _selectedAction = _TideEndCardAction.playAgain;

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

  KeyEventResult _handleKeyEvent(FocusNode node, KeyEvent event) {
    if (event is! KeyDownEvent) return KeyEventResult.ignored;

    if (event.logicalKey == LogicalKeyboardKey.arrowLeft ||
        event.logicalKey == LogicalKeyboardKey.arrowUp ||
        event.logicalKey == LogicalKeyboardKey.keyA ||
        event.logicalKey == LogicalKeyboardKey.keyW) {
      setState(() {
        _selectedAction = _TideEndCardAction.close;
      });
      return KeyEventResult.handled;
    }
    if (event.logicalKey == LogicalKeyboardKey.arrowRight ||
        event.logicalKey == LogicalKeyboardKey.arrowDown ||
        event.logicalKey == LogicalKeyboardKey.keyD ||
        event.logicalKey == LogicalKeyboardKey.keyS) {
      setState(() {
        _selectedAction = _TideEndCardAction.playAgain;
      });
      return KeyEventResult.handled;
    }
    if (event.logicalKey == LogicalKeyboardKey.enter ||
        event.logicalKey == LogicalKeyboardKey.space ||
        event.logicalKey == LogicalKeyboardKey.keyZ) {
      switch (_selectedAction) {
        case _TideEndCardAction.playAgain:
          widget.onPlayAgain();
        case _TideEndCardAction.close:
          widget.onClose();
      }
      return KeyEventResult.handled;
    }
    if (event.logicalKey == LogicalKeyboardKey.escape ||
        event.logicalKey == LogicalKeyboardKey.keyX) {
      widget.onClose();
      return KeyEventResult.handled;
    }
    return KeyEventResult.ignored;
  }

  Widget _buildScoreHeader(
    TideRunResults results,
    FerrisGameThemePalette palette,
    Color headerAccent,
  ) {
    final bool isFlooded = results.outcome == TideRunOutcome.flooded;
    final Color starColor = palette.isDark
        ? TideEndCardConstants.starFilledColor
        : TideEndCardConstants.starFilledLightColor;
    final Color emptyStarColor =
        palette.secondaryText.withValues(alpha: palette.isDark ? 0.30 : 0.25);

    return Column(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Center(
          child: Text(
            isFlooded
                ? TideEndCardConstants.titleFlooded
                : TideEndCardConstants.titleCompleted,
            textAlign: TextAlign.center,
            style: TextStyle(
              fontFamily: 'Roboto',
              fontSize: TideEndCardConstants.titleFontSize,
              fontWeight: FontWeight.w900,
              letterSpacing: 1.8,
              color: headerAccent,
            ),
          ),
        ),
        const SizedBox(height: 12.0),
        Row(
          mainAxisAlignment: MainAxisAlignment.center,
          children: List<Widget>.generate(3, (starIndex) {
            final bool isFilled = starIndex < results.starsEarned;
            return Padding(
              padding: const EdgeInsets.symmetric(horizontal: 4.0),
              child: FerrisSvgIcon(
                glyph: FerrisSvgGlyph.starXp,
                size: TideEndCardConstants.starSize,
                color: isFilled ? starColor : emptyStarColor,
              ),
            );
          }),
        ),
        const SizedBox(height: 16.0),
        Center(
          child: Column(
            children: <Widget>[
              if (results.isNewBest) ...<Widget>[
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 8.0,
                    vertical: 3.0,
                  ),
                  decoration: BoxDecoration(
                    color: TideEndCardConstants.newBestBadgeColor,
                    borderRadius: BorderRadius.circular(4.0),
                  ),
                  child: const Text(
                    'NEW PERSONAL BEST!',
                    style: TextStyle(
                      fontFamily: 'Roboto',
                      fontSize: 10.0,
                      fontWeight: FontWeight.w900,
                      letterSpacing: 1.0,
                      color: TideEndCardConstants.creamTextColor,
                    ),
                  ),
                ),
                const SizedBox(height: 6.0),
              ],
              Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  const FerrisSvgIcon.shell(size: 22.0),
                  const SizedBox(width: 8.0),
                  Text(
                    '${results.score}',
                    style: TextStyle(
                      fontFamily: 'Roboto',
                      fontSize: TideEndCardConstants.scoreFontSize,
                      fontWeight: FontWeight.w900,
                      color: palette.primaryText,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
                ],
              ),
              Text(
                'DELIVERED TO COVE',
                style: TextStyle(
                  fontFamily: 'Roboto',
                  fontSize: 11.0,
                  fontWeight: FontWeight.w600,
                  letterSpacing: 1.0,
                  color: palette.secondaryText,
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _buildMetricsCard(
    TideRunResults results,
    FerrisGameThemePalette palette,
  ) {
    final Color rewardColor = palette.isDark
        ? TideEndCardConstants.starFilledColor
        : TideEndCardConstants.starFilledLightColor;
    return Container(
      padding: const EdgeInsets.all(14.0),
      decoration: BoxDecoration(
        color: palette.elevatedCardBg,
        borderRadius: BorderRadius.circular(10.0),
        border: Border.all(color: palette.subtleBorder),
      ),
      child: Column(
        children: <Widget>[
          _buildMetricRow(
            palette: palette,
            label: 'WEEKS SURVIVED',
            value: '${results.weeksSurvived}',
          ),
          const SizedBox(height: 8.0),
          _buildMetricWidgetRow(
            palette: palette,
            label: 'BEST RECORD',
            valueChild: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Text(
                  '${results.bestScore > results.score ? results.bestScore : results.score}',
                  style: _metricValStyle(palette.primaryText),
                ),
                const SizedBox(width: 4.0),
                const FerrisSvgIcon.shell(size: 12.0),
              ],
            ),
          ),
          Divider(
            color: palette.subtleBorder,
            height: 16.0,
          ),
          _buildMetricWidgetRow(
            palette: palette,
            label: 'REWARDS EARNED',
            valueChild: _buildRewardsValueRow(results, rewardColor),
          ),
          if (results.astralBonusSparks > 0) ...<Widget>[
            const SizedBox(height: 6.0),
            _buildMetricWidgetRow(
              palette: palette,
              label: 'ASTRAL SURGE BONUS',
              valueChild: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Text(
                    '+${results.astralBonusSparks}',
                    style: _metricValStyle(ReefFoundryConstants.tealLineColor),
                  ),
                  const SizedBox(width: 4.0),
                  const FerrisSvgIcon.spark(
                    size: 12.0,
                    color: ReefFoundryConstants.tealLineColor,
                  ),
                ],
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildRewardsValueRow(TideRunResults results, Color rewardColor) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Text('+${results.xpEarned}', style: _metricValStyle(rewardColor)),
        const SizedBox(width: 4.0),
        FerrisSvgIcon(
          glyph: FerrisSvgGlyph.starXp,
          size: 12.0,
          color: rewardColor,
        ),
        Text(
          ' • +${results.sparksEarned}',
          style: _metricValStyle(rewardColor),
        ),
        const SizedBox(width: 4.0),
        FerrisSvgIcon.spark(size: 12.0, color: rewardColor),
      ],
    );
  }

  TextStyle _metricValStyle(Color color) => TextStyle(
        fontFamily: 'Roboto',
        fontSize: TideEndCardConstants.metricFontSize,
        fontWeight: FontWeight.bold,
        color: color,
        fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
      );

  Widget _buildActionButtons(
    FerrisGameThemePalette palette,
    Color headerAccent,
  ) {
    final bool isCloseSelected = _selectedAction == _TideEndCardAction.close;
    final bool isPlayAgainSelected =
        _selectedAction == _TideEndCardAction.playAgain;
    return Row(
      children: <Widget>[
        Expanded(
          child: OutlinedButton(
            key: const Key('tide_run_close_button'),
            onPressed: widget.onClose,
            style: OutlinedButton.styleFrom(
              side: BorderSide(
                color: isCloseSelected ? headerAccent : palette.subtleBorder,
                width: isCloseSelected ? 2.0 : 1.0,
              ),
              padding: const EdgeInsets.symmetric(vertical: 14.0),
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(8.0),
              ),
            ),
            child: Text(
              'CLOSE',
              style: TextStyle(
                fontFamily: 'Roboto',
                fontSize: TideEndCardConstants.metricFontSize,
                fontWeight: FontWeight.bold,
                color: isCloseSelected ? headerAccent : palette.secondaryText,
              ),
            ),
          ),
        ),
        const SizedBox(width: 12.0),
        Expanded(
          child: ElevatedButton(
            key: const Key('tide_run_play_again_button'),
            onPressed: widget.onPlayAgain,
            style: ElevatedButton.styleFrom(
              backgroundColor: headerAccent,
              foregroundColor: TideEndCardConstants.creamTextColor,
              side: BorderSide(
                color: isPlayAgainSelected
                    ? TideEndCardConstants.starFilledColor
                    : Colors.transparent,
                width: isPlayAgainSelected ? 2.0 : 0.0,
              ),
              padding: const EdgeInsets.symmetric(vertical: 14.0),
              shape: RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(8.0),
              ),
            ),
            child: const Text(
              'PLAY AGAIN',
              style: TextStyle(
                fontFamily: 'Roboto',
                fontSize: TideEndCardConstants.metricFontSize,
                fontWeight: FontWeight.w900,
                letterSpacing: 0.8,
              ),
            ),
          ),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final TideRunResults results = widget.results;
    final FerrisGameThemePalette palette = FerrisGameThemePalette.of(context);
    final Color headerAccent = results.outcome == TideRunOutcome.flooded
        ? ReefFoundryConstants.overflowCrimsonColor
        : TideEndCardConstants.accentBorderColor;

    return Focus(
      focusNode: _focusNode,
      autofocus: true,
      onKeyEvent: _handleKeyEvent,
      child: Material(
        color: Colors.black.withValues(alpha: palette.isDark ? 0.65 : 0.45),
        child: Center(
          child: SingleChildScrollView(
            padding: const EdgeInsets.symmetric(
              horizontal: 20.0,
              vertical: 16.0,
            ),
            child: Container(
              constraints: const BoxConstraints(
                maxWidth: TideEndCardConstants.maxWidth,
              ),
              padding: const EdgeInsets.all(TideEndCardConstants.padding),
              decoration: BoxDecoration(
                color: palette.cardBg,
                borderRadius: BorderRadius.circular(
                  TideEndCardConstants.borderRadius,
                ),
                border: Border.all(
                  color: headerAccent,
                  width: TideEndCardConstants.borderWidth,
                ),
                boxShadow: <BoxShadow>[
                  BoxShadow(
                    color: Colors.black.withValues(
                      alpha: palette.isDark ? 0.54 : 0.24,
                    ),
                    blurRadius: 32.0,
                    offset: const Offset(0, 12),
                  ),
                ],
              ),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: <Widget>[
                  _buildScoreHeader(results, palette, headerAccent),
                  const SizedBox(height: 20.0),
                  _buildMetricsCard(results, palette),
                  const SizedBox(height: 24.0),
                  _buildActionButtons(palette, headerAccent),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildMetricRow({
    required FerrisGameThemePalette palette,
    required String label,
    required String value,
    Color? valueColor,
  }) =>
      _buildMetricWidgetRow(
        palette: palette,
        label: label,
        valueChild: Text(
          value,
          textAlign: TextAlign.end,
          style: _metricValStyle(valueColor ?? palette.primaryText),
        ),
      );

  Widget _buildMetricWidgetRow({
    required FerrisGameThemePalette palette,
    required String label,
    required Widget valueChild,
  }) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: <Widget>[
        Text(
          label,
          style: TextStyle(
            fontFamily: 'Roboto',
            fontSize: TideEndCardConstants.metricFontSize,
            fontWeight: FontWeight.w600,
            color: palette.secondaryText,
          ),
        ),
        const SizedBox(width: 8.0),
        Flexible(child: valueChild),
      ],
    );
  }
}

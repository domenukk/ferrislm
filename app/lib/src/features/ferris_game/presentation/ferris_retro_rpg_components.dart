import 'package:flutter/material.dart';

import '../../../core/constants/ferris_quests_logbook_constants.dart';

export '../../../core/constants/ferris_quests_logbook_constants.dart';

/// Signature Rusty Oxblood, Terracotta, Copper & Amber Gold palette for
/// non-Game Boy global dialogs (Daily Quests & Logbook Achievements).
abstract final class RustyDialogPalette {
  const RustyDialogPalette._();

  static const Color dialogBg = Color(0xFF1A0D0A);
  static const Color headerBg = Color(0xFF28140F);
  static const Color cardIdleBg = Color(0xFF23120D);
  static const Color cardFocusedBg = Color(0xFF351B14);
  static const Color cardClaimableBg = Color(0xFF321E12);
  static const Color borderCopper = Color(0xFF5A2E22);
  static const Color accentRust = Color(0xFFE86F4A);
  static const Color accentGold = Color(0xFFF4A836);
  static const Color accentTeal = Color(0xFF4EB8B2);
  static const Color creamText = Color(0xFFFDF3EE);
  static const Color mutedText = Color(0xFFCFA899);

  static TextStyle style({
    required double size,
    Color color = creamText,
    FontWeight weight = FontWeight.w700,
    double letterSpacing = 0.3,
  }) =>
      TextStyle(
        fontFamily: 'Roboto',
        fontSize: size,
        fontWeight: weight,
        color: color,
        letterSpacing: letterSpacing,
        height: 1.2,
      );
}

/// Progress bar rendered on a warm oxblood track with Amber Gold or Sea-Glass Teal fill.
class RetroRpgProgressBar extends StatelessWidget {
  final double progress;
  final bool isCompleted;
  final String label;

  const RetroRpgProgressBar({
    super.key,
    required this.progress,
    required this.isCompleted,
    required this.label,
  });

  @override
  Widget build(BuildContext context) {
    final Color fillColor = isCompleted
        ? RustyDialogPalette.accentTeal
        : RustyDialogPalette.accentGold;
    return Row(
      children: <Widget>[
        Expanded(
          child: Container(
            height: FerrisQuestsLogbookConstants.progressBarHeight,
            decoration: BoxDecoration(
              color: RustyDialogPalette.dialogBg,
              borderRadius: BorderRadius.circular(999.0),
              border: Border.all(
                color: RustyDialogPalette.borderCopper,
                width: 1.2,
              ),
            ),
            alignment: Alignment.centerLeft,
            child: ClipRRect(
              borderRadius: BorderRadius.circular(999.0),
              child: FractionallySizedBox(
                widthFactor: progress.clamp(0.0, 1.0),
                child: Container(color: fillColor),
              ),
            ),
          ),
        ),
        const SizedBox(width: 8.0),
        Text(
          label,
          style: RustyDialogPalette.style(
            size: FerrisQuestsLogbookConstants.badgeFontSize,
            color: isCompleted
                ? RustyDialogPalette.accentTeal
                : RustyDialogPalette.creamText,
            weight: FontWeight.w900,
          ),
        ),
      ],
    );
  }
}

/// D-pad hints and Close action button row for Rusty-themed modal dialogs.
class RetroDialogFooter extends StatelessWidget {
  final String dpadHint;
  final String closeButtonLabel;
  final Key closeButtonKey;
  final bool isCloseFocused;
  final VoidCallback onClose;

  const RetroDialogFooter({
    super.key,
    required this.dpadHint,
    required this.closeButtonLabel,
    required this.closeButtonKey,
    required this.isCloseFocused,
    required this.onClose,
  });

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: <Widget>[
        Flexible(
          child: Text(
            dpadHint,
            overflow: TextOverflow.ellipsis,
            style: RustyDialogPalette.style(
              size: FerrisQuestsLogbookConstants.footerFontSize,
              color: RustyDialogPalette.mutedText,
              weight: FontWeight.w600,
            ),
          ),
        ),
        const SizedBox(width: 8.0),
        GestureDetector(
          key: closeButtonKey,
          onTap: onClose,
          child: Container(
            padding: const EdgeInsets.symmetric(
              horizontal: 12.0,
              vertical: 5.0,
            ),
            decoration: BoxDecoration(
              color: isCloseFocused
                  ? RustyDialogPalette.accentRust
                  : RustyDialogPalette.cardIdleBg,
              borderRadius: BorderRadius.circular(6.0),
              border: Border.all(
                color: isCloseFocused
                    ? RustyDialogPalette.accentGold
                    : RustyDialogPalette.borderCopper,
                width: 1.5,
              ),
            ),
            child: Text(
              isCloseFocused
                  ? '${FerrisQuestsLogbookConstants.cursorPrefix}$closeButtonLabel${FerrisQuestsLogbookConstants.cursorSuffix}'
                  : closeButtonLabel,
              style: RustyDialogPalette.style(
                size: FerrisQuestsLogbookConstants.badgeFontSize,
                color: RustyDialogPalette.creamText,
                weight: FontWeight.w900,
              ),
            ),
          ),
        ),
      ],
    );
  }
}

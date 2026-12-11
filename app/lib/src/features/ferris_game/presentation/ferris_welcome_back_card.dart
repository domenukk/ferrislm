import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../constants/ferris_game_constants.dart';
import '../providers/ferris_game_provider.dart';

/// Centralized UI constants, tokens, and semantic keys for the welcome back card (`L156.F.3`).
abstract final class FerrisWelcomeBackCardConstants {
  const FerrisWelcomeBackCardConstants._();

  static const String headerTitle = 'Welcome Back!';
  static const String absencePrefix = 'Away for ';
  static const String energyBadgePrefix = '* ';
  static const String energyBadgeSuffix = '%';
  static const String energy100Badge = 'Energy 100%';
  static const String dailyTideBadge = 'Tide: Ready';
  static const String questsBadge = 'Quests: Ready';
  static const String streakBadgePrefix = '🔥 Day ';
  static const String whileYouWaitedTitle = 'While You Waited';
  static const String tokensStreamedSuffix = ' tokens streamed';
  static const String secondsStreamedPrefix = ' (';
  static const String secondsStreamedSuffix = 's)';
  static const String arrowSeparator = ' -> ';
  static const String plusSign = '+';
  static const String shellsLabel = ' Shells';
  static const String sparksLabel = ' Sparks';
  static const String ampersand = ' & ';
  static const String metroTitle = 'Reef Passive Harvest';
  static const String totalEarnedPrefix = 'Total Earned: ';
  static const String claimButtonLabel = 'Claim & Continue';
  static const String claimButtonFocusedPrefix = '';
  static const String claimButtonFocusedSuffix = '';

  static const double cardMaxWidth = 520.0;
  static const double cardMaxHeight = 640.0;
  static const double cardPadding = 16.0;
  static const double innerPadding = 12.0;
  static const double sectionSpacing = 10.0;
  static const double itemSpacing = 6.0;
  static const double badgeSpacing = 6.0;
  static const double badgePaddingH = 8.0;
  static const double badgePaddingV = 4.0;
  static const double borderWidth = 1.4;
  static const double shadowOffset = 3.0;

  static const double titleFontSize = 15.0;
  static const double subtitleFontSize = 10.5;
  static const double badgeFontSize = 10.5;
  static const double sectionHeaderFontSize = 11.0;
  static const double bodyFontSize = 11.5;
  static const double buttonFontSize = 12.5;

  static const Key cardKey = Key('ferris_welcome_back_card');
  static const Key claimButtonKey = Key('ferris_welcome_back_claim_button');
  static const Key badgeEnergyKey = Key('ferris_welcome_back_badge_energy');
  static const Key badgeTideKey = Key('ferris_welcome_back_badge_tide');
  static const Key badgeQuestsKey = Key('ferris_welcome_back_badge_quests');
  static const Key badgeStreakKey = Key('ferris_welcome_back_badge_streak');
  static const Key whileYouWaitedBoxKey =
      Key('ferris_welcome_back_while_you_waited');
}

/// Theme-adaptive modal surfacing offline catchup production,
/// companion vitals rest, Daily Tide / quest availability, and waiting rewards (`L156.F.3`).
class FerrisWelcomeBackCard extends ConsumerStatefulWidget {
  final WelcomeBackReport? report;
  final VoidCallback? onDismiss;

  const FerrisWelcomeBackCard({
    super.key,
    this.report,
    this.onDismiss,
  });

  /// Displays the modal dialog over the active navigator context.
  static Future<void> show(
    BuildContext context, {
    WelcomeBackReport? report,
    VoidCallback? onDismiss,
  }) {
    return ModalGate.show<void>(
      context: context,
      barrierDismissible: true,
      barrierColor: Colors.black54,
      builder: (ctx) => FerrisWelcomeBackCard(
        report: report,
        onDismiss: onDismiss,
      ),
    );
  }

  @override
  ConsumerState<FerrisWelcomeBackCard> createState() =>
      _FerrisWelcomeBackCardState();
}

class _FerrisWelcomeBackCardState extends ConsumerState<FerrisWelcomeBackCard> {
  static const Color _accentRust = ThemeConstants.rustAccentGlow;
  static const Color _accentGold = Color(0xFFF4A836);
  static const Color _accentTeal = Color(0xFF2AA198);
  static const List<FontFeature> _digits = <FontFeature>[
    FontFeature.tabularFigures(),
  ];

  final FocusNode _focusNode = FocusNode();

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

  void _claimAndDiveIn() {
    try {
      ref.read(ferrisGameProvider.notifier).dismissWelcomeBackReport();
    } on StateError catch (err) {
      debugPrint('WelcomeBackCard: provider already disposed: $err');
    }
    widget.onDismiss?.call();
    if (mounted && Navigator.of(context).canPop()) {
      Navigator.of(context).pop();
    }
  }

  KeyEventResult _handleKeyEvent(FocusNode node, KeyEvent event) {
    if (event is! KeyDownEvent) return KeyEventResult.ignored;

    final key = event.logicalKey;
    if (key == LogicalKeyboardKey.enter ||
        key == LogicalKeyboardKey.space ||
        key == LogicalKeyboardKey.keyZ ||
        key == LogicalKeyboardKey.keyA ||
        key == LogicalKeyboardKey.keyJ) {
      _claimAndDiveIn();
      return KeyEventResult.handled;
    } else if (key == LogicalKeyboardKey.escape ||
        key == LogicalKeyboardKey.keyX ||
        key == LogicalKeyboardKey.backspace ||
        key == LogicalKeyboardKey.keyB) {
      _claimAndDiveIn();
      return KeyEventResult.handled;
    }

    return KeyEventResult.ignored;
  }

  String _formatOfflineDuration(Duration duration) {
    final int hours = duration.inHours;
    final int minutes = duration.inMinutes % 60;
    final int seconds = duration.inSeconds % 60;
    if (hours > 0) {
      return '${hours}h ${minutes}m';
    } else if (minutes > 0) {
      return '${minutes}m ${seconds}s';
    } else {
      return '${seconds}s';
    }
  }

  @override
  Widget build(BuildContext context) {
    final FerrisGameThemePalette palette = FerrisGameThemePalette.of(context);
    final WelcomeBackReport? report =
        widget.report ?? ref.watch(welcomeBackReportProvider);

    if (report == null) {
      return const SizedBox.shrink();
    }

    final List<Widget> badges = _buildConditionalBadges(palette, report);

    return Focus(
      focusNode: _focusNode,
      autofocus: true,
      onKeyEvent: _handleKeyEvent,
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(
            maxWidth: FerrisWelcomeBackCardConstants.cardMaxWidth,
            maxHeight: FerrisWelcomeBackCardConstants.cardMaxHeight,
          ),
          child: Padding(
            padding: const EdgeInsets.all(
              FerrisWelcomeBackCardConstants.cardPadding,
            ),
            child: Material(
              color: Colors.transparent,
              child: Container(
                key: FerrisWelcomeBackCardConstants.cardKey,
                decoration: BoxDecoration(
                  color: palette.cardBg,
                  borderRadius: BorderRadius.circular(16.0),
                  border: Border.all(
                    color: palette.subtleBorder,
                    width: FerrisWelcomeBackCardConstants.borderWidth,
                  ),
                ),
                padding: const EdgeInsets.all(
                  FerrisWelcomeBackCardConstants.cardPadding,
                ),
                child: SingleChildScrollView(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: <Widget>[
                      _buildHeader(palette, report),
                      if (badges.isNotEmpty) ...<Widget>[
                        const SizedBox(
                          height: FerrisWelcomeBackCardConstants.sectionSpacing,
                        ),
                        Wrap(
                          alignment: WrapAlignment.center,
                          spacing: FerrisWelcomeBackCardConstants.badgeSpacing,
                          runSpacing:
                              FerrisWelcomeBackCardConstants.badgeSpacing,
                          children: badges,
                        ),
                      ],
                      const SizedBox(
                        height: FerrisWelcomeBackCardConstants.sectionSpacing,
                      ),
                      _buildReefHarvestSection(palette, report),
                      if (report.streamTokensWaited > 0 ||
                          report.streamSecondsWaited > 0) ...<Widget>[
                        const SizedBox(
                          height: FerrisWelcomeBackCardConstants.sectionSpacing,
                        ),
                        _buildWhileYouWaitedBox(palette, report),
                      ],
                      const SizedBox(
                        height: FerrisWelcomeBackCardConstants.sectionSpacing,
                      ),
                      _buildTotalRewardsBanner(palette, report),
                      const SizedBox(
                        height: FerrisWelcomeBackCardConstants.sectionSpacing,
                      ),
                      _buildClaimButton(),
                    ],
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildHeader(
    FerrisGameThemePalette palette,
    WelcomeBackReport report,
  ) {
    return Column(
      children: <Widget>[
        Text(
          FerrisWelcomeBackCardConstants.headerTitle,
          textAlign: TextAlign.center,
          style: TextStyle(
            fontFamily: 'Roboto',
            fontSize: 16.5,
            fontWeight: FontWeight.w800,
            color: palette.primaryText,
          ),
        ),
        const SizedBox(height: FerrisWelcomeBackCardConstants.itemSpacing),
        Text(
          '${FerrisWelcomeBackCardConstants.absencePrefix}${_formatOfflineDuration(report.offlineElapsed)}',
          textAlign: TextAlign.center,
          style: TextStyle(
            fontFamily: 'Roboto',
            fontSize: 12.0,
            fontWeight: FontWeight.w600,
            color: palette.secondaryText,
            fontFeatures: _digits,
          ),
        ),
      ],
    );
  }

  List<Widget> _buildConditionalBadges(
    FerrisGameThemePalette palette,
    WelcomeBackReport report,
  ) {
    final List<Widget> badges = <Widget>[];
    if (report.energyRefilled > 0.0) {
      final int refillPct = (report.energyRefilled * 100).round();
      final String energyLabel = report.energyRefilled >= 0.99
          ? FerrisWelcomeBackCardConstants.energy100Badge
          : 'Energy +$refillPct%';
      badges.add(
        _buildSingleBadge(
          palette: palette,
          key: FerrisWelcomeBackCardConstants.badgeEnergyKey,
          label: energyLabel,
          accentColor: _accentGold,
        ),
      );
    }
    if (report.dailyTideReady) {
      badges.add(
        _buildSingleBadge(
          palette: palette,
          key: FerrisWelcomeBackCardConstants.badgeTideKey,
          label: FerrisWelcomeBackCardConstants.dailyTideBadge,
          accentColor: _accentTeal,
        ),
      );
    }
    if (report.dailyQuestsReady) {
      badges.add(
        _buildSingleBadge(
          palette: palette,
          key: FerrisWelcomeBackCardConstants.badgeQuestsKey,
          label: FerrisWelcomeBackCardConstants.questsBadge,
          accentColor: _accentRust,
        ),
      );
    }
    if (report.streakDays > 0) {
      badges.add(
        _buildSingleBadge(
          palette: palette,
          key: FerrisWelcomeBackCardConstants.badgeStreakKey,
          label:
              '${FerrisWelcomeBackCardConstants.streakBadgePrefix}${report.streakDays}',
          accentColor: _accentGold,
        ),
      );
    }
    return badges;
  }

  Widget _buildSingleBadge({
    required FerrisGameThemePalette palette,
    required Key key,
    required String label,
    required Color accentColor,
  }) {
    return Container(
      key: key,
      padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 4.5),
      decoration: BoxDecoration(
        color: accentColor.withValues(alpha: palette.isDark ? 0.16 : 0.12),
        borderRadius: BorderRadius.circular(999.0),
      ),
      child: Text(
        label,
        style: TextStyle(
          fontFamily: 'Roboto',
          fontSize: FerrisWelcomeBackCardConstants.badgeFontSize,
          fontWeight: FontWeight.w700,
          color: accentColor,
          fontFeatures: _digits,
        ),
      ),
    );
  }

  Widget _buildReefHarvestSection(
    FerrisGameThemePalette palette,
    WelcomeBackReport report,
  ) {
    final String shellsText =
        '${FerrisWelcomeBackCardConstants.plusSign}${report.metroShellsReward}${FerrisWelcomeBackCardConstants.shellsLabel}';
    final String sparksText =
        '${FerrisWelcomeBackCardConstants.plusSign}${report.metroSparksReward}${FerrisWelcomeBackCardConstants.sparksLabel}';

    return Container(
      decoration: BoxDecoration(
        color: palette.pillUnselectedBg,
        borderRadius: BorderRadius.circular(10.0),
      ),
      padding: const EdgeInsets.all(
        FerrisWelcomeBackCardConstants.innerPadding,
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(
            FerrisWelcomeBackCardConstants.metroTitle,
            style: TextStyle(
              fontFamily: 'Roboto',
              fontSize: FerrisWelcomeBackCardConstants.sectionHeaderFontSize,
              fontWeight: FontWeight.w700,
              color: palette.secondaryText,
            ),
          ),
          const SizedBox(height: FerrisWelcomeBackCardConstants.itemSpacing),
          Text(
            '$shellsText${FerrisWelcomeBackCardConstants.ampersand}$sparksText',
            style: TextStyle(
              fontFamily: 'Roboto',
              fontSize: 12.5,
              fontWeight: FontWeight.w800,
              color: palette.primaryText,
              fontFeatures: _digits,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildWhileYouWaitedBox(
    FerrisGameThemePalette palette,
    WelcomeBackReport report,
  ) {
    final String tokenInfo =
        '${report.streamTokensWaited}${FerrisWelcomeBackCardConstants.tokensStreamedSuffix}'
        '${FerrisWelcomeBackCardConstants.secondsStreamedPrefix}${report.streamSecondsWaited}${FerrisWelcomeBackCardConstants.secondsStreamedSuffix}';
    final String rewardInfo =
        '${FerrisWelcomeBackCardConstants.plusSign}${report.waitedShellsReward}${FerrisWelcomeBackCardConstants.shellsLabel}'
        '${FerrisWelcomeBackCardConstants.ampersand}${FerrisWelcomeBackCardConstants.plusSign}${report.waitedSparksReward}${FerrisWelcomeBackCardConstants.sparksLabel}';

    return Container(
      key: FerrisWelcomeBackCardConstants.whileYouWaitedBoxKey,
      decoration: BoxDecoration(
        color: palette.elevatedCardBg,
        borderRadius: BorderRadius.circular(10.0),
      ),
      padding: const EdgeInsets.all(
        FerrisWelcomeBackCardConstants.innerPadding,
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          const Text(
            FerrisWelcomeBackCardConstants.whileYouWaitedTitle,
            style: TextStyle(
              fontFamily: 'Roboto',
              fontSize: FerrisWelcomeBackCardConstants.sectionHeaderFontSize,
              fontWeight: FontWeight.w700,
              color: _accentGold,
            ),
          ),
          const SizedBox(height: FerrisWelcomeBackCardConstants.itemSpacing),
          Text(
            '$tokenInfo${FerrisWelcomeBackCardConstants.arrowSeparator}$rewardInfo',
            style: TextStyle(
              fontFamily: 'Roboto',
              fontSize: 12.0,
              fontWeight: FontWeight.w700,
              color: palette.primaryText,
              fontFeatures: _digits,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildTotalRewardsBanner(
    FerrisGameThemePalette palette,
    WelcomeBackReport report,
  ) {
    final String totalShells =
        '${FerrisWelcomeBackCardConstants.plusSign}${report.totalShellsEarned}${FerrisWelcomeBackCardConstants.shellsLabel}';
    final String totalSparks =
        '${FerrisWelcomeBackCardConstants.plusSign}${report.totalSparksEarned}${FerrisWelcomeBackCardConstants.sparksLabel}';

    return Container(
      padding: const EdgeInsets.all(
        FerrisWelcomeBackCardConstants.innerPadding,
      ),
      decoration: BoxDecoration(
        color: palette.elevatedCardBg,
        borderRadius: BorderRadius.circular(10.0),
      ),
      child: Center(
        child: Text(
          '${FerrisWelcomeBackCardConstants.totalEarnedPrefix}$totalShells${FerrisWelcomeBackCardConstants.ampersand}$totalSparks',
          textAlign: TextAlign.center,
          style: const TextStyle(
            fontFamily: 'Roboto',
            fontSize: 12.5,
            fontWeight: FontWeight.w800,
            color: _accentGold,
            fontFeatures: _digits,
          ),
        ),
      ),
    );
  }

  Widget _buildClaimButton() {
    return GestureDetector(
      key: FerrisWelcomeBackCardConstants.claimButtonKey,
      onTap: _claimAndDiveIn,
      child: Container(
        padding: const EdgeInsets.symmetric(vertical: 12.0),
        decoration: BoxDecoration(
          color: _accentRust,
          borderRadius: BorderRadius.circular(10.0),
        ),
        child: const Center(
          child: Text(
            '${FerrisWelcomeBackCardConstants.claimButtonFocusedPrefix}${FerrisWelcomeBackCardConstants.claimButtonLabel}${FerrisWelcomeBackCardConstants.claimButtonFocusedSuffix}',
            style: TextStyle(
              fontFamily: 'Roboto',
              fontSize: 13.0,
              fontWeight: FontWeight.w800,
              color: Colors.white,
            ),
          ),
        ),
      ),
    );
  }
}

part of 'ferris_arcade_hud_widgets.dart';

/// End-of-run card: result icon, NEW BEST badge, final score, personal best,
/// clear "Run Earned: +N Shells" + milestone Sparks summary, and Replay CTA.
class ArcadeGameOverCard extends StatelessWidget {
  const ArcadeGameOverCard({
    super.key,
    required this.palette,
    required this.isNewBest,
    required this.currentScore,
    required this.bestScore,
    required this.onPlayAgain,
    this.waveNumber,
    this.payout,
  });

  final FerrisGameThemePalette palette;
  final bool isNewBest;
  final int currentScore;
  final int bestScore;
  final VoidCallback onPlayAgain;
  final int? waveNumber;
  final ArcadeRunPayout? payout;

  @override
  Widget build(BuildContext context) {
    final ArcadeRunPayout? runPayout = payout;
    final int safeScore = currentScore < 0 ? 0 : currentScore;
    final int waveReached = runPayout?.finalWave ??
        waveNumber ??
        TidepoolWaveArchetype.waveNumberForScore(safeScore);
    final int earnedShells = runPayout?.shellsAwarded ?? safeScore;
    final int earnedSparks = runPayout?.sparksAwarded ?? 0;

    return Container(
      key: const Key(FerrisArcadeConstants.gameOverOverlayKey),
      color: Colors.black54,
      alignment: Alignment.center,
      child: SingleChildScrollView(
        padding: const EdgeInsets.symmetric(horizontal: 12.0, vertical: 10.0),
        child: Container(
          constraints: const BoxConstraints(maxWidth: 340.0),
          padding: const EdgeInsets.symmetric(horizontal: 26.0, vertical: 22.0),
          decoration: BoxDecoration(
            color: palette.cardBg,
            borderRadius: BorderRadius.circular(18.0),
            border: Border.all(
              color: isNewBest ? FerrisHudAccents.amber : palette.subtleBorder,
              width: isNewBest ? 1.6 : 1.0,
            ),
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Icon(
                isNewBest
                    ? Icons.emoji_events_rounded
                    : Icons.heart_broken_rounded,
                size: 40.0,
                color:
                    isNewBest ? FerrisHudAccents.amber : FerrisHudAccents.rose,
              ),
              if (isNewBest) ...<Widget>[
                const SizedBox(height: 6.0),
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 10.0,
                    vertical: 3.0,
                  ),
                  decoration: BoxDecoration(
                    color: FerrisHudAccents.amber.withValues(alpha: 0.20),
                    borderRadius: BorderRadius.circular(999.0),
                  ),
                  child: const Text(
                    FerrisArcadeConstants.newBestBadgeLabel,
                    style: TextStyle(
                      color: FerrisHudAccents.amber,
                      fontSize: 11.0,
                      fontWeight: FontWeight.w900,
                      letterSpacing: 0.8,
                    ),
                  ),
                ),
              ],
              const SizedBox(height: 6.0),
              Text(
                '$safeScore',
                key: const Key(FerrisArcadeConstants.finalScoreLabelKey),
                style: TextStyle(
                  color: palette.primaryText,
                  fontSize: ArcadeScoreStyle.finalScoreFontSize,
                  fontWeight: FontWeight.w900,
                  fontFeatures: ArcadeScoreStyle.digits,
                ),
              ),
              _buildBestAndWaveRow(waveReached),
              const SizedBox(height: 12.0),
              _buildPayoutPill(earnedShells, earnedSparks),
              const SizedBox(height: 16.0),
              FilledButton.icon(
                key: const Key(FerrisArcadeConstants.playAgainButtonKey),
                style: FilledButton.styleFrom(
                  backgroundColor: FerrisHudAccents.coral,
                  foregroundColor: Colors.white,
                  padding: const EdgeInsets.symmetric(
                    horizontal: 20.0,
                    vertical: 11.0,
                  ),
                ),
                icon: const Icon(Icons.replay_rounded, size: 18.0),
                label: const Text(
                  FerrisArcadeConstants.playAgainLabel,
                  style: TextStyle(
                    fontWeight: FontWeight.w800,
                    letterSpacing: 0.5,
                  ),
                ),
                onPressed: onPlayAgain,
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildBestAndWaveRow(int waveReached) {
    final int safeBest = bestScore < 0 ? 0 : bestScore;
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        FerrisSvgIcon(
          glyph: FerrisSvgGlyph.trophyCup,
          size: 13.5,
          color: palette.secondaryText,
        ),
        const SizedBox(width: 4.0),
        Text(
          'Best $safeBest · Wave $waveReached',
          style: TextStyle(
            color: palette.secondaryText,
            fontSize: ArcadeScoreStyle.bestFontSize,
            fontWeight: FontWeight.w700,
            fontFeatures: ArcadeScoreStyle.digits,
          ),
        ),
      ],
    );
  }

  Widget _buildPayoutPill(int shellsAwarded, int sparksAwarded) {
    final int safeShells = shellsAwarded < 0 ? 0 : shellsAwarded;
    final int safeSparks = sparksAwarded < 0 ? 0 : sparksAwarded;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12.0, vertical: 7.0),
      decoration: BoxDecoration(
        color: palette.elevatedCardBg,
        borderRadius: BorderRadius.circular(10.0),
      ),
      child: Wrap(
        alignment: WrapAlignment.center,
        crossAxisAlignment: WrapCrossAlignment.center,
        spacing: 8.0,
        runSpacing: 4.0,
        children: <Widget>[
          Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              const FerrisSvgIcon.shell(size: 14.0),
              const SizedBox(width: 4.0),
              Text(
                'Run Earned: +$safeShells Shells',
                key: const Key(FerrisArcadeConstants.payoutRewardPillKey),
                style: TextStyle(
                  color: palette.primaryText,
                  fontSize: 12.0,
                  fontWeight: FontWeight.w800,
                  fontFeatures: ArcadeScoreStyle.digits,
                ),
              ),
            ],
          ),
          if (safeSparks > 0)
            Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                const FerrisSvgIcon.spark(size: 14.0),
                const SizedBox(width: 4.0),
                Text(
                  '+$safeSparks Milestone Sparks',
                  key: const Key(FerrisArcadeConstants.payoutMilestoneBadgeKey),
                  style: const TextStyle(
                    color: FerrisHudAccents.lagoon,
                    fontSize: 12.0,
                    fontWeight: FontWeight.w800,
                    fontFeatures: ArcadeScoreStyle.digits,
                  ),
                ),
              ],
            ),
        ],
      ),
    );
  }
}

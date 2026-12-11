part of 'ferris_pocket_overworld_map.dart';

class _PocketOverworldTooltipPromptBar extends StatelessWidget {
  final OverworldLandmarkKind? facedLandmark;
  final OverworldRouteRival? facedRival;
  final bool isFacingChest;
  final PocketOverworldBiome currentBiome;
  final int playerX;
  final int playerY;
  final int badgeCount;
  final String? objectiveBanner;

  const _PocketOverworldTooltipPromptBar({
    required this.facedLandmark,
    this.facedRival,
    required this.isFacingChest,
    required this.currentBiome,
    required this.playerX,
    required this.playerY,
    this.badgeCount = 0,
    this.objectiveBanner,
  });

  @override
  Widget build(BuildContext context) {
    if (!currentBiome.isUnlocked(badgeCount)) {
      return _buildLockedBiomePrompt();
    }

    if (facedLandmark != null) {
      if (!facedLandmark!.isUnlocked(badgeCount)) {
        return _buildLockedLandmarkPrompt(facedLandmark!);
      }
      return _buildLandmarkPrompt(facedLandmark!);
    }

    if (facedRival != null) {
      return _buildRivalPrompt(facedRival!);
    }

    if (isFacingChest) {
      return _buildChestPrompt();
    }

    if (objectiveBanner != null && objectiveBanner!.isNotEmpty) {
      return Container(
        key: const Key('pocket_overworld_objective_banner'),
        padding: const EdgeInsets.symmetric(horizontal: 6.5, vertical: 3.0),
        color: _OverworldUiConstants.promptBg,
        child: Row(
          children: <Widget>[
            const PocketRpgBadge(
              label: 'GOAL',
              backgroundColor: Color(0xFFF6C945),
              textColor: Color(0xFF101828),
              fontSize: 9.2,
              padding: EdgeInsets.symmetric(horizontal: 5.0, vertical: 2.0),
            ),
            const SizedBox(width: 5.5),
            Expanded(
              child: PocketScaleDownText(
                objectiveBanner!,
                fontSize: _OverworldUiConstants.fontPrompt,
                color: _OverworldUiConstants.goldTag,
                alignment: Alignment.centerLeft,
              ),
            ),
          ],
        ),
      );
    }

    final String wildSummary = currentBiome.wildPool
        .map((MultiverseFerrisId s) => s.displayName)
        .join(' • ');

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 6.5, vertical: 3.0),
      color: _OverworldUiConstants.promptBg,
      child: Row(
        children: <Widget>[
          Expanded(
            child: PocketScaleDownText(
              '($playerX,$playerY) ${currentBiome.name}: $wildSummary',
              fontSize: _OverworldUiConstants.fontPrompt,
              color: const Color(0xFFF8FCEF),
              alignment: Alignment.centerLeft,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildRivalPrompt(OverworldRouteRival rival) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 6.5, vertical: 3.0),
      color: _OverworldUiConstants.ink,
      child: Row(
        children: <Widget>[
          PocketRpgBadge(
            label: rival.tag,
            backgroundColor: const Color(0xFFDC2626),
            textColor: Colors.white,
            fontSize: 9.5,
            padding: const EdgeInsets.symmetric(horizontal: 4.5, vertical: 1.5),
          ),
          const SizedBox(width: 5.5),
          Expanded(
            child: PocketScaleDownText(
              '> [A] CHALLENGE ${rival.name} (${rival.species.displayName})!',
              fontSize: _OverworldUiConstants.fontPrompt,
              color: _OverworldUiConstants.goldTag,
              alignment: Alignment.centerLeft,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildLockedBiomePrompt() {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 6.5, vertical: 3.0),
      color: const Color(0xFF450A0A),
      child: Row(
        children: <Widget>[
          const PocketRpgBadge(
            label: 'LOCKED',
            backgroundColor: Color(0xFFDC2626),
            textColor: Colors.white,
            fontSize: 9.0,
            padding: EdgeInsets.symmetric(horizontal: 4.0, vertical: 1.5),
          ),
          const SizedBox(width: 5.5),
          Expanded(
            child: PocketScaleDownText(
              'LOCKED: ${currentBiome.name} REQUIRES ${currentBiome.requiredBadges} ${currentBiome.requiredBadges == 1 ? "BADGE" : "BADGES"}!',
              fontSize: _OverworldUiConstants.fontPrompt,
              color: const Color(0xFFFCA5A5),
              alignment: Alignment.centerLeft,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildLockedLandmarkPrompt(OverworldLandmarkKind landmark) {
    final int req = landmark.requiredBadges;
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 6.5, vertical: 3.0),
      color: const Color(0xFF450A0A),
      child: Row(
        children: <Widget>[
          const PocketRpgBadge(
            label: 'LOCKED',
            backgroundColor: Color(0xFFDC2626),
            textColor: Colors.white,
            fontSize: 9.0,
            padding: EdgeInsets.symmetric(horizontal: 4.0, vertical: 1.5),
          ),
          const SizedBox(width: 5.5),
          Expanded(
            child: PocketScaleDownText(
              'LOCKED: ${landmark.name} REQUIRES $req ${req == 1 ? "BADGE" : "BADGES"}!',
              fontSize: _OverworldUiConstants.fontPrompt,
              color: const Color(0xFFFCA5A5),
              alignment: Alignment.centerLeft,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildLandmarkPrompt(OverworldLandmarkKind landmark) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 6.5, vertical: 3.0),
      color: _OverworldUiConstants.ink,
      child: Row(
        children: <Widget>[
          PocketRpgBadge(
            label: landmark.tag,
            backgroundColor: landmark.badgeColor,
            textColor: Colors.white,
            fontSize: 9.5,
            padding: const EdgeInsets.symmetric(horizontal: 4.5, vertical: 1.5),
          ),
          const SizedBox(width: 5.5),
          Expanded(
            child: PocketScaleDownText(
              landmark.tooltipPrompt,
              fontSize: _OverworldUiConstants.fontPrompt,
              color: _OverworldUiConstants.goldTag,
              alignment: Alignment.centerLeft,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildChestPrompt() {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 6.5, vertical: 3.0),
      color: _OverworldUiConstants.ink,
      child: const Row(
        children: <Widget>[
          PocketRpgBadge(
            label: 'CHEST',
            backgroundColor: Color(0xFFF59E0B),
            textColor: _OverworldUiConstants.ink,
            fontSize: 9.5,
            padding: EdgeInsets.symmetric(horizontal: 4.5, vertical: 1.5),
          ),
          SizedBox(width: 5.5),
          Expanded(
            child: PocketScaleDownText(
              '> [A] OPEN TIDEPOOL TREASURE CHEST • REAP BUCKS & PODS',
              fontSize: _OverworldUiConstants.fontPrompt,
              color: _OverworldUiConstants.goldTag,
              alignment: Alignment.centerLeft,
            ),
          ),
        ],
      ),
    );
  }
}

class _PocketOverworldTileCell extends StatelessWidget {
  final int gx;
  final int gy;
  final bool isPlayer;
  final bool isFacedTile;
  final int facingX;
  final int facingY;
  final bool hasTreasureChest;
  final OverworldRouteRival? routeRival;
  final bool isRivalDefeated;
  final MultiverseFerrisId leadFerris;
  final PocketOverworldBiome biome;
  final int badgeCount;
  final bool isBiomeLocked;
  final bool useCompactLockBadges;
  final VoidCallback onTap;

  const _PocketOverworldTileCell({
    required this.gx,
    required this.gy,
    required this.isPlayer,
    required this.isFacedTile,
    required this.facingX,
    required this.facingY,
    required this.hasTreasureChest,
    this.routeRival,
    this.isRivalDefeated = false,
    required this.leadFerris,
    required this.biome,
    this.badgeCount = 0,
    this.isBiomeLocked = false,
    this.useCompactLockBadges = false,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final OverworldLandmarkKind? landmark =
        OverworldLandmarkKind.findAt(gx, gy);
    final bool isCenter = landmark == OverworldLandmarkKind.center;
    final bool isDexLab = landmark == OverworldLandmarkKind.dexLab;
    final bool isMart = landmark == OverworldLandmarkKind.mart;
    final bool isRocket = landmark == OverworldLandmarkKind.specs;
    final bool isGym = landmark == OverworldLandmarkKind.gym ||
        landmark == OverworldLandmarkKind.abyssGym ||
        landmark == OverworldLandmarkKind.volcanicGym;
    final bool isKelp = PocketOverworldLayout.isKelpAt(gx, gy);
    final int? gateReq = PocketOverworldLayout.signpostGateRequiredBadges(
      gx,
      gy,
    );
    final bool showBridgeSignpost = gateReq != null && badgeCount < gateReq;

    final String? landmarkTag = landmark?.tag ??
        (routeRival != null && !isRivalDefeated ? routeRival!.tag : null) ??
        (hasTreasureChest ? 'CHEST' : null);

    return GestureDetector(
      key: Key('pocket_wild_tile_${gx}_$gy'),
      behavior: HitTestBehavior.opaque,
      excludeFromSemantics:
          isPlayer && landmarkTag == null && !showBridgeSignpost,
      onTap: onTap,
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints tileBox) {
          final bool compactTile =
              tileBox.maxWidth < _OverworldUiConstants.tileCompactBreakpoint;
          final Size spriteSize = compactTile
              ? _OverworldUiConstants.spriteCompact
              : _OverworldUiConstants.spriteStandard;

          return Stack(
            fit: StackFit.expand,
            alignment: Alignment.center,
            children: <Widget>[
              CustomPaint(
                painter: RetroOverworldTilePainter(
                  gx: gx,
                  gy: gy,
                  isPlayer: isPlayer,
                  isCenter: isCenter,
                  isDexLab: isDexLab,
                  isMart: isMart,
                  isRocket: isRocket,
                  isGym: isGym,
                  isKelp: isKelp,
                  hasTreasureChest: hasTreasureChest,
                  hasRival: routeRival != null && !isRivalDefeated,
                  isBridgeGate: gateReq != null && !isRocket,
                ),
              ),
              if (isBiomeLocked && !isPlayer) _buildSoftLockedTint(),
              if (showBridgeSignpost)
                _buildSignpostGateBadge(gateReq, compactTile),
              if (isFacedTile && !isPlayer) _buildFacedBorderOverlay(),
              if (landmarkTag != null && !showBridgeSignpost)
                _buildLandmarkTagPill(landmarkTag, compactTile),
              if (isPlayer)
                ..._buildPlayerOverlays(isKelp: isKelp, spriteSize: spriteSize),
            ],
          );
        },
      ),
    );
  }

  Widget _buildSoftLockedTint() {
    return Positioned.fill(
      child: IgnorePointer(
        child: Container(
          color: const Color(0x38101810),
        ),
      ),
    );
  }

  Widget _buildSignpostGateBadge(int requiredBadges, bool compactTile) {
    final String fullLabel =
        requiredBadges == 1 ? 'Need 1 Badge' : 'Need $requiredBadges Badges';
    final String label = useCompactLockBadges ? '🔒$requiredBadges' : fullLabel;
    return Positioned(
      left: 2.0,
      right: 2.0,
      bottom: 2.0,
      child: IgnorePointer(
        child: Semantics(
          label: fullLabel,
          child: Center(
            child: Container(
              key: Key('pocket_bridge_gate_${gx}_$gy'),
              padding: EdgeInsets.symmetric(
                horizontal: useCompactLockBadges ? 3.0 : 4.0,
                vertical: useCompactLockBadges ? 1.5 : 2.0,
              ),
              decoration: BoxDecoration(
                color: const Color(0xFF78350F),
                border: Border.all(
                  color: const Color(0xFFFDE68A),
                  width: 1.4,
                ),
              ),
              child: PocketScaleDownText(
                label,
                fontSize: compactTile ? 7.5 : 8.2,
                color: const Color(0xFFFEF3C7),
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildFacedBorderOverlay() {
    return Positioned.fill(
      child: IgnorePointer(
        child: Container(
          decoration: BoxDecoration(
            border: Border.all(
              color: _OverworldUiConstants.facingGaze,
              width: 2.0,
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildLandmarkTagPill(String landmarkTag, bool compactTile) {
    return Positioned(
      bottom: 2.0,
      left: 3.0,
      right: 3.0,
      child: Center(
        child: Container(
          padding: const EdgeInsets.symmetric(
            horizontal: 4.0,
            vertical: 1.0,
          ),
          color: isFacedTile
              ? _OverworldUiConstants.facingGaze
              : _OverworldUiConstants.ink,
          child: PocketScaleDownText(
            landmarkTag,
            fontSize: compactTile
                ? _OverworldUiConstants.fontTagCompact
                : _OverworldUiConstants.fontTagStandard,
            color: isFacedTile
                ? _OverworldUiConstants.ink
                : _OverworldUiConstants.goldTag,
          ),
        ),
      ),
    );
  }

  List<Widget> _buildPlayerOverlays({
    required bool isKelp,
    required Size spriteSize,
  }) {
    return <Widget>[
      Positioned.fill(
        child: CustomPaint(
          painter: _OverworldPlayerEffectsPainter(
            facingX: facingX,
            facingY: facingY,
            isKelp: isKelp,
            isStepping: isFacedTile || isKelp,
          ),
        ),
      ),
      Center(
        child: CustomPaint(
          size: spriteSize,
          painter: FerrisMultiverseSvgPainter(
            species: leadFerris,
            retroLcdTint: true,
            flipHorizontal: facingX < 0,
          ),
        ),
      ),
      Positioned(
        top: 2.0,
        right: 2.0,
        child: _FacingDirectionIndicator(
          facingX: facingX,
          facingY: facingY,
        ),
      ),
    ];
  }
}

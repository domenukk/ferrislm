import 'package:flutter/material.dart';

import '../../../core/constants/reef_foundry_constants.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../providers/reef_tide_run.dart';
import 'reef_foundry_dock_glyphs.dart';
import 'reef_foundry_status_pills.dart';

export 'reef_foundry_dock_glyphs.dart';
export 'reef_foundry_status_pills.dart';

const double kCompactWidthBreakpoint = 680.0;
const double kDesktopDockMaxWidth = 780.0;
const double kDesktopDockHeight = 56.0;
const double kMobileDockRowHeight = 40.0;

/// Bottom station construction dock and Tide Run drafted strategy cards bar (`L151.D.3`).
class ReefFoundryControlsBar extends StatelessWidget {
  const ReefFoundryControlsBar({
    super.key,
    required this.palette,
    required this.game,
    required this.notifier,
    this.tideRunState,
    this.selectedTideCard,
    this.onSelectTideCard,
    this.onPlaceStream,
    this.onSelectDraftCard,
    this.onConfirmDraftCard,
    this.onUpgradeStation,
    this.onCashOutTideRun,
    this.onExitTideRun,
  });

  final FerrisGameThemePalette palette;
  final FerrisGameState game;
  final ReefFoundryActionHandler notifier;
  final TideRunState? tideRunState;
  final DraftCardKind? selectedTideCard;
  final ValueChanged<DraftCardKind?>? onSelectTideCard;
  final void Function(int col, int row, GridDirection direction)? onPlaceStream;
  final ValueChanged<int>? onSelectDraftCard;
  final VoidCallback? onConfirmDraftCard;
  final void Function(int col, int row)? onUpgradeStation;
  final VoidCallback? onCashOutTideRun;
  final VoidCallback? onExitTideRun;

  static const List<ReefNodeKind> dockItems = <ReefNodeKind>[
    ReefNodeKind.harvester,
    ReefNodeKind.conveyor,
    ReefNodeKind.quantizer,
    ReefNodeKind.splitter,
    ReefNodeKind.turret,
    ReefNodeKind.capacitor,
    ReefNodeKind.prism,
    ReefNodeKind.moeRouter,
  ];

  static String dockItemShortTitle(ReefNodeKind kind) => switch (kind) {
        ReefNodeKind.harvester => 'Clam',
        ReefNodeKind.conveyor => 'Current',
        ReefNodeKind.quantizer => 'Coral',
        ReefNodeKind.splitter => 'Eddy',
        ReefNodeKind.turret => 'Anemone',
        ReefNodeKind.capacitor => 'Geyser',
        ReefNodeKind.prism => 'Prism',
        ReefNodeKind.moeRouter => 'Tide Gate',
        ReefNodeKind.empty => 'Clear',
        ReefNodeKind.coreNest => 'Ferris Cove',
      };

  static String dockItemPlayfulRole(ReefNodeKind kind) => switch (kind) {
        ReefNodeKind.harvester => 'Spawn',
        ReefNodeKind.conveyor => 'Flow',
        ReefNodeKind.quantizer =>
          '×${FerrisGameConstants.quantizerMultiplierBase.toStringAsFixed(1)}',
        ReefNodeKind.splitter => 'Split',
        ReefNodeKind.turret => '3×3',
        ReefNodeKind.capacitor => '2× Area',
        ReefNodeKind.prism =>
          '×${FerrisGameConstants.prismMultiplierBase.toStringAsFixed(1)}',
        ReefNodeKind.moeRouter => '2× Clone',
        ReefNodeKind.empty => 'Erase',
        ReefNodeKind.coreNest => 'Cove',
      };

  static String dockItemPlayfulExplanation(ReefNodeKind kind) => switch (kind) {
        ReefNodeKind.harvester =>
          'Pearl Clam — spawns fresh sea pearls onto the outgoing current',
        ReefNodeKind.conveyor =>
          'Ocean Current — connects reef stations at +60% flow speed',
        ReefNodeKind.quantizer =>
          'Sun Coral — refines passing pearls by ×${FerrisGameConstants.quantizerMultiplierBase.toStringAsFixed(1)} (+20% beside twin Coral)',
        ReefNodeKind.splitter =>
          'Eddy Splitter — alternates pearls across 2 channels (+35% neighbor speed)',
        ReefNodeKind.turret =>
          'Sea Anemone — guards a 3×3 radius, zapping Sea Urchins into ×4 Golden Pearls (+${FerrisGameConstants.turretZapBonusSparks} Sparks)',
        ReefNodeKind.capacitor =>
          'Thermal Geyser — clears neighbor congestion, boosts offline lane yield (+45%), and charges a board-wide 2× Tidal Surge',
        ReefNodeKind.prism =>
          'Sea Prism — refines passing pearls by ×${FerrisGameConstants.prismMultiplierBase.toStringAsFixed(1)} (+${FerrisGameConstants.prismMultiplierPerLevel.toStringAsFixed(2)}×/Lv, +20% beside twin Prism) & yields +1 Spark on refined ≥4× pearls',
        ReefNodeKind.moeRouter =>
          'Tide Gate — boosts pearls ×${FerrisGameConstants.moeRouterMultiplierBase.toStringAsFixed(1)} and clones a twin onto a side current (3× when fed by a Geyser)',
        ReefNodeKind.empty => 'Recycles a reef station for +50% Shells',
        ReefNodeKind.coreNest =>
          'Ferris Cove — deliver refined pearls here for Shells, Sparks & XP',
      };

  static Color _accentForTideCard(DraftCardKind card) => switch (card) {
        DraftCardKind.streams => ReefFoundryConstants.tealLineColor,
        DraftCardKind.coral => ReefFoundryConstants.amberLineColor,
        DraftCardKind.fork => ReefFoundryConstants.ochreAccentColor,
        DraftCardKind.guard => ReefFoundryConstants.warningRoseColor,
        DraftCardKind.geyser => ReefFoundryConstants.tealLineColor,
        DraftCardKind.prism => ReefFoundryConstants.violetLineColor,
        DraftCardKind.moe => ReefFoundryConstants.violetLineColor,
        DraftCardKind.upgrade => const Color(0xFF34D399),
        DraftCardKind.dredge => ReefFoundryConstants.coralLineColor,
      };

  static FerrisSvgGlyph _glyphForUtilityCard(DraftCardKind card) =>
      switch (card) {
        DraftCardKind.upgrade => FerrisSvgGlyph.upgradeChevrons,
        DraftCardKind.dredge => FerrisSvgGlyph.eraseCross,
        _ => FerrisSvgGlyph.waveTide,
      };

  @override
  Widget build(BuildContext context) {
    final TideRunState? activeTide = tideRunState;
    if (activeTide != null) {
      return _buildActiveTideRunBar(context, activeTide);
    }
    if (MediaQuery.sizeOf(context).width < kCompactWidthBreakpoint) {
      return Column(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          _buildMobileDockRow(dockItems.sublist(0, 4)),
          const SizedBox(height: 3.0),
          _buildMobileDockRow(dockItems.sublist(4, 8)),
        ],
      );
    }
    return Center(
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: kDesktopDockMaxWidth),
        child: SizedBox(
          height: kDesktopDockHeight,
          child: Row(
            children: <Widget>[
              for (final kind in dockItems)
                Expanded(
                  child: _buildDesktopDockMedallion(kind: kind),
                ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildActiveTideRunBar(
    BuildContext context,
    TideRunState activeTide,
  ) {
    final bool isCompact =
        MediaQuery.sizeOf(context).width < kCompactWidthBreakpoint;
    final List<MapEntry<DraftCardKind, int>> playableCards = activeTide
        .ownedCards.entries
        .where((e) => e.key != DraftCardKind.streams && e.value > 0)
        .toList(growable: false);
    final bool streamsSelected = selectedTideCard == null;

    return Center(
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: kDesktopDockMaxWidth),
        child: Container(
          height: isCompact ? 50.0 : 52.0,
          padding: const EdgeInsets.symmetric(horizontal: 8.0),
          decoration: BoxDecoration(
            color: palette.cardBg.withValues(alpha: 0.78),
            borderRadius: BorderRadius.circular(12.0),
          ),
          child: Row(
            children: <Widget>[
              GestureDetector(
                key: const Key('reef_tide_streams_chip'),
                behavior: HitTestBehavior.opaque,
                onTap: () => onSelectTideCard?.call(null),
                child: Container(
                  constraints: const BoxConstraints(
                    minWidth: ReefFoundryConstants.minTouchTargetExtent,
                    minHeight: ReefFoundryConstants.minTouchTargetExtent,
                  ),
                  alignment: Alignment.center,
                  padding: const EdgeInsets.symmetric(
                    horizontal: 10.0,
                    vertical: 6.0,
                  ),
                  decoration: BoxDecoration(
                    color: streamsSelected
                        ? const Color(0xFF4EB8B2).withValues(alpha: 0.22)
                        : palette.elevatedCardBg.withValues(alpha: 0.55),
                    borderRadius: BorderRadius.circular(999.0),
                  ),
                  child: Text(
                    'Streams: ${activeTide.availableStreams}',
                    style: TextStyle(
                      fontFamily: kFontFamilyRoboto,
                      fontSize: 11.2,
                      fontWeight: FontWeight.w700,
                      color: activeTide.availableStreams > 0
                          ? (streamsSelected
                              ? const Color(0xFF4EB8B2)
                              : palette.primaryText)
                          : palette.secondaryText,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
                ),
              ),
              const SizedBox(width: 8.0),
              Expanded(
                child: playableCards.isEmpty
                    ? Text(
                        isCompact
                            ? 'Drag Clams → Cove · Draft weekly'
                            : 'Drag between Clams & Ferris Cove before rings fill · Draft cards weekly',
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(
                          fontFamily: kFontFamilyRoboto,
                          fontSize: 11.2,
                          fontWeight: FontWeight.w500,
                          color: palette.secondaryText,
                        ),
                      )
                    : SingleChildScrollView(
                        scrollDirection: Axis.horizontal,
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: <Widget>[
                            for (final MapEntry<DraftCardKind, int> entry
                                in playableCards)
                              Padding(
                                padding: const EdgeInsets.only(right: 6.0),
                                child: _buildTideDraftCardChip(
                                  card: entry.key,
                                  count: entry.value,
                                  isSelected: selectedTideCard == entry.key,
                                ),
                              ),
                          ],
                        ),
                      ),
              ),
              if (onCashOutTideRun != null) ...<Widget>[
                const SizedBox(width: 6.0),
                Tooltip(
                  message:
                      '${ReefFoundryConstants.labelFinishCashOut} — bank XP, Sparks & Stars',
                  child: GestureDetector(
                    key: const Key(
                      ReefFoundryConstants.tideRunCashOutButtonKey,
                    ),
                    behavior: HitTestBehavior.opaque,
                    onTap: onCashOutTideRun,
                    child: Container(
                      constraints: const BoxConstraints(
                        minWidth: ReefFoundryConstants.minTouchTargetExtent,
                        minHeight: ReefFoundryConstants.minTouchTargetExtent,
                      ),
                      alignment: Alignment.center,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 9.0,
                        vertical: 6.0,
                      ),
                      decoration: BoxDecoration(
                        color: ReefFoundryConstants.amberLineColor
                            .withValues(alpha: palette.isDark ? 0.24 : 0.18),
                        borderRadius: BorderRadius.circular(8.0),
                      ),
                      child: Text(
                        isCompact
                            ? ReefFoundryConstants.labelCashOut
                            : ReefFoundryConstants.labelFinishCashOut,
                        style: TextStyle(
                          fontFamily: kFontFamilyRoboto,
                          fontSize: 10.8,
                          fontWeight: FontWeight.w800,
                          color: palette.isDark
                              ? ReefFoundryConstants.goldHighlightColor
                              : const Color(0xFF9A3412),
                        ),
                      ),
                    ),
                  ),
                ),
              ],
              if (onExitTideRun != null) ...<Widget>[
                const SizedBox(width: 6.0),
                GestureDetector(
                  key: const Key('reef_tide_run_exit_button'),
                  behavior: HitTestBehavior.opaque,
                  onTap: onExitTideRun,
                  child: Container(
                    constraints: const BoxConstraints(
                      minWidth: ReefFoundryConstants.minTouchTargetExtent,
                      minHeight: ReefFoundryConstants.minTouchTargetExtent,
                    ),
                    alignment: Alignment.center,
                    padding: const EdgeInsets.symmetric(
                      horizontal: 9.0,
                      vertical: 6.0,
                    ),
                    decoration: BoxDecoration(
                      color: palette.scaffoldBg.withValues(alpha: 0.65),
                      borderRadius: BorderRadius.circular(8.0),
                    ),
                    child: Text(
                      ReefFoundryConstants.labelSandbox,
                      style: TextStyle(
                        fontFamily: kFontFamilyRoboto,
                        fontSize: 10.8,
                        fontWeight: FontWeight.w700,
                        color: palette.primaryText,
                      ),
                    ),
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildTideDraftCardChip({
    required DraftCardKind card,
    required int count,
    required bool isSelected,
  }) {
    final Color accent = _accentForTideCard(card);
    return Tooltip(
      message: '${card.displayName} (×$count) — ${card.description}',
      child: GestureDetector(
        key: Key('${ReefFoundryConstants.tideCardKeyPrefix}${card.id}'),
        behavior: HitTestBehavior.opaque,
        onTap: () => onSelectTideCard?.call(isSelected ? null : card),
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 140),
          constraints: const BoxConstraints(
            minWidth: ReefFoundryConstants.minTouchTargetExtent,
            minHeight: ReefFoundryConstants.minTouchTargetExtent,
          ),
          alignment: Alignment.center,
          padding: const EdgeInsets.symmetric(horizontal: 9.0, vertical: 6.0),
          decoration: BoxDecoration(
            color: isSelected
                ? accent.withValues(alpha: palette.isDark ? 0.28 : 0.20)
                : palette.elevatedCardBg.withValues(alpha: 0.72),
            borderRadius: BorderRadius.circular(9.0),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              SizedBox(
                width: 17.0,
                height: 17.0,
                child: card.nodeKind != null
                    ? CustomPaint(
                        painter:
                            MiniMetroDockGlyphPainter(kind: card.nodeKind!),
                      )
                    : FerrisSvgIcon(
                        glyph: _glyphForUtilityCard(card),
                        size: 14.0,
                        color: accent,
                      ),
              ),
              const SizedBox(width: 5.0),
              Text(
                card.effectBadge,
                style: TextStyle(
                  fontFamily: kFontFamilyRoboto,
                  fontSize: 10.5,
                  fontWeight: isSelected ? FontWeight.w800 : FontWeight.w700,
                  color: isSelected ? accent : palette.primaryText,
                ),
              ),
              const SizedBox(width: 4.0),
              Container(
                padding:
                    const EdgeInsets.symmetric(horizontal: 4.5, vertical: 1.0),
                decoration: BoxDecoration(
                  color: accent.withValues(alpha: 0.22),
                  borderRadius: BorderRadius.circular(999.0),
                ),
                child: Text(
                  '×$count',
                  style: TextStyle(
                    fontFamily: kFontFamilyRoboto,
                    fontSize: 9.5,
                    fontWeight: FontWeight.w800,
                    color: accent,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildMobileDockRow(List<ReefNodeKind> items) {
    return SizedBox(
      height: kMobileDockRowHeight,
      child: Row(
        children: <Widget>[
          for (final kind in items)
            Expanded(
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 2.5),
                child: _buildCompactMobileDockCard(kind: kind),
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildCompactMobileDockCard({required ReefNodeKind kind}) {
    final bool isSelected = game.selectedBuildKind == kind;
    final bool isLocked = kind.unlockLevel > game.level;
    final bool canAfford = !isLocked && game.computeTokens >= kind.tokenCost;
    final String subLabel = isLocked
        ? 'Lv.${kind.unlockLevel}'
        : '${dockItemPlayfulRole(kind)} · ${kind.tokenCost}';
    return Opacity(
      opacity: (isLocked || canAfford) ? 1.0 : 0.58,
      child: GestureDetector(
        key: Key('ferris_palette_${kind.wireName}'),
        behavior: HitTestBehavior.opaque,
        onTap: () => notifier.selectBuildNodeKind(kind),
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 160),
          padding: const EdgeInsets.symmetric(horizontal: 5.5, vertical: 3.0),
          decoration: BoxDecoration(
            color: isSelected
                ? Color.alphaBlend(
                    kind.accentColor.withValues(
                      alpha: palette.isDark ? 0.25 : 0.16,
                    ),
                    palette.cardBg,
                  )
                : palette.cardBg.withValues(alpha: 0.55),
            borderRadius: BorderRadius.circular(10.0),
            border: isSelected
                ? Border.all(
                    color: kind.accentColor,
                    width: 1.5,
                  )
                : null,
          ),
          child: Row(
            children: <Widget>[
              SizedBox(
                width: 21.0,
                height: 21.0,
                child: isLocked
                    ? Icon(
                        Icons.lock_outline_rounded,
                        size: 13.0,
                        color: palette.secondaryText,
                      )
                    : CustomPaint(
                        painter: MiniMetroDockGlyphPainter(kind: kind),
                      ),
              ),
              const SizedBox(width: 4.0),
              Expanded(
                child: FittedBox(
                  fit: BoxFit.scaleDown,
                  alignment: Alignment.centerLeft,
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: <Widget>[
                      Text(
                        dockItemShortTitle(kind),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(
                          fontFamily: kFontFamilyRoboto,
                          fontSize: 10.0,
                          fontWeight:
                              isSelected ? FontWeight.w700 : FontWeight.w600,
                          color: isLocked
                              ? palette.secondaryText
                              : (isSelected
                                  ? palette.primaryText
                                  : palette.secondaryText),
                        ),
                      ),
                      Text(
                        subLabel,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(
                          fontFamily: kFontFamilyRoboto,
                          fontSize: 8.5,
                          fontWeight: FontWeight.w500,
                          color: isSelected
                              ? kind.accentColor
                              : palette.secondaryText,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildDesktopDockMedallion({required ReefNodeKind kind}) {
    final bool isSelected = game.selectedBuildKind == kind;
    final bool isLocked = kind.unlockLevel > game.level;
    final bool canAfford = !isLocked && game.computeTokens >= kind.tokenCost;
    final String subLabel = isLocked
        ? 'Lv.${kind.unlockLevel}'
        : '${dockItemPlayfulRole(kind)} · ${kind.tokenCost}';
    return Tooltip(
      message:
          '${kind.displayName} (${kind.tokenCost} Shells) — ${dockItemPlayfulExplanation(kind)}',
      child: Opacity(
        opacity: (isLocked || canAfford) ? 1.0 : 0.58,
        child: GestureDetector(
          key: Key('ferris_palette_${kind.wireName}'),
          behavior: HitTestBehavior.opaque,
          onTap: () => notifier.selectBuildNodeKind(kind),
          child: FittedBox(
            fit: BoxFit.scaleDown,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              mainAxisAlignment: MainAxisAlignment.center,
              children: <Widget>[
                AnimatedContainer(
                  duration: const Duration(milliseconds: 180),
                  width: isSelected ? 32.0 : 28.0,
                  height: isSelected ? 32.0 : 28.0,
                  decoration: BoxDecoration(
                    shape: BoxShape.circle,
                    color: isSelected
                        ? kind.accentColor.withValues(alpha: 0.20)
                        : palette.cardBg.withValues(alpha: 0.55),
                    border: isSelected
                        ? Border.all(
                            color: kind.accentColor,
                            width: 1.8,
                          )
                        : null,
                  ),
                  child: isLocked
                      ? Icon(
                          Icons.lock_outline_rounded,
                          size: isSelected ? 15.0 : 13.5,
                          color: palette.secondaryText,
                        )
                      : Padding(
                          padding: const EdgeInsets.all(4.0),
                          child: CustomPaint(
                            painter: MiniMetroDockGlyphPainter(kind: kind),
                          ),
                        ),
                ),
                const SizedBox(height: 2.0),
                Text(
                  dockItemShortTitle(kind),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontFamily: kFontFamilyRoboto,
                    fontSize: 10.0,
                    fontWeight: isSelected ? FontWeight.w700 : FontWeight.w600,
                    color: isLocked
                        ? palette.secondaryText
                        : (isSelected
                            ? palette.primaryText
                            : palette.secondaryText),
                  ),
                ),
                Text(
                  subLabel,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontFamily: kFontFamilyRoboto,
                    fontSize: 8.5,
                    fontWeight: FontWeight.w500,
                    color:
                        isSelected ? kind.accentColor : palette.secondaryText,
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

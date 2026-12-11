import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/ferris_game_portal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../providers/ferris_game_provider.dart';
import 'ferris_wardrobe_widgets.dart';

export '../../../core/constants/ferris_wardrobe_constants.dart';
export 'ferris_sessions_view.dart';
export 'ferris_wardrobe_widgets.dart';

/// Visual Wardrobe Studio: a hero pedestal wearing the live loadout plus
/// distinct labeled Style actions (`Randomize`, `Reset Look`, `Dance Preview`)
/// and uniform `"None"` labels across Hat, Hair, and Gear.
/// Save Slots & Vault live in the Portal header button.
class FerrisWardrobeView extends ConsumerStatefulWidget {
  const FerrisWardrobeView({super.key});

  @override
  ConsumerState<FerrisWardrobeView> createState() => _FerrisWardrobeViewState();
}

class _FerrisWardrobeViewState extends ConsumerState<FerrisWardrobeView> {
  static const int _hatSeedDivisor = 7;
  static const int _hairSeedDivisor = 13;
  static const int _accSeedDivisor = 29;
  static const String _noneSlotLabel = 'None';
  static const String _randomizeLabel = 'Randomize';
  static const String _resetLookLabel = 'Reset Look';
  static const String _dancePreviewLabel = 'Dance Preview';
  static const String _noDancingLabel = 'No Dancing';
  static const double _mobileHeroExtraTopPadding = 6.0;

  static String _hatLabel(FerrisHatVariant hat) =>
      hat == FerrisHatVariant.none ? _noneSlotLabel : hat.displayName;

  static String _hairLabel(FerrisHairVariant hair) =>
      hair == FerrisHairVariant.none ? _noneSlotLabel : hair.displayName;

  static String _accessoryLabel(FerrisAccessoryVariant acc) =>
      acc == FerrisAccessoryVariant.none ? _noneSlotLabel : acc.displayName;

  void _rollRandomStyle(FerrisGameState game, FerrisGameNotifier notifier) {
    final int seed = DateTime.now().microsecondsSinceEpoch ^
        game.equippedCosmetics.hashCode ^
        game.simulationTick;
    final List<FerrisShellColorVariant> shells = FerrisShellColorVariant.values
        .where(
          (s) =>
              game.unlockedShellColors.contains(s) ||
              game.level >= s.unlockLevel ||
              game.petInteractionsCount >= s.petUnlockThreshold,
        )
        .toList();
    final List<FerrisHatVariant> hats = FerrisHatVariant.values
        .where(
          (h) => game.unlockedHats.contains(h) || game.level >= h.unlockLevel,
        )
        .toList();
    final List<FerrisHairVariant> hairs = FerrisHairVariant.values
        .where(
          (h) => game.unlockedHair.contains(h) || game.level >= h.unlockLevel,
        )
        .toList();
    final List<FerrisAccessoryVariant> accs = FerrisAccessoryVariant.values
        .where(
          (a) =>
              game.unlockedAccessories.contains(a) ||
              game.level >= a.unlockLevel,
        )
        .toList();

    if (shells.isNotEmpty) {
      notifier.selectOrUnlockShellColor(shells[seed.abs() % shells.length]);
    }
    if (hats.isNotEmpty) {
      notifier.selectOrUnlockHat(
        hats[(seed.abs() ~/ _hatSeedDivisor) % hats.length],
      );
    }
    if (hairs.isNotEmpty) {
      notifier.selectOrUnlockHair(
        hairs[(seed.abs() ~/ _hairSeedDivisor) % hairs.length],
      );
    }
    if (accs.isNotEmpty) {
      notifier.selectOrUnlockAccessory(
        accs[(seed.abs() ~/ _accSeedDivisor) % accs.length],
      );
    }
  }

  Widget _buildHeroSection({
    required BuildContext context,
    required FerrisGameState game,
    required FerrisGameNotifier notifier,
    required FerrisGameThemePalette palette,
    required int unlockedCount,
    required int totalCount,
  }) {
    final bool isStill =
        game.equippedCosmetics.activePose == FerrisCompanionPose.still;
    final bool isCompactViewport = MediaQuery.sizeOf(context).width <
        FerrisGamePortalConstants.touchControlsBreakpoint;
    final double heroTopPadding = FerrisWardrobeConstants.titleGap +
        (isCompactViewport ? _mobileHeroExtraTopPadding : 0.0);
    return Padding(
      padding: EdgeInsets.fromLTRB(
        FerrisWardrobeConstants.surfacePadding,
        heroTopPadding,
        FerrisWardrobeConstants.surfacePadding,
        FerrisWardrobeConstants.headerBottomPadding,
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          HeroPedestal(game: game, palette: palette),
          const SizedBox(height: FerrisWardrobeConstants.pedestalBottomGap),
          FittedBox(
            fit: BoxFit.scaleDown,
            child: Row(
              mainAxisAlignment: MainAxisAlignment.center,
              children: <Widget>[
                ActiveLoadoutSynergyStrip(
                  worn: game.equippedCosmetics,
                  unlockedCount: unlockedCount,
                  totalCount: totalCount,
                  palette: palette,
                ),
                const SizedBox(width: 10.0),
                _labeledActionBtn(
                  key: FerrisWardrobeConstants.rollStyleButtonKey,
                  svgGlyph: FerrisSvgGlyph.diceRoll,
                  label: _randomizeLabel,
                  tooltip: _randomizeLabel,
                  fg: palette.primaryText,
                  iconColor: palette.secondaryText,
                  palette: palette,
                  onPressed: () => _rollRandomStyle(game, notifier),
                ),
                const SizedBox(width: 6.0),
                _labeledActionBtn(
                  key: FerrisWardrobeConstants.resetNothingButtonKey,
                  svgGlyph: FerrisSvgGlyph.rotateCw,
                  label: _resetLookLabel,
                  tooltip: FerrisWardrobeConstants.resetToNothingTooltip,
                  fg: palette.primaryText,
                  iconColor: palette.secondaryText,
                  palette: palette,
                  onPressed: notifier.resetCosmeticsToNothing,
                ),
                const SizedBox(width: 6.0),
                _labeledActionBtn(
                  key: FerrisWardrobeConstants.noDancingButtonKey,
                  svgGlyph: isStill
                      ? FerrisSvgGlyph.noDancing
                      : FerrisSvgGlyph.dancingOn,
                  label: isStill ? _noDancingLabel : _dancePreviewLabel,
                  tooltip: isStill
                      ? FerrisWardrobeConstants.dancingOffButton
                      : FerrisWardrobeConstants.dancingOnButton,
                  fg: isStill
                      ? ThemeConstants.rustAccentGlow
                      : palette.primaryText,
                  iconColor: isStill
                      ? ThemeConstants.rustAccentGlow
                      : palette.secondaryText,
                  isHighlighted: isStill,
                  palette: palette,
                  onPressed: notifier.toggleNoDancing,
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final FerrisGameThemePalette palette = FerrisGameThemePalette.of(context);
    ref.watch(
      ferrisGameProvider.select(
        (FerrisGameState s) => (
          s.equippedCosmetics,
          s.unlockedShellColors,
          s.unlockedHats,
          s.unlockedHair,
          s.unlockedAccessories,
          s.level,
          s.petInteractionsCount,
          s.computeTokens >= FerrisGameConstants.cosmeticTokenUnlockCost,
        ),
      ),
    );
    final FerrisGameState game = ref.read(ferrisGameProvider);
    final FerrisGameNotifier notifier = ref.read(ferrisGameProvider.notifier);
    final List<CosmeticSection> allSections = _sections(game, notifier);
    int unlockedCount = 0;
    int totalCount = 0;
    for (final CosmeticSection section in allSections) {
      totalCount += section.entries.length;
      for (final CosmeticEntry entry in section.entries) {
        if (entry.isUnlocked) unlockedCount++;
      }
    }

    return Material(
      color: palette.scaffoldBg,
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(
            maxWidth: FerrisWardrobeConstants.maxContentWidth,
          ),
          child: Column(
            children: <Widget>[
              _buildHeroSection(
                context: context,
                game: game,
                notifier: notifier,
                palette: palette,
                unlockedCount: unlockedCount,
                totalCount: totalCount,
              ),
              Expanded(
                child: ListView(
                  padding: const EdgeInsets.fromLTRB(
                    FerrisWardrobeConstants.surfacePadding,
                    FerrisWardrobeConstants.titleGap,
                    FerrisWardrobeConstants.surfacePadding,
                    FerrisWardrobeConstants.listBottomPadding,
                  ),
                  children: <Widget>[
                    for (final CosmeticSection section
                        in allSections) ...<Widget>[
                      const SizedBox(
                        height: FerrisWardrobeConstants.sectionGap,
                      ),
                      WardrobeSectionHeader(
                        icon: section.icon,
                        svgGlyph: section.svgGlyph,
                        title: section.title,
                        palette: palette,
                      ),
                      const SizedBox(height: FerrisWardrobeConstants.rowGap),
                      Wrap(
                        alignment: WrapAlignment.center,
                        spacing: FerrisWardrobeConstants.cosmeticSpacing,
                        runSpacing: FerrisWardrobeConstants.cosmeticRunSpacing,
                        children: <Widget>[
                          for (final CosmeticEntry entry in section.entries)
                            CosmeticCard(entry: entry, palette: palette),
                        ],
                      ),
                    ],
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _labeledActionBtn({
    required Key key,
    required FerrisSvgGlyph svgGlyph,
    required String label,
    required String tooltip,
    required Color fg,
    required Color iconColor,
    required FerrisGameThemePalette palette,
    required VoidCallback onPressed,
    bool isHighlighted = false,
  }) {
    return Tooltip(
      message: tooltip,
      child: InkWell(
        key: key,
        borderRadius: BorderRadius.circular(999.0),
        onTap: onPressed,
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 5.5),
          decoration: BoxDecoration(
            color: isHighlighted
                ? ThemeConstants.rustAccentGlow.withValues(alpha: 0.16)
                : palette.pillUnselectedBg,
            borderRadius: BorderRadius.circular(999.0),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              FerrisSvgIcon(glyph: svgGlyph, size: 14.0, color: iconColor),
              const SizedBox(width: 5.0),
              Text(
                label,
                style: wardrobeText(
                  color: fg,
                  size: FerrisWardrobeConstants.labelFontSize,
                  weight: FontWeight.w700,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  CosmeticSection _buildShellSection(
    FerrisGameState game,
    FerrisGameNotifier notifier,
    FerrisShellColorVariant activeShell,
  ) {
    return CosmeticSection(
      icon: Icons.water_drop_rounded,
      svgGlyph: FerrisSvgGlyph.shell,
      title: FerrisWardrobeConstants.shellSection,
      entries:
          <FerrisShellColorVariant>[...FerrisShellColorVariant.values].map((s) {
        final bool unlocked = game.unlockedShellColors.contains(s) ||
            game.level >= s.unlockLevel ||
            game.petInteractionsCount >= s.petUnlockThreshold;
        final bool equipped = activeShell == s;
        return CosmeticEntry(
          cardKey:
              Key('${FerrisWardrobeConstants.colorKeyPrefix}${s.wireName}'),
          label: s.shortLabel,
          perkBadge: FerrisWardrobeConstants.shellPerk,
          accentColor: s.baseColor,
          previewLoadout: FerrisCosmeticLoadout(shellColor: s),
          isUnlocked: unlocked,
          isEquipped: equipped,
          unlockLevel: s.unlockLevel,
          petUnlockThreshold: s.petUnlockThreshold,
          canAffordTokenUnlock: false,
          tooltip: _tooltip(
            name: s.displayName,
            perk: FerrisWardrobeConstants.shellPerk,
            isUnlocked: unlocked,
            isEquipped: equipped,
            lockedHint: FerrisWardrobeConstants.unlockByCare(
              s.unlockLevel,
              s.petUnlockThreshold,
            ),
          ),
          onTap: () => notifier.selectOrUnlockShellColor(s),
        );
      }).toList(),
    );
  }

  CosmeticSection _buildHatSection(
    FerrisGameState game,
    FerrisGameNotifier notifier,
    FerrisShellColorVariant activeShell,
    bool canAfford,
  ) {
    return CosmeticSection(
      icon: Icons.sailing_rounded,
      svgGlyph: FerrisSvgGlyph.trophyCup,
      title: FerrisWardrobeConstants.hatSection,
      entries: <FerrisHatVariant>[...FerrisHatVariant.values].map((h) {
        final bool unlocked =
            game.unlockedHats.contains(h) || game.level >= h.unlockLevel;
        final bool equipped = game.equippedCosmetics.hat == h;
        final String displayLabel = _hatLabel(h);
        return CosmeticEntry(
          cardKey: Key('${FerrisWardrobeConstants.hatKeyPrefix}${h.wireName}'),
          label: displayLabel,
          perkBadge: h.perkBadge,
          accentColor: h.accentColor,
          previewLoadout:
              FerrisCosmeticLoadout(hat: h, shellColor: activeShell),
          isUnlocked: unlocked,
          isEquipped: equipped,
          unlockLevel: h.unlockLevel,
          canAffordTokenUnlock: canAfford,
          tooltip: _tooltip(
            name: displayLabel,
            detail: h.description,
            perk: h.perkBadge,
            isUnlocked: unlocked,
            isEquipped: equipped,
            lockedHint: FerrisWardrobeConstants.unlockByLevel(h.unlockLevel),
          ),
          onTap: () => notifier.selectOrUnlockHat(
            equipped && h != FerrisHatVariant.none ? FerrisHatVariant.none : h,
          ),
        );
      }).toList(),
    );
  }

  CosmeticSection _buildHairSection(
    FerrisGameState game,
    FerrisGameNotifier notifier,
    FerrisShellColorVariant activeShell,
    bool canAfford,
  ) {
    return CosmeticSection(
      icon: Icons.waves_rounded,
      svgGlyph: FerrisSvgGlyph.waveTide,
      title: FerrisWardrobeConstants.hairSection,
      entries: <FerrisHairVariant>[...FerrisHairVariant.values].map((h) {
        final bool unlocked =
            game.unlockedHair.contains(h) || game.level >= h.unlockLevel;
        final bool equipped = game.equippedCosmetics.hair == h;
        final String displayLabel = _hairLabel(h);
        return CosmeticEntry(
          cardKey: Key('${FerrisWardrobeConstants.hairKeyPrefix}${h.wireName}'),
          label: displayLabel,
          perkBadge: h.perkBadge,
          accentColor: h.accentColor,
          previewLoadout:
              FerrisCosmeticLoadout(hair: h, shellColor: activeShell),
          isUnlocked: unlocked,
          isEquipped: equipped,
          unlockLevel: h.unlockLevel,
          canAffordTokenUnlock: canAfford,
          tooltip: _tooltip(
            name: displayLabel,
            detail: h.description,
            perk: h.perkBadge,
            isUnlocked: unlocked,
            isEquipped: equipped,
            lockedHint: FerrisWardrobeConstants.unlockByLevel(h.unlockLevel),
          ),
          onTap: () => notifier.selectOrUnlockHair(
            equipped && h != FerrisHairVariant.none
                ? FerrisHairVariant.none
                : h,
          ),
        );
      }).toList(),
    );
  }

  CosmeticSection _buildAccessorySection(
    FerrisGameState game,
    FerrisGameNotifier notifier,
    FerrisShellColorVariant activeShell,
    bool canAfford,
  ) {
    return CosmeticSection(
      icon: Icons.anchor_rounded,
      title: FerrisWardrobeConstants.accessorySection,
      entries:
          <FerrisAccessoryVariant>[...FerrisAccessoryVariant.values].map((a) {
        final bool unlocked =
            game.unlockedAccessories.contains(a) || game.level >= a.unlockLevel;
        final bool equipped = game.equippedCosmetics.accessory == a;
        final String displayLabel = _accessoryLabel(a);
        return CosmeticEntry(
          cardKey:
              Key('${FerrisWardrobeConstants.accessoryKeyPrefix}${a.wireName}'),
          label: displayLabel,
          perkBadge: a.perkBadge,
          accentColor: a.accentColor,
          previewLoadout:
              FerrisCosmeticLoadout(accessory: a, shellColor: activeShell),
          isUnlocked: unlocked,
          isEquipped: equipped,
          unlockLevel: a.unlockLevel,
          canAffordTokenUnlock: canAfford,
          tooltip: _tooltip(
            name: displayLabel,
            detail: a.description,
            perk: a.perkBadge,
            isUnlocked: unlocked,
            isEquipped: equipped,
            lockedHint: FerrisWardrobeConstants.unlockByLevel(a.unlockLevel),
          ),
          onTap: () => notifier.selectOrUnlockAccessory(
            equipped && a != FerrisAccessoryVariant.none
                ? FerrisAccessoryVariant.none
                : a,
          ),
        );
      }).toList(),
    );
  }

  List<CosmeticSection> _sections(
    FerrisGameState game,
    FerrisGameNotifier notifier,
  ) {
    final bool canAfford =
        game.computeTokens >= FerrisGameConstants.cosmeticTokenUnlockCost;
    final FerrisShellColorVariant activeShell =
        game.equippedCosmetics.shellColor;

    return <CosmeticSection>[
      _buildShellSection(game, notifier, activeShell),
      _buildHatSection(game, notifier, activeShell, canAfford),
      _buildHairSection(game, notifier, activeShell, canAfford),
      _buildAccessorySection(game, notifier, activeShell, canAfford),
    ];
  }

  static String _tooltip({
    required String name,
    required String perk,
    required bool isUnlocked,
    required bool isEquipped,
    required String lockedHint,
    String detail = '',
  }) {
    final StringBuffer buffer = StringBuffer(name);
    if (detail.isNotEmpty) {
      buffer.write(' — $detail');
    }
    buffer.write('\n$perk');
    if (isEquipped) {
      buffer.write(' • ${FerrisWardrobeConstants.equippedHint}');
    } else if (isUnlocked) {
      buffer.write(' • ${FerrisWardrobeConstants.equipHint}');
    } else {
      buffer.write('\n$lockedHint');
    }
    return buffer.toString();
  }
}

import 'package:flutter/material.dart';

import 'ferris_pocket_league_models.dart';
import 'ferris_pocket_mart_painters.dart';
import 'ferris_pocket_roster_mart_types.dart';
import 'ferris_pocket_rpg_widgets.dart';

/// Strongly-typed catalog entry uniting shop provisions and held battle gear.
sealed class _MartCatalogEntry {
  const _MartCatalogEntry();

  String get id;
  String get name;
  int get baseCostBucks;
  String get shortEffect;
}

final class _ShopItemCatalogEntry extends _MartCatalogEntry {
  final BattleShopItemKind item;

  const _ShopItemCatalogEntry(this.item);

  @override
  String get id => item.id;
  @override
  String get name => item.name;
  @override
  int get baseCostBucks => item.costBucks;
  @override
  String get shortEffect => item.shortEffect;
}

final class _HeldGearCatalogEntry extends _MartCatalogEntry {
  final PocketHeldGearItem gear;

  const _HeldGearCatalogEntry(this.gear);

  @override
  String get id => gear.id;
  @override
  String get name => gear.name;
  @override
  int get baseCostBucks => gear.costBucks;
  @override
  String get shortEffect => gear.shortEffect;
}

/// Authentic 8-Bit Handheld RPG Shop Screen (`SHELL MART`).
class PocketPowerupMartList extends StatefulWidget {
  final ValueChanged<BattleShopItemKind> onBuy;
  final List<BattleShopItemKind> items;
  final int shellBucks;
  final int crabPods;
  final int fieldPotions;
  final double catchBonusPct;
  final double atkBonusPct;
  final double defBonusPct;
  final int atkUpgradeSteps;
  final int defUpgradeSteps;
  final VoidCallback? onHealAtCenter;
  final int computeTokens;
  final double sanctuaryMood;
  final Set<PocketHeldGearItem> ownedHeldGear;
  final PocketHeldGearItem? equippedHeldGearForLead;
  final ValueChanged<PocketHeldGearItem>? onBuyHeldGear;
  final int selectedIndex;
  final ValueChanged<int>? onSelectIndex;

  const PocketPowerupMartList({
    super.key,
    required this.onBuy,
    required this.items,
    this.shellBucks = 180,
    this.crabPods = 5,
    this.fieldPotions = 2,
    this.catchBonusPct = 0.0,
    this.atkBonusPct = 0,
    this.defBonusPct = 0,
    this.atkUpgradeSteps = 0,
    this.defUpgradeSteps = 0,
    this.onHealAtCenter,
    this.computeTokens = 0,
    this.sanctuaryMood = 0.0,
    this.ownedHeldGear = const <PocketHeldGearItem>{},
    this.equippedHeldGearForLead,
    this.onBuyHeldGear,
    this.selectedIndex = 0,
    this.onSelectIndex,
  });

  @override
  State<PocketPowerupMartList> createState() => _PocketPowerupMartListState();
}

class _PocketPowerupMartListState extends State<PocketPowerupMartList> {
  int _selectedIndex = 0;
  final Map<PocketHeldGearItem, int> _ownedGear = <PocketHeldGearItem, int>{};

  @override
  void initState() {
    super.initState();
    final List<_MartCatalogEntry> catalog = _effectiveCatalog;
    final int maxIdx = catalog.isEmpty ? 0 : catalog.length - 1;
    _selectedIndex = widget.selectedIndex.clamp(0, maxIdx);
  }

  @override
  void didUpdateWidget(covariant PocketPowerupMartList oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.selectedIndex != oldWidget.selectedIndex) {
      final List<_MartCatalogEntry> catalog = _effectiveCatalog;
      final int maxIdx = catalog.isEmpty ? 0 : catalog.length - 1;
      _selectedIndex = widget.selectedIndex.clamp(0, maxIdx);
    }
  }

  int get _effectiveBucks => widget.shellBucks;
  int get _effectiveTokens => widget.computeTokens;

  List<_MartCatalogEntry> get _effectiveCatalog {
    final List<_MartCatalogEntry> catalog = <_MartCatalogEntry>[
      for (final BattleShopItemKind item in widget.items)
        _ShopItemCatalogEntry(item),
    ];
    for (final PocketHeldGearItem gear in PocketHeldGearItem.values) {
      if (!catalog.any((_MartCatalogEntry entry) => entry.id == gear.id)) {
        catalog.add(_HeldGearCatalogEntry(gear));
      }
    }
    return catalog;
  }

  int _costForItem(_MartCatalogEntry entry) {
    return switch (entry) {
      _ShopItemCatalogEntry(item: BattleShopItemKind.zeroCostPlating) =>
        BattleShopItemKind.zeroCostPlating.costForStep(widget.defUpgradeSteps),
      _ShopItemCatalogEntry(item: BattleShopItemKind.simdOverclockChip) =>
        BattleShopItemKind.simdOverclockChip
            .costForStep(widget.atkUpgradeSteps),
      _ShopItemCatalogEntry(:final BattleShopItemKind item) => item.costBucks,
      _HeldGearCatalogEntry(:final PocketHeldGearItem gear) => gear.costBucks,
    };
  }

  bool _isItemCapped(_MartCatalogEntry entry) {
    return switch (entry) {
      _ShopItemCatalogEntry(item: BattleShopItemKind.zeroCostPlating) =>
        widget.defUpgradeSteps >= BattleShopItemKind.maxStatUpgradeSteps,
      _ShopItemCatalogEntry(item: BattleShopItemKind.simdOverclockChip) =>
        widget.atkUpgradeSteps >= BattleShopItemKind.maxStatUpgradeSteps,
      _ShopItemCatalogEntry() || _HeldGearCatalogEntry() => false,
    };
  }

  bool _isOwnedHeldGear(_MartCatalogEntry entry) =>
      entry is _HeldGearCatalogEntry &&
      (widget.ownedHeldGear.contains(entry.gear) ||
          (_ownedGear[entry.gear] ?? 0) > 0);

  void _handleBuy(_MartCatalogEntry entry) {
    if (_isItemCapped(entry)) return;
    switch (entry) {
      case _HeldGearCatalogEntry(:final PocketHeldGearItem gear):
        if (widget.onBuyHeldGear != null) {
          widget.onBuyHeldGear!(gear);
          return;
        }
        if (_isOwnedHeldGear(entry)) return;
        final int cost = gear.costBucks;
        final int deficit = (cost - _effectiveBucks).clamp(0, cost);
        final int requiredTokens =
            deficit * PocketRosterMartUiConstants.computeTokensPerShellBuck;
        if (_effectiveBucks < cost && _effectiveTokens < requiredTokens) return;
        setState(() => _ownedGear[gear] = 1);
      case _ShopItemCatalogEntry(:final BattleShopItemKind item):
        widget.onBuy(item);
    }
  }

  String _ownedTagForItem(_MartCatalogEntry entry) {
    return switch (entry) {
      _HeldGearCatalogEntry(:final PocketHeldGearItem gear) =>
        'OWNED: ${(widget.ownedHeldGear.contains(gear) ? 1 : 0) + (_ownedGear[gear] ?? 0)} IN BAG • [${gear.gearCategory}]',
      _ShopItemCatalogEntry(item: BattleShopItemKind.kelpPotion) =>
        'OWNED: ${widget.fieldPotions} POTIONS IN BAG',
      _ShopItemCatalogEntry(item: BattleShopItemKind.masterCrabPod) => widget
                  .catchBonusPct >
              0
          ? 'OWNED: ${widget.crabPods} PODS (+${widget.catchBonusPct.round()}% CATCH BONUS)'
          : 'OWNED: ${widget.crabPods} CAPTURE PODS',
      _ShopItemCatalogEntry(item: BattleShopItemKind.zeroCostPlating) =>
        'ACTIVE DEF: +${widget.defBonusPct.round()}% (${widget.defUpgradeSteps}/${BattleShopItemKind.maxStatUpgradeSteps})',
      _ShopItemCatalogEntry(item: BattleShopItemKind.simdOverclockChip) =>
        'ACTIVE ATK: +${widget.atkBonusPct.round()}% (${widget.atkUpgradeSteps}/${BattleShopItemKind.maxStatUpgradeSteps})',
    };
  }

  @override
  Widget build(BuildContext context) {
    final List<_MartCatalogEntry> catalog = _effectiveCatalog;
    final int safeIdx =
        catalog.isEmpty ? 0 : _selectedIndex.clamp(0, catalog.length - 1);
    final _MartCatalogEntry? selectedItem =
        catalog.isNotEmpty ? catalog[safeIdx] : null;

    return Container(
      color: PocketRosterMartUiConstants.dotMatrixBg,
      padding: const EdgeInsets.symmetric(
        horizontal: PocketRosterMartUiConstants.mainPaddingH,
        vertical: PocketRosterMartUiConstants.mainPaddingV,
      ),
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints martConstraints) {
          final bool isCompact = martConstraints.maxWidth <
              PocketRosterMartUiConstants.minWideWidth;

          if (isCompact) {
            return Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: <Widget>[
                _PocketMartWalletPanel(
                  shellBucks: _effectiveBucks,
                  computeTokens: _effectiveTokens,
                  sanctuaryMood: widget.sanctuaryMood,
                  crabPods: widget.crabPods,
                  fieldPotions: widget.fieldPotions,
                  atkBonusPct: widget.atkBonusPct,
                  defBonusPct: widget.defBonusPct,
                ),
                const SizedBox(height: 4.5),
                Expanded(child: _buildVerticalShopCatalog(catalog)),
                const SizedBox(height: 4.5),
                if (selectedItem != null) _buildBottomDialogBox(selectedItem),
              ],
            );
          }

          return Row(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              Expanded(
                flex: 38,
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: <Widget>[
                    const Expanded(child: _PocketMartScenePanel()),
                    const SizedBox(height: 5.0),
                    _PocketMartWalletPanel(
                      shellBucks: _effectiveBucks,
                      computeTokens: _effectiveTokens,
                      sanctuaryMood: widget.sanctuaryMood,
                      crabPods: widget.crabPods,
                      fieldPotions: widget.fieldPotions,
                      atkBonusPct: widget.atkBonusPct,
                      defBonusPct: widget.defBonusPct,
                    ),
                  ],
                ),
              ),
              const SizedBox(width: 6.0),
              Expanded(
                flex: 62,
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: <Widget>[
                    Expanded(child: _buildVerticalShopCatalog(catalog)),
                    const SizedBox(height: 4.5),
                    if (selectedItem != null)
                      _buildBottomDialogBox(selectedItem),
                  ],
                ),
              ),
            ],
          );
        },
      ),
    );
  }

  Widget _buildVerticalShopCatalog(List<_MartCatalogEntry> catalog) {
    return PocketRpgCard(
      padding: const EdgeInsets.all(5.5),
      backgroundColor: PocketRosterMartUiConstants.cardCream,
      borderWidth: PocketRosterMartUiConstants.borderWidthStandard,
      shadowOffset: PocketRosterMartUiConstants.shadowOffsetStandard,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          _PocketMartMenuHeader(onHealAtCenter: widget.onHealAtCenter),
          const SizedBox(height: 4.5),
          Expanded(
            child: ListView.separated(
              itemCount: catalog.length,
              separatorBuilder: (_, __) => const SizedBox(height: 4.0),
              itemBuilder: (BuildContext context, int i) {
                final _MartCatalogEntry entry = catalog[i];
                final bool isSelected = i == _selectedIndex;
                final int cost = _costForItem(entry);
                final bool isCapped = _isItemCapped(entry);
                final bool isOwnedGear = _isOwnedHeldGear(entry);
                final bool isEquippedGear = isOwnedGear &&
                    entry is _HeldGearCatalogEntry &&
                    widget.equippedHeldGearForLead == entry.gear;
                final int deficit = (cost - _effectiveBucks).clamp(0, cost);
                final int requiredTokens = deficit *
                    PocketRosterMartUiConstants.computeTokensPerShellBuck;
                final bool canAffordNormal =
                    !isCapped && !isOwnedGear && _effectiveBucks >= cost;
                final bool canAffordWithTokens = !isCapped &&
                    !isOwnedGear &&
                    _effectiveTokens >= requiredTokens;
                final bool canAfford = canAffordNormal ||
                    canAffordWithTokens ||
                    (isOwnedGear && !isEquippedGear);

                return _VerticalShopMenuRow(
                  entry: entry,
                  effectiveCost: cost,
                  isCapped: isCapped,
                  isOwnedGear: isOwnedGear,
                  isEquippedGear: isEquippedGear,
                  index: i,
                  isSelected: isSelected,
                  canAffordNormal: canAffordNormal,
                  canAffordWithTokens: canAffordWithTokens,
                  requiredTokens: requiredTokens,
                  canAfford: canAfford,
                  onSelect: () {
                    setState(() => _selectedIndex = i);
                    widget.onSelectIndex?.call(i);
                  },
                  onBuy: () {
                    setState(() => _selectedIndex = i);
                    widget.onSelectIndex?.call(i);
                    _handleBuy(entry);
                  },
                );
              },
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildBottomDialogBox(_MartCatalogEntry entry) {
    return PocketRpgCard(
      padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 5.5),
      backgroundColor: PocketRosterMartUiConstants.ink,
      borderWidth: PocketRosterMartUiConstants.borderWidthThin,
      shadowOffset: 0.0,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          PocketScaleDownText(
            '> ${entry.name}: ${entry.shortEffect}',
            fontSize: PocketRosterMartUiConstants.fontBody,
            color: PocketRosterMartUiConstants.goldTag,
            alignment: Alignment.centerLeft,
          ),
          const SizedBox(height: 2.0),
          PocketScaleDownText(
            _ownedTagForItem(entry),
            fontSize: PocketRosterMartUiConstants.fontSub,
            color: PocketRpgPalette.caughtMintBg,
            alignment: Alignment.centerLeft,
          ),
        ],
      ),
    );
  }
}

class _VerticalShopMenuRow extends StatelessWidget {
  final _MartCatalogEntry entry;
  final int effectiveCost;
  final bool isCapped;
  final bool isOwnedGear;
  final bool isEquippedGear;
  final int index;
  final bool isSelected;
  final bool canAffordNormal;
  final bool canAffordWithTokens;
  final int requiredTokens;
  final bool canAfford;
  final VoidCallback onSelect;
  final VoidCallback onBuy;

  const _VerticalShopMenuRow({
    required this.entry,
    required this.effectiveCost,
    this.isCapped = false,
    this.isOwnedGear = false,
    this.isEquippedGear = false,
    required this.index,
    required this.isSelected,
    required this.canAffordNormal,
    required this.canAffordWithTokens,
    required this.requiredTokens,
    required this.canAfford,
    required this.onSelect,
    required this.onBuy,
  });

  @override
  Widget build(BuildContext context) {
    final Color rowBg = isSelected
        ? PocketRosterMartUiConstants.rowSelected
        : PocketRosterMartUiConstants.rowIdle;

    final String buyLabel = isEquippedGear
        ? 'EQUIPPED'
        : (isOwnedGear
            ? 'EQUIP'
            : (isCapped
                ? 'MAX CAP'
                : (canAffordNormal
                    ? 'BUY \$$effectiveCost'
                    : (canAffordWithTokens
                        ? 'Convert -> \$$effectiveCost'
                        : 'NEED \$$effectiveCost'))));

    return GestureDetector(
      key: Key('pocket_mart_row_${entry.id}'),
      behavior: HitTestBehavior.opaque,
      onTap: isSelected ? onBuy : onSelect,
      child: PocketRpgCard(
        padding: const EdgeInsets.symmetric(horizontal: 7.0, vertical: 5.0),
        backgroundColor: rowBg,
        borderWidth: isSelected
            ? PocketRosterMartUiConstants.borderWidthStandard
            : PocketRosterMartUiConstants.borderWidthThin,
        shadowOffset: 0.0,
        child: Row(
          children: <Widget>[
            Text(
              isSelected ? '>' : ' ',
              style: PocketRpgPalette.mono(
                size: PocketRosterMartUiConstants.fontHeader,
                color: const Color(0xFFB91C1C),
              ),
            ),
            const SizedBox(width: 4.0),
            CustomPaint(
              size: const Size(
                PocketRosterMartUiConstants.shopIconSize,
                PocketRosterMartUiConstants.shopIconSize,
              ),
              painter: RetroPixelItemIconPainter(itemIndex: index),
            ),
            const SizedBox(width: 7.0),
            Expanded(
              child: PocketScaleDownText(
                entry.name,
                fontSize: PocketRosterMartUiConstants.fontHeader,
                alignment: Alignment.centerLeft,
              ),
            ),
            const SizedBox(width: 6.0),
            ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 40.0),
              child: GestureDetector(
                key: Key('pocket_mart_buy_${entry.id}'),
                behavior: HitTestBehavior.opaque,
                onTap: onBuy,
                child: Container(
                  alignment: Alignment.center,
                  padding: const EdgeInsets.symmetric(
                    horizontal: 9.0,
                    vertical: 8.0,
                  ),
                  decoration: BoxDecoration(
                    color: isEquippedGear
                        ? PocketRosterMartUiConstants.activeGreen
                        : (isOwnedGear
                            ? PocketRosterMartUiConstants.caughtMint
                            : (canAfford
                                ? (canAffordNormal
                                    ? PocketRosterMartUiConstants.goldTag
                                    : const Color(0xFF38BDF8))
                                : PocketRpgPalette.mutedSlate)),
                    border: Border.all(
                      color: PocketRosterMartUiConstants.ink,
                      width: 1.8,
                    ),
                    borderRadius: BorderRadius.circular(2.0),
                  ),
                  child: Text(
                    '>$buyLabel',
                    style: PocketRpgPalette.mono(
                      size: PocketRosterMartUiConstants.fontSub,
                      color: isEquippedGear
                          ? Colors.white
                          : (canAfford
                              ? PocketRosterMartUiConstants.ink
                              : Colors.white),
                    ).copyWith(
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _PocketMartScenePanel extends StatelessWidget {
  const _PocketMartScenePanel();

  @override
  Widget build(BuildContext context) {
    return const PocketRpgCard(
      backgroundColor: PocketRpgPalette.meadowMint,
      borderWidth: 2.8,
      shadowOffset: 3.0,
      child: Stack(
        alignment: Alignment.center,
        children: <Widget>[
          Positioned.fill(
            child: CustomPaint(painter: RetroPixelMartScenePainter()),
          ),
          Positioned(
            top: 5.0,
            left: 5.0,
            right: 5.0,
            child: PocketRpgCard(
              padding: EdgeInsets.symmetric(horizontal: 5.5, vertical: 2.5),
              borderWidth: 2.0,
              shadowOffset: 0.0,
              child: PocketScaleDownText(
                'HARBOR SHELL MART • CLERK CHRONO',
                fontSize: 10.0,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _PocketMartWalletPanel extends StatelessWidget {
  final int shellBucks;
  final int computeTokens;
  final double sanctuaryMood;
  final int crabPods;
  final int fieldPotions;
  final double atkBonusPct;
  final double defBonusPct;

  const _PocketMartWalletPanel({
    required this.shellBucks,
    this.computeTokens = 0,
    this.sanctuaryMood = 0.0,
    required this.crabPods,
    this.fieldPotions = 2,
    required this.atkBonusPct,
    required this.defBonusPct,
  });

  @override
  Widget build(BuildContext context) {
    final bool isBliss =
        sanctuaryMood >= PocketRosterMartUiConstants.highMoodThreshold;

    return PocketRpgCard(
      padding: const EdgeInsets.symmetric(horizontal: 7.0, vertical: 5.0),
      borderWidth: PocketRosterMartUiConstants.borderWidthThick,
      shadowOffset: PocketRosterMartUiConstants.shadowOffsetStandard,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: <Widget>[
              const Flexible(
                child: PocketScaleDownText(
                  'WALLET & RESERVES:',
                  fontSize: PocketRosterMartUiConstants.fontHeader,
                  alignment: Alignment.centerLeft,
                ),
              ),
              const SizedBox(width: 4.0),
              Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  PocketRpgBadge(
                    label: '\$$shellBucks',
                    fontSize: PocketRosterMartUiConstants.fontHeader,
                    padding: const EdgeInsets.symmetric(
                      horizontal: 6.0,
                      vertical: 2.0,
                    ),
                  ),
                  if (computeTokens > 0) ...<Widget>[
                    const SizedBox(width: 4.0),
                    PocketRpgBadge(
                      label: '• $computeTokens Shells',
                      backgroundColor: const Color(0xFF38BDF8),
                      textColor: PocketRosterMartUiConstants.ink,
                      fontSize: PocketRosterMartUiConstants.fontSub,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 5.0,
                        vertical: 2.0,
                      ),
                    ),
                  ],
                ],
              ),
            ],
          ),
          const SizedBox(height: 3.0),
          PocketScaleDownText(
            'BAG: $crabPods PODS • $fieldPotions TONIC • +${atkBonusPct.round()}% ATK • +${defBonusPct.round()}% DEF',
            fontSize: PocketRosterMartUiConstants.fontSub,
            color: PocketRpgPalette.forestGreenText,
            alignment: Alignment.centerLeft,
          ),
          if (isBliss || computeTokens > 0) ...<Widget>[
            const SizedBox(height: 2.5),
            PocketScaleDownText(
              isBliss
                  ? 'SANCTUARY BLISS: +15% DMG • +6% CATCH'
                  : 'SPARK EXCHANGE: SHELLS CONVERTIBLE 1:1 TO POCKET BUCKS',
              fontSize: 10.5,
              color:
                  isBliss ? const Color(0xFFB45309) : const Color(0xFF0284C7),
              alignment: Alignment.centerLeft,
            ),
          ],
        ],
      ),
    );
  }
}

class _PocketMartMenuHeader extends StatelessWidget {
  final VoidCallback? onHealAtCenter;

  const _PocketMartMenuHeader({this.onHealAtCenter});

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 6.5, vertical: 3.5),
      color: PocketRosterMartUiConstants.ink,
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: <Widget>[
          const Flexible(
            child: PocketScaleDownText(
              'SHELL MART • REEF PROVISIONS',
              fontSize: PocketRosterMartUiConstants.fontHeader,
              color: PocketRosterMartUiConstants.goldTag,
              alignment: Alignment.centerLeft,
            ),
          ),
          if (onHealAtCenter != null)
            Flexible(
              child: PocketRpgBadge(
                label: '+HEAL TEAM',
                backgroundColor: PocketRosterMartUiConstants.activeGreen,
                textColor: Colors.white,
                fontSize: PocketRosterMartUiConstants.fontSub,
                padding:
                    const EdgeInsets.symmetric(horizontal: 5.5, vertical: 1.5),
                onTap: onHealAtCenter,
              ),
            ),
        ],
      ),
    );
  }
}

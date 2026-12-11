import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/ferris_game_portal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../providers/ferris_game_provider.dart';
import 'ferris_game_portal_nav.dart';
import 'ferris_svg_icons.dart';

abstract final class _ResearchTokens {
  static const Color accentRust = ThemeConstants.rustAccentGlow;
  static const Color accentGold = Color(0xFFF4A836);
  static const Color accentTeal = Color(0xFF4EB8B2);
  static const double closeIconSize = 18.0;
  static const double closeButtonMinSize = 32.0;
  static const String closeTooltip = 'Close';
  static const String desktopKeyHint = 'Enter: Research · Esc: Close';
  static const List<FontFeature> digits = <FontFeature>[
    FontFeature.tabularFigures(),
  ];
}

/// Theme-adaptive dialog for purchasing permanent Reef Research perks (`L156.C.2`)
/// supporting Light, Dark, and OLED themes with consistent category names & icons.
class ReefResearchDialog extends ConsumerStatefulWidget {
  const ReefResearchDialog({super.key});

  static Future<void> show(BuildContext context) {
    return ModalGate.show<void>(
      context: context,
      barrierDismissible: true,
      barrierColor: Colors.black54,
      builder: (ctx) => const ReefResearchDialog(),
    );
  }

  @override
  ConsumerState<ReefResearchDialog> createState() => _ReefResearchDialogState();
}

class _ReefResearchDialogState extends ConsumerState<ReefResearchDialog> {
  int _selectedDomainIndex = 0; // 0: All, 1..4: Domains
  int _selectedIndex = 0;
  final FocusNode _focusNode = FocusNode();

  List<ReefResearchDomain?> get _domains => <ReefResearchDomain?>[
        null,
        ...ReefResearchDomain.values,
      ];

  static Widget _buildDomainIcon(
    ReefResearchDomain? domain, {
    required double size,
    required Color color,
  }) {
    if (domain == ReefResearchDomain.pocket) {
      return RetroBattleShieldTabIcon(color: color, size: size);
    }
    final FerrisSvgGlyph glyph = switch (domain) {
      null => FerrisSvgGlyph.researchFlask,
      ReefResearchDomain.reef => FerrisSvgGlyph.waveTide,
      ReefResearchDomain.arcade => FerrisSvgGlyph.arcadePad,
      ReefResearchDomain.pocket => FerrisSvgGlyph.trophyCup,
      ReefResearchDomain.sanctuary => FerrisSvgGlyph.moodHeart,
    };
    return FerrisSvgIcon(glyph: glyph, size: size, color: color);
  }

  static Color _colorForDomain(ReefResearchDomain? domain) => switch (domain) {
        null => _ResearchTokens.accentRust,
        ReefResearchDomain.reef => const Color(0xFF0284C7),
        ReefResearchDomain.arcade => const Color(0xFFD97706),
        ReefResearchDomain.pocket => const Color(0xFFE86F4A),
        ReefResearchDomain.sanctuary => const Color(0xFFDB2777),
      };

  List<ReefResearchPerk> _filteredPerks() {
    final domain = _domains[_selectedDomainIndex];
    if (domain == null) return ReefResearchCatalog.allPerks;
    return ReefResearchCatalog.allPerks
        .where((p) => p.domain == domain)
        .toList(growable: false);
  }

  @override
  void initState() {
    super.initState();
    _focusNode.requestFocus();
  }

  @override
  void dispose() {
    _focusNode.dispose();
    super.dispose();
  }

  KeyEventResult _handleKeyEvent(FocusNode node, KeyEvent event) {
    if (event is! KeyDownEvent) return KeyEventResult.ignored;

    final perks = _filteredPerks();
    final logical = event.logicalKey;

    if (logical == LogicalKeyboardKey.arrowDown ||
        logical == LogicalKeyboardKey.keyS) {
      if (perks.isNotEmpty) {
        setState(() {
          _selectedIndex = (_selectedIndex + 1) % perks.length;
        });
        return KeyEventResult.handled;
      }
    } else if (logical == LogicalKeyboardKey.arrowUp ||
        logical == LogicalKeyboardKey.keyW) {
      if (perks.isNotEmpty) {
        setState(() {
          _selectedIndex = (_selectedIndex - 1 + perks.length) % perks.length;
        });
        return KeyEventResult.handled;
      }
    } else if (logical == LogicalKeyboardKey.arrowRight ||
        logical == LogicalKeyboardKey.keyD) {
      setState(() {
        _selectedDomainIndex = (_selectedDomainIndex + 1) % _domains.length;
        _selectedIndex = 0;
      });
      return KeyEventResult.handled;
    } else if (logical == LogicalKeyboardKey.arrowLeft ||
        logical == LogicalKeyboardKey.keyA) {
      setState(() {
        _selectedDomainIndex =
            (_selectedDomainIndex - 1 + _domains.length) % _domains.length;
        _selectedIndex = 0;
      });
      return KeyEventResult.handled;
    } else if (logical == LogicalKeyboardKey.enter ||
        logical == LogicalKeyboardKey.space ||
        logical == LogicalKeyboardKey.keyZ) {
      if (perks.isNotEmpty && _selectedIndex < perks.length) {
        _attemptPurchase(perks[_selectedIndex]);
        return KeyEventResult.handled;
      }
    } else if (logical == LogicalKeyboardKey.escape ||
        logical == LogicalKeyboardKey.keyX ||
        logical == LogicalKeyboardKey.backspace) {
      Navigator.of(context).pop();
      return KeyEventResult.handled;
    }

    return KeyEventResult.ignored;
  }

  void _attemptPurchase(ReefResearchPerk perk) {
    final notifier = ref.read(ferrisGameProvider.notifier);
    notifier.purchaseResearchPerk(perk);
  }

  @override
  Widget build(BuildContext context) {
    final FerrisGameThemePalette palette = FerrisGameThemePalette.of(context);
    final bool isTouchViewport = MediaQuery.sizeOf(context).width <
        FerrisGamePortalConstants.touchControlsBreakpoint;
    final game = ref.watch(ferrisGameProvider);
    final perks = _filteredPerks();

    return Focus(
      focusNode: _focusNode,
      autofocus: true,
      onKeyEvent: _handleKeyEvent,
      child: Dialog(
        backgroundColor: palette.cardBg,
        surfaceTintColor: Colors.transparent,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(16.0),
          side: BorderSide(color: palette.subtleBorder, width: 1.4),
        ),
        insetPadding:
            const EdgeInsets.symmetric(horizontal: 16.0, vertical: 24.0),
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 580.0, maxHeight: 660.0),
          child: Container(
            padding: const EdgeInsets.all(16.0),
            decoration: BoxDecoration(
              color: palette.cardBg,
              borderRadius: BorderRadius.circular(16.0),
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: <Widget>[
                _buildHeader(palette, game),
                const SizedBox(height: 12.0),
                _buildDomainFilterBar(palette),
                const SizedBox(height: 12.0),
                Expanded(
                  child: perks.isEmpty
                      ? Center(
                          child: Text(
                            'No research perks found in this category.',
                            style: TextStyle(color: palette.secondaryText),
                          ),
                        )
                      : ListView.separated(
                          itemCount: perks.length,
                          separatorBuilder: (_, __) =>
                              const SizedBox(height: 8.0),
                          itemBuilder: (ctx, idx) {
                            final perk = perks[idx];
                            final isSelected = idx == _selectedIndex;
                            return _buildPerkCard(
                              palette,
                              game,
                              perk,
                              idx,
                              isSelected,
                            );
                          },
                        ),
                ),
                const SizedBox(height: 12.0),
                _buildFooterControls(palette, isTouchViewport),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildHeader(FerrisGameThemePalette palette, FerrisGameState game) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: <Widget>[
        Flexible(
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              const FerrisSvgIcon(
                glyph: FerrisSvgGlyph.researchFlask,
                color: _ResearchTokens.accentRust,
                size: 20.0,
              ),
              const SizedBox(width: 8.0),
              Flexible(
                child: Text(
                  'REEF RESEARCH LAB',
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontFamily: 'Roboto',
                    fontSize: 15.5,
                    fontWeight: FontWeight.w900,
                    color: palette.primaryText,
                    letterSpacing: 0.9,
                  ),
                ),
              ),
            ],
          ),
        ),
        Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Padding(
              padding: const EdgeInsets.symmetric(
                horizontal: 6.0,
                vertical: 4.0,
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  const FerrisSvgIcon.spark(size: 14.5),
                  const SizedBox(width: 4.5),
                  Text(
                    '${game.sparks}',
                    style: const TextStyle(
                      fontFamily: 'Roboto',
                      fontSize: 13.0,
                      fontWeight: FontWeight.w900,
                      color: _ResearchTokens.accentGold,
                      fontFeatures: _ResearchTokens.digits,
                    ),
                  ),
                ],
              ),
            ),
            const SizedBox(width: 4.0),
            IconButton(
              icon: Icon(
                Icons.close_rounded,
                size: _ResearchTokens.closeIconSize,
                color: palette.secondaryText,
              ),
              tooltip: _ResearchTokens.closeTooltip,
              visualDensity: VisualDensity.compact,
              padding: EdgeInsets.zero,
              constraints: const BoxConstraints(
                minWidth: _ResearchTokens.closeButtonMinSize,
                minHeight: _ResearchTokens.closeButtonMinSize,
              ),
              onPressed: () => Navigator.of(context).pop(),
            ),
          ],
        ),
      ],
    );
  }

  Widget _buildDomainFilterBar(FerrisGameThemePalette palette) {
    return Row(
      children: List<Widget>.generate(_domains.length, (idx) {
        final domain = _domains[idx];
        final isSelected = idx == _selectedDomainIndex;
        final String title = domain?.displayName ?? 'All';
        final Color accent = _colorForDomain(domain);

        return Expanded(
          child: Padding(
            padding:
                EdgeInsets.only(right: idx == _domains.length - 1 ? 0.0 : 4.0),
            child: GestureDetector(
              onTap: () {
                setState(() {
                  _selectedDomainIndex = idx;
                  _selectedIndex = 0;
                });
              },
              child: Container(
                padding:
                    const EdgeInsets.symmetric(horizontal: 4.0, vertical: 6.0),
                decoration: BoxDecoration(
                  color: isSelected
                      ? accent.withValues(alpha: palette.isDark ? 0.22 : 0.16)
                      : palette.pillUnselectedBg,
                  borderRadius: BorderRadius.circular(8.0),
                ),
                alignment: Alignment.center,
                child: FittedBox(
                  fit: BoxFit.scaleDown,
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      _buildDomainIcon(
                        domain,
                        size: 12.0,
                        color: isSelected ? accent : palette.secondaryText,
                      ),
                      const SizedBox(width: 3.0),
                      Text(
                        title,
                        maxLines: 1,
                        style: TextStyle(
                          fontFamily: 'Roboto',
                          fontSize: 11.0,
                          fontWeight:
                              isSelected ? FontWeight.w800 : FontWeight.w600,
                          color: isSelected
                              ? palette.primaryText
                              : palette.secondaryText,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );
      }),
    );
  }

  Widget _buildPerkCard(
    FerrisGameThemePalette palette,
    FerrisGameState game,
    ReefResearchPerk perk,
    int index,
    bool isSelected,
  ) {
    final int currentRank = game.researchRank(perk);
    final bool isMaxed = perk.isMaxed(currentRank);
    final int cost = perk.costForRank(currentRank);
    final bool canAfford = !isMaxed && game.sparks >= cost;
    final Color domainColor = _colorForDomain(perk.domain);

    return GestureDetector(
      key: Key('research_card_${perk.id}'),
      behavior: HitTestBehavior.opaque,
      onTap: () {
        if (_selectedIndex != index) {
          setState(() => _selectedIndex = index);
        }
      },
      child: Container(
        padding: const EdgeInsets.all(12.0),
        decoration: BoxDecoration(
          color: isSelected ? palette.elevatedCardBg : palette.pillUnselectedBg,
          borderRadius: BorderRadius.circular(10.0),
          border: isSelected
              ? Border.all(
                  color: domainColor.withValues(alpha: 0.8),
                  width: 1.5,
                )
              : null,
        ),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Container(
              padding: const EdgeInsets.all(8.0),
              decoration: BoxDecoration(
                color: domainColor.withValues(alpha: 0.14),
                borderRadius: BorderRadius.circular(8.0),
              ),
              child: _buildDomainIcon(
                perk.domain,
                color: isSelected ? domainColor : palette.secondaryText,
                size: 18.0,
              ),
            ),
            const SizedBox(width: 12.0),
            Expanded(
              child: _buildPerkCardDetails(
                palette: palette,
                perk: perk,
                currentRank: currentRank,
                isMaxed: isMaxed,
                domainColor: domainColor,
              ),
            ),
            const SizedBox(width: 8.0),
            _buildBuyButton(
              palette: palette,
              perk: perk,
              isMaxed: isMaxed,
              cost: cost,
              canAfford: canAfford,
              onTap: () {
                if (_selectedIndex != index) {
                  setState(() => _selectedIndex = index);
                }
                _attemptPurchase(perk);
              },
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildPerkCardDetails({
    required FerrisGameThemePalette palette,
    required ReefResearchPerk perk,
    required int currentRank,
    required bool isMaxed,
    required Color domainColor,
  }) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Row(
          children: <Widget>[
            Flexible(
              child: Text(
                perk.displayName,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontFamily: 'Roboto',
                  fontSize: 13.5,
                  fontWeight: FontWeight.w700,
                  color: palette.primaryText,
                ),
              ),
            ),
            const SizedBox(width: 6.0),
            Container(
              padding:
                  const EdgeInsets.symmetric(horizontal: 6.0, vertical: 2.0),
              decoration: BoxDecoration(
                color: domainColor.withValues(alpha: 0.18),
                borderRadius: BorderRadius.circular(4.0),
              ),
              child: Text(
                perk.shortTag,
                style: TextStyle(
                  fontFamily: 'Roboto',
                  fontSize: 9.5,
                  fontWeight: FontWeight.w800,
                  color: domainColor,
                ),
              ),
            ),
          ],
        ),
        const SizedBox(height: 4.0),
        Text(
          perk.description,
          style: TextStyle(
            fontFamily: 'Roboto',
            fontSize: 11.5,
            color: palette.secondaryText,
          ),
        ),
        const SizedBox(height: 8.0),
        Row(
          children: <Widget>[
            Row(
              children: List<Widget>.generate(perk.maxRank, (pipIdx) {
                final bool isUnlocked = pipIdx < currentRank;
                return Padding(
                  padding: const EdgeInsets.only(right: 4.0),
                  child: Container(
                    width: 8.0,
                    height: 8.0,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      color: isUnlocked
                          ? domainColor
                          : palette.secondaryText.withValues(alpha: 0.14),
                      border: Border.all(
                        color: isUnlocked
                            ? domainColor
                            : palette.secondaryText.withValues(
                                alpha: palette.isDark ? 0.68 : 0.58,
                              ),
                        width: 1.6,
                      ),
                    ),
                  ),
                );
              }),
            ),
            const SizedBox(width: 6.0),
            Text(
              'RANK $currentRank/${perk.maxRank}',
              style: TextStyle(
                fontFamily: 'Roboto',
                fontSize: 10.5,
                fontWeight: FontWeight.w700,
                color: isMaxed
                    ? _ResearchTokens.accentTeal
                    : palette.secondaryText,
                fontFeatures: _ResearchTokens.digits,
              ),
            ),
          ],
        ),
      ],
    );
  }

  Widget _buildBuyButton({
    required FerrisGameThemePalette palette,
    required ReefResearchPerk perk,
    required bool isMaxed,
    required int cost,
    required bool canAfford,
    required VoidCallback onTap,
  }) {
    if (isMaxed) {
      return Container(
        key: Key('buy_research_${perk.id}'),
        padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 6.0),
        decoration: BoxDecoration(
          color: _ResearchTokens.accentTeal.withValues(alpha: 0.16),
          borderRadius: BorderRadius.circular(6.0),
        ),
        child: const Text(
          'MAXED',
          style: TextStyle(
            fontFamily: 'Roboto',
            fontSize: 10.5,
            fontWeight: FontWeight.w900,
            color: _ResearchTokens.accentTeal,
          ),
        ),
      );
    }

    return GestureDetector(
      key: Key('buy_research_${perk.id}'),
      onTap: canAfford ? onTap : null,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 6.0),
        decoration: BoxDecoration(
          color: canAfford
              ? _ResearchTokens.accentRust
              : palette.subtleBorder.withValues(alpha: 0.45),
          borderRadius: BorderRadius.circular(6.0),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            FerrisSvgIcon.spark(
              size: 13.0,
              color: canAfford
                  ? _ResearchTokens.accentGold
                  : palette.secondaryText,
            ),
            const SizedBox(width: 4.0),
            Text(
              '$cost',
              style: TextStyle(
                fontFamily: 'Roboto',
                fontSize: 11.5,
                fontWeight: FontWeight.w900,
                color: canAfford ? Colors.white : palette.secondaryText,
                fontFeatures: _ResearchTokens.digits,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildFooterControls(
    FerrisGameThemePalette palette,
    bool isTouchViewport,
  ) {
    return Row(
      mainAxisAlignment: isTouchViewport
          ? MainAxisAlignment.end
          : MainAxisAlignment.spaceBetween,
      children: <Widget>[
        if (!isTouchViewport)
          Flexible(
            child: Text(
              _ResearchTokens.desktopKeyHint,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                fontFamily: 'Roboto',
                fontSize: 11.0,
                color: palette.secondaryText,
              ),
            ),
          ),
        TextButton(
          key: const Key('close_reef_research_dialog'),
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(
            'CLOSE',
            style: TextStyle(
              fontFamily: 'Roboto',
              fontSize: 12.0,
              fontWeight: FontWeight.w800,
              color: _ResearchTokens.accentRust,
            ),
          ),
        ),
      ],
    );
  }
}

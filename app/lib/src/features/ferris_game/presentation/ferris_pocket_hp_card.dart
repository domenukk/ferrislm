import 'dart:math' as math;
import 'package:flutter/material.dart';

import 'ferris_multiverse_svg_painter.dart';
import 'ferris_pocket_rpg_widgets.dart';

/// Retro Game Boy HP status card for player and enemy Ferrises with Party Orbs,
/// Elemental Matchup Badge, inline `[TAG]` switch chip, and Borrow-Checker Overdrive Gauge.
class PocketRetroHpCard extends StatelessWidget {
  final String title;
  final String subtitle;
  final MultiverseSpecialtyType type;
  final int level;
  final int hp;
  final int maxHp;
  final int? partyCount;
  final int maxPartyCount;
  final double? overdriveCharge;
  final double? xpRatio;
  final String? matchupBadge;
  final Color? matchupColor;
  final bool isPlayer;
  final VoidCallback? onTagSwitch;
  final PocketStatusCondition? statusCondition;

  const PocketRetroHpCard({
    super.key,
    required this.title,
    required this.subtitle,
    required this.type,
    required this.level,
    required this.hp,
    required this.maxHp,
    this.partyCount,
    this.maxPartyCount = 3,
    this.overdriveCharge,
    this.xpRatio,
    this.matchupBadge,
    this.matchupColor,
    this.isPlayer = false,
    this.onTagSwitch,
    this.statusCondition,
  });

  static const Color _ink = Color(0xFF101810);
  static const double _minCardLogicalWidth = 156.0;

  @override
  Widget build(BuildContext context) {
    final double ratio = (hp / math.max(1, maxHp)).clamp(0.0, 1.0);
    final Color barColor = ratio > 0.5
        ? const Color(0xFF16A34A)
        : (ratio > 0.22 ? const Color(0xFFEAB308) : const Color(0xFFDC2626));
    final double od = (overdriveCharge ?? 0.0).clamp(0.0, 1.0);
    final bool odReady = od >= 0.99;
    final double xp = (xpRatio ?? 0.0).clamp(0.0, 1.0);

    return PocketLBracketHud(
      isEnemy: !isPlayer,
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints constraints) {
          final double targetWidth = constraints.maxWidth.isFinite
              ? math.max(constraints.maxWidth, _minCardLogicalWidth)
              : _minCardLogicalWidth;
          return FittedBox(
            fit: BoxFit.scaleDown,
            alignment: Alignment.centerLeft,
            child: SizedBox(
              width: targetWidth,
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  _buildHeaderRow(),
                  const SizedBox(height: 3.0),
                  _buildSubtitleRow(),
                  const SizedBox(height: 4.0),
                  _buildHpGaugeRow(ratio, barColor),
                  if (overdriveCharge != null) ...<Widget>[
                    const SizedBox(height: 3.5),
                    _buildOverdriveRow(od, odReady, xp),
                  ],
                ],
              ),
            ),
          );
        },
      ),
    );
  }

  Widget _buildHeaderRow() {
    return Row(
      children: <Widget>[
        Expanded(
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Flexible(
                child: PocketScaleDownText(
                  title,
                  fontSize: 14.5,
                  alignment: Alignment.centerLeft,
                  height: 1.05,
                  letterSpacing: 0.5,
                ),
              ),
              if (statusCondition != null) ...<Widget>[
                const SizedBox(width: 4.0),
                Container(
                  key: Key('pocket_status_name_${statusCondition!.label}'),
                  padding: const EdgeInsets.symmetric(
                    horizontal: 3.0,
                    vertical: 0.5,
                  ),
                  decoration: BoxDecoration(
                    color: statusCondition!.badgeColor,
                    borderRadius: BorderRadius.circular(3.0),
                    border: Border.all(color: _ink, width: 1.0),
                  ),
                  child: Text(
                    statusCondition!.badgeLabel,
                    style: PocketRpgPalette.mono(
                      size: 9.0,
                      color: _ink,
                      weight: FontWeight.w900,
                    ),
                  ),
                ),
              ],
            ],
          ),
        ),
        const SizedBox(width: 6.0),
        Text(
          ':L$level',
          style: PocketRpgPalette.mono(
            size: 13.5,
            color: _ink,
            letterSpacing: 0.4,
          ).copyWith(
            fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
          ),
        ),
      ],
    );
  }

  Widget _buildSubtitleRow() {
    return Row(
      children: <Widget>[
        Expanded(
          child: PocketScaleDownText(
            subtitle.toUpperCase(),
            fontSize: 11.2,
            color: const Color(0xFF1E3A2F),
            alignment: Alignment.centerLeft,
            height: 1.05,
            letterSpacing: 0.25,
          ),
        ),
        if (partyCount != null && partyCount! > 0) ...<Widget>[
          const SizedBox(width: 4.0),
          Row(
            mainAxisSize: MainAxisSize.min,
            children: List<Widget>.generate(math.max(1, maxPartyCount), (
              int idx,
            ) {
              final bool active = idx < partyCount!;
              return Padding(
                padding: const EdgeInsets.only(right: 2.5),
                child: CustomPaint(
                  size: const Size(10.0, 10.0),
                  painter: PocketCaughtPodIconPainter(
                    isCaught: active,
                    isSeen: true,
                  ),
                ),
              );
            }),
          ),
        ],
        if (onTagSwitch != null) ...<Widget>[
          const SizedBox(width: 5.0),
          GestureDetector(
            key: const Key('pocket_quick_tag_switch'),
            behavior: HitTestBehavior.opaque,
            onTap: onTagSwitch,
            child: Text(
              '>TAG',
              style: PocketRpgPalette.mono(
                size: 11.2,
                color: const Color(0xFFB45309),
              ),
            ),
          ),
        ],
        if (matchupBadge != null) ...<Widget>[
          const SizedBox(width: 5.0),
          Text(
            matchupBadge!,
            style: PocketRpgPalette.mono(
              size: 11.0,
              color: matchupColor ?? const Color(0xFF15803D),
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildHpGaugeRow(double ratio, Color barColor) {
    return Row(
      children: <Widget>[
        Text(
          'HP:',
          style: PocketRpgPalette.mono(
            size: 12.0,
            color: _ink,
          ),
        ),
        const SizedBox(width: 5.0),
        Expanded(
          child: Pocket8BitPixelBar(
            ratio: ratio,
            fillColor: barColor,
            height: 9.0,
          ),
        ),
        const SizedBox(width: 6.0),
        Text(
          '$hp/$maxHp',
          style: PocketRpgPalette.mono(
            size: 12.2,
            color: _ink,
          ).copyWith(
            fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
          ),
        ),
      ],
    );
  }

  Widget _buildOverdriveRow(double od, bool odReady, double xp) {
    final int odPct = (od * 100).round();
    return Row(
      children: <Widget>[
        Text(
          'EXP',
          style: PocketRpgPalette.mono(
            size: 10.5,
            color: const Color(0xFF0369A1),
          ),
        ),
        const SizedBox(width: 4.0),
        Expanded(
          child: Pocket8BitPixelBar(
            ratio: xp,
            fillColor: const Color(0xFF06B6D4),
            height: 5.5,
          ),
        ),
        const SizedBox(width: 6.0),
        Container(
          key: const Key('pocket_overdrive_pill'),
          padding: const EdgeInsets.symmetric(horizontal: 5.0, vertical: 1.5),
          decoration: BoxDecoration(
            color: odReady ? const Color(0xFFFACC15) : const Color(0xFF1E293B),
            border: Border.all(
              color: odReady ? const Color(0xFFB45309) : _ink,
              width: 1.4,
            ),
            boxShadow: odReady
                ? const <BoxShadow>[
                    BoxShadow(
                      color: Color(0x99FACC15),
                      blurRadius: 4.0,
                      spreadRadius: 0.5,
                    ),
                  ]
                : const <BoxShadow>[],
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Icon(
                Icons.bolt_rounded,
                size: 11.0,
                color: odReady ? _ink : const Color(0xFFFACC15),
              ),
              const SizedBox(width: 2.0),
              Text(
                odReady ? 'OVERDRIVE' : '$odPct%',
                style: PocketRpgPalette.mono(
                  size: 9.8,
                  color: odReady ? _ink : const Color(0xFFFACC15),
                  weight: FontWeight.w900,
                ).copyWith(
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

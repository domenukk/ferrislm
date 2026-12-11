part of 'ferris_pocket_battle_view.dart';

extension _FerrisPocketBattleOverlaysExt on _FerrisPocketBattleViewState {
  Widget _buildStartMenuModal() {
    const Color ink = Color(0xFF101810);
    const Color lcdCream = Color(0xFFEFF8E0);
    const Color selectedRed = Color(0xFFB91C1C);
    final String blinkCursor =
        (_lcdAnimController.value % 0.5 < 0.25 || _isTestEnv) ? '>' : ' ';

    return Positioned(
      top: 46.0,
      right: 8.0,
      bottom: 4.0,
      child: Align(
        alignment: Alignment.topRight,
        child: LayoutBuilder(
          builder: (BuildContext context, BoxConstraints box) {
            final int itemCount = PocketStartMenuItem.values.length;
            final double availH =
                box.maxHeight.isFinite ? box.maxHeight : 310.0;
            final double itemHeight =
                ((availH - 22.0) / itemCount).clamp(26.0, 44.0);
            final double itemPadV = itemHeight < 36.0 ? 2.0 : 6.0;
            return Container(
              key: const Key('pocket_start_menu_modal'),
              width: 184.0,
              padding: const EdgeInsets.all(2.5),
              decoration: BoxDecoration(
                color: lcdCream,
                border: Border.all(color: ink, width: 3.0),
                boxShadow: const <BoxShadow>[
                  BoxShadow(
                    color: ink,
                    offset: Offset(3.0, 3.0),
                  ),
                ],
              ),
              child: Container(
                padding:
                    const EdgeInsets.symmetric(horizontal: 8.0, vertical: 4.0),
                decoration: BoxDecoration(
                  color: lcdCream,
                  border: Border.all(color: ink, width: 1.5),
                ),
                child: SingleChildScrollView(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: <Widget>[
                      for (int i = 0; i < itemCount; i++) ...<Widget>[
                        GestureDetector(
                          key: Key('pocket_start_menu_item_$i'),
                          behavior: HitTestBehavior.opaque,
                          onTap: () {
                            _update(() => _startMenuCursorIndex = i);
                            _onPressA();
                          },
                          child: ConstrainedBox(
                            constraints: BoxConstraints(minHeight: itemHeight),
                            child: Align(
                              alignment: Alignment.centerLeft,
                              child: Padding(
                                padding: EdgeInsets.symmetric(
                                  horizontal: 2.0,
                                  vertical: itemPadV,
                                ),
                                child: FittedBox(
                                  fit: BoxFit.scaleDown,
                                  alignment: Alignment.centerLeft,
                                  child: Text(
                                    _startMenuCursorIndex == i
                                        ? '$blinkCursor ${PocketStartMenuItem.values[i].label}'
                                        : '   ${PocketStartMenuItem.values[i].label}',
                                    style: TextStyle(
                                      fontFamily:
                                          ThemeConstants.monospaceFontFamily,
                                      fontFamilyFallback:
                                          ThemeConstants.monospaceFontFallback,
                                      fontSize: 12.0,
                                      fontWeight: FontWeight.w900,
                                      height: 1.1,
                                      color: _startMenuCursorIndex == i
                                          ? selectedRed
                                          : ink,
                                      letterSpacing: 0.6,
                                    ),
                                  ),
                                ),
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
          },
        ),
      ),
    );
  }

  /// 1-tap 8-Type Matchup Cheat-Sheet Overlay (replaces colliding SELECT bar).
  Widget _buildTypeChartOverlay() {
    const Color ink = Color(0xFF101810);
    const Color lcdCream = Color(0xFFEFF8E0);
    return Positioned(
      left: 8.0,
      right: 8.0,
      top: 46.0,
      child: Container(
        key: const Key('pocket_type_chart_overlay'),
        padding: const EdgeInsets.all(2.0),
        decoration: BoxDecoration(
          color: lcdCream,
          border: Border.all(color: ink, width: 2.4),
          boxShadow: const <BoxShadow>[
            BoxShadow(color: ink, offset: Offset(3.0, 3.0)),
          ],
        ),
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 6.0),
          decoration: BoxDecoration(
            color: lcdCream,
            border: Border.all(color: ink, width: 1.2),
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              Row(
                children: <Widget>[
                  const Expanded(
                    child: Text(
                      '8-TYPE MATCHUP CHART (2× SUPER / 0.5× WEAK)',
                      style: TextStyle(
                        fontFamily: ThemeConstants.monospaceFontFamily,
                        fontFamilyFallback:
                            ThemeConstants.monospaceFontFallback,
                        fontSize: 10.5,
                        fontWeight: FontWeight.w900,
                        color: ink,
                      ),
                    ),
                  ),
                  GestureDetector(
                    key: const Key('pocket_type_chart_close'),
                    behavior: HitTestBehavior.opaque,
                    onTap: () => _update(() => _isTypeChartOpen = false),
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 6.0,
                        vertical: 2.0,
                      ),
                      color: ink,
                      child: const Text(
                        'CLOSE [B]',
                        style: TextStyle(
                          fontFamily: ThemeConstants.monospaceFontFamily,
                          fontFamilyFallback:
                              ThemeConstants.monospaceFontFallback,
                          fontSize: 9.0,
                          fontWeight: FontWeight.w900,
                          color: Color(0xFFFACC15),
                        ),
                      ),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 5.0),
              for (final MultiverseSpecialtyType t
                  in MultiverseSpecialtyType.values)
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 1.5),
                  child: Row(
                    children: <Widget>[
                      SizedBox(
                        width: 52.0,
                        child: PocketRpgBadge(
                          label: t.label,
                          backgroundColor: t.badgeColor,
                          textColor: t.badgeTextColor,
                          fontSize: 8.2,
                          padding: const EdgeInsets.symmetric(
                            horizontal: 4.0,
                            vertical: 1.0,
                          ),
                        ),
                      ),
                      const SizedBox(width: 6.0),
                      Expanded(
                        child: FittedBox(
                          fit: BoxFit.scaleDown,
                          alignment: Alignment.centerLeft,
                          child: Text(
                            '2× ${t.strongAgainstAll.join(", ")}  ·  0.5× ${t.weakAgainstAll.join(", ")}',
                            style: const TextStyle(
                              fontFamily: ThemeConstants.monospaceFontFamily,
                              fontFamilyFallback:
                                  ThemeConstants.monospaceFontFallback,
                              fontSize: 9.2,
                              fontWeight: FontWeight.w800,
                              color: ink,
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildMapLegendOverlay() {
    const Color ink = Color(0xFF101810);
    const Color lcdCream = Color(0xFFEFF8E0);
    const Color tealLoc = Color(0xFF0F766E);
    const Color slateMuted = Color(0xFF334155);

    final (int cx, int cy) = _chestCoords;
    final String locationDesc = _resolveMapLocationDesc(cx, cy);

    return Positioned(
      left: 8.0,
      right: 8.0,
      top: 46.0,
      child: Container(
        key: const Key('pocket_map_legend_overlay'),
        padding: const EdgeInsets.all(2.0),
        decoration: BoxDecoration(
          color: lcdCream,
          border: Border.all(color: ink, width: 2.2),
          boxShadow: const <BoxShadow>[
            BoxShadow(
              color: ink,
              offset: Offset(2.0, 2.0),
            ),
          ],
        ),
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 5.0),
          decoration: BoxDecoration(
            color: lcdCream,
            border: Border.all(color: ink, width: 1.2),
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              _buildMapLegendHeaderRow(cx, cy),
              const SizedBox(height: 3.0),
              Text(
                'LOCATION: $locationDesc',
                style: const TextStyle(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: 10.5,
                  fontWeight: FontWeight.w800,
                  color: tealLoc,
                ),
              ),
              const SizedBox(height: 2.0),
              const Text(
                'TIDEPOOL (0B): [0,0] CENTER • [1,0] MART • [2,0] DEX • [2,3] GYM #1 | ABYSS (1B): [4,3] GYM 2-3 | VENT (2B): [6,2] GYM #4 (3B) • [6,3] TOP 4 (4B)',
                style: TextStyle(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: 9.0,
                  fontWeight: FontWeight.w700,
                  color: slateMuted,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  String _resolveMapLocationDesc(int cx, int cy) {
    final OverworldLandmarkKind? landmark =
        OverworldLandmarkKind.findAt(_wildPlayerX, _wildPlayerY);
    if (landmark != null) {
      return '${landmark.name} (${landmark.tag})';
    }
    final OverworldRouteRival? rival =
        OverworldRouteRival.findAt(_wildPlayerX, _wildPlayerY);
    if (rival != null && !_defeatedRivalIds.contains(rival.id)) {
      return 'ROUTE RIVAL: ${rival.name}';
    }
    if (_wildPlayerX == cx && _wildPlayerY == cy) {
      return 'CHEST TILE (TREASURE POD!)';
    }
    if (PocketOverworldLayout.isKelpAt(_wildPlayerX, _wildPlayerY)) {
      return 'TALL KELP PATCH (WILD CRABS)';
    }
    return 'COBBLESTONE ROAD (SAFE)';
  }

  Widget _buildMapLegendHeaderRow(int cx, int cy) {
    const Color ink = Color(0xFF101810);
    const Color amberChest = Color(0xFFB45309);
    return Row(
      children: <Widget>[
        Flexible(
          child: FittedBox(
            fit: BoxFit.scaleDown,
            alignment: Alignment.centerLeft,
            child: Text(
              'COVE OVERWORLD MAP • POS: ($_wildPlayerX, $_wildPlayerY)',
              style: const TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: 11.5,
                fontWeight: FontWeight.w900,
                color: ink,
              ),
            ),
          ),
        ),
        const SizedBox(width: 6.0),
        Text(
          'CHEST: ($cx, $cy)',
          style: const TextStyle(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontSize: 10.5,
            fontWeight: FontWeight.w800,
            color: amberChest,
          ),
        ),
      ],
    );
  }
}

part of 'ferris_multiverse_svg_painter.dart';

/// Extension on [FerrisMultiverseSvgPainter] providing the 8-bit Game Boy pixel-art
/// raster matrix generator and integer-aligned renderer for all 12 Multiverse species.
extension FerrisMultiverseGameboySpritesExt on FerrisMultiverseSvgPainter {
  static final Map<(MultiverseFerrisId, int, bool), List<String>> _matrixCache =
      <(MultiverseFerrisId, int, bool), List<String>>{};

  /// Renders a true, integer-aligned 8-bit pixel-art sprite (`24x18` raster matrix)
  /// for all 12 species (Crabs, Tensor LLaMA, Dart Humming-Drake, eBPF Tux-Emperor,
  /// and Async Gopher-Mech) across Evolution Stages 1, 2, and 3.
  void _paint8BitGameBoySprite(Canvas canvas, Size size) {
    final int clampedStage = evolutionStage.clamp(1, 3);
    final List<String> matrix = _matrixCache.putIfAbsent(
      (species, clampedStage, isBackSprite),
      () => switch (species.archetype) {
        CreatureArchetype.llama => _buildLlamaMatrix(),
        CreatureArchetype.dartBird => _buildDartBirdMatrix(),
        CreatureArchetype.penguin => _buildPenguinMatrix(),
        CreatureArchetype.gopher => _buildGopherMatrix(),
        CreatureArchetype.crab =>
          isBackSprite ? _buildBackCrabMatrix() : _buildFrontCrabMatrix(),
      },
    );

    final int gridW = matrix.fold<int>(
      24,
      (int best, String row) => math.max(best, row.length),
    );
    final int gridH = matrix.length;
    final double rawPx = math.min(size.width / gridW, size.height / gridH);
    final double px =
        rawPx >= 2.0 ? rawPx.floorToDouble() : math.max(1.0, rawPx);
    final double totalW = gridW * px;
    final double totalH = gridH * px;
    final double originX = ((size.width - totalW) * 0.5).roundToDouble();
    final int bobSteps = (math.sin(phase * 2.0 * math.pi) * 1.1).round();
    final double originY =
        ((size.height - totalH) * 0.5 + bobSteps * px).roundToDouble();

    const Color ink = Color(0xFF101810);
    const Color pureWhite = Color(0xFFF8FCEF);
    const Color gold = Color(0xFFFACC15);
    const Color cyan = Color(0xFF38BDF8);
    const Color red = Color(0xFFEF4444);
    const Color orange = Color(0xFFF97316);
    const Color emerald = Color(0xFF16A34A);
    final Color c1 = species.primaryColor;
    final Color c2 = species.secondaryColor;
    final Color shade = Color.lerp(c1, ink, 0.38)!;
    final Color hi = Color.lerp(c1, pureWhite, 0.52)!;

    Color? colorFor(int codeUnit) => switch (codeUnit) {
          0x23 /* # */ => ink,
          0x31 /* 1 */ => c1,
          0x32 /* 2 */ => c2,
          0x53 /* S */ => shade,
          0x48 /* H */ => hi,
          0x57 /* W */ => pureWhite,
          0x47 /* G */ => gold,
          0x43 /* C */ => cyan,
          0x52 /* R */ => red,
          0x4F /* O */ => orange,
          0x45 /* E */ => emerald,
          _ => null,
        };

    double xEdge(int col) => (originX + col * px).roundToDouble();
    double yEdge(int row) => (originY + row * px).roundToDouble();

    final Paint paint = FerrisMultiverseSvgPainter._sharedPixelPaint;
    for (int y = 0; y < gridH && y < matrix.length; y++) {
      final String row = matrix[y];
      final double y0 = yEdge(y);
      final double y1 = yEdge(y + 1);
      if (y1 <= y0) continue;
      int x = 0;
      while (x < gridW) {
        final int srcX = flipHorizontal ? (gridW - 1 - x) : x;
        final int ch = srcX < row.length ? row.codeUnitAt(srcX) : 0x2E;
        final Color? col = colorFor(ch);
        if (col == null) {
          x++;
          continue;
        }
        int runEnd = x + 1;
        while (runEnd < gridW) {
          final int nextSrcX = flipHorizontal ? (gridW - 1 - runEnd) : runEnd;
          final int nextCh =
              nextSrcX < row.length ? row.codeUnitAt(nextSrcX) : 0x2E;
          if (nextCh != ch) break;
          runEnd++;
        }
        final double x0 = xEdge(x);
        final double x1 = xEdge(runEnd);
        if (x1 > x0) {
          paint.color = col;
          canvas.drawRect(Rect.fromLTRB(x0, y0, x1, y1), paint);
        }
        x = runEnd;
      }
    }
  }

  List<String> _buildFrontCrabBaseRows() =>
      switch (evolutionStage.clamp(1, 3)) {
        1 => <String>[
            '........................',
            '..##................##..',
            '.#H1#....######....#1H#.',
            '#H1.#..##HHHHHH##..#.1H#',
            '#1S###.#H111111H#.###S1#',
            '.#S11###11111111###11S#.',
            '..####111111111111####..',
            '....#111W#1111W#111#....',
            '....#111##1111##111#....',
            '....#11111####11111#....',
            '....#S111111111111S#....',
            '...##SS1111111111SS##...',
            '..#1S##############S1#..',
            '.#1#..#1S#....#S1#..#1#.',
            '.##..#1#..#1##1#..#1#.##',
            '....##...#1#..#1#...##..',
            '.........##....##.......',
            '........................',
          ],
        2 => <String>[
            '.##.......####.......##.',
            '#2H#....##2222##....#H2#',
            '#H1#..##HHHHHHHH##..#1H#',
            '#1..##.#H111111H#.##..1#',
            '#1S#2#.#11111111#.#2#S1#',
            '.#S11###11111111###11S#.',
            '..####211111111112####..',
            '....#111W#1111W#111#....',
            '....#111##1111##111#....',
            '....#11111####11111#....',
            '....#S211111111112S#....',
            '...##SS1111111111SS##...',
            '..#2S##############S2#..',
            '.#2#..#2S#....#S2#..#2#.',
            '.##..#2#..#2##2#..#2#.##',
            '....##...#2#..#2#...##..',
            '.........##....##.......',
            '........................',
          ],
        _ => <String>[
            '.##...#..#.##.#..#...##.',
            '#GH#..##GGGGGGGG##..#HG#',
            '#H1#.#GGGGGRRGGGGG#.#1H#',
            '#1..###HHHHHHHHHH###..1#',
            '#1S#G##H11111111H##G#S1#',
            '.#SG1###11111111###1GS#.',
            '..####G1111111111G####..',
            '....#111W#1111W#111#....',
            '....#111##1111##111#....',
            '....#11111####11111#....',
            '....#SG111GGGG111GS#....',
            '...##SS1111111111SS##...',
            '..#GS##############SG#..',
            '.#G#..#2S#....#S2#..#G#.',
            '.##..#2#..#G##G#..#2#.##',
            '....##...#2#..#2#...##..',
            '.........##....##.......',
            '........................',
          ],
      };

  List<String> _buildFrontCrabMatrix() {
    final List<String> rows = _buildFrontCrabBaseRows();

    void patch(int y, int x, String segment) {
      if (y < 0 || y >= rows.length) return;
      final String r = rows[y];
      final int end = (x + segment.length).clamp(0, r.length);
      rows[y] =
          r.substring(0, x) + segment.substring(0, end - x) + r.substring(end);
    }

    switch (species) {
      case MultiverseFerrisId.mechaFerris:
        // Curved twin cyber-antennae + sleek glowing cyan visor across eyes
        patch(0, 6, '#C#......#C#');
        patch(1, 7, '#2######2#');
        patch(7, 6, '#CCCCCCCCCC#');
        patch(8, 6, '#CCWWCCCCWW#');
      case MultiverseFerrisId.unsafeFerris:
        // Forehead crimson 3rd eye + Cthulhu mouth tentacles
        patch(5, 10, '#RR#');
        patch(9, 8, '#2#22#2#');
        patch(10, 8, '.2.##.2.');
      case MultiverseFerrisId.cryoFerris:
        // Pointed ice crystal crown spires
        patch(0, 8, '.#C##C#.');
        patch(1, 7, '#CW#WW#WC#');
      case MultiverseFerrisId.shogunFerris:
        // Crescent golden kabuto horns
        patch(0, 6, '#G#......#G#');
        patch(1, 7, '#GG####GG#');
      case MultiverseFerrisId.chronoFerris:
        // Golden hourglass crest on forehead
        patch(5, 10, '#GG#');
      case MultiverseFerrisId.magmaFerris:
        // Glowing magma fissure on dome
        patch(5, 9, 'GOOGOO');
      case MultiverseFerrisId.astralFerris:
        // Starlight crown pips
        patch(5, 9, 'W.GG.W');
      default:
        break;
    }
    return rows;
  }

  List<String> _buildBackCrabMatrix() {
    final bool s2 = evolutionStage >= 2;
    final bool s3 = evolutionStage >= 3;
    return <String>[
      s3 ? '.......#.##.##.#..####..' : '..................####..',
      s3
          ? '......##GGGGGGGG##GH1H#.'
          : (s2 ? '.......##222222##.#H1H#.' : '..................#H1H#.'),
      s3 ? '.....#GGGRRGGGGGG#1..1H#' : '......##########.#1..1H#',
      '....##HHHHHHHHHH###S11H#',
      '.###H11111111111H###11S#',
      '#H1##11111111111111##S#.',
      '#1.1#111111W#11W#111#...',
      '#1S1#111111##11##111#...',
      '.#S1###1111111111111#...',
      '..####2211111####11S#...',
      '....#S221111111111SS#...',
      '...##SS1111GGGG11SS##...',
      '..#1S##############S2#..',
      '.#1#..#1S#....#S2#..#2#.',
      '.##..#1#..#1##2#..#2#.##',
      '....##...#1#..#2#...##..',
      '.........##....##.......',
      '........................',
    ];
  }

  List<String> _buildLlamaMatrix() {
    final bool s2 = evolutionStage >= 2;
    final bool s3 = evolutionStage >= 3;
    return <String>[
      s3 ? '....##.#G#.#####..........' : '....##...##...............',
      s3 ? '...#1H###G#1H#CCCCCCCC#...' : '...#1H#.#1H#..............',
      s3 ? '...#11###1111##GGGGGG##...' : '...#11###111#.............',
      '..#H111111111#............',
      '.#W11CCCCCC11#............',
      '.#111CW11WC11#..######....',
      '..####111111###2222222#...',
      '.....#11222211#2GGGG222#..',
      '.....#11111111#2G22G222#..',
      '.....#H1111111122222222#..',
      '.....#1111111111111111S###',
      '.....#S111111111111111S#G#',
      '......##S111111111111S###.',
      '.......#1S#.#1S#.#1S#.#1S#',
      '.......#1S#.#1S#.#1S#.#1S#',
      s2 ? '.......#GG#.#GG#.#GG#.#GG#' : '.......#SS#.#SS#.#SS#.#SS#',
      '.......###..###..###..###.',
      '..........................',
    ];
  }

  List<String> _buildDartBirdMatrix() {
    final bool s2 = evolutionStage >= 2;
    final bool s3 = evolutionStage >= 3;
    return <String>[
      s3 ? '..........##GG##..........' : '...........####...........',
      s2 ? '.........##GGGG##.........' : '..........#2222#..........',
      '.###.....#H1111H#.....###.',
      '.#2H##..#H111111H#..##H2#.',
      '#222H###11W#11W#11###H222#',
      '.#22222#11##11##11#22222#.',
      '..#S222#111OOOO111#222S#..',
      '...##S2#1111OO1111#2S##...',
      s3 ? '.##..###11GGGGGG11###..##.' : '.....###11WWWWWW11###.....',
      s3 ? '#GH#...#1WWWWWWWW1#...#HG#' : '.......#1WWWWWWWW1#.......',
      '.......#S1WWWWWW1S#.......',
      '........#S111111S#........',
      '.........###GG###.........',
      '........#G##GG##G#........',
      '........##.#GG#.##........',
      '...........#GG#...........',
      '............##............',
      '..........................',
    ];
  }

  List<String> _buildPenguinMatrix() {
    final bool s2 = evolutionStage >= 2;
    final bool s3 = evolutionStage >= 3;
    return <String>[
      s3 ? '.......#G##G##G#...#G#...' : '........#G##G#.....#G#...',
      '.......#GGGGGGGG#.#GGG#..',
      '.......##########.#.#G#..',
      '......##H111111H##..#G#..',
      '.....#111W#11W#111#.#G#..',
      '.....#111##11##111#.#G#..',
      '.....#1111OOOO1111#.#G#..',
      s2 ? '...###R11WWWWWW11R###G#..' : '....##111WWWWWW111##.#G#.',
      s2 ? '..#R1#11WWWWWWWW11#1R#G#.' : '...#1#11WWWWWWWW11#1#G#..',
      s2 ? '..#R1#11WWWRRWWW11#1R#G#.' : '...#1#11WWWWWWWW11#1#G#..',
      s2 ? '..#R1#11WWWWWWWW11#1R#G#.' : '...#1#11WWWWWWWW11#1#G#..',
      '...###S1WWWWWWWW1S###G#..',
      '.....#S11WWWWWW11S#.#G#..',
      '......##S111111S##..#G#..',
      '......#OO######OO#..#G#..',
      '.....#OOO#....#OOO#..#...',
      '.....#####....#####......',
      '.........................',
    ];
  }

  List<String> _buildGopherMatrix() {
    final bool s2 = evolutionStage >= 2;
    final bool s3 = evolutionStage >= 3;
    return <String>[
      s3 ? '..###...########...###..' : '........########........',
      s2 ? '.#GGG#.#GGGWWGGG#.#GGG#.' : '.......#GGGGGGGG#.......',
      '######.#GGGGGGGG#.######',
      '#EEEE###HHHHHHHH###EEEE#',
      '#E11E##1111111111##E11E#',
      '#EEEE#11WW#11WW#11#EEEE#',
      '.#EE##11W##11W##11##EE#.',
      '.#EE##11111##11111##EE#.',
      '.####.#111WWWW111#.####.',
      '......#111W##W111#......',
      s3 ? '......#11GGGGGG11#......' : '......#1111111111#......',
      '......#S11111111S#......',
      '......#SS111111SS#......',
      '.......##SSSSSS##.......',
      '......#GG######GG#......',
      '.....#GGG#....#GGG#.....',
      '.....#####....#####.....',
      '........................',
    ];
  }
}

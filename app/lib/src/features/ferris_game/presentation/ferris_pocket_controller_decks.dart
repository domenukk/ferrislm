part of 'ferris_pocket_bottom_bar.dart';

/// Handheld landscape left wing containing the red battery indicator,
/// molded cross D-Pad, and SELECT system button.
class PocketHandheldLeftWing extends StatelessWidget {
  final void Function(int dx, int dy) onDirection;
  final VoidCallback onSelect;

  const PocketHandheldLeftWing({
    super.key,
    required this.onDirection,
    required this.onSelect,
  });

  @override
  Widget build(BuildContext context) {
    return Column(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: <Widget>[
        Row(
          children: <Widget>[
            Container(
              width: 10.0,
              height: 10.0,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: const Color(0xFFE11D48),
                border: Border.all(color: const Color(0xFF101810), width: 2.0),
              ),
            ),
            const SizedBox(width: 6.0),
            const Text(
              'BATTERY',
              style: TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: 10.5,
                fontWeight: FontWeight.w900,
                color: Color(0xFF101810),
                letterSpacing: 1.0,
              ),
            ),
          ],
        ),
        RetroMoldedCrossDpad(size: 118.0, onDirection: onDirection),
        PocketSystemPillButton(
          buttonKey: const Key('pocket_btn_select'),
          label: 'SELECT',
          onTap: onSelect,
        ),
      ],
    );
  }
}

/// Handheld landscape right wing containing retro branding,
/// angled A/B round action cluster, and START button.
class PocketHandheldRightWing extends StatelessWidget {
  final VoidCallback onPressA;
  final VoidCallback onPressB;
  final VoidCallback onStart;

  const PocketHandheldRightWing({
    super.key,
    required this.onPressA,
    required this.onPressB,
    required this.onStart,
  });

  @override
  Widget build(BuildContext context) {
    return Column(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: <Widget>[
        const Text(
          'CRAB-BOY 8-BIT',
          style: TextStyle(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontSize: 11.5,
            fontWeight: FontWeight.w900,
            fontStyle: FontStyle.italic,
            color: Color(0xFF1E1B4B),
            letterSpacing: 0.6,
          ),
        ),
        PocketActionABCluster(onPressA: onPressA, onPressB: onPressB),
        PocketSystemPillButton(
          buttonKey: const Key('pocket_btn_start'),
          label: 'START',
          onTap: onStart,
        ),
      ],
    );
  }
}

/// Handheld portrait bottom controller deck with centered SELECT/START,
/// cross D-Pad on the left, and A/B cluster on the right (compact & vertically centered).
class PocketHandheldPortraitDeck extends StatelessWidget {
  final void Function(int dx, int dy) onDirection;
  final VoidCallback onSelect;
  final VoidCallback onStart;
  final VoidCallback onPressA;
  final VoidCallback onPressB;

  const PocketHandheldPortraitDeck({
    super.key,
    required this.onDirection,
    required this.onSelect,
    required this.onStart,
    required this.onPressA,
    required this.onPressB,
  });

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints deckConstraints) {
        const double minDeckWidth = 360.0;
        const double minDeckHeight = 110.0;
        final double deckWidth = deckConstraints.maxWidth.isFinite
            ? math.max(deckConstraints.maxWidth, minDeckWidth)
            : minDeckWidth;
        final double deckHeight = deckConstraints.maxHeight.isFinite
            ? math.max(deckConstraints.maxHeight, minDeckHeight)
            : minDeckHeight;
        return FittedBox(
          fit: BoxFit.scaleDown,
          child: SizedBox(
            width: deckWidth,
            height: deckHeight,
            child: Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              crossAxisAlignment: CrossAxisAlignment.center,
              children: <Widget>[
                RetroMoldedCrossDpad(size: 102.0, onDirection: onDirection),
                Expanded(
                  child: Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 6.0),
                    child: FittedBox(
                      fit: BoxFit.scaleDown,
                      child: Column(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: <Widget>[
                          Text(
                            '* CRAB-BOY 8-BIT *',
                            style: PocketRpgPalette.mono(
                              size: 9.5,
                              color: const Color(0xFF1E1B4B),
                              letterSpacing: 0.8,
                            ),
                          ),
                          const SizedBox(height: 10.0),
                          Row(
                            mainAxisSize: MainAxisSize.min,
                            children: <Widget>[
                              PocketSystemPillButton(
                                buttonKey: const Key('pocket_btn_select'),
                                label: 'SELECT',
                                onTap: onSelect,
                              ),
                              const SizedBox(width: 8.0),
                              PocketSystemPillButton(
                                buttonKey: const Key('pocket_btn_start'),
                                label: 'START',
                                onTap: onStart,
                              ),
                            ],
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
                PocketActionABCluster(onPressA: onPressA, onPressB: onPressB),
              ],
            ),
          ),
        );
      },
    );
  }
}

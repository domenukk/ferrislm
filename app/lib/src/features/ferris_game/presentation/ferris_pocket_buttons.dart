part of 'ferris_pocket_bottom_bar.dart';

/// Handheld A/B arcade button cluster.
class PocketActionABCluster extends StatelessWidget {
  final VoidCallback onPressA;
  final VoidCallback onPressB;

  const PocketActionABCluster({
    super.key,
    required this.onPressA,
    required this.onPressB,
  });

  @override
  Widget build(BuildContext context) {
    Widget buildRoundBtn({
      required Key key,
      required String label,
      required Color color,
      required VoidCallback onTap,
    }) {
      return GestureDetector(
        key: key,
        onTap: onTap,
        child: Container(
          width: 50.0,
          height: 50.0,
          alignment: Alignment.center,
          decoration: BoxDecoration(
            shape: BoxShape.circle,
            color: color,
            border: Border.all(color: const Color(0xFF101810), width: 3.0),
            boxShadow: const <BoxShadow>[
              BoxShadow(color: Color(0xFF101810), offset: Offset(3, 4)),
            ],
          ),
          child: Text(
            label,
            style: const TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: 18.0,
              fontWeight: FontWeight.w900,
              color: Colors.white,
            ),
          ),
        ),
      );
    }

    return SizedBox(
      width: 118.0,
      height: 88.0,
      child: Stack(
        children: <Widget>[
          Positioned(
            left: 2.0,
            bottom: 4.0,
            child: buildRoundBtn(
              key: const Key('pocket_btn_b'),
              label: 'B',
              color: const Color(0xFF9F1239),
              onTap: onPressB,
            ),
          ),
          Positioned(
            right: 2.0,
            top: 4.0,
            child: buildRoundBtn(
              key: const Key('pocket_btn_a'),
              label: 'A',
              color: const Color(0xFFBE123C),
              onTap: onPressA,
            ),
          ),
        ],
      ),
    );
  }
}

/// Handheld SELECT / START stepped 8-bit pixel pill button.
class PocketSystemPillButton extends StatelessWidget {
  final Key buttonKey;
  final String label;
  final VoidCallback onTap;

  const PocketSystemPillButton({
    super.key,
    required this.buttonKey,
    required this.label,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      key: buttonKey,
      onTap: onTap,
      child: PocketRpgCard(
        backgroundColor: const Color(0xFF3F3F46),
        borderColor: const Color(0xFF101810),
        borderWidth: 2.0,
        shadowOffset: 2.0,
        padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 4.5),
        child: Text(
          label,
          style: const TextStyle(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontSize: 9.8,
            fontWeight: FontWeight.w900,
            color: Color(0xFFF8FAFC),
            letterSpacing: 0.6,
          ),
        ),
      ),
    );
  }
}

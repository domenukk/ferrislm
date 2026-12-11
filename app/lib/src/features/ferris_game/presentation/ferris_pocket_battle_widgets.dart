part of 'ferris_pocket_battle_view.dart';

/// Console frame and battle arena sub-widgets for Ferris Pocket Battle (`L151.D.3`).
class PocketBattleConsoleShell extends StatelessWidget {
  const PocketBattleConsoleShell({
    super.key,
    required this.isLandscape,
    required this.lcdScreen,
    required this.onDirection,
    required this.onSelect,
    required this.onStart,
    required this.onPressA,
    required this.onPressB,
  });

  final bool isLandscape;
  final Widget lcdScreen;
  final void Function(int dx, int dy) onDirection;
  final VoidCallback onSelect;
  final VoidCallback onStart;
  final VoidCallback onPressA;
  final VoidCallback onPressB;

  @override
  Widget build(BuildContext context) {
    return Container(
      key: const Key('ferris_pocket_battle_console_shell'),
      margin: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 4.0),
      padding: const EdgeInsets.all(12.0),
      decoration: BoxDecoration(
        gradient: const LinearGradient(
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
          colors: <Color>[
            Color(0xFFD2CFC2),
            Color(0xFFC0BDB0),
            Color(0xFFA8A496),
          ],
        ),
        borderRadius: const BorderRadius.only(
          topLeft: Radius.circular(18.0),
          topRight: Radius.circular(18.0),
          bottomLeft: Radius.circular(18.0),
          bottomRight: Radius.circular(46.0),
        ),
        border: Border.all(color: const Color(0xFF6E6B5F), width: 2.4),
        boxShadow: const <BoxShadow>[
          BoxShadow(
            color: Colors.black54,
            blurRadius: 16.0,
            offset: Offset(0.0, 8.0),
          ),
        ],
      ),
      child: isLandscape
          ? Row(
              children: <Widget>[
                SizedBox(
                  width: 128.0,
                  child: PocketHandheldLeftWing(
                    onDirection: onDirection,
                    onSelect: onSelect,
                  ),
                ),
                const SizedBox(width: 8.0),
                Expanded(child: lcdScreen),
                const SizedBox(width: 8.0),
                SizedBox(
                  width: 128.0,
                  child: PocketHandheldRightWing(
                    onPressA: onPressA,
                    onPressB: onPressB,
                    onStart: onStart,
                  ),
                ),
              ],
            )
          : Column(
              children: <Widget>[
                Expanded(child: lcdScreen),
                const SizedBox(height: 8.0),
                SizedBox(
                  height: 118.0,
                  child: PocketHandheldPortraitDeck(
                    onDirection: onDirection,
                    onSelect: onSelect,
                    onStart: onStart,
                    onPressA: onPressA,
                    onPressB: onPressB,
                  ),
                ),
              ],
            ),
    );
  }
}

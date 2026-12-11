import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'ferris_pocket_journey_types.dart';
import 'ferris_pocket_models.dart';
import 'ferris_pocket_rpg_widgets.dart';
import 'ferris_pocket_starter_widgets.dart';

export 'ferris_pocket_journey_types.dart';
export 'ferris_pocket_starter_widgets.dart';

/// Modal dialog for choosing 1 of 3 Lv5 starters or confirming a New Journey reset.
class FerrisPocketStarterModal extends StatefulWidget {
  final MultiverseFerrisId? initialStarter;
  final ValueChanged<MultiverseFerrisId> onStarterChosen;
  final VoidCallback? onCancel;
  final bool isRestart;

  const FerrisPocketStarterModal({
    super.key,
    this.initialStarter,
    required this.onStarterChosen,
    this.onCancel,
    this.isRestart = false,
  });

  @override
  State<FerrisPocketStarterModal> createState() =>
      FerrisPocketStarterModalState();
}

class FerrisPocketStarterModalState extends State<FerrisPocketStarterModal> {
  final FocusNode _modalFocusNode = FocusNode();
  late int _selectedIndex;
  bool _confirmPromptOpen = false;
  int _confirmChoiceIndex = 0; // 0 = CONFIRM, 1 = CANCEL

  @override
  void initState() {
    super.initState();
    final int idx = widget.initialStarter != null
        ? PocketJourneyConstants.starters.indexOf(widget.initialStarter!)
        : 0;
    _selectedIndex = idx >= 0 ? idx : 0;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) {
        _modalFocusNode.requestFocus();
      }
    });
  }

  @override
  void dispose() {
    _modalFocusNode.dispose();
    super.dispose();
  }

  MultiverseFerrisId get currentStarter =>
      PocketJourneyConstants.starters[_selectedIndex];
  bool get isConfirmPromptOpen => _confirmPromptOpen;
  int get confirmChoiceIndex => _confirmChoiceIndex;

  /// External D-Pad navigation router called by handheld console shell.
  void handleDirection(int dx, int dy) {
    if (_confirmPromptOpen) {
      if (dx != 0 || dy != 0) {
        setState(() {
          _confirmChoiceIndex = (_confirmChoiceIndex + 1) % 2;
        });
      }
      return;
    }
    if (dx != 0) {
      final int len = PocketJourneyConstants.starters.length;
      setState(() {
        _selectedIndex = ((_selectedIndex + dx) % len + len) % len;
      });
    }
  }

  /// External A button router.
  void handlePressA() {
    if (_confirmPromptOpen) {
      if (_confirmChoiceIndex == 0) {
        widget.onStarterChosen(currentStarter);
      } else {
        setState(() => _confirmPromptOpen = false);
      }
      return;
    }
    setState(() {
      _confirmPromptOpen = true;
      _confirmChoiceIndex = 0;
    });
  }

  /// External B button router.
  void handlePressB() {
    if (_confirmPromptOpen) {
      setState(() => _confirmPromptOpen = false);
      return;
    }
    if (widget.onCancel != null) {
      widget.onCancel!();
    }
  }

  KeyEventResult _handleKey(FocusNode node, KeyEvent event) {
    if (event is! KeyDownEvent) return KeyEventResult.ignored;
    final LogicalKeyboardKey k = event.logicalKey;
    if (k == LogicalKeyboardKey.arrowLeft || k == LogicalKeyboardKey.keyA) {
      handleDirection(-1, 0);
      return KeyEventResult.handled;
    } else if (k == LogicalKeyboardKey.arrowRight ||
        k == LogicalKeyboardKey.keyD) {
      handleDirection(1, 0);
      return KeyEventResult.handled;
    } else if (k == LogicalKeyboardKey.arrowUp ||
        k == LogicalKeyboardKey.arrowDown ||
        k == LogicalKeyboardKey.keyW ||
        k == LogicalKeyboardKey.keyS) {
      handleDirection(0, 1);
      return KeyEventResult.handled;
    } else if (k == LogicalKeyboardKey.enter ||
        k == LogicalKeyboardKey.space ||
        k == LogicalKeyboardKey.keyZ) {
      handlePressA();
      return KeyEventResult.handled;
    } else if (k == LogicalKeyboardKey.escape ||
        k == LogicalKeyboardKey.backspace ||
        k == LogicalKeyboardKey.keyX) {
      handlePressB();
      return KeyEventResult.handled;
    }
    return KeyEventResult.ignored;
  }

  @override
  Widget build(BuildContext context) {
    final MultiverseFerrisId starter = currentStarter;
    final String desc =
        PocketJourneyConstants.starterDescriptions[starter] ?? '';

    return Focus(
      focusNode: _modalFocusNode,
      autofocus: true,
      onKeyEvent: _handleKey,
      child: SizedBox.expand(
        child: Container(
          key: const Key('ferris_pocket_starter_modal'),
          color: StarterModalTokens.bgCream,
          padding: const EdgeInsets.all(StarterModalTokens.modalPadding),
          child: Stack(
            children: <Widget>[
              Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: <Widget>[
                  _buildModalHeaderBar(),
                  const SizedBox(height: 6.0),
                  Expanded(
                    child: SingleChildScrollView(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: <Widget>[
                          _buildCarouselRow(),
                          const SizedBox(height: 6.0),
                          StarterDetailCard(
                            starter: starter,
                            description: desc,
                          ),
                        ],
                      ),
                    ),
                  ),
                  const SizedBox(height: 6.0),
                  _buildFooterRow(),
                ],
              ),
              if (_confirmPromptOpen)
                StarterConfirmOverlay(
                  starter: starter,
                  isRestart: widget.isRestart,
                  confirmChoiceIndex: _confirmChoiceIndex,
                  onConfirm: widget.onStarterChosen,
                  onCancel: () => setState(() => _confirmPromptOpen = false),
                ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildModalHeaderBar() {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: 6.0,
        vertical: 3.5,
      ),
      color: StarterModalTokens.ink,
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: <Widget>[
          Expanded(
            child: PocketScaleDownText(
              widget.isRestart
                  ? 'NEW JOURNEY • CHOOSE PARTNER'
                  : 'PROFESSOR FERRIS LAB • PICK STARTER',
              fontSize: StarterModalTokens.fontTitle,
              color: StarterModalTokens.goldTag,
              alignment: Alignment.centerLeft,
            ),
          ),
          const SizedBox(width: 4.0),
          const PocketRpgBadge(
            label: 'LV 5',
            backgroundColor: Color(0xFFF6C945),
            textColor: Color(0xFF101810),
            fontSize: StarterModalTokens.fontSubtitle,
            padding: EdgeInsets.symmetric(
              horizontal: 6.0,
              vertical: 2.0,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildCarouselRow() {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceEvenly,
      children: <Widget>[
        for (int i = 0;
            i < PocketJourneyConstants.starters.length;
            i++) ...<Widget>[
          if (i > 0) const SizedBox(width: 4.0),
          Expanded(
            child: StarterMiniCard(
              species: PocketJourneyConstants.starters[i],
              isSelected: i == _selectedIndex,
              index: i,
              onSelected: (int index) {
                setState(() {
                  _selectedIndex = index;
                });
              },
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildFooterRow() {
    return Row(
      children: <Widget>[
        StarterNavButton(
          key: const Key('pocket_starter_prev'),
          label: '< PREV',
          onTap: () => handleDirection(-1, 0),
        ),
        const SizedBox(width: 4.0),
        Expanded(
          child: GestureDetector(
            key: const Key('pocket_starter_choose_button'),
            behavior: HitTestBehavior.opaque,
            onTap: handlePressA,
            child: ConstrainedBox(
              constraints: const BoxConstraints(minHeight: 44.0),
              child: const PocketRpgCard(
                padding: EdgeInsets.symmetric(vertical: 4.0),
                backgroundColor: StarterModalTokens.ink,
                borderWidth: StarterModalTokens.borderWidthThin,
                shadowOffset: 0.0,
                child: Center(
                  child: PocketScaleDownText(
                    '> [A] CHOOSE PARTNER',
                    fontSize: StarterModalTokens.fontSubtitle,
                    color: StarterModalTokens.goldTag,
                  ),
                ),
              ),
            ),
          ),
        ),
        const SizedBox(width: 4.0),
        StarterNavButton(
          key: const Key('pocket_starter_next'),
          label: 'NEXT >',
          onTap: () => handleDirection(1, 0),
        ),
      ],
    );
  }
}

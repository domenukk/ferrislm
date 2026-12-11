import 'package:flutter/material.dart';

import '../../../../core/constants/composer_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../models/ensemble_dispatch_preset.dart';

export '../../models/ensemble_dispatch_preset.dart';

/// Zero-clutter gesture wrapper around the existing Send (`↑`) button (`L112.D.1`).
///
/// Preserves standard tap-to-send behavior with zero extra permanent icons while opening
/// the 3-preset ensemble dispatch popover on long-press or secondary-click (right-click).
class SendButtonEnsembleGestureWrapper extends StatelessWidget {
  final Widget child;
  final bool enabled;
  final ValueChanged<EnsembleDispatchPreset> onSelectPreset;

  const SendButtonEnsembleGestureWrapper({
    super.key,
    required this.child,
    required this.enabled,
    required this.onSelectPreset,
  });

  Future<void> _showPresetPopover(
      BuildContext context, Offset globalPos) async {
    if (!enabled) {
      return;
    }
    final overlay =
        Overlay.maybeOf(context)?.context.findRenderObject() as RenderBox?;
    final RelativeRect position = overlay != null
        ? RelativeRect.fromRect(
            Rect.fromPoints(globalPos, globalPos),
            Offset.zero & overlay.size,
          )
        : const RelativeRect.fromLTRB(200.0, 200.0, 20.0, 80.0);

    final selected = await showMenu<EnsembleDispatchPreset>(
      context: context,
      position: position,
      items: EnsembleDispatchPreset.values.map((preset) {
        return PopupMenuItem<EnsembleDispatchPreset>(
          key: Key(ComposerConstants.ensemblePresetKey(preset.name)),
          value: preset,
          child: Row(
            children: <Widget>[
              Icon(
                preset.icon,
                size: LayoutConstants.iconSizeSmall,
                color: ThemeConstants.primarySeedColor,
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    Text(
                      preset.label,
                      style: const TextStyle(
                        fontWeight: FontWeight.w600,
                        fontSize: 13.0,
                      ),
                    ),
                    Text(
                      preset.subtitle,
                      style: const TextStyle(fontSize: 11.0),
                    ),
                  ],
                ),
              ),
            ],
          ),
        );
      }).toList(),
    );

    if (selected != null) {
      onSelectPreset(selected);
    }
  }

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      key: const Key(ComposerConstants.sendEnsembleGestureWrapperKey),
      excludeFromSemantics: true,
      behavior: HitTestBehavior.translucent,
      onLongPressStart: enabled
          ? (details) => _showPresetPopover(context, details.globalPosition)
          : null,
      onSecondaryTapDown: enabled
          ? (details) => _showPresetPopover(context, details.globalPosition)
          : null,
      child: child,
    );
  }
}

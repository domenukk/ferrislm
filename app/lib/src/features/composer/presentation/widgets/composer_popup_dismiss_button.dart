import 'package:flutter/material.dart';

/// Compact trailing `×` shown in composer `/` and `@` popup headers on touch
/// platforms, where there is no `Esc` key to dismiss the popover.
class ComposerPopupDismissButton extends StatelessWidget {
  const ComposerPopupDismissButton({
    required this.onDismiss,
    required this.height,
    super.key,
  });

  /// Tooltip and screen-reader label.
  static const String label = 'Dismiss suggestions';

  static const double _width = 36.0;
  static const double _iconSize = 15.0;

  final VoidCallback onDismiss;

  /// Matches the (text-scaled) header height so the target spans the header.
  final double height;

  /// Whether [platform] has no hardware `Esc` affordance by default.
  static bool isTouchPlatform(TargetPlatform platform) =>
      platform == TargetPlatform.iOS ||
      platform == TargetPlatform.android ||
      platform == TargetPlatform.fuchsia;

  @override
  Widget build(BuildContext context) {
    final ColorScheme colors = Theme.of(context).colorScheme;
    return SizedBox(
      width: _width,
      height: height,
      child: IconButton(
        tooltip: label,
        padding: EdgeInsets.zero,
        constraints: BoxConstraints.tightFor(width: _width, height: height),
        style: IconButton.styleFrom(
          tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        ),
        icon: Icon(
          Icons.close_rounded,
          size: _iconSize,
          color: colors.onSurfaceVariant,
        ),
        onPressed: onDismiss,
      ),
    );
  }
}

import 'package:flutter/widgets.dart';

import '../presentation/composer_overlay_types.dart';
import '../presentation/slash_command_autocomplete.dart';

/// Named gesture thresholds shared by composer capsule and autocomplete row swipe-right acceptance.
abstract final class ComposerSwipeThresholds {
  /// Minimum rightward drag distance (dp) required to accept an active suggestion.
  static const double acceptRightMinDx = 32.0;

  /// Minimum `|dx| / |dy|` ratio so vertical scrolls or diagonal drags never misfire.
  static const double acceptRightAxisRatio = 1.4;

  /// Minimum rightward fling velocity (dp/s) required to accept an active suggestion.
  static const double acceptRightMinVelocity = 280.0;

  /// Returns whether a pointer displacement `(dx, dy)` qualifies as a rightward accept swipe.
  static bool isSwipeRightOffset({
    required double dx,
    required double dy,
  }) {
    return dx >= acceptRightMinDx && dx.abs() > dy.abs() * acceptRightAxisRatio;
  }

  /// Returns whether a horizontal drag end [primaryVelocity] qualifies as a rightward fling.
  static bool isSwipeRightVelocity(double? primaryVelocity) {
    return primaryVelocity != null && primaryVelocity >= acceptRightMinVelocity;
  }
}

/// Pure inline ghost-text completion logic and shared hint glyphs for `ChatComposer`.
abstract final class ComposerGhostCompletion {
  /// Monospace glyph rendered on highlighted autocomplete rows and compact/touch accept chips.
  static const String acceptCueGlyph = '→';

  /// Wide/desktop inline ghost accept chip label.
  static const String wideAcceptChipLabel = 'Tab';

  /// Returns whether [platform] is a direct-touch mobile/foldable OS.
  static bool isTouchPlatform(TargetPlatform platform) =>
      platform == TargetPlatform.android || platform == TargetPlatform.iOS;

  /// Computes the trailing ghost suffix to render after [text] without mutating the controller.
  ///
  /// Returns `null` unless:
  /// - [trigger] and [selectedCandidate] are both active,
  /// - [text] is strictly single-line (`!text.contains('\n')`),
  /// - [selection] is valid, collapsed, and positioned at `text.length`, and
  /// - [selectedCandidate] starts with the typed trigger token (case-insensitive)
  ///   and is strictly longer than it.
  static String? computeGhostSuffix({
    required String text,
    required TextSelection selection,
    required ComposerActiveTriggerToken? trigger,
    required String? selectedCandidate,
  }) {
    if (trigger == null ||
        selectedCandidate == null ||
        selectedCandidate.isEmpty) {
      return null;
    }
    if (text.isEmpty || text.contains('\n')) {
      return null;
    }
    if (!selection.isValid ||
        !selection.isCollapsed ||
        selection.baseOffset != text.length) {
      return null;
    }
    final int start = trigger.tokenStartOffset.clamp(0, text.length);
    final int end = trigger.tokenEndOffset.clamp(start, text.length);
    final bool allowEmptyToken = trigger.kind == ComposerPopupKind.slashOption;
    if (end != text.length || (!allowEmptyToken && end <= start)) {
      return null;
    }
    final String typedToken = text.substring(start, end);
    if (selectedCandidate.length <= typedToken.length) {
      return null;
    }
    if (!selectedCandidate.toLowerCase().startsWith(typedToken.toLowerCase())) {
      return null;
    }
    return selectedCandidate.substring(typedToken.length);
  }
}

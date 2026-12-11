import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

/// State of the chat list scroll anchoring and jump button visibility.
@immutable
class ScrollAnchorState {
  final bool isScrolledUp;
  final bool autoScrollEnabled;

  const ScrollAnchorState({
    this.isScrolledUp = false,
    this.autoScrollEnabled = true,
  });

  ScrollAnchorState copyWith({bool? isScrolledUp, bool? autoScrollEnabled}) {
    return ScrollAnchorState(
      isScrolledUp: isScrolledUp ?? this.isScrolledUp,
      autoScrollEnabled: autoScrollEnabled ?? this.autoScrollEnabled,
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ScrollAnchorState &&
          other.isScrolledUp == isScrolledUp &&
          other.autoScrollEnabled == autoScrollEnabled;

  @override
  int get hashCode => Object.hash(isScrolledUp, autoScrollEnabled);
}

/// Notifier managing scroll offset triggers and auto-anchoring state.
class ScrollAnchorNotifier extends StateNotifier<ScrollAnchorState> {
  ScrollAnchorNotifier() : super(const ScrollAnchorState());

  /// Updates scroll offset distance from bottom edge.
  void handleScrollDelta(double distanceFromBottom, double threshold) {
    final scrolledUp = distanceFromBottom > threshold;
    final nextAutoScroll = !scrolledUp;
    if (scrolledUp != state.isScrolledUp ||
        nextAutoScroll != state.autoScrollEnabled) {
      state = state.copyWith(
        isScrolledUp: scrolledUp,
        autoScrollEnabled: nextAutoScroll,
      );
    }
  }

  /// Immediately pauses auto-scroll when the user initiates an upward drag/scroll.
  void disableAutoScroll() {
    if (!state.autoScrollEnabled) return;
    state = state.copyWith(autoScrollEnabled: false);
  }

  /// Re-enables auto scroll when user requests jumping to bottom.
  void resetToBottom() {
    if (!state.isScrolledUp && state.autoScrollEnabled) return;
    state = state.copyWith(isScrolledUp: false, autoScrollEnabled: true);
  }
}

/// Provider for scroll anchoring state.
final scrollAnchorProvider =
    StateNotifierProvider<ScrollAnchorNotifier, ScrollAnchorState>((ref) {
  return ScrollAnchorNotifier();
});

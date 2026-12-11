import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../rust/api/config.dart';
import '../data/settings_config_error.dart';
import 'settings_provider.dart';

/// Lifecycle of the Rust configuration snapshot behind the Settings screen.
sealed class SettingsLoadState {
  const SettingsLoadState();
}

/// The first snapshot has not arrived yet.
final class SettingsLoading extends SettingsLoadState {
  const SettingsLoading();
}

/// A snapshot is live; [lastApplyError] reports the most recent rejected patch, if any.
final class SettingsReady extends SettingsLoadState {
  const SettingsReady({required this.snapshot, this.lastApplyError});

  /// Latest snapshot received from Rust.
  final ConfigOverviewDto snapshot;

  /// Error of the most recent `config_apply` that Rust rejected; cleared by the next success.
  final SettingsConfigError? lastApplyError;
}

/// No snapshot could be read; the UI shows [error] and offers a retry.
final class SettingsLoadFailed extends SettingsLoadState {
  const SettingsLoadFailed({required this.error});

  /// Why the snapshot is unavailable.
  final SettingsConfigError error;
}

/// Holder for [SettingsLoadState], driven exclusively by [SettingsNotifier].
class SettingsLoadStateNotifier extends StateNotifier<SettingsLoadState> {
  SettingsLoadStateNotifier() : super(const SettingsLoading());

  /// Resets to the loading state ahead of a (re)load.
  void markLoading() => state = const SettingsLoading();

  /// Records a successfully received snapshot and clears any apply error.
  void markReady(ConfigOverviewDto snapshot) =>
      state = SettingsReady(snapshot: snapshot);

  /// Records that the initial read failed.
  void markFailed(SettingsConfigError error) =>
      state = SettingsLoadFailed(error: error);

  /// Records a rejected patch while keeping the last good snapshot on screen.
  void markApplyFailed(SettingsConfigError error) {
    state = switch (state) {
      SettingsReady(:final snapshot) => SettingsReady(
          snapshot: snapshot,
          lastApplyError: error,
        ),
      SettingsLoading() ||
      SettingsLoadFailed() =>
        SettingsLoadFailed(error: error),
    };
  }

  /// Dismisses the apply error banner.
  void clearApplyError() {
    if (state case SettingsReady(:final snapshot)) {
      state = SettingsReady(snapshot: snapshot);
    }
  }
}

/// Global provider exposing whether the Rust configuration is loading, ready or failed.
final settingsLoadStateProvider =
    StateNotifierProvider<SettingsLoadStateNotifier, SettingsLoadState>((ref) {
  return ref.watch(settingsProvider.notifier).loadState;
});

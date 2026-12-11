import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

/// Test-only notifier that starts from an explicit, seeded game state so tests
/// can exercise mid- and late-game content without in-game shortcuts.
class SeededFerrisGameNotifier extends FerrisGameNotifier {
  SeededFerrisGameNotifier({
    required super.ref,
    required super.storage,
    super.clock,
    required FerrisGameState Function(FerrisGameState base) seed,
  }) {
    state = seed(state);
  }
}

/// Provider override that seeds [ferrisGameProvider] with [seed].
Override seededFerrisGameOverride({
  required FerrisSessionStorage storage,
  required FerrisGameState Function(FerrisGameState base) seed,
  FakeGameClock? clock,
}) {
  return ferrisGameProvider.overrideWith(
    (ref) => clock == null
        ? SeededFerrisGameNotifier(ref: ref, storage: storage, seed: seed)
        : SeededFerrisGameNotifier(
            ref: ref,
            storage: storage,
            clock: clock.call,
            seed: seed,
          ),
  );
}

/// Controllable wall clock for [FerrisGameNotifier] so tests can step past
/// care-action cooldowns deterministically.
class FakeGameClock {
  FakeGameClock() : _now = DateTime.utc(2026, 1, 1);

  DateTime _now;

  DateTime call() => _now;

  void advance(Duration delta) => _now = _now.add(delta);
}

/// Longer than every care-action cooldown.
const Duration kSkipCareCooldown = Duration(minutes: 5);

/// Provider override driving [ferrisGameProvider] with [clock].
Override clockedFerrisGameOverride({
  required FerrisSessionStorage storage,
  required FakeGameClock clock,
}) {
  return ferrisGameProvider.overrideWith(
    (ref) => FerrisGameNotifier(ref: ref, storage: storage, clock: clock.call),
  );
}

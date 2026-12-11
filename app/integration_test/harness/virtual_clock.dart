/// Deterministic virtual time provider for repeatable UI scenarios.
class VirtualClock {
  DateTime _currentTime;

  VirtualClock([DateTime? initialTime])
      : _currentTime = initialTime ?? DateTime.utc(2026, 9, 14, 12, 0, 0);

  DateTime get now => _currentTime;

  int get millisecondsSinceEpoch => _currentTime.millisecondsSinceEpoch;

  /// Advances the virtual clock by the given [duration].
  void advanceBy(Duration duration) {
    _currentTime = _currentTime.add(duration);
  }

  /// Sets the virtual clock to a specific [time].
  void setTime(DateTime time) {
    _currentTime = time;
  }

  /// Resets virtual clock to baseline epoch.
  void reset() {
    _currentTime = DateTime.utc(2026, 9, 14, 12, 0, 0);
  }
}

part of 'ferris_game_provider.dart';

/// Provider for the session directory storage gateway.
final ferrisSessionStorageProvider = Provider<FerrisSessionStorage>((ref) {
  return FerrisSessionStorage();
});

/// Global Riverpod provider for the Ferris Companion Sanctuary & Reef Foundry game.
final ferrisGameProvider =
    StateNotifierProvider<FerrisGameNotifier, FerrisGameState>(
  (ref) => FerrisGameNotifier(
      ref: ref, storage: ref.watch(ferrisSessionStorageProvider)),
);

/// Global provider for the active daily quests list (`L156.F.1`).
final dailyQuestsProvider = Provider<List<DailyQuest>>((ref) {
  ref.watch(ferrisGameProvider);
  return ref.watch(ferrisGameProvider.notifier).dailyQuests;
});

/// Global provider for the current daily streak state (`L156.F.1`).
final dailyStreakProvider = Provider<DailyStreakState>((ref) {
  ref.watch(ferrisGameProvider);
  return ref.watch(ferrisGameProvider.notifier).streakState;
});

/// Global provider for the live logbook achievements list (`L156.F.2`).
final logbookAchievementsProvider = Provider<List<LogbookAchievement>>((ref) {
  ref.watch(ferrisGameProvider);
  return ref.watch(ferrisGameProvider.notifier).logbookAchievements;
});

/// Global provider for the welcome back report (`L156.F.3`).
final welcomeBackReportProvider = Provider<WelcomeBackReport?>((ref) {
  ref.watch(ferrisGameProvider);
  return ref.watch(ferrisGameProvider.notifier).welcomeBackReport;
});

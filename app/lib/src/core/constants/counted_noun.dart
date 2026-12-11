/// A noun the workbench header bands count.
///
/// The band states what the tab currently holds ("3 turns"), never the tab's
/// own name — the tab strip directly above it already says that.
enum CountedNoun {
  /// One conversation turn on the branch timeline.
  turn(singular: 'turn', plural: 'turns'),

  /// One workspace file an agent tool rewrote.
  changedFile(singular: 'changed file', plural: 'changed files'),

  /// One agent run that has not finished yet.
  runningAgent(singular: 'agent running', plural: 'agents running');

  const CountedNoun({required this.singular, required this.plural});

  /// Form used for exactly one.
  final String singular;

  /// Form used for zero or many.
  final String plural;

  /// `1 turn`, `4 turns`.
  String countLabel(int count) => '$count ${count == 1 ? singular : plural}';
}

/// Named route identifier enumerations and path mapping.
enum AppRoute {
  /// Primary chat & conversation interface.
  chat('/chat'),

  /// Sandboxed workspace files, Python/Rust scripts, context pinning & diffs.
  files('/files'),

  /// Interactive Studio artifacts, WebApps, diagrams & study decks.
  studio('/studio'),

  /// Unified conversation history & jj VCS checkpoint timeline.
  history('/history'),

  /// Model management, download & repack progress.
  models('/models'),

  /// Durable scheduled script tasks (timers and cron) backed by the orchestrator ledger.
  tasks('/tasks'),

  /// Application settings and backend configuration.
  settings('/settings'),

  /// Developer Nerd Stats and diagnostics panel.
  developer('/settings/developer');

  final String path;
  const AppRoute(this.path);
}

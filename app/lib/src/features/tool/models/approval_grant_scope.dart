/// Strongly-typed decision scopes for interactive tool permission authorization.
///
/// Matches the Rust engine's `ApprovalGrantScope` in `crates/flm-agent/src/config.rs`.
enum ApprovalGrantScope {
  /// Allows this single tool execution once.
  allowOnce,

  /// Approves access for the duration of the active conversation session.
  allowForSession,

  /// Appends canonical file path to `[filesystem.allowlist].files` in `agent.toml`.
  allowFileAlways,

  /// Appends canonical parent directory to `[filesystem.allowlist].directories` in `agent.toml`.
  allowFolderAlways,

  /// Rejects this single tool execution and yields a permission error.
  denyOnce,

  /// Appends path pattern to `[filesystem.denylist].paths` in `agent.toml`.
  neverAllowPath,

  /// Runs the exact shell command string once.
  runCommandOnce,

  /// Approves this exact shell command string for the current conversation session.
  allowCommandForSession,

  /// Appends the exact shell command string to `[shell.allowlist].exact_commands` in `agent.toml`.
  allowExactCommandAlways,

  /// Appends the command prefix/glob pattern to `[shell.allowlist].command_patterns` in `agent.toml`.
  allowCommandPrefixAlways,

  /// Appends command pattern to `[shell.denylist].patterns` in `agent.toml`.
  neverAllowCommand,

  /// Immediately stops/aborts the running Python script and halts execution.
  abortScript,
}

/// What the app restores after a reload, quit or crash (`[session].autoresume`).
///
/// Mirrors `flm_config::session::AutoresumePolicy`; [wireName] is the canonical TOML/FFI
/// spelling and the declaration order is the resume ladder (least to most restoration).
enum AutoresumePolicy {
  off(
    wireName: 'off',
    displayName: 'Off',
    description:
        'Start fresh. Interrupted turns are marked as interrupted and nothing is reopened.',
  ),
  restoreView(
    wireName: 'restore_view',
    displayName: 'Restore view',
    description:
        'Reopen the last conversation, draft and scroll position without regenerating anything.',
  ),
  resumePrompt(
    wireName: 'resume_prompt',
    displayName: 'Resume prompt',
    description:
        'Restore the view and regenerate the interrupted turn from its last user prompt.',
  ),
  continueOutput(
    wireName: 'continue_output',
    displayName: 'Continue output',
    description:
        'Restore the view and continue the interrupted assistant output token-exactly when possible.',
  );

  const AutoresumePolicy({
    required this.wireName,
    required this.displayName,
    required this.description,
  });

  /// Canonical wire spelling shared with `agent.toml`, the CLI and the FFI.
  final String wireName;

  /// Short label for pickers.
  final String displayName;

  /// One-line explanation shown under the label.
  final String description;

  /// Parses a wire spelling, returning `null` for an unknown value.
  static AutoresumePolicy? tryParseWire(String raw) {
    for (final AutoresumePolicy policy in AutoresumePolicy.values) {
      if (policy.wireName == raw) {
        return policy;
      }
    }
    return null;
  }
}

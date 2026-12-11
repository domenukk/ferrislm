import 'package:flutter/material.dart';

/// Preset ensemble dispatch modes surfaced on Send-button long-press / secondary-click
/// or `Ctrl+Shift+Enter` (`L112.D.1`, `docs/design/ensemble_parallel_turns.md` §5.2).
///
/// Adds zero permanent icons or floating pills to the input bar while giving immediate
/// access to parallel exploration, coder+auditor verification, and model comparison.
enum EnsembleDispatchPreset {
  /// `2× Parallel Explore` (`/ensemble 2 <prompt>`).
  parallelExplore2x(
    label: '2× Parallel Explore',
    subtitle: 'Dispatch 2 sibling branches with shared prefill (/ensemble 2)',
    icon: Icons.call_split_rounded,
  ),

  /// `Coder + Auditor Pair` (`/split [coder | auditor] <prompt>`).
  coderAuditorPair(
    label: 'Coder + Auditor Pair',
    subtitle: 'Implementation branch + security/correctness auditor (/split)',
    icon: Icons.verified_user_outlined,
  ),

  /// `Model A vs. Model B` (`/split [model_a | model_b] <prompt>`).
  modelAVsModelB(
    label: 'Model A vs. Model B',
    subtitle: 'Side-by-side comparison across two model bindings',
    icon: Icons.compare_arrows_rounded,
  );

  final String label;
  final String subtitle;
  final IconData icon;

  const EnsembleDispatchPreset({
    required this.label,
    required this.subtitle,
    required this.icon,
  });

  /// Formats the user's draft prompt into the corresponding `/ensemble` or `/split` slash command.
  String formatSlashPrompt(String rawDraft) {
    final trimmed = rawDraft.trim();
    final effectivePrompt =
        trimmed.isEmpty ? 'Explore and solve task' : trimmed;
    switch (this) {
      case EnsembleDispatchPreset.parallelExplore2x:
        return '/ensemble 2 $effectivePrompt';
      case EnsembleDispatchPreset.coderAuditorPair:
        return '/split [coder | auditor] $effectivePrompt';
      case EnsembleDispatchPreset.modelAVsModelB:
        return '/split [model_a | model_b] $effectivePrompt';
    }
  }
}

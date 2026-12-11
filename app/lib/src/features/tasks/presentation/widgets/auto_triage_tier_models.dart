import 'package:flutter/material.dart';

import '../../../../core/constants/scheduled_tasks_constants.dart';
import '../../../model/presentation/cloud_tier_controls.dart';

/// Auto-triage tier step definition showing how the Tiny router dispatches tasks by complexity.
typedef AutoTriageTierStep = ({
  ModelTierSlotOption slot,
  String stepTitle,
  String routingRule,
  IconData icon,
});

/// On-device tier routing steps derived directly from canonical Rust `ALL_MODEL_TIER_DESCRIPTORS`.
final List<AutoTriageTierStep> kAutoTriageTierSteps =
    List<AutoTriageTierStep>.unmodifiable(
  const <ModelTierSlotOption>[
    ModelTierSlotOption.tiny,
    ModelTierSlotOption.small,
    ModelTierSlotOption.medium,
    ModelTierSlotOption.large,
    ModelTierSlotOption.xlarge,
  ].map(
    (ModelTierSlotOption slot) => (
      slot: slot,
      stepTitle: slot.roleTitle,
      routingRule: slot.bestFor,
      icon: slot.fallbackIcon,
    ),
  ),
);

/// Formats a model ID for concise display within tier picker chips.
String shortDisplayModelId(String rawModelId) {
  final String trimmed = rawModelId.trim();
  if (trimmed == 'os/android-gemini-nano' || trimmed == 'gemini-nano') {
    return ScheduledTasksConstants.geminiNanoLabel;
  }
  if (trimmed == 'os/apple-foundation-models' ||
      trimmed == 'os/apple-foundation-models-macos' ||
      trimmed == 'apple-ane-3b') {
    return ScheduledTasksConstants.appleIntelligenceLabel;
  }
  if (trimmed == 'remote') {
    return ScheduledTasksConstants.cloudTierLabel;
  }
  if (trimmed.startsWith('os/')) {
    return trimmed.substring(3);
  }
  if (trimmed.startsWith('cloud:')) {
    final String withoutPrefix = trimmed.substring('cloud:'.length);
    final int slashIdx = withoutPrefix.indexOf('/');
    final String clean =
        slashIdx >= 0 ? withoutPrefix.substring(slashIdx + 1) : withoutPrefix;
    return clean.isEmpty || clean == 'remote'
        ? ScheduledTasksConstants.cloudTierLabel
        : clean;
  }
  return trimmed;
}

import 'package:flutter/foundation.dart';

import '../../core/constants/command_palette_constants.dart';

export '../composer/models/slash_command_descriptors_generated.dart'
    show SlashCommandKind;

enum ConsentState {
  requiresConsent(CommandPaletteConstants.consentRequiresPromptLabel),
  consented(CommandPaletteConstants.consentGrantedLabel),
  denied(CommandPaletteConstants.consentDeniedLabel);

  const ConsentState(this.label);

  final String label;

  bool get isGranted => this == ConsentState.consented;
  bool get requiresPrompt => this == ConsentState.requiresConsent;
}

@immutable
class SkillCardModel {
  final String id;
  final String name;
  final String description;
  final List<String> allowedTools;
  final ConsentState consentState;
  final bool isPersistent;

  const SkillCardModel({
    required this.id,
    required this.name,
    required this.description,
    required this.allowedTools,
    this.consentState = ConsentState.requiresConsent,
    this.isPersistent = false,
  });
}

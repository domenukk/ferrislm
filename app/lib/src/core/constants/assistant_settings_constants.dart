import 'package:flutter/foundation.dart';

/// Centralized semantic constants, widget keys, and display strings for
/// [AssistantSettingsPage] and the sampling & generation card.
@immutable
abstract final class AssistantSettingsConstants {
  // Preset default max output tokens, mirroring `crates/flm-chat/src/app/presets.rs`.
  static const int presetFallbackMaxTokens = 4096;

  // Widget Keys
  static const String samplingParametersCardKey =
      'settings_sampling_parameters_card';
  static const String temperatureSliderKey =
      'settings_sampling_temperature_slider';
  static const String topPSliderKey = 'settings_sampling_top_p_slider';
  static const String maxTokensDropdownKey =
      'settings_sampling_max_tokens_dropdown';
  static const String seedButtonKey = 'settings_sampling_seed_button';
  static const String seedIncrementButtonKey =
      'settings_sampling_seed_increment_button';

  // Card Titles & Subtitles
  static const String samplingParametersTitle =
      'Sampling & Generation Parameters';
  static const String samplingParametersSubtitle =
      'Default creativity, output length, and reproducibility.';

  // Parameter Labels & Formatting
  static String temperatureLabel(double value) =>
      'Temperature: ${value.toStringAsFixed(2)}';
  static String topPLabel(double value) => 'Top-P: ${value.toStringAsFixed(2)}';

  static const String maxTokensTitle = 'Max Output Tokens';
  static String maxTokensSubtitle(int count) => '$count tokens per turn';
  static String tokenDropdownItemLabel(int count) => '$count tokens';

  static const String seedTitle = 'Sampling Seed';
  static String seedSubtitlePinned(int seed) => 'Pinned seed: $seed';
  static const String seedSubtitleRandom = 'Random seed per turn';
  static const String incrementSeedLabel = '+1';
  static const String clearSeedLabel = 'Clear Seed';
  static const String pinSeedLabel = 'Pin Seed';

  // Layout Dimensions & Grid
  static const double labelColumnWidth = 140.0;
  static const int defaultPinnedSeed = 1;

  // Sampling Ranges & Granularities
  static const double minTemperature = 0.0;
  static const double maxTemperature = 2.0;
  static const int temperatureDivisions = 40;

  static const double minTopP = 0.1;
  static const double maxTopP = 1.0;
  static const int topPDivisions = 18;

  static const int defaultMaxOutputTokens = 4096;
  static const double defaultTemperature = 0.70;
  static const double defaultTopP = 0.90;
  static const double minOutputTokensSlider = 256.0;
  static const double maxOutputTokensSlider = 16384.0;
  static const int maxTokensSliderDivisions = 63;
  static const int randomSeedMaxExclusive = 1000000;
  static const double sheetMaxWidth = 640.0;
  static const double sheetMaxHeightFraction = 0.90;
  static const double dragHandleWidth = 36.0;
  static const double dragHandleHeight = 4.0;
  static const double dragHandleAlpha = 0.40;
  static const double personaBorderAlpha = 0.50;
  static const double sliderTrackHeight = 4.0;
  static const double sliderThumbRadius = 7.0;
  static const double sliderOverlayRadius = 14.0;
  static const double randomizeButtonSize = 40.0;
  static const double twoColumnBreakpoint = 420.0;

  // TuneAssistantSheet Keys & Labels
  static const String tuneClearSeedButtonKey =
      'tune_assistant_clear_seed_button';
  static const String tuneResetSamplingButtonKey =
      'tune_assistant_reset_sampling_button';
  static const String tuneScopeAllModelsKey = 'tune_sampling_scope_all_models';
  static const String tuneScopeActiveModelKey =
      'tune_sampling_scope_active_model';
  static const String tuneSamplingStatusCueKey = 'tune_sampling_status_cue';

  static const String tunePersonaNewButtonKey = 'tune_persona_new_button';
  static const String tunePersonaImportButtonKey = 'tune_persona_import_button';
  static const String tunePersonaExportButtonKey = 'tune_persona_export_button';
  static const String tunePersonaEditKeyPrefix = 'tune_persona_edit_';
  static const String tunePersonaDeleteKeyPrefix = 'tune_persona_delete_';
  static const String tunePersonaEditorDialogKey = 'tune_persona_editor_dialog';
  static const String tunePersonaNameFieldKey = 'tune_persona_name_field';
  static const String tunePersonaDescriptionFieldKey =
      'tune_persona_description_field';
  static const String tunePersonaPromptFieldKey = 'tune_persona_prompt_field';
  static const String tunePersonaTemperatureFieldKey =
      'tune_persona_temperature_field';
  static const String tunePersonaTopPFieldKey = 'tune_persona_top_p_field';
  static const String tunePersonaSaveButtonKey = 'tune_persona_save_button';
  static const String tunePersonaImportDialogKey = 'tune_persona_import_dialog';
  static const String tunePersonaImportTextFieldKey =
      'tune_persona_import_text_field';
  static const String tunePersonaImportPickFileButtonKey =
      'tune_persona_import_pick_file_button';
  static const String tunePersonaImportConfirmButtonKey =
      'tune_persona_import_confirm_button';
  static const String tunePersonaDeleteConfirmButtonKey =
      'tune_persona_delete_confirm_button';

  static const String resetSamplingLabel = 'Reset';
  static const String resetSamplingTooltip =
      'Reset sampling parameters to defaults';
  static const String allModelsScopeLabel = 'All models';
  static const String usingPresetDefaultCue = 'Preset default';
  static const String customOverrideCue = 'Custom override';
  static const String _cueDetailSeparator = ' · ';

  /// Subtitle shown when sampling sliders reflect the active preset's defaults.
  static String presetDefaultCueFor(String? personaTitle) {
    final String trimmed = (personaTitle ?? '').trim();
    if (trimmed.isEmpty) {
      return usingPresetDefaultCue;
    }
    return '$usingPresetDefaultCue$_cueDetailSeparator$trimmed';
  }

  /// Subtitle shown when explicit global or per-model sampling overrides apply.
  static String customOverrideCueFor({
    required bool isPerModel,
    String? modelShortName,
  }) {
    final String trimmed = (modelShortName ?? '').trim();
    if (isPerModel && trimmed.isNotEmpty) {
      return '$customOverrideCue$_cueDetailSeparator$trimmed';
    }
    return customOverrideCue;
  }

  static const String newPersonaButtonLabel = 'New';
  static const String newPersonaTooltip = 'Create custom persona';
  static const String importPersonasTooltip = 'Import personas (TOML / JSON)';
  static const String exportPersonasTooltip = 'Export custom personas';
  static const String editPersonaTooltip = 'Edit persona';
  static const String deletePersonaTooltip = 'Delete persona';
  static const String createPersonaDialogTitle = 'New Custom Persona';
  static const String editPersonaDialogTitle = 'Edit Custom Persona';
  static const String personaNameLabel = 'Name';
  static const String personaNameHint = 'e.g. Security Reviewer';
  static const String personaDescriptionLabel = 'Description';
  static const String personaDescriptionHint =
      'Short summary shown in the persona list';
  static const String personaSystemPromptLabel = 'System Prompt';
  static const String personaSystemPromptHint =
      'Instructions defining tone, expertise, and behavior…';
  static const String personaOptionalTempLabel = 'Temperature (optional)';
  static const String personaOptionalTopPLabel = 'Top-P (optional)';
  static const String personaSaveLabel = 'Save';
  static const String importPersonasDialogTitle = 'Import Personas';
  static const String importPersonasHint =
      'Paste [agents.<slug>] TOML or JSON persona definition…';
  static const String importPickFileLabel = 'Load file…';
  static const String importConfirmLabel = 'Import';
  static const String deletePersonaDialogTitle = 'Delete custom persona?';
  static const String deletePersonaButtonLabel = 'Delete';
  static const String noCustomPersonasToExportMessage =
      'No custom personas yet — copied active preset template to clipboard';

  static String personaSlugPreview(String slug) => '[agents.$slug]';
  static String deletePersonaDialogBody(String title, String slug) =>
      'Remove "$title" ([agents.$slug]) from agent.toml?';
  static String exportedPersonasToast(int count) => count == 1
      ? 'Copied 1 custom persona to clipboard'
      : 'Copied $count custom personas to clipboard';
  static String importedPersonasToast(int count) => count == 1
      ? 'Imported 1 custom persona'
      : 'Imported $count custom personas';
  static String savedPersonaToast(String title) => 'Saved persona "$title"';
  static String deletedPersonaToast(String title) => 'Deleted persona "$title"';
  static String personaSaveFailedToast(Object error) =>
      'Failed saving persona: $error';
  static String perModelSamplingResetToast(String modelName) =>
      'Reset sampling overrides for $modelName';

  static const double personaDialogWidth = 460.0;
  static const double scopePillVerticalPadding = 5.0;
  static const double scopePillHorizontalPadding = 10.0;
  static const double scopeContainerPadding = 3.0;
  static const double scopeActiveAlpha = 0.14;
  static const double headerActionIconSize = 16.0;
  static const double customPersonaBadgeFontSize = 10.5;
  static const double samplingEpsilon = 0.0005;

  static const List<int> allowedMaxOutputTokens = <int>[
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
  ];
}

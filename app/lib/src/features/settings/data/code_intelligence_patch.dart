import 'code_intelligence_config_dto.dart';
import 'settings_patch.dart';

/// Strongly-typed patch for `[lsp]` and `[formatters]` code intelligence settings (`L151.A.2`).
final class CodeIntelligencePatch implements SettingsGatewayPatch {
  const CodeIntelligencePatch({
    this.lspEnabled,
    this.formatOnSave,
  });

  /// Optional override for `[lsp].enabled`.
  final bool? lspEnabled;

  /// Optional override for `[formatters].format_on_edit` (exposed in UI as formatOnSave).
  final bool? formatOnSave;

  /// Validates that at least one field is provided.
  @override
  void validate() {
    if (lspEnabled == null && formatOnSave == null) {
      throw ArgumentError(
        'CodeIntelligencePatch must specify at least one field',
      );
    }
  }

  /// Applies this patch to `tomlText` while preserving user comments and other keys.
  String applyToTomlText(String tomlText) {
    validate();
    String result = tomlText;
    if (lspEnabled != null) {
      result = ConfigCodeIntelligenceDto.updateLspEnabledInToml(
        result,
        lspEnabled!,
      );
    }
    if (formatOnSave != null) {
      result = ConfigCodeIntelligenceDto.updateFormatOnEditInToml(
        result,
        formatOnSave!,
      );
    }
    return result;
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is CodeIntelligencePatch &&
          runtimeType == other.runtimeType &&
          lspEnabled == other.lspEnabled &&
          formatOnSave == other.formatOnSave;

  @override
  int get hashCode => Object.hash(lspEnabled, formatOnSave);
}

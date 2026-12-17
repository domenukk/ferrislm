import 'dart:convert';

import 'package:flutter/foundation.dart' show Uint8List, debugPrint;
import 'package:flutter/material.dart';

import '../../../../core/constants/assistant_settings_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/services/native_file_dialog_service.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../data/tune_assistant_toml_codec.dart';
import '../../models/preset_persona_info.dart';

/// Opens a borderless dialog to create or edit a custom `[agents.<slug>]` persona.
Future<CustomPersonaProfile?> showCustomPersonaEditorDialog(
  BuildContext context, {
  CustomPersonaProfile? existing,
  required Set<String> builtInIds,
}) {
  return showDialog<CustomPersonaProfile>(
    context: context,
    builder: (BuildContext dialogCtx) => _CustomPersonaEditorDialog(
      existing: existing,
      builtInIds: builtInIds,
    ),
  );
}

/// Opens a borderless dialog to import `[agents.<slug>]` TOML or JSON personas via paste or file pick.
Future<List<CustomPersonaProfile>?> showImportPersonasDialog(
  BuildContext context, {
  Future<String?> Function()? onPickFileText,
}) {
  return showDialog<List<CustomPersonaProfile>>(
    context: context,
    builder: (BuildContext dialogCtx) => _ImportPersonasDialog(
      onPickFileText: onPickFileText,
    ),
  );
}

/// Opens a clean confirmation dialog before deleting a custom persona from `agent.toml`.
Future<bool> showConfirmDeletePersonaDialog(
  BuildContext context, {
  required PresetPersonaInfo persona,
}) async {
  return await showDialog<bool>(
        context: context,
        builder: (BuildContext dialogCtx) {
          final ThemeData theme = Theme.of(dialogCtx);
          return AlertDialog(
            title: const Text(
              AssistantSettingsConstants.deletePersonaDialogTitle,
            ),
            content: Text(
              AssistantSettingsConstants.deletePersonaDialogBody(
                persona.title,
                persona.id,
              ),
            ),
            actions: <Widget>[
              TextButton(
                onPressed: () => Navigator.of(dialogCtx).pop(false),
                child: const Text(StringConstants.cancel),
              ),
              FilledButton(
                key: const Key(
                  AssistantSettingsConstants.tunePersonaDeleteConfirmButtonKey,
                ),
                style: FilledButton.styleFrom(
                  backgroundColor: theme.colorScheme.error,
                ),
                onPressed: () => Navigator.of(dialogCtx).pop(true),
                child: const Text(
                  AssistantSettingsConstants.deletePersonaButtonLabel,
                ),
              ),
            ],
          );
        },
      ) ??
      false;
}

class _CustomPersonaEditorDialog extends StatefulWidget {
  final CustomPersonaProfile? existing;
  final Set<String> builtInIds;

  const _CustomPersonaEditorDialog({
    required this.existing,
    required this.builtInIds,
  });

  @override
  State<_CustomPersonaEditorDialog> createState() =>
      _CustomPersonaEditorDialogState();
}

class _CustomPersonaEditorDialogState
    extends State<_CustomPersonaEditorDialog> {
  late final TextEditingController _nameController;
  late final TextEditingController _descriptionController;
  late final TextEditingController _promptController;
  late final TextEditingController _tempController;
  late final TextEditingController _topPController;
  String? _errorText;

  bool get _isEditing => widget.existing != null;

  @override
  void initState() {
    super.initState();
    final CustomPersonaProfile? existing = widget.existing;
    _nameController = TextEditingController(text: existing?.name ?? '');
    _descriptionController =
        TextEditingController(text: existing?.description ?? '');
    _promptController =
        TextEditingController(text: existing?.systemPrompt ?? '');
    _tempController = TextEditingController(
      text: existing?.temperature != null
          ? existing!.temperature!.toStringAsFixed(2)
          : '',
    );
    _topPController = TextEditingController(
      text: existing?.topP != null ? existing!.topP!.toStringAsFixed(2) : '',
    );
  }

  @override
  void dispose() {
    _nameController.dispose();
    _descriptionController.dispose();
    _promptController.dispose();
    _tempController.dispose();
    _topPController.dispose();
    super.dispose();
  }

  String get _effectiveSlug =>
      widget.existing?.slug ??
      CustomPersonaProfile.slugify(_nameController.text);

  void _submit() {
    final String name = _nameController.text.trim();
    final String slug = _effectiveSlug;
    if (name.isEmpty || !CustomPersonaProfile.isValidSlug(slug)) {
      setState(() {
        _errorText = 'Enter a persona name using letters or numbers.';
      });
      return;
    }
    if (!_isEditing && widget.builtInIds.contains(slug)) {
      setState(() {
        _errorText =
            '"$slug" is reserved by a built-in preset. Pick another name.';
      });
      return;
    }

    double? temperature;
    final String rawTemp = _tempController.text.trim();
    if (rawTemp.isNotEmpty) {
      temperature = double.tryParse(rawTemp);
      if (temperature == null) {
        setState(() {
          _errorText = 'Temperature must be a valid decimal (e.g. 0.40).';
        });
        return;
      }
    }

    double? topP;
    final String rawTopP = _topPController.text.trim();
    if (rawTopP.isNotEmpty) {
      topP = double.tryParse(rawTopP);
      if (topP == null) {
        setState(() {
          _errorText = 'Top-P must be a valid decimal (e.g. 0.90).';
        });
        return;
      }
    }

    final CustomPersonaProfile profile = CustomPersonaProfile(
      slug: slug,
      name: name,
      description: _descriptionController.text.trim(),
      systemPrompt: _promptController.text.trim(),
      temperature: temperature,
      topP: topP,
    );
    final String? validationError =
        TuneAssistantTomlCodec.validateProfile(profile);
    if (validationError != null) {
      setState(() => _errorText = validationError);
      return;
    }
    Navigator.of(context).pop(profile);
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String slug = _effectiveSlug;
    return AlertDialog(
      key: const Key(AssistantSettingsConstants.tunePersonaEditorDialogKey),
      title: Row(
        children: <Widget>[
          Expanded(
            child: Text(
              _isEditing
                  ? AssistantSettingsConstants.editPersonaDialogTitle
                  : AssistantSettingsConstants.createPersonaDialogTitle,
              overflow: TextOverflow.ellipsis,
            ),
          ),
          IconButton(
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.cancel,
              fallbackIcon: Icons.close_rounded,
              size: LayoutConstants.iconSizeSmallMedium,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            tooltip: StringConstants.cancel,
            visualDensity: VisualDensity.compact,
            onPressed: () => Navigator.of(context).pop(),
          ),
        ],
      ),
      content: SizedBox(
        width: AssistantSettingsConstants.personaDialogWidth,
        child: SingleChildScrollView(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              TextField(
                key: const Key(
                  AssistantSettingsConstants.tunePersonaNameFieldKey,
                ),
                controller: _nameController,
                autofocus: true,
                onChanged: (_) => setState(() => _errorText = null),
                decoration: InputDecoration(
                  isDense: true,
                  labelText: AssistantSettingsConstants.personaNameLabel,
                  hintText: AssistantSettingsConstants.personaNameHint,
                  helperText: slug.isNotEmpty
                      ? AssistantSettingsConstants.personaSlugPreview(slug)
                      : null,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingMedium),
              TextField(
                key: const Key(
                  AssistantSettingsConstants.tunePersonaDescriptionFieldKey,
                ),
                controller: _descriptionController,
                decoration: const InputDecoration(
                  isDense: true,
                  labelText: AssistantSettingsConstants.personaDescriptionLabel,
                  hintText: AssistantSettingsConstants.personaDescriptionHint,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingMedium),
              TextField(
                key: const Key(
                  AssistantSettingsConstants.tunePersonaPromptFieldKey,
                ),
                controller: _promptController,
                minLines: 3,
                maxLines: 6,
                decoration: const InputDecoration(
                  isDense: true,
                  alignLabelWithHint: true,
                  labelText:
                      AssistantSettingsConstants.personaSystemPromptLabel,
                  hintText: AssistantSettingsConstants.personaSystemPromptHint,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingMedium),
              Row(
                children: <Widget>[
                  Expanded(
                    child: TextField(
                      key: const Key(
                        AssistantSettingsConstants
                            .tunePersonaTemperatureFieldKey,
                      ),
                      controller: _tempController,
                      keyboardType:
                          const TextInputType.numberWithOptions(decimal: true),
                      style: const TextStyle(
                        fontFeatures: <FontFeature>[
                          FontFeature.tabularFigures(),
                        ],
                      ),
                      onChanged: (_) => setState(() => _errorText = null),
                      decoration: const InputDecoration(
                        isDense: true,
                        labelText:
                            AssistantSettingsConstants.personaOptionalTempLabel,
                        hintText: '0.70',
                      ),
                    ),
                  ),
                  const SizedBox(width: LayoutConstants.spacingMedium),
                  Expanded(
                    child: TextField(
                      key: const Key(
                        AssistantSettingsConstants.tunePersonaTopPFieldKey,
                      ),
                      controller: _topPController,
                      keyboardType:
                          const TextInputType.numberWithOptions(decimal: true),
                      style: const TextStyle(
                        fontFeatures: <FontFeature>[
                          FontFeature.tabularFigures(),
                        ],
                      ),
                      onChanged: (_) => setState(() => _errorText = null),
                      decoration: const InputDecoration(
                        isDense: true,
                        labelText:
                            AssistantSettingsConstants.personaOptionalTopPLabel,
                        hintText: '0.90',
                      ),
                    ),
                  ),
                ],
              ),
              if (_errorText != null) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingSmall),
                Text(
                  _errorText!,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.error,
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
      actions: <Widget>[
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(StringConstants.cancel),
        ),
        FilledButton(
          key: const Key(AssistantSettingsConstants.tunePersonaSaveButtonKey),
          onPressed: _submit,
          child: const Text(AssistantSettingsConstants.personaSaveLabel),
        ),
      ],
    );
  }
}

class _ImportPersonasDialog extends StatefulWidget {
  final Future<String?> Function()? onPickFileText;

  const _ImportPersonasDialog({this.onPickFileText});

  @override
  State<_ImportPersonasDialog> createState() => _ImportPersonasDialogState();
}

class _ImportPersonasDialogState extends State<_ImportPersonasDialog> {
  final TextEditingController _inputController = TextEditingController();
  String? _errorText;

  @override
  void dispose() {
    _inputController.dispose();
    super.dispose();
  }

  Future<void> _pickFile() async {
    try {
      final String? pickedText;
      if (widget.onPickFileText != null) {
        pickedText = await widget.onPickFileText!();
      } else {
        final PickedPlatformFile? picked =
            await NativeFileDialogService.pickFile(
          dialogTitle: AssistantSettingsConstants.importPersonasDialogTitle,
        );
        if (picked == null) return;
        final Uint8List bytes = await picked.readAsBytes();
        pickedText = utf8.decode(bytes, allowMalformed: false);
      }
      if (!mounted || pickedText == null) return;
      final String resolvedText = pickedText;
      setState(() {
        _inputController.text = resolvedText;
        _errorText = null;
      });
    } on Object catch (err, stackTrace) {
      debugPrint('[ImportPersonasDialog] File pick failed: $err\n$stackTrace');
      if (!mounted) return;
      setState(() {
        _errorText = 'Could not read persona file: $err';
      });
    }
  }

  void _confirmImport() {
    final PersonaImportResult result =
        TuneAssistantTomlCodec.parseImportedPersonas(_inputController.text);
    switch (result) {
      case PersonaImportSuccess(:final profiles):
        Navigator.of(context).pop(profiles);
      case PersonaImportFailure(:final message):
        setState(() => _errorText = message);
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return AlertDialog(
      key: const Key(AssistantSettingsConstants.tunePersonaImportDialogKey),
      title: Row(
        children: <Widget>[
          const Expanded(
            child: Text(AssistantSettingsConstants.importPersonasDialogTitle),
          ),
          IconButton(
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.cancel,
              fallbackIcon: Icons.close_rounded,
              size: LayoutConstants.iconSizeSmallMedium,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            tooltip: StringConstants.cancel,
            visualDensity: VisualDensity.compact,
            onPressed: () => Navigator.of(context).pop(),
          ),
        ],
      ),
      content: SizedBox(
        width: AssistantSettingsConstants.personaDialogWidth,
        child: SingleChildScrollView(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              TextField(
                key: const Key(
                  AssistantSettingsConstants.tunePersonaImportTextFieldKey,
                ),
                controller: _inputController,
                autofocus: true,
                minLines: 5,
                maxLines: 10,
                onChanged: (_) {
                  if (_errorText != null) {
                    setState(() => _errorText = null);
                  }
                },
                decoration: const InputDecoration(
                  isDense: true,
                  hintText: AssistantSettingsConstants.importPersonasHint,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              Align(
                alignment: Alignment.centerLeft,
                child: FilledButton.tonalIcon(
                  key: const Key(
                    AssistantSettingsConstants
                        .tunePersonaImportPickFileButtonKey,
                  ),
                  style: FilledButton.styleFrom(
                    elevation: 0,
                    visualDensity: VisualDensity.compact,
                  ),
                  icon: OnboardingSvgIcon(
                    glyph: OnboardingSvgGlyph.download,
                    fallbackIcon: Icons.upload_file_outlined,
                    size: LayoutConstants.iconSizeSmall,
                    color: theme.colorScheme.onSecondaryContainer,
                  ),
                  label: const Text(
                    AssistantSettingsConstants.importPickFileLabel,
                  ),
                  onPressed: _pickFile,
                ),
              ),
              if (_errorText != null) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingSmall),
                Text(
                  _errorText!,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.error,
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
      actions: <Widget>[
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(StringConstants.cancel),
        ),
        FilledButton(
          key: const Key(
            AssistantSettingsConstants.tunePersonaImportConfirmButtonKey,
          ),
          onPressed: _confirmImport,
          child: const Text(AssistantSettingsConstants.importConfirmLabel),
        ),
      ],
    );
  }
}

import 'dart:async';
import 'dart:math';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/assistant_settings_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../composer/providers/composer_provider.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../models/providers/model_provider.dart';
import '../data/settings_config_error.dart';
import '../data/toml_config_mutator.dart';
import '../data/tune_assistant_toml_codec.dart';
import '../models/preset_persona_info.dart';
import '../models/settings_state.dart';
import '../providers/settings_provider.dart';
import 'widgets/tune_persona_dialogs.dart';
import 'widgets/tune_persona_section.dart';
import 'widgets/tune_sampling_section.dart';

export '../data/tune_assistant_toml_codec.dart';
export '../models/preset_persona_info.dart';
export 'widgets/tune_persona_dialogs.dart';
export 'widgets/tune_persona_section.dart';
export 'widgets/tune_sampling_section.dart';

/// Sheet allowing users to switch/manage personas and adjust global or per-model sampling parameters.
class TuneAssistantSheet extends ConsumerStatefulWidget {
  const TuneAssistantSheet({super.key});

  /// Displays the modal bottom sheet.
  static Future<void> show(BuildContext context) {
    return ModalGate.show<void>(
      context: context,
      builder: (BuildContext ctx) => const Align(
        alignment: Alignment.bottomCenter,
        child: TuneAssistantSheet(),
      ),
    );
  }

  @override
  ConsumerState<TuneAssistantSheet> createState() => _TuneAssistantSheetState();
}

class _TuneAssistantSheetState extends ConsumerState<TuneAssistantSheet> {
  late final TextEditingController _seedController;
  TuneSamplingScope _samplingScope = TuneSamplingScope.allModels;

  @override
  void initState() {
    super.initState();
    final int? seed = ref.read(settingsProvider).seed;
    _seedController = TextEditingController(
      text: seed != null ? seed.toString() : '',
    );
  }

  @override
  void dispose() {
    _seedController.dispose();
    super.dispose();
  }

  static String _shortModelName(String modelId) {
    final String stripped = modelId.startsWith('cloud:')
        ? modelId.substring('cloud:'.length)
        : modelId;
    return stripped.split('/').last;
  }

  String? _resolveActiveModelId(WidgetRef ref) {
    final String? pinnedOverride = ref.watch(
      composerProvider.select((s) => s.selectedModelOverride),
    );
    if (pinnedOverride != null && pinnedOverride.trim().isNotEmpty) {
      return pinnedOverride.trim();
    }
    final String? activeId = ref.watch(
      modelManagerProvider.select((s) => s.activeModelOrNull?.id),
    );
    if (activeId != null && activeId.trim().isNotEmpty) {
      return activeId.trim();
    }
    return null;
  }

  void _syncSeedController(int? seed) {
    final String desired = seed != null ? seed.toString() : '';
    if (_seedController.text != desired) {
      _seedController.text = desired;
    }
  }

  void _switchSamplingScope(
    TuneSamplingScope next,
    SettingsState settings,
    String? activeModelId,
  ) {
    if (next == _samplingScope) return;
    setState(() {
      _samplingScope = next;
      if (next == TuneSamplingScope.activeModel && activeModelId != null) {
        final ModelSamplingOverride override =
            TuneAssistantTomlCodec.parsePerModelSampling(
          settings.rustConfigToml,
          activeModelId,
        );
        _syncSeedController(override.seed ?? settings.seed);
      } else {
        _syncSeedController(settings.seed);
      }
    });
  }

  Future<void> _applyPerModelSamplingMutation({
    required String modelId,
    double? temperature,
    double? topP,
    int? maxOutputTokens,
    int? seed,
    bool clearSeed = false,
  }) async {
    final SettingsState settings = ref.read(settingsProvider);
    final String updatedToml = TuneAssistantTomlCodec.upsertPerModelSampling(
      settings.rustConfigToml,
      modelId,
      temperature: temperature,
      topP: topP,
      maxOutputTokens: maxOutputTokens,
      seed: seed,
      clearSeed: clearSeed,
    );
    final SettingsConfigError? err =
        await ref.read(settingsProvider.notifier).applyRawToml(updatedToml);
    if (err != null && err is! ConfigStoreUnavailable && mounted) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text(AssistantSettingsConstants.personaSaveFailedToast(err)),
        ),
        dedupKey: 'tune-per-model-sampling-error:$modelId',
        severity: NoticeSeverity.error,
      );
    }
  }

  void _handleTemperatureChanged(double val, String? activeModelId) {
    if (_samplingScope == TuneSamplingScope.activeModel &&
        activeModelId != null) {
      unawaited(
        _applyPerModelSamplingMutation(
            modelId: activeModelId, temperature: val),
      );
      return;
    }
    ref.read(settingsProvider.notifier).setTemperature(val);
  }

  void _handleTopPChanged(double val, String? activeModelId) {
    if (_samplingScope == TuneSamplingScope.activeModel &&
        activeModelId != null) {
      unawaited(
        _applyPerModelSamplingMutation(modelId: activeModelId, topP: val),
      );
      return;
    }
    ref.read(settingsProvider.notifier).setTopP(val);
  }

  void _handleMaxTokensChanged(int val, String? activeModelId) {
    if (_samplingScope == TuneSamplingScope.activeModel &&
        activeModelId != null) {
      unawaited(
        _applyPerModelSamplingMutation(
          modelId: activeModelId,
          maxOutputTokens: val,
        ),
      );
      return;
    }
    ref.read(settingsProvider.notifier).setMaxOutputTokens(val);
  }

  void _handleSeedChanged(String val, String? activeModelId) {
    setState(() {});
    final int? parsed = int.tryParse(val.trim());
    if (_samplingScope == TuneSamplingScope.activeModel &&
        activeModelId != null) {
      unawaited(
        _applyPerModelSamplingMutation(
          modelId: activeModelId,
          seed: parsed,
          clearSeed: parsed == null,
        ),
      );
      return;
    }
    ref.read(settingsProvider.notifier).setSeed(parsed);
  }

  void _randomizeSeed(String? activeModelId) {
    final int randomSeed =
        Random().nextInt(AssistantSettingsConstants.randomSeedMaxExclusive);
    setState(() {
      _seedController.text = randomSeed.toString();
    });
    if (_samplingScope == TuneSamplingScope.activeModel &&
        activeModelId != null) {
      unawaited(
        _applyPerModelSamplingMutation(
            modelId: activeModelId, seed: randomSeed),
      );
      return;
    }
    ref.read(settingsProvider.notifier).setSeed(randomSeed);
  }

  void _clearSeed(String? activeModelId) {
    setState(() {
      _seedController.clear();
    });
    if (_samplingScope == TuneSamplingScope.activeModel &&
        activeModelId != null) {
      unawaited(
        _applyPerModelSamplingMutation(modelId: activeModelId, clearSeed: true),
      );
      return;
    }
    ref.read(settingsProvider.notifier).setSeed(null);
  }

  void _resetSamplingDefaults(String? activeModelId) {
    if (_samplingScope == TuneSamplingScope.activeModel &&
        activeModelId != null) {
      final SettingsState settings = ref.read(settingsProvider);
      final String updatedToml = TuneAssistantTomlCodec.removePerModelSampling(
        settings.rustConfigToml,
        activeModelId,
      );
      setState(() {
        _syncSeedController(settings.seed);
      });
      unawaited(
        ref.read(settingsProvider.notifier).applyRawToml(updatedToml).then((_) {
          if (!mounted) return;
          NotificationCoordinator.notifyFromSnackBar(
            context,
            SnackBar(
              content: Text(
                AssistantSettingsConstants.perModelSamplingResetToast(
                  _shortModelName(activeModelId),
                ),
              ),
            ),
            dedupKey: 'tune-per-model-reset:$activeModelId',
          );
        }),
      );
      return;
    }
    setState(() {
      _seedController.clear();
    });
    unawaited(
        ref.read(settingsProvider.notifier).resetGlobalSamplingDefaults());
  }

  Future<void> _handleCreateOrEditPersona({
    PresetPersonaInfo? existing,
  }) async {
    final CustomPersonaProfile? saved = await showCustomPersonaEditorDialog(
      context,
      existing: existing?.toCustomProfile(),
      builtInIds: PresetPersonaInfo.builtInIds,
    );
    if (saved == null || !mounted) return;

    final SettingsState settings = ref.read(settingsProvider);
    final String updatedToml = TuneAssistantTomlCodec.upsertCustomPersona(
      settings.rustConfigToml,
      saved,
    );
    final SettingsNotifier notifier = ref.read(settingsProvider.notifier);
    final SettingsConfigError? err = await notifier.applyRawToml(updatedToml);
    if (!mounted) return;
    if (err != null && err is! ConfigStoreUnavailable) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text(AssistantSettingsConstants.personaSaveFailedToast(err)),
        ),
        dedupKey: 'tune-persona-save-failed:${saved.slug}',
        severity: NoticeSeverity.error,
      );
      return;
    }
    await notifier.setActivePreset(saved.slug);
    if (!mounted) return;
    NotificationCoordinator.notifyFromSnackBar(
      context,
      SnackBar(
        content: Text(AssistantSettingsConstants.savedPersonaToast(saved.name)),
      ),
      dedupKey: 'tune-persona-saved:${saved.slug}',
    );
  }

  Future<void> _handleDeletePersona(PresetPersonaInfo persona) async {
    final bool confirmed = await showConfirmDeletePersonaDialog(
      context,
      persona: persona,
    );
    if (!confirmed || !mounted) return;

    final SettingsState settings = ref.read(settingsProvider);
    final String updatedToml = TuneAssistantTomlCodec.deleteCustomPersona(
      settings.rustConfigToml,
      persona.id,
    );
    final SettingsNotifier notifier = ref.read(settingsProvider.notifier);
    await notifier.applyRawToml(updatedToml);
    if (settings.activePreset == persona.id) {
      await notifier.setActivePreset(TomlConfigMutator.defaultPresetWire);
    }
    if (!mounted) return;
    NotificationCoordinator.notifyFromSnackBar(
      context,
      SnackBar(
        content: Text(
          AssistantSettingsConstants.deletedPersonaToast(persona.title),
        ),
      ),
      dedupKey: 'tune-persona-deleted:${persona.id}',
    );
  }

  Future<void> _handleExportPersonas(
    SettingsState settings,
    List<PresetPersonaInfo> personas,
  ) async {
    final List<CustomPersonaProfile> customProfiles =
        TuneAssistantTomlCodec.parseCustomPersonas(settings.rustConfigToml)
            .where(
              (CustomPersonaProfile p) =>
                  !PresetPersonaInfo.builtInIds.contains(p.slug),
            )
            .toList(growable: false);

    final String exportText;
    final String toastMessage;
    if (customProfiles.isNotEmpty) {
      exportText = TuneAssistantTomlCodec.exportPersonasToml(customProfiles);
      toastMessage = AssistantSettingsConstants.exportedPersonasToast(
        customProfiles.length,
      );
    } else {
      final PresetPersonaInfo active = personas.firstWhere(
        (PresetPersonaInfo p) => p.id == settings.activePreset,
        orElse: () => personas.first,
      );
      final CustomPersonaProfile starter = CustomPersonaProfile(
        slug: '${active.id}_custom',
        name: '${active.title} Custom',
        description: active.subtitle,
        systemPrompt: active.systemPrompt ?? '',
        temperature: settings.temperature,
        topP: settings.topP,
      );
      exportText = TuneAssistantTomlCodec.exportPersonasToml(
        <CustomPersonaProfile>[starter],
      );
      toastMessage = AssistantSettingsConstants.noCustomPersonasToExportMessage;
    }

    await Clipboard.setData(ClipboardData(text: exportText));
    if (!mounted) return;
    NotificationCoordinator.notifyFromSnackBar(
      context,
      SnackBar(content: Text(toastMessage)),
      dedupKey: 'tune-persona-export',
    );
  }

  Future<void> _handleImportPersonas() async {
    final List<CustomPersonaProfile>? imported =
        await showImportPersonasDialog(context);
    if (imported == null || imported.isEmpty || !mounted) return;

    final SettingsState settings = ref.read(settingsProvider);
    String updatedToml = settings.rustConfigToml;
    for (final CustomPersonaProfile profile in imported) {
      updatedToml = TuneAssistantTomlCodec.upsertCustomPersona(
        updatedToml,
        profile,
      );
    }
    final SettingsNotifier notifier = ref.read(settingsProvider.notifier);
    final SettingsConfigError? err = await notifier.applyRawToml(updatedToml);
    if (!mounted) return;
    if (err != null && err is! ConfigStoreUnavailable) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text(AssistantSettingsConstants.personaSaveFailedToast(err)),
        ),
        dedupKey: 'tune-persona-import-failed',
        severity: NoticeSeverity.error,
      );
      return;
    }
    await notifier.setActivePreset(imported.first.slug);
    if (!mounted) return;
    NotificationCoordinator.notifyFromSnackBar(
      context,
      SnackBar(
        content: Text(
          AssistantSettingsConstants.importedPersonasToast(imported.length),
        ),
      ),
      dedupKey: 'tune-persona-imported:${imported.length}',
    );
  }

  static bool _hasExplicitProvenance(SettingsState settings, String dotKey) {
    final String? layer =
        settings.rustConfigProvenance[dotKey]?.trim().toLowerCase();
    return layer != null && layer.isNotEmpty && layer != 'default';
  }

  static ({
    double temperature,
    double topP,
    int maxTokens,
    int? seed,
    bool hasExplicitOverride,
  }) _resolveGlobalSampling(
    SettingsState settings,
    PresetPersonaInfo activePersona,
  ) {
    final ModelSamplingOverride tomlOverride =
        TuneAssistantTomlCodec.parseGlobalSampling(settings.rustConfigToml);
    final bool hasTempOverride = tomlOverride.temperature != null ||
        _hasExplicitProvenance(settings, 'sampling.temperature');
    final bool hasTopPOverride = tomlOverride.topP != null ||
        _hasExplicitProvenance(settings, 'sampling.top_p');
    final bool hasMaxTokensOverride = tomlOverride.maxOutputTokens != null ||
        _hasExplicitProvenance(settings, 'sampling.max_output_tokens');
    final bool hasSeedOverride =
        tomlOverride.seed != null || settings.seed != null;
    return (
      temperature: hasTempOverride
          ? (tomlOverride.temperature ?? settings.temperature)
          : activePersona.defaultTemperature,
      topP: hasTopPOverride
          ? (tomlOverride.topP ?? settings.topP)
          : activePersona.defaultTopP,
      maxTokens: hasMaxTokensOverride
          ? (tomlOverride.maxOutputTokens ?? settings.maxOutputTokens)
          : activePersona.defaultMaxTokens,
      seed: tomlOverride.seed ?? settings.seed,
      hasExplicitOverride: hasTempOverride ||
          hasTopPOverride ||
          hasMaxTokensOverride ||
          hasSeedOverride,
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final SettingsState settings = ref.watch(settingsProvider);
    final List<PresetPersonaInfo> personas = PresetPersonaInfo.resolveList(
      settings.availablePresets,
      rustConfigToml: settings.rustConfigToml,
    );
    final PresetPersonaInfo activePersona = personas
            .where((PresetPersonaInfo p) => p.id == settings.activePreset)
            .firstOrNull ??
        PresetPersonaInfo.resolveForId(settings.activePreset);
    final String? activeModelId = _resolveActiveModelId(ref);
    final String? activeModelShortName =
        activeModelId != null ? _shortModelName(activeModelId) : null;
    final TuneSamplingScope effectiveScope =
        activeModelId == null ? TuneSamplingScope.allModels : _samplingScope;
    final bool isPerModel = effectiveScope == TuneSamplingScope.activeModel &&
        activeModelId != null;
    final ModelSamplingOverride perModelOverride = isPerModel
        ? TuneAssistantTomlCodec.parsePerModelSampling(
            settings.rustConfigToml,
            activeModelId,
          )
        : ModelSamplingOverride.empty;
    final globalSampling = _resolveGlobalSampling(settings, activePersona);
    final bool hasExplicitOverride = isPerModel
        ? perModelOverride.hasAnyOverride
        : globalSampling.hasExplicitOverride;
    final double effectiveTemperature = isPerModel
        ? (perModelOverride.temperature ??
            (perModelOverride.hasAnyOverride
                ? globalSampling.temperature
                : activePersona.defaultTemperature))
        : globalSampling.temperature;
    final double effectiveTopP = isPerModel
        ? (perModelOverride.topP ??
            (perModelOverride.hasAnyOverride
                ? globalSampling.topP
                : activePersona.defaultTopP))
        : globalSampling.topP;
    final int effectiveMaxTokens = isPerModel
        ? (perModelOverride.maxOutputTokens ??
            (perModelOverride.hasAnyOverride
                ? globalSampling.maxTokens
                : activePersona.defaultMaxTokens))
        : globalSampling.maxTokens;
    final int? effectiveSeed = isPerModel
        ? (perModelOverride.seed ?? globalSampling.seed)
        : globalSampling.seed;

    return Align(
      alignment: Alignment.topCenter,
      heightFactor: 1.0,
      child: ConstrainedBox(
        constraints: const BoxConstraints(
          maxWidth: AssistantSettingsConstants.sheetMaxWidth,
        ),
        child: Material(
          key: const Key(ToolActionConstants.tuneAssistantSheetKey),
          color: theme.colorScheme.surface,
          borderRadius: const BorderRadius.vertical(
            top: Radius.circular(LayoutConstants.radiusLarge),
          ),
          clipBehavior: Clip.antiAlias,
          child: Container(
            constraints: BoxConstraints(
              maxWidth: AssistantSettingsConstants.sheetMaxWidth,
              maxHeight: MediaQuery.of(context).size.height *
                  AssistantSettingsConstants.sheetMaxHeightFraction,
            ),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                _buildDragHandle(theme),
                _buildHeader(context, theme),
                Flexible(
                  child: ListView(
                    shrinkWrap: true,
                    padding: const EdgeInsets.fromLTRB(
                      LayoutConstants.spacingLarge,
                      LayoutConstants.spacingTiny,
                      LayoutConstants.spacingLarge,
                      LayoutConstants.spacingLarge,
                    ),
                    children: <Widget>[
                      TunePersonaSection(
                        activePreset: settings.activePreset,
                        personas: personas,
                        onPresetSelected: (String id) => ref
                            .read(settingsProvider.notifier)
                            .setActivePreset(id),
                        onCreatePersona: () =>
                            unawaited(_handleCreateOrEditPersona()),
                        onEditPersona: (PresetPersonaInfo persona) => unawaited(
                          _handleCreateOrEditPersona(existing: persona),
                        ),
                        onDeletePersona: (PresetPersonaInfo persona) =>
                            unawaited(_handleDeletePersona(persona)),
                        onImportPersonas: () =>
                            unawaited(_handleImportPersonas()),
                        onExportPersonas: () => unawaited(
                          _handleExportPersonas(settings, personas),
                        ),
                      ),
                      const SizedBox(height: LayoutConstants.spacingMedium),
                      TuneSamplingSection(
                        settings: settings,
                        seedController: _seedController,
                        scope: effectiveScope,
                        activeModelShortName: activeModelShortName,
                        activePersonaTitle: activePersona.title,
                        onScopeChanged: (TuneSamplingScope next) =>
                            _switchSamplingScope(next, settings, activeModelId),
                        effectiveTemperature: effectiveTemperature,
                        effectiveTopP: effectiveTopP,
                        effectiveMaxOutputTokens: effectiveMaxTokens,
                        effectiveSeed: effectiveSeed,
                        hasCustomOverride: hasExplicitOverride,
                        onTemperatureChanged: (double val) =>
                            _handleTemperatureChanged(val, activeModelId),
                        onTopPChanged: (double val) =>
                            _handleTopPChanged(val, activeModelId),
                        onMaxTokensChanged: (int val) =>
                            _handleMaxTokensChanged(val, activeModelId),
                        onSeedChanged: (String val) =>
                            _handleSeedChanged(val, activeModelId),
                        onClearSeed: () => _clearSeed(activeModelId),
                        onRandomizeSeed: () => _randomizeSeed(activeModelId),
                        onResetDefaults: () =>
                            _resetSamplingDefaults(activeModelId),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildDragHandle(ThemeData theme) {
    return Center(
      child: Container(
        margin: const EdgeInsets.only(top: LayoutConstants.spacingSmall),
        width: AssistantSettingsConstants.dragHandleWidth,
        height: AssistantSettingsConstants.dragHandleHeight,
        decoration: BoxDecoration(
          color: theme.colorScheme.onSurfaceVariant.withValues(
            alpha: AssistantSettingsConstants.dragHandleAlpha,
          ),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        ),
      ),
    );
  }

  Widget _buildHeader(BuildContext context, ThemeData theme) {
    return Padding(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingLarge,
        vertical: LayoutConstants.spacingTiny,
      ),
      child: Row(
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.personaTune,
            fallbackIcon: Icons.tune,
            size: LayoutConstants.iconSizeMedium,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              StringConstants.tuneAssistantTitle,
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.bold,
              ),
            ),
          ),
          IconButton(
            key: const Key(ToolActionConstants.tuneAssistantCloseButtonKey),
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.cancel,
              fallbackIcon: Icons.close_rounded,
              size: LayoutConstants.iconSizeMedium,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            tooltip: StringConstants.cancel,
            constraints: const BoxConstraints(
              minWidth: LayoutConstants.minTouchTargetSize,
              minHeight: LayoutConstants.minTouchTargetSize,
            ),
            onPressed: () => Navigator.of(context).pop(),
          ),
        ],
      ),
    );
  }
}

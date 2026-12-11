import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../model/models/model_item.dart';
import '../../../model/presentation/model_manager_screen.dart';
import '../../../model/providers/model_manager_provider.dart';
import 'settings_card_header.dart';

/// Checkbox card gating which checkpoints may be picked per message or
/// requested by inter-agent messages (`routing.allowed_models`).
///
/// The rows are the backend's real catalogue (`listModels` via
/// [modelManagerProvider]); the checked set is the allowlist Rust persisted.
class AllowedModelsCard extends ConsumerWidget {
  const AllowedModelsCard({
    super.key,
    required this.isModelAllowed,
    required this.onToggleModel,
    this.initialModels,
    this.forcedState,
  });

  final bool Function(String modelId) isModelAllowed;
  final void Function(String modelId, bool allowed) onToggleModel;
  final List<ModelItem>? initialModels;
  final ModelCatalogueLoadState? forcedState;

  static const Key cardKey = Key(ToolActionConstants.allowedModelsCardKey);
  static const Key catalogueLoadingKey =
      Key(ToolActionConstants.allowedModelsCatalogueLoadingKey);
  static const Key catalogueEmptyKey =
      Key(ToolActionConstants.allowedModelsCatalogueEmptyKey);
  static const Key catalogueErrorKey =
      Key(ToolActionConstants.allowedModelsCatalogueErrorKey);
  static const Key catalogueRetryKey =
      Key(ToolActionConstants.allowedModelsCatalogueRetryKey);

  static const String webUnsupportedBackendToken = 'mlx';

  static Key modelToggleKey(String modelId) =>
      Key('${ToolActionConstants.allowedModelTogglePrefix}$modelId');

  static bool isSupportedOnCurrentPlatform(
    ModelItem model, {
    required bool isWeb,
    TargetPlatform? platform,
  }) {
    if (platform != null && !isOsModelAvailableOnPlatform(model.id, platform)) {
      return false;
    }
    if (!isWeb) {
      return true;
    }
    return !model.id.toLowerCase().contains(webUnsupportedBackendToken) &&
        !model.name.toLowerCase().contains(webUnsupportedBackendToken) &&
        !model.description.toLowerCase().contains(webUnsupportedBackendToken) &&
        !(model.hubRepo ?? '')
            .toLowerCase()
            .contains(webUnsupportedBackendToken);
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final ModelManagerState catalogue = ref.watch(modelManagerProvider);
    final ModelCatalogueLoadState effectiveState =
        forcedState ?? catalogue.catalogueState;
    final List<ModelItem> platformModels = initialModels ??
        catalogue.models
            .where(
              (ModelItem m) => isSupportedOnCurrentPlatform(
                m,
                isWeb: kIsWeb,
                platform: theme.platform,
              ),
            )
            .toList(growable: false);
    final ModelManagerNotifier notifier = ref.read(
      modelManagerProvider.notifier,
    );
    return Card(
      key: cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const SettingsCardHeader(
              icon: Icons.model_training_outlined,
              title: StringConstants.allowedModelsTitle,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              StringConstants.allowedModelsSubtitle,
              style: theme.textTheme.bodySmall,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            switch (effectiveState) {
              ModelCatalogueLoadState.loading => const Padding(
                  key: catalogueLoadingKey,
                  padding: EdgeInsets.all(LayoutConstants.spacingMedium),
                  child: Center(child: CircularProgressIndicator()),
                ),
              ModelCatalogueLoadState.failed => _CatalogueError(
                  error: catalogue.catalogueError,
                  onRetry: notifier.refreshCatalogue,
                ),
              ModelCatalogueLoadState.loaded => platformModels.isEmpty
                  ? Text(
                      ModelManagerScreen.noModelsInCatalogue,
                      key: catalogueEmptyKey,
                      style: theme.textTheme.bodyMedium,
                    )
                  : Column(
                      children: <Widget>[
                        for (final ModelItem model in platformModels)
                          CheckboxListTile(
                            key: modelToggleKey(model.id),
                            contentPadding: EdgeInsets.zero,
                            title: Text(model.name),
                            subtitle: Text(model.description),
                            value: isModelAllowed(model.id),
                            onChanged: (bool? allowed) {
                              if (allowed != null) {
                                onToggleModel(model.id, allowed);
                              }
                            },
                          ),
                      ],
                    ),
            },
          ],
        ),
      ),
    );
  }
}

/// Inline catalogue failure with the same retry affordance as the Model Manager.
class _CatalogueError extends StatelessWidget {
  const _CatalogueError({required this.error, required this.onRetry});

  final String? error;
  final Future<void> Function() onRetry;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Row(
      key: AllowedModelsCard.catalogueErrorKey,
      children: <Widget>[
        Icon(
          Icons.error_outline,
          color: theme.colorScheme.error,
          size: LayoutConstants.iconSizeMedium,
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: Text(
            '${ModelManagerScreen.modelCatalogueLoadFailed}${error ?? ''}',
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.error,
            ),
          ),
        ),
        TextButton(
          key: AllowedModelsCard.catalogueRetryKey,
          onPressed: onRetry,
          child: const Text(ModelManagerScreen.retryButton),
        ),
      ],
    );
  }
}

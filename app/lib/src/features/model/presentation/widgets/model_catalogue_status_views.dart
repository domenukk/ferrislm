import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';

/// Error card rendered when the model catalogue failed to load.
class ModelCatalogueErrorCard extends StatelessWidget {
  const ModelCatalogueErrorCard({
    super.key,
    required this.error,
    required this.onRetry,
  });

  final String? error;
  final Future<void> Function() onRetry;

  static const String modelCatalogueLoadFailed =
      'Could not load the model catalogue: ';
  static const String retryButton = 'Retry';

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Container(
      key: const Key('model_catalogue_error'),
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color: theme.colorScheme.errorContainer,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Row(
        children: <Widget>[
          Icon(
            Icons.error_outline,
            color: theme.colorScheme.onErrorContainer,
            size: LayoutConstants.iconSizeMedium,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              '$modelCatalogueLoadFailed${error ?? ""}',
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onErrorContainer,
              ),
            ),
          ),
          TextButton(
            key: const Key('model_catalogue_retry'),
            onPressed: onRetry,
            child: const Text(retryButton),
          ),
        ],
      ),
    );
  }
}

/// Placeholder rendered when the catalogue loaded but contains no visible models.
class ModelCatalogueEmptyCard extends StatelessWidget {
  const ModelCatalogueEmptyCard({
    super.key,
    this.message =
        'No models installed or available for download from this backend.',
  });

  final String message;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Padding(
      key: const Key('model_catalogue_empty'),
      padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
      child: Text(
        message,
        style: theme.textTheme.bodyMedium,
        textAlign: TextAlign.center,
      ),
    );
  }
}

/// Placeholder rendered when the current search query or use-case filter matches 0 models.
class ModelCatalogueSearchEmptyCard extends StatelessWidget {
  const ModelCatalogueSearchEmptyCard({
    super.key,
    this.message = StringConstants.searchNoMatchingItems,
  });

  final String message;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Padding(
      key: const Key('model_catalogue_search_empty'),
      padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
      child: Text(
        message,
        style: theme.textTheme.bodyMedium?.copyWith(
          color: theme.colorScheme.onSurfaceVariant,
        ),
        textAlign: TextAlign.center,
      ),
    );
  }
}

/// Banner rendered when a top-level error message is reported by [ModelManagerState].
class ModelManagerErrorBanner extends StatelessWidget {
  const ModelManagerErrorBanner({
    super.key,
    required this.errorMessage,
  });

  final String errorMessage;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Container(
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color: theme.colorScheme.errorContainer,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Row(
        children: <Widget>[
          Icon(
            Icons.error_outline,
            color: theme.colorScheme.onErrorContainer,
            size: LayoutConstants.iconSizeMedium,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              errorMessage,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onErrorContainer,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

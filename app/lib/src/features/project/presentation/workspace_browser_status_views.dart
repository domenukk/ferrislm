import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/workspace_browser_constants.dart';
import '../../../core/services/workspace_service.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../providers/project_provider.dart';

/// Displayed when the entire workspace is unavailable (e.g. backend offline or permissions denied).
class WorkspaceUnavailableBanner extends StatelessWidget {
  const WorkspaceUnavailableBanner({
    super.key,
    required this.reason,
  });

  final WorkspaceUnavailableReason reason;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Center(
      key: WorkspaceBrowserConstants.unavailableBannerKey,
      child: SingleChildScrollView(
        child: Padding(
          padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Icon(
                Icons.cloud_off_rounded,
                size: WorkspaceBrowserConstants.errorIconSize,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              Text(
                WorkspaceBrowserConstants.unavailableTitle,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingTiny),
              Text(
                reason.description,
                textAlign: TextAlign.center,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// Displayed when a workspace operation fails while no files are cached.
class WorkspaceErrorBanner extends StatelessWidget {
  const WorkspaceErrorBanner({
    super.key,
    required this.error,
    required this.onRetry,
  });

  final WorkspaceFailed error;
  final VoidCallback onRetry;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Center(
      key: WorkspaceBrowserConstants.errorBannerKey,
      child: SingleChildScrollView(
        child: Padding(
          padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Icon(
                Icons.error_outline_rounded,
                size: WorkspaceBrowserConstants.errorIconSize,
                color: theme.colorScheme.error,
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              Text(
                WorkspaceBrowserConstants.errorTitle(error.operation.wireName),
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                  color: theme.colorScheme.error,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingTiny),
              Text(
                error.message,
                textAlign: TextAlign.center,
                style: theme.textTheme.bodySmall,
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              OutlinedButton.icon(
                key: WorkspaceBrowserConstants.retryButtonKey,
                onPressed: onRetry,
                icon: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.refreshCw,
                  fallbackIcon: Icons.refresh_rounded,
                  size: 16,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
                label: const Text(WorkspaceBrowserConstants.retryButtonLabel),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// Displayed when a folder contains no matching files.
class WorkspaceEmptyFolderView extends StatelessWidget {
  const WorkspaceEmptyFolderView({
    super.key,
    this.message,
    this.onImportFile,
    this.dropHint,
  });

  final String? message;
  final VoidCallback? onImportFile;
  final String? dropHint;

  static const double _dropHintAlpha = 0.78;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Center(
      key: WorkspaceBrowserConstants.emptyFolderKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.localFolder,
              fallbackIcon: Icons.folder_open_outlined,
              size: WorkspaceBrowserConstants.emptyIconSize,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Text(
              message ?? WorkspaceBrowserConstants.emptyFolderTitle,
              textAlign: TextAlign.center,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            if (onImportFile != null) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingMedium),
              FilledButton.tonalIcon(
                key: WorkspaceBrowserConstants.emptyFolderImportButtonKey,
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
                label: const Text(WorkspaceBrowserConstants.importFileLabel),
                onPressed: onImportFile,
              ),
            ],
            if (dropHint != null && dropHint!.trim().isNotEmpty) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingTiny),
              Text(
                dropHint!,
                textAlign: TextAlign.center,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant
                      .withValues(alpha: _dropHintAlpha),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

import 'dart:async' show unawaited;

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/router/app_router.dart';
import '../../chat/providers/chat_provider.dart';
import '../../composer/providers/composer_provider.dart';
import '../providers/studio_provider.dart';
import 'studio_workbench.dart';

/// Tablet / foldable slide-over split drawer view for studio artifacts.
class TabletStudioDrawer extends ConsumerWidget {
  const TabletStudioDrawer({this.widthOverride, super.key});

  /// Optional crease-aligned width override (e.g. snapping to the right half of an iPhone Duo).
  final double? widthOverride;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final theme = Theme.of(context);
    final studio = ref.watch(studioProvider);

    if (!studio.isOpen || studio.activeArtifact == null) {
      return const SizedBox.shrink();
    }

    final artifact = studio.activeArtifact!;

    return Material(
      color: theme.colorScheme.surface,
      child: Container(
        width: widthOverride ?? LayoutConstants.tabletStudioDrawerWidth,
        decoration: BoxDecoration(
          border: Border(
            left: BorderSide(
              color: theme.colorScheme.outlineVariant.withValues(alpha: 0.5),
            ),
          ),
        ),
        child: StudioWorkbench(
          artifact: artifact,
          onTriggerRepair: (String prompt) {
            final thinking = ref.read(composerProvider).thinkingMode;
            unawaited(
              ref.read(chatProvider.notifier).sendMessage(
                    prompt,
                    const [],
                    thinkingMode: thinking,
                  ),
            );
            if (ref.read(routerProvider).isSecondaryRoute) {
              ref.read(routerProvider.notifier).openChat();
            }
          },
          onClose: () => ref.read(studioProvider.notifier).closeStudio(),
        ),
      ),
    );
  }
}

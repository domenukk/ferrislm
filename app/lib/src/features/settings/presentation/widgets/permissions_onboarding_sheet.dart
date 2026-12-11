import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/agent_settings_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/notifications/modal_gate.dart';
import '../../../model/providers/model_manager_provider.dart';
import '../../providers/settings_provider.dart';
import 'permissions_onboarding_panel.dart';

/// Modal bottom sheet wrapping [PermissionsOnboardingPanel] so users can run
/// guided permissions onboarding directly from [EmptyChatView],
/// [OnboardingWizardModal], or [SecuritySettingsPage].
class PermissionsOnboardingSheet extends ConsumerWidget {
  const PermissionsOnboardingSheet({super.key});

  static const double _maxDesktopSheetWidth = 680.0;

  static Future<void> show(BuildContext context) {
    return ModalGate.show<void>(
      context: context,
      barrierColor: Colors.black54,
      builder: (BuildContext sheetContext) {
        final ThemeData theme = Theme.of(sheetContext);
        return Align(
          alignment: Alignment.bottomCenter,
          child: ConstrainedBox(
            constraints: BoxConstraints(
              maxWidth: _maxDesktopSheetWidth,
              maxHeight: MediaQuery.sizeOf(sheetContext).height *
                  LayoutConstants.permissionsSheetHeightFactor,
            ),
            child: Material(
              color: theme.colorScheme.surface,
              borderRadius: const BorderRadius.vertical(
                top: Radius.circular(LayoutConstants.radiusLarge),
              ),
              clipBehavior: Clip.antiAlias,
              child: const PermissionsOnboardingSheet(),
            ),
          ),
        );
      },
    );
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final SettingsNotifier settingsNotifier =
        ref.read(settingsProvider.notifier);

    final bool isCompact =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;

    return Scaffold(
      key: const Key(AgentSettingsConstants.permissionsOnboardingSheetKey),
      appBar: AppBar(
        toolbarHeight: LayoutConstants.permissionsSheetToolbarHeight,
        title: Text(
          isCompact
              ? AgentSettingsConstants.permissionsSheetTitleCompact
              : AgentSettingsConstants.permissionsSheetTitle,
        ),
        leading: IconButton(
          key: const Key(
            AgentSettingsConstants.permissionsOnboardingCloseButtonKey,
          ),
          icon: const Icon(Icons.close_rounded),
          onPressed: () => Navigator.of(context).pop(),
        ),
        actions: <Widget>[
          FilledButton.icon(
            key: const Key(
              AgentSettingsConstants.permissionsOnboardingCompleteButtonKey,
            ),
            icon: const Icon(
              Icons.check_rounded,
              size: LayoutConstants.iconSizeSmall,
            ),
            label: const Text(
              AgentSettingsConstants.permissionsSheetApplyButtonLabel,
            ),
            onPressed: () {
              final modelState = ref.read(modelManagerProvider);
              final settings = ref.read(settingsProvider);
              if (modelState.hasActiveModel || settings.isRemoteBackend) {
                settingsNotifier.completeOnboarding();
              }
              Navigator.of(context).pop();
            },
          ),
          const SizedBox(width: LayoutConstants.spacingMedium),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        children: const <Widget>[
          PermissionsOnboardingPanel(flat: true),
        ],
      ),
    );
  }
}

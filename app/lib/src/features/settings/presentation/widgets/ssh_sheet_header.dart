import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';

/// Header section for [SshKeysSettingsSheet].
///
/// Renders a centered drag handle, key icon, title, close button,
/// write-only vault privacy note, and dynamic status/error banner.
class SshSheetHeader extends StatelessWidget {
  final VoidCallback? onClose;
  final String? statusBannerText;
  final bool isErrorBanner;

  const SshSheetHeader({
    super.key,
    this.onClose,
    this.statusBannerText,
    this.isErrorBanner = false,
  });

  Widget _buildDragHandle(ThemeData theme) {
    return Center(
      child: Container(
        margin: const EdgeInsets.only(bottom: LayoutConstants.spacingSmall),
        width: LayoutConstants.sshSheetDragHandleWidth,
        height: LayoutConstants.sshSheetDragHandleHeight,
        decoration: BoxDecoration(
          color: theme.colorScheme.onSurfaceVariant.withValues(
            alpha: LayoutConstants.sshSheetDragHandleAlpha,
          ),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        ),
      ),
    );
  }

  Widget _buildTitleRow(BuildContext context, ThemeData theme) {
    return Row(
      children: <Widget>[
        OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.sshKey,
          fallbackIcon: Icons.vpn_key_outlined,
          size: LayoutConstants.iconSizeMedium,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: Text(
            ToolActionConstants.sshSheetTitle,
            style: theme.textTheme.titleMedium?.copyWith(
              fontWeight: FontWeight.w600,
            ),
          ),
        ),
        IconButton(
          key: const Key(ToolActionConstants.sshSheetCloseButtonKey),
          icon: const Icon(Icons.close),
          tooltip: ToolActionConstants.sshSheetCloseTooltip,
          constraints: const BoxConstraints(
            minWidth: LayoutConstants.minTouchTargetSize,
            minHeight: LayoutConstants.minTouchTargetSize,
          ),
          onPressed: onClose ?? () => Navigator.of(context).maybePop(),
        ),
      ],
    );
  }

  Widget? _buildStatusBanner(ThemeData theme) {
    final String? text = statusBannerText;
    if (text == null || text.isEmpty) return null;

    return Container(
      key: const Key(ToolActionConstants.sshVaultStatusBannerKey),
      width: double.infinity,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall,
      ),
      decoration: BoxDecoration(
        color: isErrorBanner
            ? theme.colorScheme.errorContainer.withValues(
                alpha: LayoutConstants.sshSheetErrorBannerAlpha,
              )
            : theme.colorScheme.primaryContainer.withValues(
                alpha: LayoutConstants.sshSheetInfoBannerAlpha,
              ),
        border: Border(
          left: BorderSide(
            width: LayoutConstants.sshSheetBannerLeftBorderWidth,
            color: isErrorBanner
                ? theme.colorScheme.error
                : theme.colorScheme.primary,
          ),
        ),
      ),
      child: Text(
        text,
        style: theme.textTheme.bodySmall?.copyWith(
          color: isErrorBanner
              ? theme.colorScheme.error
              : theme.colorScheme.onSurface,
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final Widget? banner = _buildStatusBanner(theme);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        _buildDragHandle(theme),
        _buildTitleRow(context, theme),
        const SizedBox(height: LayoutConstants.spacingTiny),
        Text(
          ToolActionConstants.sshSheetPrivacyNote,
          style: theme.textTheme.bodySmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
        if (banner != null) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingMedium),
          banner,
        ],
      ],
    );
  }
}

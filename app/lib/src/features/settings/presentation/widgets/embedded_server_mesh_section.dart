import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../../core/constants/embedded_server_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';

/// P2P Mesh peripheral node pairing & active mesh connections section.
class EmbeddedServerMeshSection extends StatelessWidget {
  final String currentPairingUri;
  final TextEditingController meshPairingUriController;
  final VoidCallback onPairNode;
  final ValueChanged<String> onUnpairNode;
  final String? meshPairingError;
  final List<String> pairedMeshNodes;

  const EmbeddedServerMeshSection({
    super.key,
    required this.currentPairingUri,
    required this.meshPairingUriController,
    required this.onPairNode,
    required this.onUnpairNode,
    this.meshPairingError,
    required this.pairedMeshNodes,
  });

  static const Key meshPairingUriInputKey =
      Key(EmbeddedServerConstants.meshPairingUriInputKey);
  static const Key pairMeshNodeButtonKey =
      Key(EmbeddedServerConstants.pairMeshNodeButtonKey);
  static const Key copyMeshPairingUriButtonKey =
      Key(EmbeddedServerConstants.copyMeshPairingUriButtonKey);

  Widget _buildCurrentPairingUriRow(ThemeData theme) {
    return Container(
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingExtraSmall,
      ),
      child: Row(
        children: <Widget>[
          Expanded(
            child: SelectableText(
              currentPairingUri,
              maxLines: 3,
              style: theme.textTheme.bodySmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              ),
            ),
          ),
          IconButton(
            key: copyMeshPairingUriButtonKey,
            tooltip: EmbeddedServerConstants.copyMeshPairingUriTooltip,
            constraints: const BoxConstraints(
              minWidth: LayoutConstants.compactButtonRowHeight,
              minHeight: LayoutConstants.compactButtonRowHeight,
            ),
            icon: const Icon(
              Icons.qr_code_2_rounded,
              size: LayoutConstants.iconSizeSmall,
            ),
            onPressed: () => Clipboard.setData(
              ClipboardData(text: currentPairingUri),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildPairingInputBar() {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final Widget inputField = TextField(
          key: meshPairingUriInputKey,
          controller: meshPairingUriController,
          decoration: const InputDecoration(
            isDense: true,
            labelText: EmbeddedServerConstants.pairMeshNodeInputLabel,
            hintText: EmbeddedServerConstants.pairMeshNodeInputHint,
          ),
        );
        final Widget pairButton = FilledButton.tonalIcon(
          key: pairMeshNodeButtonKey,
          onPressed: onPairNode,
          icon: const Icon(
            Icons.link_rounded,
            size: LayoutConstants.iconSizeSmall,
          ),
          label: const Text(EmbeddedServerConstants.pairNodeButtonLabel),
        );
        if (constraints.maxWidth < LayoutConstants.quotaStackBreakpoint) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              inputField,
              const SizedBox(height: LayoutConstants.spacingSmall),
              Align(
                alignment: Alignment.centerRight,
                child: pairButton,
              ),
            ],
          );
        }
        return Row(
          children: <Widget>[
            Expanded(child: inputField),
            const SizedBox(width: LayoutConstants.spacingSmall),
            pairButton,
          ],
        );
      },
    );
  }

  Widget _buildPairedNodeTile(ThemeData theme, String nodeSummary) {
    return ListTile(
      dense: true,
      contentPadding: EdgeInsets.zero,
      leading: const Icon(Icons.phonelink_setup_rounded),
      title: Text(
        nodeSummary,
        maxLines: 2,
        overflow: TextOverflow.ellipsis,
        style: theme.textTheme.bodySmall?.copyWith(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
        ),
      ),
      trailing: IconButton(
        tooltip: EmbeddedServerConstants.unpairNodeTooltip,
        constraints: const BoxConstraints(
          minWidth: LayoutConstants.compactButtonRowHeight,
          minHeight: LayoutConstants.compactButtonRowHeight,
        ),
        icon: const Icon(
          Icons.link_off_rounded,
          size: LayoutConstants.iconSizeSmall,
        ),
        onPressed: () => onUnpairNode(nodeSummary),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return Padding(
      padding: const EdgeInsets.only(top: LayoutConstants.spacingSmall),
      child: Container(
        width: double.infinity,
        padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerLow,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              EmbeddedServerConstants.meshSectionTitle,
              style: theme.textTheme.labelMedium?.copyWith(
                fontWeight: FontWeight.bold,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingExtraSmall),
            _buildCurrentPairingUriRow(theme),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildPairingInputBar(),
            if (meshPairingError != null)
              Padding(
                padding: const EdgeInsets.only(
                  top: LayoutConstants.spacingExtraSmall,
                ),
                child: Text(
                  meshPairingError!,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.error,
                  ),
                ),
              ),
            ...pairedMeshNodes.map(
              (String nodeSummary) => _buildPairedNodeTile(theme, nodeSummary),
            ),
          ],
        ),
      ),
    );
  }
}

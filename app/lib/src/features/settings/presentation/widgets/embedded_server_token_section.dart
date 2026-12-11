import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../../core/constants/embedded_server_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';

/// Configuration inputs for TCP port, client token name, quota spec, and token generation container.
class EmbeddedServerTokenSection extends StatelessWidget {
  final TextEditingController portController;
  final TextEditingController clientNameController;
  final TextEditingController quotaSpecController;
  final VoidCallback onMintToken;
  final String? lastGeneratedTokenSpec;
  final bool isPortEnabled;

  const EmbeddedServerTokenSection({
    super.key,
    required this.portController,
    required this.clientNameController,
    required this.quotaSpecController,
    required this.onMintToken,
    this.lastGeneratedTokenSpec,
    this.isPortEnabled = true,
  });

  static const Key portFieldKey = Key(EmbeddedServerConstants.portFieldKey);
  static const Key clientNameFieldKey =
      Key(EmbeddedServerConstants.clientNameFieldKey);
  static const Key quotaSpecFieldKey =
      Key(EmbeddedServerConstants.quotaSpecFieldKey);
  static const Key mintTokenButtonKey =
      Key(EmbeddedServerConstants.mintTokenButtonKey);
  static const Key tokenSpecContainerKey =
      Key(EmbeddedServerConstants.tokenSpecContainerKey);
  static const Key copyTokenSpecButtonKey =
      Key(EmbeddedServerConstants.copyTokenSpecButtonKey);

  Widget _buildPortAndClientNameRow() {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.quotaStackBreakpoint;
        return Row(
          children: <Widget>[
            SizedBox(
              width: LayoutConstants.portFieldWidth,
              child: TextField(
                key: portFieldKey,
                controller: portController,
                enabled: isPortEnabled,
                keyboardType: TextInputType.number,
                style: const TextStyle(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: 13.0,
                ),
                decoration: const InputDecoration(
                  isDense: true,
                  labelText: EmbeddedServerConstants.tcpPortLabel,
                  contentPadding: EdgeInsets.symmetric(
                    horizontal: 10.0,
                    vertical: 10.0,
                  ),
                  prefixIcon: Icon(Icons.numbers_rounded, size: 16.0),
                  prefixIconConstraints:
                      BoxConstraints(minWidth: 30.0, minHeight: 32.0),
                ),
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: TextField(
                key: clientNameFieldKey,
                controller: clientNameController,
                style: const TextStyle(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: 13.0,
                ),
                decoration: InputDecoration(
                  isDense: true,
                  labelText: isCompact
                      ? EmbeddedServerConstants.clientTokenNameCompactLabel
                      : EmbeddedServerConstants.clientTokenNameLabel,
                  prefixIcon: const Icon(Icons.badge_outlined, size: 16.0),
                  prefixIconConstraints: const BoxConstraints(
                    minWidth: 34.0,
                    minHeight: 32.0,
                  ),
                ),
              ),
            ),
          ],
        );
      },
    );
  }

  Widget _buildQuotaAndMintRow() {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.quotaStackBreakpoint;
        final Widget quotaField = TextField(
          key: quotaSpecFieldKey,
          controller: quotaSpecController,
          style: const TextStyle(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontSize: 13.0,
          ),
          decoration: InputDecoration(
            isDense: true,
            labelText: isCompact
                ? EmbeddedServerConstants.quotaSpecCompactLabel
                : EmbeddedServerConstants.quotaSpecLabel,
            prefixIcon: const Icon(Icons.speed_rounded, size: 16.0),
            prefixIconConstraints:
                const BoxConstraints(minWidth: 34.0, minHeight: 32.0),
          ),
        );
        final Widget mintButton = FilledButton.tonalIcon(
          key: mintTokenButtonKey,
          onPressed: onMintToken,
          icon: const Icon(Icons.vpn_key_rounded, size: 16.0),
          label: const Text(EmbeddedServerConstants.mintTokenLabel),
        );
        if (isCompact) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              quotaField,
              const SizedBox(height: LayoutConstants.spacingSmall),
              SizedBox(
                width: double.infinity,
                child: mintButton,
              ),
            ],
          );
        }
        return Row(
          children: <Widget>[
            Expanded(child: quotaField),
            const SizedBox(width: LayoutConstants.spacingSmall),
            mintButton,
          ],
        );
      },
    );
  }

  Widget _buildGeneratedTokenSpecContainer(ThemeData theme) {
    return Container(
      key: tokenSpecContainerKey,
      width: double.infinity,
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        children: <Widget>[
          Expanded(
            child: SelectableText(
              lastGeneratedTokenSpec!,
              style: theme.textTheme.bodySmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              ),
            ),
          ),
          IconButton(
            key: copyTokenSpecButtonKey,
            tooltip: EmbeddedServerConstants.copyTokenSpecTooltip,
            constraints: const BoxConstraints(
              minWidth: LayoutConstants.compactButtonRowHeight,
              minHeight: LayoutConstants.compactButtonRowHeight,
            ),
            icon: const Icon(
              Icons.copy_rounded,
              size: LayoutConstants.iconSizeSmall,
            ),
            onPressed: () => Clipboard.setData(
              ClipboardData(text: lastGeneratedTokenSpec!),
            ),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        _buildPortAndClientNameRow(),
        const SizedBox(height: LayoutConstants.spacingSmall),
        _buildQuotaAndMintRow(),
        if (lastGeneratedTokenSpec != null) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          _buildGeneratedTokenSpecContainer(theme),
        ],
      ],
    );
  }
}

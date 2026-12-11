import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../../core/constants/embedded_server_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../rust/api/embedded_server.dart';
import '../../models/embedded_server_models.dart';

/// Active server endpoints and client environment export snippets panel.
class EmbeddedServerEndpointsPanel extends StatelessWidget {
  final EmbeddedServerStatusDto status;
  final List<String> advertisedUrls;
  final List<String> envSnippets;

  const EmbeddedServerEndpointsPanel({
    super.key,
    required this.status,
    required this.advertisedUrls,
    required this.envSnippets,
  });

  static const Key runningEndpointsContainerKey =
      Key(EmbeddedServerConstants.runningEndpointsContainerKey);

  static Key copyEnvSnippetKey(EmbeddedServerClientEnvKind kind) =>
      Key(EmbeddedServerConstants.copyEnvSnippetKey(kind.name));

  Widget _buildActiveEndpointsBox(
    ThemeData theme, {
    required String baseUrl,
    required String modelId,
    required String unixUri,
  }) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: SingleChildScrollView(
        scrollDirection: Axis.horizontal,
        child: SelectableText(
          'MCP Server: $baseUrl/mcp\n'
          'Anthropic: $baseUrl/v1/messages\n'
          'OpenAI: $baseUrl/v1/chat/completions\n'
          'Ollama: $baseUrl/api/chat\n'
          'Gemini: $baseUrl/v1beta/models/$modelId:streamGenerateContent\n'
          'Quotas: $baseUrl/v1/flm/quotas\n'
          'Unix Socket: $unixUri\n'
          'Advertised URLs: ${advertisedUrls.join(", ")}',
          style: theme.textTheme.bodySmall?.copyWith(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          ),
        ),
      ),
    );
  }

  Widget _buildEnvSnippetRow(
    ThemeData theme,
    MapEntry<int, String> entry,
  ) {
    final int index = entry.key;
    final String snippet = entry.value;
    final EmbeddedServerClientEnvKind? envKind =
        index < EmbeddedServerClientEnvKind.values.length
            ? EmbeddedServerClientEnvKind.values[index]
            : null;
    return Padding(
      padding: const EdgeInsets.only(bottom: LayoutConstants.spacingSmall),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          if (envKind != null) ...<Widget>[
            Text(
              envKind.label,
              style: theme.textTheme.labelSmall?.copyWith(
                fontWeight: FontWeight.w600,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingMicro),
          ],
          Container(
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
                  child: SingleChildScrollView(
                    scrollDirection: Axis.horizontal,
                    child: SelectableText(
                      snippet,
                      style: theme.textTheme.bodySmall?.copyWith(
                        fontFamily: ThemeConstants.monospaceFontFamily,
                        fontFamilyFallback:
                            ThemeConstants.monospaceFontFallback,
                      ),
                    ),
                  ),
                ),
                IconButton(
                  key: envKind != null ? copyEnvSnippetKey(envKind) : null,
                  tooltip: EmbeddedServerConstants.copyEnvSnippetTooltip,
                  constraints: const BoxConstraints(
                    minWidth: LayoutConstants.compactButtonRowHeight,
                    minHeight: LayoutConstants.compactButtonRowHeight,
                  ),
                  icon: const Icon(
                    Icons.copy_rounded,
                    size: LayoutConstants.iconSizeSmall,
                  ),
                  onPressed: () =>
                      Clipboard.setData(ClipboardData(text: snippet)),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String baseUrl =
        status.tcpBaseUrl ?? EmbeddedServerConstants.defaultLoopbackEndpoint;
    final String rawModelId = status.modelId?.trim() ?? '';
    final String modelId = rawModelId.isNotEmpty
        ? rawModelId
        : EmbeddedServerConstants.defaultModelId;
    final String unixUri =
        status.unixSocketUri ?? EmbeddedServerConstants.defaultUnixSocketUri;

    return Padding(
      padding: const EdgeInsets.only(top: LayoutConstants.spacingMedium),
      child: Container(
        key: runningEndpointsContainerKey,
        width: double.infinity,
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerLow,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              '${EmbeddedServerConstants.activeEndpointsHeadingPrefix} ($modelId)',
              style: theme.textTheme.labelMedium?.copyWith(
                fontWeight: FontWeight.bold,
                color: theme.colorScheme.primary,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildActiveEndpointsBox(
              theme,
              baseUrl: baseUrl,
              modelId: modelId,
              unixUri: unixUri,
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            Text(
              EmbeddedServerConstants.envSnippetsHeading,
              style: theme.textTheme.labelMedium?.copyWith(
                fontWeight: FontWeight.bold,
                color: theme.colorScheme.primary,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            ...envSnippets.asMap().entries.map(
                  (MapEntry<int, String> entry) =>
                      _buildEnvSnippetRow(theme, entry),
                ),
          ],
        ),
      ),
    );
  }
}

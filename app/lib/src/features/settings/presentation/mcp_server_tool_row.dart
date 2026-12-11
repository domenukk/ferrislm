import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../models/mcp_server_ui_model.dart';

/// Centralized constants for [McpServerToolRow].
abstract final class McpServerToolRowConstants {
  static const double compactToolBreakpoint = 460.0;
  static const double toolNameFontSize = 12.0;
  static const double descriptionFontSize = 11.0;
  static const double metadataFontSize = 10.0;
  static const double badgeFontSize = 9.0;
  static const double badgeHorizontalPadding = 5.0;
  static const double badgeVerticalPadding = 1.0;
  static const double badgeAlpha = 0.16;
  static const double inspectIconSize = 14.0;

  static const String rowKeyPrefix = 'mcp_server_tool_row_';
  static const String inspectKeyPrefix = 'mcp_server_tool_inspect_';
  static const String switchKeyPrefix = 'mcp_server_tool_switch_';
  static const String writeConsentLabel = 'WRITE · CONSENT';
  static const String readLabel = 'READ';
  static const String schemaLabel = 'Schema';
  static const String schemaAndTestLabel = 'Schema & Test';
  static const String paramsPrefix = 'params: ';
}

/// Single tool row within an expanded MCP server tile displaying tool metadata,
/// canonical name, read/write consent status, required parameters, and inspect/enable controls.
class McpServerToolRow extends StatelessWidget {
  final String serverId;
  final McpServerToolUiModel tool;
  final void Function(String toolName, bool enabled) onToggleTool;
  final void Function(McpServerToolUiModel tool) onInspectTool;
  final bool canTestCall;

  const McpServerToolRow({
    super.key,
    required this.serverId,
    required this.tool,
    required this.onToggleTool,
    required this.onInspectTool,
    this.canTestCall = false,
  });

  bool get _hasDistinctCanonicalName {
    final String autoCanonical = 'mcp__${serverId}__${tool.name}';
    return tool.canonicalName.isNotEmpty &&
        tool.canonicalName != tool.name &&
        tool.canonicalName != autoCanonical;
  }

  Widget _buildToolInfo(ThemeData theme) {
    final bool isDark = theme.brightness == Brightness.dark;
    final Color badgeColor = tool.isWriteCapable
        ? (isDark ? const Color(0xFFFBBF24) : const Color(0xFFD97706))
        : theme.colorScheme.onSurfaceVariant;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Wrap(
          spacing: LayoutConstants.spacingFine,
          runSpacing: LayoutConstants.spacingExtraSmall,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: <Widget>[
            Tooltip(
              message: tool.canonicalName,
              child: Text(
                tool.name,
                style: const TextStyle(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: McpServerToolRowConstants.toolNameFontSize,
                  fontWeight: FontWeight.w700,
                ),
              ),
            ),
            if (_hasDistinctCanonicalName)
              Text(
                '(${tool.canonicalName})',
                style: TextStyle(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: McpServerToolRowConstants.metadataFontSize,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            Container(
              padding: const EdgeInsets.symmetric(
                horizontal: McpServerToolRowConstants.badgeHorizontalPadding,
                vertical: McpServerToolRowConstants.badgeVerticalPadding,
              ),
              decoration: BoxDecoration(
                color: badgeColor.withValues(
                  alpha: McpServerToolRowConstants.badgeAlpha,
                ),
                borderRadius: BorderRadius.circular(LayoutConstants.radiusTiny),
              ),
              child: Text(
                tool.isWriteCapable
                    ? McpServerToolRowConstants.writeConsentLabel
                    : McpServerToolRowConstants.readLabel,
                style: TextStyle(
                  fontSize: McpServerToolRowConstants.badgeFontSize,
                  fontWeight: FontWeight.w700,
                  color: badgeColor,
                ),
              ),
            ),
            if (tool.requiredParams.isNotEmpty)
              Text(
                '${McpServerToolRowConstants.paramsPrefix}${tool.requiredParams.map((String p) => "$p*").join(", ")}',
                style: TextStyle(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: McpServerToolRowConstants.metadataFontSize,
                  color: theme.colorScheme.primary,
                ),
              ),
          ],
        ),
        const SizedBox(height: LayoutConstants.spacingMicro),
        Text(
          tool.description,
          style: theme.textTheme.bodySmall?.copyWith(
            fontSize: McpServerToolRowConstants.descriptionFontSize,
          ),
        ),
      ],
    );
  }

  Widget _buildActionControls() {
    return Wrap(
      spacing: LayoutConstants.spacingExtraSmall,
      runSpacing: LayoutConstants.spacingMicro,
      crossAxisAlignment: WrapCrossAlignment.center,
      alignment: WrapAlignment.end,
      children: <Widget>[
        OutlinedButton.icon(
          key: Key(
            '${McpServerToolRowConstants.inspectKeyPrefix}${serverId}_${tool.name}',
          ),
          style: OutlinedButton.styleFrom(
            visualDensity: VisualDensity.compact,
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingSmall,
            ),
            minimumSize: const Size(0, LayoutConstants.compactButtonRowHeight),
          ),
          icon: const Icon(
            Icons.code_rounded,
            size: McpServerToolRowConstants.inspectIconSize,
          ),
          label: Text(
            canTestCall
                ? McpServerToolRowConstants.schemaAndTestLabel
                : McpServerToolRowConstants.schemaLabel,
          ),
          onPressed: () => onInspectTool(tool),
        ),
        Switch(
          key: Key(
            '${McpServerToolRowConstants.switchKeyPrefix}${serverId}_${tool.name}',
          ),
          materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
          value: tool.enabled,
          onChanged: (bool val) => onToggleTool(tool.name, val),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return Padding(
      key: Key(
        '${McpServerToolRowConstants.rowKeyPrefix}${serverId}_${tool.name}',
      ),
      padding: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingExtraSmall,
      ),
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints toolConstraints) {
          final bool isCompactTool = toolConstraints.maxWidth <
              McpServerToolRowConstants.compactToolBreakpoint;
          final Widget toolInfo = _buildToolInfo(theme);
          final Widget actionControls = _buildActionControls();

          if (isCompactTool) {
            return Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                toolInfo,
                const SizedBox(height: LayoutConstants.spacingExtraSmall),
                Align(
                  alignment: Alignment.centerRight,
                  child: actionControls,
                ),
              ],
            );
          }

          return Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Expanded(child: toolInfo),
              const SizedBox(width: LayoutConstants.spacingFine),
              actionControls,
            ],
          );
        },
      ),
    );
  }
}

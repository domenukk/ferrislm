import 'dart:convert';

import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../models/mcp_server_ui_model.dart';

/// Centralized constants for [McpToolInspectorDialog].
abstract final class McpToolInspectorDialogConstants {
  static const double dialogWidth = 520.0;
  static const double boxRadius = 6.0;
  static const double sectionSpacing = 10.0;
  static const double codeFontSize = 11.0;
  static const double runIconSize = 16.0;
  static const int argsFieldMaxLines = 4;

  static const String jsonIndent = '  ';
  static const String dialogKeyPrefix = 'mcp_tool_inspector_dialog_';
  static const String schemaViewerKey = 'mcp_tool_schema_viewer';
  static const String testArgsFieldKey = 'mcp_tool_test_args_field';
  static const String testResultBoxKey = 'mcp_tool_test_result_box';
  static const String runTestCallBtnKey = 'mcp_tool_run_test_call_btn';

  static const String titlePrefix = 'MCP Tool: ';
  static const String schemaSectionTitle = 'Input Schema';
  static const String requiredParamsSectionTitle = 'Required Parameters';
  static const String testArgsSectionTitle = 'Test Call Arguments';
  static const String closeButtonLabel = 'Close';
  static const String runTestCallLabel = 'Run Test Call';
  static const String callErrorPrefix = 'Error: ';
}

/// Modal dialog for inspecting an MCP tool's JSON Schema and executing a live `tools/call` test.
class McpToolInspectorDialog extends StatefulWidget {
  final McpServerUiModel server;
  final McpServerToolUiModel tool;
  final Future<String> Function(
    String serverId,
    String toolName,
    String argumentsJson,
  )? onCallTool;

  const McpToolInspectorDialog({
    super.key,
    required this.server,
    required this.tool,
    this.onCallTool,
  });

  @override
  State<McpToolInspectorDialog> createState() => _McpToolInspectorDialogState();
}

class _McpToolInspectorDialogState extends State<McpToolInspectorDialog> {
  late final TextEditingController _argsController;
  String? _callResultText;

  @override
  void initState() {
    super.initState();
    final Map<String, String> sampleArgs = <String, String>{
      for (final String p in widget.tool.requiredParams) p: '<sample_$p>',
    };
    _argsController = TextEditingController(
      text: const JsonEncoder.withIndent(
        McpToolInspectorDialogConstants.jsonIndent,
      ).convert(sampleArgs),
    );
  }

  @override
  void dispose() {
    _argsController.dispose();
    super.dispose();
  }

  Future<void> _handleRunTestCall() async {
    final Future<String> Function(
      String serverId,
      String toolName,
      String argumentsJson,
    )? callTool = widget.onCallTool;
    if (callTool == null) {
      return;
    }
    final String rawArgs = _argsController.text.trim();
    try {
      final String response = await callTool(
        widget.server.id,
        widget.tool.name,
        rawArgs,
      );
      if (mounted) {
        setState(() {
          _callResultText = response;
        });
      }
    } on Object catch (err) {
      debugPrint('[McpToolInspectorDialog] onCallTool failed: $err');
      if (mounted) {
        setState(() {
          _callResultText =
              '${McpToolInspectorDialogConstants.callErrorPrefix}$err';
        });
      }
    }
  }

  Widget _buildCodeBox({
    required Key key,
    required Color backgroundColor,
    required String text,
  }) {
    return Container(
      key: key,
      width: double.infinity,
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: backgroundColor,
        borderRadius: BorderRadius.circular(
          McpToolInspectorDialogConstants.boxRadius,
        ),
      ),
      child: SelectableText(
        text,
        style: const TextStyle(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontSize: McpToolInspectorDialogConstants.codeFontSize,
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool hasLiveTestCall = widget.onCallTool != null;
    final TextStyle? sectionHeadingStyle =
        theme.textTheme.labelMedium?.copyWith(
      fontWeight: FontWeight.w700,
      color: theme.colorScheme.onSurfaceVariant,
    );
    return AlertDialog(
      key: Key(
        '${McpToolInspectorDialogConstants.dialogKeyPrefix}${widget.server.id}_${widget.tool.name}',
      ),
      title: Text(
        '${McpToolInspectorDialogConstants.titlePrefix}${widget.tool.canonicalName}',
      ),
      content: SizedBox(
        width: McpToolInspectorDialogConstants.dialogWidth,
        child: SingleChildScrollView(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Text(
                widget.tool.description,
                style: theme.textTheme.bodyMedium,
              ),
              if (widget.tool.requiredParams.isNotEmpty) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingSmall),
                Text(
                  McpToolInspectorDialogConstants.requiredParamsSectionTitle,
                  style: sectionHeadingStyle,
                ),
                const SizedBox(height: LayoutConstants.spacingExtraSmall),
                Wrap(
                  spacing: LayoutConstants.spacingExtraSmall,
                  runSpacing: LayoutConstants.spacingExtraSmall,
                  children: <Widget>[
                    for (final String param in widget.tool.requiredParams)
                      Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: LayoutConstants.spacingSmall,
                          vertical: LayoutConstants.spacingMicro,
                        ),
                        decoration: BoxDecoration(
                          color: theme.colorScheme.surfaceContainerHighest,
                          borderRadius: BorderRadius.circular(
                            LayoutConstants.radiusSmall,
                          ),
                        ),
                        child: Text(
                          param,
                          style: const TextStyle(
                            fontFamily: ThemeConstants.monospaceFontFamily,
                            fontFamilyFallback:
                                ThemeConstants.monospaceFontFallback,
                            fontSize:
                                McpToolInspectorDialogConstants.codeFontSize,
                          ),
                        ),
                      ),
                  ],
                ),
              ],
              const SizedBox(height: LayoutConstants.spacingSmall),
              Text(
                McpToolInspectorDialogConstants.schemaSectionTitle,
                style: sectionHeadingStyle,
              ),
              const SizedBox(height: LayoutConstants.spacingExtraSmall),
              _buildCodeBox(
                key: const Key(McpToolInspectorDialogConstants.schemaViewerKey),
                backgroundColor: theme.colorScheme.surfaceContainerHighest,
                text: widget.tool.inputSchemaJson,
              ),
              if (hasLiveTestCall) ...<Widget>[
                const SizedBox(
                  height: McpToolInspectorDialogConstants.sectionSpacing,
                ),
                Text(
                  McpToolInspectorDialogConstants.testArgsSectionTitle,
                  style: sectionHeadingStyle,
                ),
                const SizedBox(height: LayoutConstants.spacingExtraSmall),
                TextField(
                  key: const Key(
                    McpToolInspectorDialogConstants.testArgsFieldKey,
                  ),
                  controller: _argsController,
                  maxLines: McpToolInspectorDialogConstants.argsFieldMaxLines,
                  style: const TextStyle(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: McpToolInspectorDialogConstants.codeFontSize,
                  ),
                  decoration: const InputDecoration(
                    isDense: true,
                  ),
                ),
                if (_callResultText != null) ...<Widget>[
                  const SizedBox(height: LayoutConstants.spacingSmall),
                  _buildCodeBox(
                    key: const Key(
                      McpToolInspectorDialogConstants.testResultBoxKey,
                    ),
                    backgroundColor: theme.colorScheme.surfaceContainerLow,
                    text: _callResultText!,
                  ),
                ],
              ],
            ],
          ),
        ),
      ),
      actions: <Widget>[
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(McpToolInspectorDialogConstants.closeButtonLabel),
        ),
        if (hasLiveTestCall)
          FilledButton.icon(
            key: const Key(McpToolInspectorDialogConstants.runTestCallBtnKey),
            icon: const Icon(
              Icons.play_arrow_rounded,
              size: McpToolInspectorDialogConstants.runIconSize,
            ),
            label: const Text(McpToolInspectorDialogConstants.runTestCallLabel),
            onPressed: _handleRunTestCall,
          ),
      ],
    );
  }
}

/// Shows a modal dialog to inspect an MCP tool's JSON Schema and execute a live `tools/call` test.
Future<void> showMcpToolInspectorDialog(
  BuildContext context, {
  required McpServerUiModel server,
  required McpServerToolUiModel tool,
  Future<String> Function(
    String serverId,
    String toolName,
    String argumentsJson,
  )? onCallTool,
}) async {
  await ModalGate.show<void>(
    context: context,
    builder: (BuildContext ctx) => McpToolInspectorDialog(
      server: server,
      tool: tool,
      onCallTool: onCallTool,
    ),
  );
}

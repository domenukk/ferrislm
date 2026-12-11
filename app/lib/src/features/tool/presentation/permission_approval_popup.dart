import 'dart:convert';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../models/approval_grant_scope.dart';
import '../models/tool_approval_request.dart';

/// Modal dialog and card presenting granular permission approval options for external files and shell commands.
class PermissionApprovalPopup extends StatelessWidget {
  final ToolApprovalRequest request;
  final ValueChanged<ApprovalGrantScope> onScopeSelected;
  final bool showHeaderAndPayload;

  const PermissionApprovalPopup({
    super.key,
    required this.request,
    required this.onScopeSelected,
    this.showHeaderAndPayload = true,
  });

  /// Shows the granular approval popup as a modal dialog.
  static Future<ApprovalGrantScope?> show(
    BuildContext context,
    ToolApprovalRequest request,
  ) {
    return ModalGate.show<ApprovalGrantScope>(
      context: context,
      barrierDismissible: false,
      builder: (dialogCtx) {
        final bool isCompact = MediaQuery.sizeOf(dialogCtx).width <
            LayoutConstants.phoneBreakpoint;
        return Dialog(
          insetPadding: isCompact
              ? const EdgeInsets.symmetric(horizontal: 16.0, vertical: 24.0)
              : const EdgeInsets.symmetric(horizontal: 40.0, vertical: 24.0),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
          ),
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 520),
            child: SingleChildScrollView(
              padding: EdgeInsets.all(
                isCompact
                    ? LayoutConstants.spacingMedium
                    : LayoutConstants.spacingLarge,
              ),
              child: PermissionApprovalPopup(
                request: request,
                onScopeSelected: (scope) => Navigator.of(dialogCtx).pop(scope),
              ),
            ),
          ),
        );
      },
    );
  }

  bool get _isShellTool {
    final lower = request.toolName.toLowerCase();
    return lower.contains('shell') ||
        lower.contains('command') ||
        lower.contains('exec') ||
        lower.contains('script') ||
        lower.contains('python') ||
        lower == 'bash' ||
        lower == 'sh' ||
        lower == 'terminal';
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        if (showHeaderAndPayload) ...<Widget>[
          _buildHeader(theme),
          const SizedBox(height: LayoutConstants.spacingMedium),
          _buildPayloadDetails(theme),
          const SizedBox(height: LayoutConstants.spacingMedium),
        ],
        _buildGrantScopes(theme),
      ],
    );
  }

  Widget _buildHeader(ThemeData theme) {
    return Row(
      children: <Widget>[
        Container(
          padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
          decoration: BoxDecoration(
            color: theme.colorScheme.errorContainer,
            shape: BoxShape.circle,
          ),
          child: Icon(
            _isShellTool ? Icons.terminal_rounded : Icons.folder_open_rounded,
            size: LayoutConstants.iconSizeMedium,
            color: theme.colorScheme.error,
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingMedium),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Text(
                _isShellTool
                    ? 'Shell Command Execution Request'
                    : 'External File Access Request',
                style: theme.textTheme.titleMedium?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),
              Text(
                'Tool: ${request.toolName} · Turn: ${request.provenanceTurnId}',
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _buildPayloadDetails(ThemeData theme) {
    final String primaryPayload = _extractCommandOrPath(request.formattedArgs);
    final String? cwd = _extractCwd(request.formattedArgs);
    return Container(
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.4),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(
            _isShellTool ? 'Command payload:' : 'Target resource / Arguments:',
            style: theme.textTheme.labelSmall?.copyWith(
              fontWeight: FontWeight.bold,
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingTiny),
          SelectableText(
            primaryPayload.isNotEmpty ? primaryPayload : request.toolName,
            style: theme.textTheme.bodySmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontWeight: FontWeight.w600,
            ),
          ),
          if (cwd != null && cwd.isNotEmpty) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              'cwd: $cwd',
              style: theme.textTheme.labelSmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildGrantScopes(ThemeData theme) {
    if (_isShellTool) {
      return _buildShellScopes(theme);
    }
    return _buildFilesystemScopes(theme);
  }

  Widget _buildFilesystemScopes(ThemeData theme) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        Text(
          'Allowlist & Permission Scope:',
          style: theme.textTheme.labelMedium?.copyWith(
            fontWeight: FontWeight.bold,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        Wrap(
          spacing: LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingSmall,
          children: <Widget>[
            FilledButton(
              onPressed: () => onScopeSelected(ApprovalGrantScope.allowOnce),
              child: const Text(StringConstants.allowOnce),
            ),
            FilledButton.tonal(
              onPressed: () =>
                  onScopeSelected(ApprovalGrantScope.allowForSession),
              child: const Text(StringConstants.allowForSession),
            ),
            FilledButton.tonal(
              onPressed: () =>
                  onScopeSelected(ApprovalGrantScope.allowFileAlways),
              child: const Text(StringConstants.alwaysAllowFile),
            ),
            FilledButton.tonal(
              onPressed: () =>
                  onScopeSelected(ApprovalGrantScope.allowFolderAlways),
              child: const Text(StringConstants.alwaysAllowFolder),
            ),
          ],
        ),
        const Divider(height: 20),
        Wrap(
          alignment: WrapAlignment.start,
          spacing: LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingSmall,
          children: <Widget>[
            TextButton(
              onPressed: () => onScopeSelected(ApprovalGrantScope.denyOnce),
              child: const Text(StringConstants.denyOnce),
            ),
            TextButton(
              style: TextButton.styleFrom(
                foregroundColor: theme.colorScheme.error,
                backgroundColor: theme.colorScheme.errorContainer.withValues(
                  alpha: 0.35,
                ),
              ),
              onPressed: () =>
                  onScopeSelected(ApprovalGrantScope.neverAllowPath),
              child: const Text(StringConstants.neverAllowPath),
            ),
            FilledButton.icon(
              key: const Key('permission_popup_stop_python_script_btn'),
              style: FilledButton.styleFrom(
                backgroundColor: theme.colorScheme.error,
                foregroundColor: theme.colorScheme.onError,
              ),
              onPressed: () => onScopeSelected(ApprovalGrantScope.abortScript),
              icon: const Icon(Icons.stop_circle_outlined, size: 16),
              label: Text(request.toolName.contains('python')
                  ? StringConstants.stopPythonScript
                  : 'Deny & Stop Turn'),
            ),
          ],
        ),
      ],
    );
  }

  Widget _buildShellScopes(ThemeData theme) {
    final prefix = _deriveCommandPrefix(request.formattedArgs);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        Text(
          'Shell Execution Scope:',
          style: theme.textTheme.labelMedium?.copyWith(
            fontWeight: FontWeight.bold,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        Wrap(
          spacing: LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingSmall,
          children: <Widget>[
            FilledButton(
              onPressed: () =>
                  onScopeSelected(ApprovalGrantScope.runCommandOnce),
              child: const Text(StringConstants.runOnce),
            ),
            FilledButton.tonal(
              onPressed: () =>
                  onScopeSelected(ApprovalGrantScope.allowCommandForSession),
              child: const Text(StringConstants.allowForSession),
            ),
            FilledButton.tonal(
              onPressed: () =>
                  onScopeSelected(ApprovalGrantScope.allowExactCommandAlways),
              child: const Text(StringConstants.alwaysAllowExact),
            ),
            FilledButton.tonal(
              onPressed: () =>
                  onScopeSelected(ApprovalGrantScope.allowCommandPrefixAlways),
              child: Text(
                '${StringConstants.alwaysAllowPrefix} ("$prefix*")',
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
              ),
            ),
          ],
        ),
        const Divider(height: 20),
        Wrap(
          alignment: WrapAlignment.start,
          spacing: LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingSmall,
          children: <Widget>[
            TextButton(
              onPressed: () => onScopeSelected(ApprovalGrantScope.denyOnce),
              child: const Text(StringConstants.denyOnce),
            ),
            TextButton(
              style: TextButton.styleFrom(
                foregroundColor: theme.colorScheme.error,
                backgroundColor: theme.colorScheme.errorContainer.withValues(
                  alpha: 0.35,
                ),
              ),
              onPressed: () =>
                  onScopeSelected(ApprovalGrantScope.neverAllowCommand),
              child: const Text(StringConstants.neverAllowDenylist),
            ),
            FilledButton.icon(
              key: const Key('permission_popup_stop_python_script_shell_btn'),
              style: FilledButton.styleFrom(
                backgroundColor: theme.colorScheme.error,
                foregroundColor: theme.colorScheme.onError,
              ),
              onPressed: () => onScopeSelected(ApprovalGrantScope.abortScript),
              icon: const Icon(Icons.stop_circle_outlined, size: 16),
              label: Text(request.toolName.contains('python')
                  ? StringConstants.stopPythonScript
                  : 'Deny & Stop Turn'),
            ),
          ],
        ),
      ],
    );
  }

  static const int _maxCommandPrefixDisplayChars = 24;

  String _deriveCommandPrefix(String args) {
    final extracted = _extractCommandOrPath(args).trim();
    if (extracted.isEmpty) return 'command ';
    final firstWord = extracted.split(RegExp(r'\s+')).first;
    final capped = firstWord.length > _maxCommandPrefixDisplayChars
        ? '${firstWord.substring(0, _maxCommandPrefixDisplayChars)}…'
        : firstWord;
    return '$capped ';
  }

  String _extractCommandOrPath(String args) {
    final trimmed = args.trim();
    if (!trimmed.startsWith('{')) return trimmed;
    try {
      final Object? decoded = jsonDecode(trimmed);
      if (decoded is Map<String, Object?>) {
        for (final String key in const <String>[
          'command',
          'cmd',
          'script',
          'path',
          'file_path',
          'target_file',
        ]) {
          final Object? val = decoded[key];
          if (val is String && val.trim().isNotEmpty) {
            return val.trim();
          }
        }
      }
    } on FormatException catch (error, stackTrace) {
      debugPrint(
        '[PermissionApprovalPopup] Non-JSON or malformed formattedArgs ($error)\n$stackTrace',
      );
    }
    return trimmed;
  }

  String? _extractCwd(String args) {
    final trimmed = args.trim();
    if (!trimmed.startsWith('{')) return null;
    try {
      final Object? decoded = jsonDecode(trimmed);
      if (decoded is Map<String, Object?>) {
        final Object? val = decoded['cwd'] ?? decoded['working_directory'];
        if (val is String && val.trim().isNotEmpty) {
          return val.trim();
        }
      }
    } on FormatException catch (error, stackTrace) {
      debugPrint(
        '[PermissionApprovalPopup] Failed to decode cwd from formattedArgs ($error)\n$stackTrace',
      );
    }
    return null;
  }
}

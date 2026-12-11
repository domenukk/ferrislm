import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show HapticFeedback;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/markdown/flm_inline_code_span_chip.dart';
import '../../../rust/api/mirror/models.dart';
import '../../chat/providers/chat_provider.dart';
import '../../device/native_action_preview_card.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../project/models/project_workspace.dart';
import '../../project/presentation/workspace_browser.dart';
import '../../project/providers/project_provider.dart';
import '../models/approval_grant_scope.dart';
import '../models/tool_approval_request.dart';
import '../models/tool_payload_preview.dart';
import 'command_approval_card.dart';
import 'config_approval_card.dart';
import 'permission_approval_popup.dart';
import 'tool_payload_field_table.dart';

/// Interactive approval bar allowing users to grant or deny tool execution permissions (`L18.10`, `L107.C.1`).
///
/// Clicking `Granular Scopes` expands an inline collapsible drawer inside the bar/deck
/// without pushing any modal `showDialog` route.
class ApprovalBar extends ConsumerStatefulWidget {
  final ToolApprovalRequest request;
  final ValueChanged<ApprovalDecision> onDecision;
  final int similarCount;
  final VoidCallback? onApproveAllSimilar;
  final bool embeddedInDeck;

  /// Key of the payload table describing what a grant would authorize.
  static const Key payloadPreviewKey = Key('approval_payload_preview');

  const ApprovalBar({
    super.key,
    required this.request,
    required this.onDecision,
    this.similarCount = 1,
    this.onApproveAllSimilar,
    this.embeddedInDeck = false,
  });

  @override
  ConsumerState<ApprovalBar> createState() => _ApprovalBarState();
}

class _ApprovalBarState extends ConsumerState<ApprovalBar> {
  bool _isGranularScopesExpanded = false;

  static bool _isCommandTool(String toolName) {
    final String lower = toolName.trim().toLowerCase();
    return lower == 'shell' ||
        lower == 'shell_exec' ||
        lower == 'bash' ||
        lower == 'run_command' ||
        lower == 'terminal_exec' ||
        lower == 'execute_command';
  }

  static bool _isNativeActionTool(String toolName) {
    final String lower = toolName.trim().toLowerCase();
    return lower == 'calendar_create' ||
        lower == 'create_calendar_event' ||
        lower == 'contacts_create' ||
        lower == 'external_intent' ||
        lower == 'launch_external_intent' ||
        lower == 'android_intent' ||
        lower == 'device_schedule_notification' ||
        lower == 'send_os_notification' ||
        lower == 'set_clipboard';
  }

  static const String _jsonObjectPrefix = '\x7B';

  static Map<String, Object?> _tryDecodeArgsMap(String rawArgs) {
    final String trimmed = rawArgs.trim();
    if (!trimmed.startsWith(_jsonObjectPrefix)) {
      return const <String, Object?>{};
    }
    try {
      final Object? decoded = jsonDecode(trimmed);
      if (decoded is Map<String, Object?>) {
        return decoded;
      }
      if (decoded is Map) {
        return decoded.map(
          (Object? k, Object? v) => MapEntry<String, Object?>(k.toString(), v),
        );
      }
    } on FormatException catch (err) {
      debugPrint('[ApprovalBar] Non-JSON formattedArgs preview: $err');
    }
    return const <String, Object?>{};
  }

  static (String, String?) _extractCommandAndCwd(String rawArgs) {
    final Map<String, Object?> map = _tryDecodeArgsMap(rawArgs);
    final Object? cmdVal = map['command'] ?? map['cmd'];
    final Object? cwdVal = map['cwd'] ?? map['working_directory'];
    final String command = cmdVal is String && cmdVal.trim().isNotEmpty
        ? cmdVal.trim()
        : rawArgs.trim();
    final String? cwd =
        cwdVal is String && cwdVal.trim().isNotEmpty ? cwdVal.trim() : null;
    return (command, cwd);
  }

  static NativeActionDraftPayload _extractNativeActionPayload(
    String toolName,
    String rawArgs,
  ) {
    final String lower = toolName.trim().toLowerCase();
    final Map<String, Object?> map = _tryDecodeArgsMap(rawArgs);
    String readStr(List<String> keys) {
      for (final String k in keys) {
        final Object? v = map[k];
        if (v is String && v.trim().isNotEmpty) {
          return v.trim();
        }
        if (v is List) {
          final String joined = v
              .map((Object? item) => item?.toString().trim() ?? '')
              .where((String s) => s.isNotEmpty)
              .join(', ');
          if (joined.isNotEmpty) {
            return joined;
          }
        }
      }
      return '';
    }

    if (lower == 'calendar_create' || lower == 'create_calendar_event') {
      return NativeActionDraftPayload(
        actionType: NativeActionType.calendarCreate,
        title: readStr(const <String>['title', 'summary', 'name']),
        location: readStr(const <String>['location', 'place']),
        startTimeIso: readStr(const <String>[
          'start_time_iso',
          'start_iso',
          'start_time',
          'startTimeIso',
          'start',
        ]),
        endTimeIso: readStr(const <String>[
          'end_time_iso',
          'end_iso',
          'end_time',
          'endTimeIso',
          'end',
        ]),
        attendees: readStr(const <String>['attendees', 'guests']),
      );
    }
    String body = readStr(
      const <String>['body', 'text', 'message', 'content', 'note', 'notes'],
    );
    if (body.isEmpty && map['extras'] is Map) {
      body = jsonEncode(map['extras']);
    }
    return NativeActionDraftPayload(
      actionType: NativeActionType.appIntent,
      intentUri: readStr(
        const <String>[
          'target_uri',
          'data_uri',
          'intent_uri',
          'uri',
          'url',
          'action',
        ],
      ),
      recipient: readStr(
        const <String>[
          'recipient',
          'to',
          'package_name',
          'display_name',
          'channel',
        ],
      ),
      subject: readStr(const <String>['subject', 'title', 'action']),
      body: body,
    );
  }

  @override
  void didUpdateWidget(covariant ApprovalBar oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.request.id != widget.request.id) {
      _isGranularScopesExpanded = false;
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final request = widget.request;
    final List<Widget> previewWidgets = _buildPayloadPreviewSection(request);
    final bool hasPreviewArea =
        previewWidgets.isNotEmpty || _isGranularScopesExpanded;

    final Widget content = Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        _buildApprovalHeader(theme, request),
        if (hasPreviewArea) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          Flexible(
            child: ConstrainedBox(
              constraints: const BoxConstraints(
                maxHeight: _approvalPreviewMaxHeight,
              ),
              child: Container(
                padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
                decoration: BoxDecoration(
                  color: theme.colorScheme.surface.withValues(alpha: 0.55),
                  borderRadius:
                      BorderRadius.circular(LayoutConstants.radiusSmall),
                ),
                child: ClipRRect(
                  borderRadius:
                      BorderRadius.circular(LayoutConstants.radiusSmall),
                  child: SingleChildScrollView(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      mainAxisSize: MainAxisSize.min,
                      children: <Widget>[
                        if (_isGranularScopesExpanded) ...<Widget>[
                          Container(
                            key: const Key(ComposerAndCardActionConstants
                                .approvalBarGranularDrawerKey),
                            padding: const EdgeInsets.all(
                              LayoutConstants.spacingSmall,
                            ),
                            decoration: BoxDecoration(
                              color: theme.colorScheme.surfaceContainerHighest
                                  .withValues(
                                alpha: ThemeConstants.granularDrawerBgAlpha,
                              ),
                              borderRadius: BorderRadius.circular(
                                LayoutConstants.radiusSmall,
                              ),
                            ),
                            child: PermissionApprovalPopup(
                              request: request,
                              showHeaderAndPayload: false,
                              onScopeSelected: (scope) {
                                setState(
                                  () => _isGranularScopesExpanded = false,
                                );
                                _handleScopeSelected(scope);
                              },
                            ),
                          ),
                          if (previewWidgets.isNotEmpty)
                            const SizedBox(
                                height: LayoutConstants.spacingSmall),
                        ],
                        ...previewWidgets,
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        ],
        const SizedBox(height: LayoutConstants.spacingSmall),
        _buildActionButtons(context),
      ],
    );

    if (widget.embeddedInDeck) {
      return KeyedSubtree(
        key: widget.key ??
            const Key(ComposerAndCardActionConstants.approvalBarKey),
        child: content,
      );
    }

    return Semantics(
      container: true,
      liveRegion: true,
      child: Container(
        key: widget.key ??
            const Key(ComposerAndCardActionConstants.approvalBarKey),
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingSmall,
        ),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerLow,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        ),
        child: content,
      ),
    );
  }

  static const double _approvalPreviewMaxHeight = 200.0;
  static const double _singleRowActionsBreakpoint = 360.0;
  static const double _compactActionVerticalPad = 6.0;
  static const double _compactActionHorizontalPad = 10.0;
  static const double _compactButtonMinHeight = 32.0;
  static const double _rulesIconButtonSize = 30.0;
  static const String _approvalRulesTooltip =
      'Approval rules (always allow file/folder, never allow, or stop turn)';
  static const String _approvalFolderPillKeyPrefix =
      'approval_bar_folder_pill_';
  static const String _approvalFilePillKeyPrefix = 'approval_bar_file_pill_';
  static final RegExp _rawUuidPattern = RegExp(
    r'^(?:turn[_-])?[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$',
  );

  static String _conciseApprovalActionTitle(
    String toolName, {
    required bool hasTargetChip,
  }) {
    final String lower = toolName.trim().toLowerCase();
    final String? verb = switch (lower) {
      'file_write' || 'write_file' => 'Write',
      'file_edit' || 'edit_file' || 'apply_patch' => 'Edit',
      'file_read' || 'read_file' => 'Read',
      'file_delete' || 'delete_file' => 'Delete',
      'shell' ||
      'shell_exec' ||
      'bash' ||
      'run_command' ||
      'terminal_exec' ||
      'execute_command' =>
        'Run',
      'python' => 'Python',
      'web_fetch' => 'Fetch',
      'webview_inspect' => 'Serve',
      _ => null,
    };
    if (verb != null) {
      return verb;
    }
    return hasTargetChip ? toolName.trim() : 'Approve ${toolName.trim()}';
  }

  String? _namedProvenanceLabel(ToolApprovalRequest request) {
    final String raw = request.provenanceTurnId.trim();
    if (raw.isEmpty ||
        raw.toLowerCase() == 'current turn' ||
        _rawUuidPattern.hasMatch(raw)) {
      return null;
    }
    return '${StringConstants.provenanceLabel} $raw';
  }

  static String? _extractPrimaryTargetBadge(String rawArgs) {
    final Map<String, Object?> map = _tryDecodeArgsMap(rawArgs);
    for (final String key in const <String>[
      'path',
      'file_path',
      'target_file',
      'url',
      'uri',
    ]) {
      final Object? v = map[key];
      if (v is String && v.trim().isNotEmpty) {
        return v.trim();
      }
    }
    return null;
  }

  List<Widget> _buildTargetChips(
    BuildContext context,
    ThemeData theme,
    String targetBadge,
  ) {
    final (Color pillBg, Color pillFg) =
        FlmInlineCodeSpanChip.resolveUnifiedFilePillColors(theme);
    final bool isExternalUrl = targetBadge.startsWith('http://') ||
        targetBadge.startsWith('https://') ||
        targetBadge.contains('://');
    if (isExternalUrl) {
      return <Widget>[
        Flexible(
          child: FlmInlineCodeSpanChip.buildUnifiedPathPillBody(
            label: targetBadge,
            backgroundColor: pillBg,
            foregroundColor: pillFg,
            glyph: OnboardingSvgGlyph.globe,
            fallbackIcon: Icons.language_rounded,
          ),
        ),
      ];
    }

    final String cleanPath =
        FlmInlineCodeSpanChip.extractCleanFilePath(targetBadge);
    final List<String> segments = cleanPath
        .split(RegExp(r'[/\\]'))
        .where((String s) => s.isNotEmpty && s != '.')
        .toList(growable: false);
    if (segments.isEmpty) {
      return const <Widget>[];
    }
    final String normalizedPath = segments.join('/');
    final String fileName = segments.last;
    final String? parentDir = segments.length > 1
        ? segments.sublist(0, segments.length - 1).join('/')
        : null;
    final bool isScript = FlmInlineCodeSpanChip.scriptFileExtensions.any(
      normalizedPath.toLowerCase().endsWith,
    );

    return <Widget>[
      if (parentDir != null) ...<Widget>[
        Flexible(
          child: Tooltip(
            message: '$parentDir/ — Open folder in sidebar',
            child: Material(
              color: Colors.transparent,
              child: InkWell(
                key: Key('$_approvalFolderPillKeyPrefix$parentDir'),
                borderRadius: BorderRadius.circular(
                  FlmInlineCodeSpanChip.inkWellBorderRadius,
                ),
                onTap: () =>
                    openWorkspaceDirectoryInWorkbench(context, parentDir),
                child: FlmInlineCodeSpanChip.buildUnifiedPathPillBody(
                  label: '$parentDir/',
                  backgroundColor: pillBg,
                  foregroundColor: pillFg,
                  glyph: OnboardingSvgGlyph.localFolder,
                  fallbackIcon: Icons.folder_outlined,
                ),
              ),
            ),
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingTiny),
      ],
      Flexible(
        flex: 2,
        child: Tooltip(
          message: '$normalizedPath — Open in sidebar',
          child: Material(
            color: Colors.transparent,
            child: InkWell(
              key: Key('$_approvalFilePillKeyPrefix$normalizedPath'),
              borderRadius: BorderRadius.circular(
                FlmInlineCodeSpanChip.inkWellBorderRadius,
              ),
              onTap: () {
                final ProjectState projectState = ref.read(projectProvider);
                final ProjectFileItem? existingFile =
                    WorkspaceFileResolver.resolve(
                  projectState: projectState,
                  notifier: ref.read(projectProvider.notifier),
                  selectedPath: normalizedPath,
                );
                if (existingFile == null && parentDir != null) {
                  final bool folderExists = projectState.currentFiles.any(
                    (ProjectFileItem f) =>
                        f.isDirectory &&
                        WorkspaceFileResolver.normalizeRelativePath(f.path) ==
                            parentDir,
                  );
                  if (folderExists) {
                    openWorkspaceDirectoryInWorkbench(context, parentDir);
                    return;
                  }
                }
                openWorkspaceFileInWorkbench(context, normalizedPath);
              },
              child: FlmInlineCodeSpanChip.buildUnifiedPathPillBody(
                label: fileName,
                backgroundColor: pillBg,
                foregroundColor: pillFg,
                glyph: isScript
                    ? OnboardingSvgGlyph.terminal
                    : OnboardingSvgGlyph.fileNote,
                fallbackIcon: isScript
                    ? Icons.terminal_rounded
                    : Icons.insert_drive_file_outlined,
              ),
            ),
          ),
        ),
      ),
    ];
  }

  Widget _buildApprovalHeader(ThemeData theme, ToolApprovalRequest request) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isNarrow =
            constraints.maxWidth < LayoutConstants.approvalNarrowBreakpoint;
        final String? targetBadge =
            _extractPrimaryTargetBadge(request.formattedArgs);
        final String titleText = _conciseApprovalActionTitle(
          request.toolName,
          hasTargetChip: targetBadge != null,
        );
        final String? provenanceText = _namedProvenanceLabel(request);
        final Widget titleWidget = Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(
              Icons.shield_outlined,
              size: LayoutConstants.iconSizeSmall,
              color: ThemeConstants.decisionAccentFor(theme.brightness),
            ),
            const SizedBox(width: LayoutConstants.spacingTiny),
            if (targetBadge != null)
              Text(
                titleText,
                maxLines: 1,
                softWrap: false,
                style: theme.textTheme.labelMedium?.copyWith(
                  fontWeight: FontWeight.w700,
                  color: theme.colorScheme.onSurface,
                ),
              )
            else
              Flexible(
                child: Text(
                  titleText,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.w700,
                    color: theme.colorScheme.onSurface,
                  ),
                ),
              ),
            if (targetBadge != null) ...<Widget>[
              const SizedBox(width: LayoutConstants.spacingSmall),
              ..._buildTargetChips(context, theme, targetBadge),
            ],
          ],
        );
        if (provenanceText == null) {
          return titleWidget;
        }
        final Widget provenanceWidget = Tooltip(
          message: provenanceText,
          child: Text(
            provenanceText,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        );
        if (isNarrow) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              titleWidget,
              const SizedBox(height: LayoutConstants.spacingMicro),
              provenanceWidget,
            ],
          );
        }
        return Row(
          children: <Widget>[
            Expanded(child: titleWidget),
            const SizedBox(width: LayoutConstants.spacingSmall),
            provenanceWidget,
          ],
        );
      },
    );
  }

  List<Widget> _buildPayloadPreviewSection(ToolApprovalRequest request) {
    if (request.configPreview != null) {
      return <Widget>[
        const SizedBox(height: LayoutConstants.spacingTiny),
        ConfigApprovalCard(preview: request.configPreview!),
      ];
    }
    if (_isNativeActionTool(request.toolName)) {
      return <Widget>[
        const SizedBox(height: LayoutConstants.spacingTiny),
        // Read-only preview: ApprovalBar's Deny / Allow buttons below control the
        // tool decision until argument-patching approval replies are wired.
        FocusScope(
          canRequestFocus: false,
          descendantsAreFocusable: false,
          child: AbsorbPointer(
            child: NativeActionPreviewCard(
              key: ApprovalBar.payloadPreviewKey,
              initialPayload: _extractNativeActionPayload(
                request.toolName,
                request.formattedArgs,
              ),
              onConfirm: (_) => widget.onDecision(ApprovalDecision.allowOnce),
              onCancel: () => widget.onDecision(ApprovalDecision.deny),
            ),
          ),
        ),
      ];
    }
    if (_isCommandTool(request.toolName) && request.formattedArgs.isNotEmpty) {
      final (String cmd, String? cwd) =
          _extractCommandAndCwd(request.formattedArgs);
      return <Widget>[
        CommandApprovalCard(
          key: ApprovalBar.payloadPreviewKey,
          command: cmd,
          workingDirectory: cwd,
          payloadPreview: ToolPayloadPreview.fromRaw(request.formattedArgs),
          showActions: false,
          embedded: true,
          onDecision: (CommandApprovalDecision decision) {
            switch (decision) {
              case CommandApprovalDecision.allowOnce:
                widget.onDecision(ApprovalDecision.allowOnce);
              case CommandApprovalDecision.allowSession:
                widget.onDecision(ApprovalDecision.allowConversation);
              case CommandApprovalDecision.deny:
                widget.onDecision(ApprovalDecision.deny);
            }
          },
        ),
      ];
    }
    if (request.formattedArgs.isNotEmpty) {
      ToolPayloadPreview preview =
          ToolPayloadPreview.fromRaw(request.formattedArgs);
      if (widget.embeddedInDeck &&
          preview is ToolPayloadFields &&
          _extractPrimaryTargetBadge(request.formattedArgs) != null) {
        final List<ToolPayloadField> remaining = preview.fields
            .where((ToolPayloadField f) => f.label != 'Path')
            .toList(growable: false);
        if (remaining.isNotEmpty) {
          preview = ToolPayloadFields(remaining);
        }
      }
      return <Widget>[
        ToolPayloadFieldTable(
          key: ApprovalBar.payloadPreviewKey,
          preview: preview,
        ),
      ];
    }
    return const <Widget>[];
  }

  Widget _buildActionButtons(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isTouchPlatform = theme.platform == TargetPlatform.iOS ||
        theme.platform == TargetPlatform.android;
    final bool isCompactViewport =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    final bool useTouchTargets = isTouchPlatform || isCompactViewport;
    final MaterialTapTargetSize tapTargetSize = useTouchTargets
        ? MaterialTapTargetSize.padded
        : MaterialTapTargetSize.shrinkWrap;
    final Size minBtnSize = Size(
      0.0,
      useTouchTargets ? 40.0 : _compactButtonMinHeight,
    );
    const EdgeInsets buttonPad = EdgeInsets.symmetric(
      horizontal: _compactActionHorizontalPad,
      vertical: _compactActionVerticalPad,
    );
    void dispatchDecision(ApprovalDecision decision) {
      if (isTouchPlatform) {
        HapticFeedback.mediumImpact();
      }
      widget.onDecision(decision);
    }

    final Widget denyBtn = TextButton(
      key: const Key(ComposerAndCardActionConstants.approvalBarDenyKey),
      onPressed: () => dispatchDecision(ApprovalDecision.deny),
      style: TextButton.styleFrom(
        visualDensity: VisualDensity.compact,
        tapTargetSize: tapTargetSize,
        padding: buttonPad,
        minimumSize: minBtnSize,
        foregroundColor: theme.colorScheme.error,
      ),
      child: const Text(StringConstants.deny),
    );
    final Widget allowOnceBtn = FilledButton.tonal(
      key: const Key(ComposerAndCardActionConstants.approvalBarAllowOnceKey),
      style: FilledButton.styleFrom(
        visualDensity: VisualDensity.compact,
        tapTargetSize: tapTargetSize,
        padding: buttonPad,
        minimumSize: minBtnSize,
      ),
      onPressed: () => dispatchDecision(ApprovalDecision.allowOnce),
      child: const Text(StringConstants.allowOnce),
    );
    final Widget allowChatBtn = FilledButton(
      key: const Key(ComposerAndCardActionConstants.approvalBarAllowSessionKey),
      style: FilledButton.styleFrom(
        visualDensity: VisualDensity.compact,
        tapTargetSize: tapTargetSize,
        padding: buttonPad,
        minimumSize: minBtnSize,
      ),
      onPressed: () => dispatchDecision(ApprovalDecision.allowConversation),
      child: const Text(StringConstants.allowConversation),
    );
    final Widget? approveSimilarBtn = (widget.similarCount > 1 &&
            widget.onApproveAllSimilar != null)
        ? FilledButton.tonalIcon(
            key: const Key(
              ComposerAndCardActionConstants.approvalBarApproveAllSimilarKey,
            ),
            style: FilledButton.styleFrom(
              visualDensity: VisualDensity.compact,
              tapTargetSize: tapTargetSize,
              padding: buttonPad,
              minimumSize: minBtnSize,
            ),
            icon: const Icon(
              Icons.done_all_rounded,
              size: LayoutConstants.iconSizeMini,
            ),
            label: Text('Approve All (${widget.similarCount})'),
            onPressed: () {
              if (isTouchPlatform) {
                HapticFeedback.mediumImpact();
              }
              widget.onApproveAllSimilar?.call();
            },
          )
        : null;

    final double rulesSize = useTouchTargets ? 40.0 : _rulesIconButtonSize;
    final Widget rulesToggleBtn = IconButton(
      key: const Key(
        ComposerAndCardActionConstants.approvalBarToggleGranularScopesKey,
      ),
      tooltip: _approvalRulesTooltip,
      padding: EdgeInsets.zero,
      constraints: BoxConstraints.tightFor(
        width: rulesSize,
        height: rulesSize,
      ),
      style: IconButton.styleFrom(
        tapTargetSize: tapTargetSize,
        visualDensity: VisualDensity.compact,
        backgroundColor: _isGranularScopesExpanded
            ? theme.colorScheme.primary.withValues(alpha: 0.14)
            : Colors.transparent,
      ),
      icon: Icon(
        _isGranularScopesExpanded
            ? Icons.expand_less_rounded
            : Icons.tune_rounded,
        size: LayoutConstants.iconSizeSmall,
        color: _isGranularScopesExpanded
            ? theme.colorScheme.primary
            : theme.colorScheme.onSurfaceVariant,
      ),
      onPressed: () {
        setState(() {
          _isGranularScopesExpanded = !_isGranularScopesExpanded;
        });
      },
    );

    final double textScale =
        MediaQuery.textScalerOf(context).scale(14.0) / 14.0;
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        if (constraints.maxWidth >= _singleRowActionsBreakpoint &&
            approveSimilarBtn == null &&
            textScale <= 1.25) {
          return Row(
            children: <Widget>[
              denyBtn,
              const SizedBox(width: LayoutConstants.spacingMicro),
              rulesToggleBtn,
              const Spacer(),
              allowOnceBtn,
              const SizedBox(width: LayoutConstants.spacingTiny),
              allowChatBtn,
            ],
          );
        }
        return Wrap(
          spacing: LayoutConstants.spacingTiny,
          runSpacing: LayoutConstants.spacingTiny,
          alignment: WrapAlignment.end,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: <Widget>[
            denyBtn,
            rulesToggleBtn,
            if (approveSimilarBtn != null) approveSimilarBtn,
            allowOnceBtn,
            allowChatBtn,
          ],
        );
      },
    );
  }

  void _handleScopeSelected(ApprovalGrantScope scope) {
    switch (scope) {
      case ApprovalGrantScope.allowOnce:
      case ApprovalGrantScope.runCommandOnce:
        widget.onDecision(ApprovalDecision.allowOnce);
      case ApprovalGrantScope.allowForSession:
      case ApprovalGrantScope.allowFileAlways:
      case ApprovalGrantScope.allowFolderAlways:
      case ApprovalGrantScope.allowCommandForSession:
      case ApprovalGrantScope.allowExactCommandAlways:
      case ApprovalGrantScope.allowCommandPrefixAlways:
        widget.onDecision(ApprovalDecision.allowConversation);
      case ApprovalGrantScope.denyOnce:
      case ApprovalGrantScope.neverAllowPath:
      case ApprovalGrantScope.neverAllowCommand:
        widget.onDecision(ApprovalDecision.deny);
      case ApprovalGrantScope.abortScript:
        widget.onDecision(ApprovalDecision.deny);
        ref.read(chatProvider.notifier).stopTurn();
    }
  }
}

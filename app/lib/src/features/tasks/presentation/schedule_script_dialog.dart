import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/services/script_runner_service.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../project/domain/script_kind.dart';

/// How the user expresses when a scheduled script should fire.
enum ScheduleMode {
  delay(
    label: StudioAndAttachmentStrings.scheduleModeDelayLabel,
    shortLabel: StudioAndAttachmentStrings.scheduleModeDelayShortLabel,
    compactLabel: StudioAndAttachmentStrings.scheduleModeDelayCompactLabel,
    icon: Icons.timer_outlined,
    glyph: OnboardingSvgGlyph.clockHistory,
  ),
  cron(
    label: StudioAndAttachmentStrings.scheduleModeCronLabel,
    shortLabel: StudioAndAttachmentStrings.scheduleModeCronShortLabel,
    compactLabel: StudioAndAttachmentStrings.scheduleModeCronCompactLabel,
    icon: Icons.repeat_rounded,
    glyph: OnboardingSvgGlyph.refreshCw,
  );

  final String label;
  final String shortLabel;
  final String compactLabel;
  final IconData icon;
  final OnboardingSvgGlyph glyph;

  const ScheduleMode({
    required this.label,
    required this.shortLabel,
    required this.compactLabel,
    required this.icon,
    required this.glyph,
  });
}

/// One-tap human-friendly delay presets for manual scheduling.
enum _DelayQuickPreset {
  fiveMinutes(label: '5 min', seconds: 300),
  fifteenMinutes(label: '15 min', seconds: 900),
  oneHour(label: '1 hour', seconds: 3600);

  const _DelayQuickPreset({required this.label, required this.seconds});
  final String label;
  final int seconds;
}

/// One-tap human-friendly recurring schedule presets for manual scheduling (all cron times are UTC).
enum _CronQuickPreset {
  hourly(label: 'Hourly', expr: '0 * * * *'),
  dailyMorning(label: 'Daily 09:00 UTC', expr: '0 9 * * *'),
  weekdaysMorning(label: 'Weekdays 09:00 UTC', expr: '0 9 * * 1-5');

  const _CronQuickPreset({required this.label, required this.expr});
  final String label;
  final String expr;
}

/// Starter automation script templates suggested when no runnable scripts exist in the workspace yet.
const List<String> _kStarterScriptTemplatePaths = <String>[
  'scripts/health_check.py',
  'scripts/daily_digest.py',
  'scripts/cleanup_tmp.py',
];

const List<(int, int)> _kCronFieldBounds = <(int, int)>[
  (0, 59), // minute
  (0, 23), // hour
  (1, 31), // day of month
  (1, 12), // month
  (0, 7), // day of week
];

const Set<String> _kCronMacroNames = <String>{
  '@yearly',
  '@annually',
  '@monthly',
  '@weekly',
  '@daily',
  '@midnight',
  '@hourly',
};

const Map<String, int> _kCronMonthLiterals = <String, int>{
  'jan': 1,
  'feb': 2,
  'mar': 3,
  'apr': 4,
  'may': 5,
  'jun': 6,
  'jul': 7,
  'aug': 8,
  'sep': 9,
  'oct': 10,
  'nov': 11,
  'dec': 12,
};

const Map<String, int> _kCronDowLiterals = <String, int>{
  'sun': 0,
  'mon': 1,
  'tue': 2,
  'wed': 3,
  'thu': 4,
  'fri': 5,
  'sat': 6,
};

/// Smallest accepted one-shot delay.
const int kMinScheduleDelaySeconds = 1;

/// Largest accepted one-shot delay (10 years in seconds).
const int kMaxScheduleDelaySeconds = 315360000;

/// Default one-shot delay pre-filled in the dialog.
const int kDefaultScheduleDelaySeconds = 300;

/// Default cron expression pre-filled in the dialog (every day at 09:00).
const String kDefaultCronExpression = '0 9 * * *';

/// Dialog collecting a label and a [ScheduleSpec] for [script].
///
/// Returns the [ScheduleScriptRequest] to persist, or null when dismissed.
class ScheduleScriptDialog extends StatefulWidget {
  final RunScriptRequest script;
  final bool allowEditingScriptPath;

  /// Real runnable script paths currently present in the active workspace.
  final List<String> availableScriptPaths;

  /// Optional callback routing the user to the agent in Chat instead of manual setup.
  final VoidCallback? onAskAgent;

  const ScheduleScriptDialog({
    super.key,
    required this.script,
    this.allowEditingScriptPath = false,
    this.availableScriptPaths = const <String>[],
    this.onAskAgent,
  });

  static const Key dialogKey = Key(ToolActionConstants.scheduleScriptDialogKey);
  static const Key pathFieldKey =
      Key(ToolActionConstants.scheduleScriptPathFieldKey);
  static const Key labelFieldKey =
      Key(ToolActionConstants.scheduleLabelFieldKey);
  static const Key modeSelectorKey =
      Key(ToolActionConstants.scheduleModeSelectorKey);
  static const Key delayFieldKey =
      Key(ToolActionConstants.scheduleDelayFieldKey);
  static const Key cronFieldKey = Key(ToolActionConstants.scheduleCronFieldKey);
  static const Key submitButtonKey =
      Key(ToolActionConstants.scheduleSubmitButtonKey);
  static const Key askAgentButtonKey = Key('schedule_ask_agent_button');

  static Key presetChipKey(String scriptPath) =>
      Key('${ToolActionConstants.scheduleScriptPresetPrefix}$scriptPath');

  /// Shows the dialog and returns the request or null when cancelled.
  static Future<ScheduleScriptRequest?> show(
    BuildContext context,
    RunScriptRequest script, {
    bool allowEditingScriptPath = false,
    List<String> availableScriptPaths = const <String>[],
    VoidCallback? onAskAgent,
  }) {
    Widget buildDialog(BuildContext _) => ScheduleScriptDialog(
          script: script,
          allowEditingScriptPath: allowEditingScriptPath,
          availableScriptPaths: availableScriptPaths,
          onAskAgent: onAskAgent,
        );
    if (ModalGate.activeModalCount > 0 &&
        !Navigator.of(context, rootNavigator: true).canPop()) {
      return showDialog<ScheduleScriptRequest>(
        context: context,
        builder: buildDialog,
      );
    }
    return ModalGate.show<ScheduleScriptRequest>(
      context: context,
      builder: buildDialog,
    );
  }

  @override
  State<ScheduleScriptDialog> createState() => _ScheduleScriptDialogState();
}

class _ScheduleScriptDialogState extends State<ScheduleScriptDialog> {
  static const String _askAgentLabel = 'Ask agent instead';
  final _formKey = GlobalKey<FormState>();
  late final TextEditingController _pathController;
  late final TextEditingController _labelController;
  late final TextEditingController _delayController;
  late final TextEditingController _cronController;
  ScheduleMode _mode = ScheduleMode.delay;

  @override
  void initState() {
    super.initState();
    _pathController = TextEditingController(text: widget.script.relPath);
    _labelController = TextEditingController(
      text: widget.allowEditingScriptPath
          ? 'Run ${widget.script.relPath}'
          : widget.script.relPath,
    );
    _delayController = TextEditingController(
      text: '$kDefaultScheduleDelaySeconds',
    );
    _cronController = TextEditingController(text: kDefaultCronExpression);
  }

  static int? _parseCronAtom(String atom, int fieldIndex) {
    final String lower = atom.toLowerCase();
    if (fieldIndex == 3 && _kCronMonthLiterals.containsKey(lower)) {
      return _kCronMonthLiterals[lower];
    }
    if (fieldIndex == 4 && _kCronDowLiterals.containsKey(lower)) {
      return _kCronDowLiterals[lower];
    }
    return int.tryParse(atom);
  }

  static bool _isValidCronField(String field, int fieldIndex) {
    final (int min, int max) = _kCronFieldBounds[fieldIndex];
    final List<String> parts = field.split(',');
    if (parts.isEmpty) return false;
    for (final String rawPart in parts) {
      final String part = rawPart.trim();
      if (part.isEmpty) return false;
      final List<String> slashParts = part.split('/');
      if (slashParts.length > 2) return false;
      if (slashParts.length == 2) {
        final int? step = int.tryParse(slashParts[1]);
        if (step == null || step <= 0) return false;
      }
      final String rangePart = slashParts[0];
      if (rangePart == '*') continue;
      if (rangePart.contains('-')) {
        final List<String> bounds = rangePart.split('-');
        if (bounds.length != 2) return false;
        final int? start = _parseCronAtom(bounds[0], fieldIndex);
        final int? end = _parseCronAtom(bounds[1], fieldIndex);
        if (start == null ||
            end == null ||
            start < min ||
            end > max ||
            start > end) {
          return false;
        }
      } else {
        final int? val = _parseCronAtom(rangePart, fieldIndex);
        if (val == null || val < min || val > max) return false;
      }
    }
    return true;
  }

  void _selectPresetScript(String scriptPath) {
    final String previousPath = _pathController.text.trim();
    final String previousDefaultLabel = 'Run $previousPath';
    final String currentLabel = _labelController.text.trim();
    setState(() {
      _pathController.text = scriptPath;
      if (currentLabel.isEmpty ||
          currentLabel == previousDefaultLabel ||
          currentLabel == previousPath) {
        _labelController.text = 'Run $scriptPath';
      }
    });
  }

  @override
  void dispose() {
    _pathController.dispose();
    _labelController.dispose();
    _delayController.dispose();
    _cronController.dispose();
    super.dispose();
  }

  String? _validateDelay(String? value) {
    final parsed = int.tryParse((value ?? '').trim());
    if (parsed == null ||
        parsed < kMinScheduleDelaySeconds ||
        parsed > kMaxScheduleDelaySeconds) {
      return '${ToolActionConstants.scheduleDelayValidationPrefix}$kMinScheduleDelaySeconds';
    }
    return null;
  }

  String? _validateCron(String? value) {
    final String trimmed = (value ?? '').trim();
    if (_kCronMacroNames.contains(trimmed.toLowerCase())) {
      return null;
    }
    final List<String> fields = trimmed.split(RegExp(r'\s+'));
    if (fields.length != 5) {
      return ToolActionConstants.scheduleCronValidationMessage;
    }
    for (int i = 0; i < 5; i++) {
      if (fields[i].isEmpty || !_isValidCronField(fields[i], i)) {
        return ToolActionConstants.scheduleCronValidationMessage;
      }
    }
    return null;
  }

  void _submit() {
    if (!(_formKey.currentState?.validate() ?? false)) return;
    final spec = switch (_mode) {
      ScheduleMode.delay => ScheduleSpec.delaySeconds(
          seconds: BigInt.from(int.parse(_delayController.text.trim())),
        ),
      ScheduleMode.cron => ScheduleSpec.cron(expr: _cronController.text.trim()),
    };
    final relPath = widget.allowEditingScriptPath
        ? _pathController.text.trim()
        : widget.script.relPath;
    final ScriptRunner resolvedRunner = widget.allowEditingScriptPath
        ? (ScriptKind.forFileName(relPath) == ScriptKind.shell
            ? ScriptRunner.systemShell
            : ScriptRunner.embeddedPython)
        : widget.script.runner;
    Navigator.of(context).pop(
      ScheduleScriptRequest(
        script: RunScriptRequest(
          rootId: widget.script.rootId,
          relPath: relPath,
          runner: resolvedRunner,
          args: widget.script.args,
        ),
        spec: spec,
        label: _labelController.text.trim(),
      ),
    );
  }

  InputDecoration _fieldDecoration(
    ThemeData theme, {
    required String label,
    String? hint,
    String? helper,
  }) {
    return InputDecoration(
      labelText: label,
      hintText: hint,
      helperText: helper,
      helperMaxLines: 2,
      isDense: true,
      filled: true,
      fillColor:
          theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.38),
      border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        borderSide: BorderSide.none,
      ),
    );
  }

  Widget _buildQuickChip(
    ThemeData theme, {
    required String label,
    required bool selected,
    required VoidCallback onTap,
  }) {
    final Color fg = selected
        ? theme.colorScheme.primary
        : theme.colorScheme.onSurfaceVariant;
    return InkWell(
      borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 5.0),
        decoration: BoxDecoration(
          color: selected
              ? ThemeConstants.primarySeedColor.withValues(alpha: 0.18)
              : theme.colorScheme.surfaceContainerHigh.withValues(alpha: 0.55),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        ),
        child: Text(
          label,
          style: theme.textTheme.labelSmall?.copyWith(
            color: fg,
            fontWeight: selected ? FontWeight.w700 : FontWeight.w500,
            fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final double screenWidth = MediaQuery.sizeOf(context).width;
    final bool isCompact = screenWidth < LayoutConstants.phoneBreakpoint;
    final VoidCallback? askAgent = widget.onAskAgent;
    return AlertDialog(
      key: ScheduleScriptDialog.dialogKey,
      scrollable: true,
      actionsOverflowButtonSpacing: LayoutConstants.spacingSmall,
      insetPadding: isCompact
          ? const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingMedium,
              vertical: LayoutConstants.spacingLarge,
            )
          : const EdgeInsets.symmetric(
              horizontal: LayoutConstants.dialogInsetPaddingWide,
              vertical: LayoutConstants.spacingLarge,
            ),
      title: Row(
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.clockHistory,
            size: 20.0,
            color: theme.colorScheme.primary,
            isHighlighted: true,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              widget.allowEditingScriptPath
                  ? ToolActionConstants.scheduleScriptTaskTitle
                  : 'Schedule ${widget.script.relPath}',
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ],
      ),
      content: ConstrainedBox(
        constraints: BoxConstraints(
          maxWidth: 480.0,
          minWidth: isCompact ? 0.0 : 360.0,
        ),
        child: Form(
          key: _formKey,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              if (widget.allowEditingScriptPath) _buildScriptPathSection(theme),
              TextFormField(
                key: ScheduleScriptDialog.labelFieldKey,
                controller: _labelController,
                decoration: _fieldDecoration(
                  theme,
                  label: ToolActionConstants.scheduleLabelFieldLabel,
                ),
                validator: (value) => (value ?? '').trim().isEmpty
                    ? ToolActionConstants.scheduleLabelRequired
                    : null,
              ),
              const SizedBox(height: LayoutConstants.spacingMedium),
              SegmentedButton<ScheduleMode>(
                key: ScheduleScriptDialog.modeSelectorKey,
                showSelectedIcon: false,
                style: SegmentedButton.styleFrom(
                  side: BorderSide.none,
                  backgroundColor: theme.colorScheme.surfaceContainerHigh
                      .withValues(alpha: 0.45),
                  selectedBackgroundColor:
                      ThemeConstants.primarySeedColor.withValues(alpha: 0.18),
                ),
                segments: ScheduleMode.values
                    .map(
                      (m) => ButtonSegment<ScheduleMode>(
                        value: m,
                        icon: OnboardingSvgIcon(
                          glyph: m.glyph,
                          fallbackIcon: m.icon,
                          size: LayoutConstants.iconSizeSmall,
                          isHighlighted: _mode == m,
                        ),
                        label: Text(
                          screenWidth < 380.0
                              ? m.compactLabel
                              : (screenWidth < 520.0 ? m.shortLabel : m.label),
                        ),
                      ),
                    )
                    .toList(growable: false),
                selected: <ScheduleMode>{_mode},
                onSelectionChanged: (next) => setState(() {
                  _mode = next.first;
                }),
              ),
              const SizedBox(height: LayoutConstants.spacingMedium),
              _buildModeField(theme),
            ],
          ),
        ),
      ),
      actions: <Widget>[
        if (askAgent != null)
          TextButton.icon(
            key: ScheduleScriptDialog.askAgentButtonKey,
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.reasoningSpark,
              size: 15.0,
              color: theme.colorScheme.primary,
            ),
            label: const Text(_askAgentLabel),
            onPressed: () {
              Navigator.of(context).pop();
              askAgent();
            },
          ),
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(StringConstants.cancel),
        ),
        FilledButton.icon(
          key: ScheduleScriptDialog.submitButtonKey,
          icon: const OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.readyCheck,
            fallbackIcon: Icons.schedule_send_rounded,
            size: LayoutConstants.iconSizeSmall,
            color: Colors.white,
            isHighlighted: true,
          ),
          label: const Text(StudioAndAttachmentStrings.scheduleSubmitAction),
          onPressed: _submit,
        ),
      ],
    );
  }

  Widget _buildScriptPathSection(ThemeData theme) {
    final List<String> workspacePresets = widget.availableScriptPaths
        .where((String p) => p.trim().isNotEmpty)
        .toList(growable: false);
    final List<String> presets = workspacePresets.isNotEmpty
        ? workspacePresets
        : _kStarterScriptTemplatePaths;
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        TextFormField(
          key: ScheduleScriptDialog.pathFieldKey,
          controller: _pathController,
          decoration: _fieldDecoration(
            theme,
            label: ToolActionConstants.scheduleScriptPathLabel,
            hint: ToolActionConstants.scheduleScriptPathHint,
          ),
          validator: (value) => (value ?? '').trim().isEmpty
              ? ToolActionConstants.scheduleScriptPathRequired
              : null,
        ),
        if (presets.isNotEmpty) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          Wrap(
            spacing: LayoutConstants.spacingSmall,
            runSpacing: LayoutConstants.spacingTiny,
            children: presets
                .map(
                  (String scriptPath) => ActionChip(
                    key: ScheduleScriptDialog.presetChipKey(scriptPath),
                    visualDensity: VisualDensity.compact,
                    side: BorderSide.none,
                    avatar: const OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.codeBrackets,
                      fallbackIcon: Icons.code_rounded,
                      size: LayoutConstants.iconSizeSmall,
                    ),
                    label: Text(
                      scriptPath,
                      style: const TextStyle(
                        fontSize: LayoutConstants.fontSizeMicro,
                      ),
                    ),
                    onPressed: () => _selectPresetScript(scriptPath),
                  ),
                )
                .toList(growable: false),
          ),
        ],
        const SizedBox(height: LayoutConstants.spacingMedium),
      ],
    );
  }

  Widget _buildModeField(ThemeData theme) {
    return switch (_mode) {
      ScheduleMode.delay => Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Wrap(
              spacing: 6.0,
              runSpacing: 6.0,
              children: _DelayQuickPreset.values.map((_DelayQuickPreset p) {
                final bool selected =
                    _delayController.text.trim() == '${p.seconds}';
                return _buildQuickChip(
                  theme,
                  label: p.label,
                  selected: selected,
                  onTap: () => setState(() {
                    _delayController.text = '${p.seconds}';
                  }),
                );
              }).toList(growable: false),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            TextFormField(
              key: ScheduleScriptDialog.delayFieldKey,
              controller: _delayController,
              keyboardType: TextInputType.number,
              style: const TextStyle(
                fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
              ),
              decoration: _fieldDecoration(
                theme,
                label: ToolActionConstants.scheduleDelayFieldLabel,
              ),
              onChanged: (_) => setState(() {}),
              validator: _validateDelay,
            ),
          ],
        ),
      ScheduleMode.cron => Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Wrap(
              spacing: 6.0,
              runSpacing: 6.0,
              children: _CronQuickPreset.values.map((_CronQuickPreset p) {
                final bool selected = _cronController.text.trim() == p.expr;
                return _buildQuickChip(
                  theme,
                  label: p.label,
                  selected: selected,
                  onTap: () => setState(() {
                    _cronController.text = p.expr;
                  }),
                );
              }).toList(growable: false),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            TextFormField(
              key: ScheduleScriptDialog.cronFieldKey,
              controller: _cronController,
              decoration: _fieldDecoration(
                theme,
                label: ToolActionConstants.scheduleCronFieldLabel,
                helper: ToolActionConstants.scheduleCronHelperText,
              ),
              onChanged: (_) => setState(() {}),
              validator: _validateCron,
            ),
          ],
        ),
    };
  }
}

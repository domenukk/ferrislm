import 'package:flutter/material.dart';

import '../../core/constants/layout_constants.dart';
import '../../core/constants/native_action_constants.dart';
import '../../core/constants/string_constants.dart';
import '../../core/constants/theme_constants.dart';

export '../../core/constants/native_action_constants.dart'
    show NativeActionConstants;

/// Supported native action preview types (`L65.6`).
enum NativeActionType {
  /// Preview and confirm a calendar event before writing to the OS calendar.
  calendarCreate(
    title: StringConstants.nativeActionCalendarTitle,
    confirmLabel: StringConstants.confirmAndCreateButton,
    headerIcon: Icons.event_available,
    confirmIcon: Icons.check,
  ),

  /// Preview and edit an outbound app intent (`mailto:`, `sms:`, `tel:`, etc.).
  appIntent(
    title: StringConstants.nativeActionIntentTitle,
    confirmLabel: StringConstants.openInAppButton,
    headerIcon: Icons.open_in_new,
    confirmIcon: Icons.launch,
  );

  /// Card header title.
  final String title;

  /// Primary confirmation button label.
  final String confirmLabel;

  /// Leading header icon.
  final IconData headerIcon;

  /// Primary confirmation button icon.
  final IconData confirmIcon;

  const NativeActionType({
    required this.title,
    required this.confirmLabel,
    required this.headerIcon,
    required this.confirmIcon,
  });

  /// Returns true when this action creates a calendar event.
  bool get isCalendar => this == NativeActionType.calendarCreate;
}

/// Editable payload for [NativeActionPreviewCard].
@immutable
class NativeActionDraftPayload {
  /// Action type (`calendarCreate` or `appIntent`).
  final NativeActionType actionType;

  /// Calendar event title (used when [actionType] is `calendarCreate`).
  final String title;

  /// Calendar event location (used when [actionType] is `calendarCreate`).
  final String location;

  /// Calendar event start time ISO-8601 string.
  final String startTimeIso;

  /// Calendar event end time ISO-8601 string.
  final String endTimeIso;

  /// Comma-separated list of attendees.
  final String attendees;

  /// Outbound intent URI (`mailto:`, `sms:`, `tel:`).
  final String intentUri;

  /// Outbound message recipient.
  final String recipient;

  /// Outbound message subject.
  final String subject;

  /// Outbound message body.
  final String body;

  /// Creates a [NativeActionDraftPayload].
  const NativeActionDraftPayload({
    required this.actionType,
    this.title = '',
    this.location = '',
    this.startTimeIso = '',
    this.endTimeIso = '',
    this.attendees = '',
    this.intentUri = '',
    this.recipient = '',
    this.subject = '',
    this.body = '',
  });

  /// Returns a copy of this payload with updated fields.
  NativeActionDraftPayload copyWith({
    String? title,
    String? location,
    String? startTimeIso,
    String? endTimeIso,
    String? attendees,
    String? intentUri,
    String? recipient,
    String? subject,
    String? body,
  }) {
    return NativeActionDraftPayload(
      actionType: actionType,
      title: title ?? this.title,
      location: location ?? this.location,
      startTimeIso: startTimeIso ?? this.startTimeIso,
      endTimeIso: endTimeIso ?? this.endTimeIso,
      attendees: attendees ?? this.attendees,
      intentUri: intentUri ?? this.intentUri,
      recipient: recipient ?? this.recipient,
      subject: subject ?? this.subject,
      body: body ?? this.body,
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is NativeActionDraftPayload &&
          runtimeType == other.runtimeType &&
          actionType == other.actionType &&
          title == other.title &&
          location == other.location &&
          startTimeIso == other.startTimeIso &&
          endTimeIso == other.endTimeIso &&
          attendees == other.attendees &&
          intentUri == other.intentUri &&
          recipient == other.recipient &&
          subject == other.subject &&
          body == other.body;

  @override
  int get hashCode => Object.hash(
        actionType,
        title,
        location,
        startTimeIso,
        endTimeIso,
        attendees,
        intentUri,
        recipient,
        subject,
        body,
      );
}

/// Interactive confirmation card for write/outbound host device actions (`L65.6`).
///
/// Ensures the agent never silently mutates the user's calendar or dispatches
/// external messages without explicit review and inline editing.
class NativeActionPreviewCard extends StatefulWidget {
  /// Initial draft payload proposed by the agent.
  final NativeActionDraftPayload initialPayload;

  /// Callback invoked with the (potentially user-edited) payload upon confirmation.
  final ValueChanged<NativeActionDraftPayload> onConfirm;

  /// Callback invoked when the user cancels the native action.
  final VoidCallback onCancel;

  /// Creates a [NativeActionPreviewCard].
  const NativeActionPreviewCard({
    super.key,
    required this.initialPayload,
    required this.onConfirm,
    required this.onCancel,
  });

  static const List<String> _monthNames = <String>[
    'Jan',
    'Feb',
    'Mar',
    'Apr',
    'May',
    'Jun',
    'Jul',
    'Aug',
    'Sep',
    'Oct',
    'Nov',
    'Dec',
  ];

  /// Formats an ISO-8601 timestamp into a concise human date (`Nov 30, 2026 · 14:00`).
  static String formatIsoForDisplay(String rawIso) {
    final String trimmed = rawIso.trim();
    if (trimmed.isEmpty) return '';
    final Match? wallClock = RegExp(
      r'^(\d{4})-(\d{2})-(\d{2})[Tt ](\d{2}):(\d{2})',
    ).firstMatch(trimmed);
    if (wallClock != null) {
      final int? year = int.tryParse(wallClock.group(1)!);
      final int? month = int.tryParse(wallClock.group(2)!);
      final int? day = int.tryParse(wallClock.group(3)!);
      final String hh = wallClock.group(4)!;
      final String mm = wallClock.group(5)!;
      if (year != null &&
          month != null &&
          month >= 1 &&
          month <= 12 &&
          day != null &&
          day >= 1 &&
          day <= 31) {
        return '${_monthNames[month - 1]} $day, $year · $hh:$mm';
      }
    }
    final DateTime? parsed = DateTime.tryParse(trimmed);
    if (parsed == null) return trimmed;
    final String monthStr = _monthNames[parsed.month - 1];
    final String hh = parsed.hour.toString().padLeft(2, '0');
    final String mm = parsed.minute.toString().padLeft(2, '0');
    return '$monthStr ${parsed.day}, ${parsed.year} · $hh:$mm';
  }

  /// Resolves user-edited display text back into a valid ISO-8601 timestamp on submit.
  static String resolveIsoForSubmit({
    required String editedText,
    required String originalIso,
  }) {
    final String trimmed = editedText.trim();
    if (trimmed.isEmpty) return '';
    final String cleanOriginal = originalIso.trim();
    if (cleanOriginal.isNotEmpty &&
        trimmed == formatIsoForDisplay(cleanOriginal)) {
      return cleanOriginal;
    }
    if (DateTime.tryParse(trimmed) != null) {
      return trimmed;
    }
    final Match? humanMatch = RegExp(
      r'^([A-Za-z]{3})\s+(\d{1,2}),\s*(\d{4})\s*(?:·|-|,|\s)\s*(\d{1,2}):(\d{2})$',
    ).firstMatch(trimmed);
    if (humanMatch != null) {
      final String monToken = humanMatch.group(1)!.toLowerCase();
      final int monthIdx = _monthNames.indexWhere(
        (String m) => m.toLowerCase() == monToken,
      );
      final int? day = int.tryParse(humanMatch.group(2)!);
      final int? year = int.tryParse(humanMatch.group(3)!);
      final int? hour = int.tryParse(humanMatch.group(4)!);
      final int? minute = int.tryParse(humanMatch.group(5)!);
      if (monthIdx >= 0 &&
          day != null &&
          year != null &&
          hour != null &&
          minute != null) {
        final Match? tzMatch =
            RegExp(r'(Z|[+-]\d{2}:\d{2})$').firstMatch(cleanOriginal);
        final String tzSuffix = tzMatch?.group(1) ?? 'Z';
        final String yyyy = year.toString().padLeft(4, '0');
        final String mo = (monthIdx + 1).toString().padLeft(2, '0');
        final String dd = day.toString().padLeft(2, '0');
        final String hh = hour.toString().padLeft(2, '0');
        final String mi = minute.toString().padLeft(2, '0');
        return '$yyyy-$mo-${dd}T$hh:$mi:00$tzSuffix';
      }
    }
    return trimmed;
  }

  @override
  State<NativeActionPreviewCard> createState() =>
      _NativeActionPreviewCardState();
}

class _NativeActionPreviewCardState extends State<NativeActionPreviewCard> {
  late final TextEditingController _titleController;
  late final TextEditingController _locationController;
  late final TextEditingController _startController;
  late final TextEditingController _endController;
  late final TextEditingController _attendeesController;
  late final TextEditingController _recipientController;
  late final TextEditingController _subjectController;
  late final TextEditingController _bodyController;

  @override
  void initState() {
    super.initState();
    _titleController = TextEditingController(text: widget.initialPayload.title);
    _locationController = TextEditingController(
      text: widget.initialPayload.location,
    );
    _startController = TextEditingController(
      text: NativeActionPreviewCard.formatIsoForDisplay(
        widget.initialPayload.startTimeIso,
      ),
    );
    _endController = TextEditingController(
      text: NativeActionPreviewCard.formatIsoForDisplay(
        widget.initialPayload.endTimeIso,
      ),
    );
    _attendeesController = TextEditingController(
      text: widget.initialPayload.attendees,
    );
    _recipientController = TextEditingController(
      text: widget.initialPayload.recipient,
    );
    _subjectController = TextEditingController(
      text: widget.initialPayload.subject,
    );
    _bodyController = TextEditingController(text: widget.initialPayload.body);
  }

  @override
  void didUpdateWidget(covariant NativeActionPreviewCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.initialPayload != widget.initialPayload) {
      _titleController.text = widget.initialPayload.title;
      _locationController.text = widget.initialPayload.location;
      _startController.text = NativeActionPreviewCard.formatIsoForDisplay(
        widget.initialPayload.startTimeIso,
      );
      _endController.text = NativeActionPreviewCard.formatIsoForDisplay(
        widget.initialPayload.endTimeIso,
      );
      _attendeesController.text = widget.initialPayload.attendees;
      _recipientController.text = widget.initialPayload.recipient;
      _subjectController.text = widget.initialPayload.subject;
      _bodyController.text = widget.initialPayload.body;
    }
  }

  @override
  void dispose() {
    _titleController.dispose();
    _locationController.dispose();
    _startController.dispose();
    _endController.dispose();
    _attendeesController.dispose();
    _recipientController.dispose();
    _subjectController.dispose();
    _bodyController.dispose();
    super.dispose();
  }

  NativeActionDraftPayload _buildEditedPayload() {
    return widget.initialPayload.copyWith(
      title: _titleController.text.trim(),
      location: _locationController.text.trim(),
      startTimeIso: NativeActionPreviewCard.resolveIsoForSubmit(
        editedText: _startController.text,
        originalIso: widget.initialPayload.startTimeIso,
      ),
      endTimeIso: NativeActionPreviewCard.resolveIsoForSubmit(
        editedText: _endController.text,
        originalIso: widget.initialPayload.endTimeIso,
      ),
      attendees: _attendeesController.text.trim(),
      recipient: _recipientController.text.trim(),
      subject: _subjectController.text.trim(),
      body: _bodyController.text.trim(),
    );
  }

  String _resolveUriBadgeText() {
    final String trimmedUri = widget.initialPayload.intentUri.trim();
    final int schemeSep = trimmedUri.indexOf(':');
    if (_recipientController.text.trim().isNotEmpty && schemeSep > 0) {
      return trimmedUri.substring(0, schemeSep).toUpperCase();
    }
    return trimmedUri;
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final NativeActionType actionType = widget.initialPayload.actionType;
    final String uriBadgeText = _resolveUriBadgeText();

    return Card(
      key: const Key(NativeActionConstants.cardKey),
      elevation: 0,
      color: theme.colorScheme.surfaceContainerLow,
      margin: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingSmall,
      ),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            _buildHeaderRow(theme, actionType, uriBadgeText),
            const SizedBox(height: LayoutConstants.spacingMedium),
            if (actionType.isCalendar)
              ..._buildCalendarFields(theme)
            else
              ..._buildIntentFields(theme),
            const SizedBox(height: LayoutConstants.spacingMedium),
            _buildActionsRow(actionType),
          ],
        ),
      ),
    );
  }

  Widget _buildHeaderRow(
    ThemeData theme,
    NativeActionType actionType,
    String uriBadgeText,
  ) {
    return Row(
      children: <Widget>[
        Icon(
          actionType.headerIcon,
          size: LayoutConstants.iconSizeMedium,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: Text(
            actionType.title,
            style: theme.textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.w600,
            ),
          ),
        ),
        if (!actionType.isCalendar && uriBadgeText.isNotEmpty) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingSmall),
          _buildUriBadge(theme, uriBadgeText),
        ],
      ],
    );
  }

  Widget _buildUriBadge(ThemeData theme, String uriBadgeText) {
    return ConstrainedBox(
      constraints: const BoxConstraints(
        maxWidth: NativeActionConstants.uriBadgeMaxWidth,
      ),
      child: Container(
        key: const Key(NativeActionConstants.intentUriBadgeKey),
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
          uriBadgeText,
          maxLines: NativeActionConstants.singleLineMinLines,
          overflow: TextOverflow.ellipsis,
          style: theme.textTheme.labelSmall?.copyWith(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontSize: NativeActionConstants.uriBadgeFontSize,
            color: theme.colorScheme.onSurfaceVariant,
            fontWeight: FontWeight.w600,
          ),
        ),
      ),
    );
  }

  InputDecoration _borderlessFieldDecoration(ThemeData theme, String label) {
    return InputDecoration(
      labelText: label,
      filled: true,
      fillColor: theme.colorScheme.surfaceContainerHigh,
      border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        borderSide: BorderSide.none,
      ),
      isDense: true,
    );
  }

  List<Widget> _buildCalendarFields(ThemeData theme) {
    return <Widget>[
      TextField(
        key: const Key(NativeActionConstants.titleFieldKey),
        controller: _titleController,
        minLines: NativeActionConstants.singleLineMinLines,
        maxLines: NativeActionConstants.compactFieldMaxLines,
        decoration: _borderlessFieldDecoration(
          theme,
          StringConstants.fieldLabelTitle,
        ),
      ),
      const SizedBox(height: LayoutConstants.spacingSmall),
      TextField(
        key: const Key(NativeActionConstants.locationFieldKey),
        controller: _locationController,
        minLines: NativeActionConstants.singleLineMinLines,
        maxLines: NativeActionConstants.compactFieldMaxLines,
        decoration: _borderlessFieldDecoration(
          theme,
          StringConstants.fieldLabelLocation,
        ),
      ),
      const SizedBox(height: LayoutConstants.spacingSmall),
      _buildTimeFieldsRow(theme),
      const SizedBox(height: LayoutConstants.spacingSmall),
      TextField(
        key: const Key(NativeActionConstants.attendeesFieldKey),
        controller: _attendeesController,
        minLines: NativeActionConstants.singleLineMinLines,
        maxLines: NativeActionConstants.compactFieldMaxLines,
        decoration: _borderlessFieldDecoration(
          theme,
          StringConstants.fieldLabelAttendees,
        ),
      ),
    ];
  }

  Widget _buildTimeFieldsRow(ThemeData theme) {
    final TextStyle? timeStyle = theme.textTheme.bodyMedium?.copyWith(
      fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
    );
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints timeConstraints) {
        final Widget startField = TextField(
          key: const Key(NativeActionConstants.startFieldKey),
          controller: _startController,
          style: timeStyle,
          decoration: _borderlessFieldDecoration(
            theme,
            StringConstants.fieldLabelStartTime,
          ),
        );
        final Widget endField = TextField(
          key: const Key(NativeActionConstants.endFieldKey),
          controller: _endController,
          style: timeStyle,
          decoration: _borderlessFieldDecoration(
            theme,
            StringConstants.fieldLabelEndTime,
          ),
        );
        if (timeConstraints.maxWidth <
            NativeActionConstants.timeRowBreakpoint) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              startField,
              const SizedBox(height: LayoutConstants.spacingSmall),
              endField,
            ],
          );
        }
        return Row(
          children: <Widget>[
            Expanded(child: startField),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(child: endField),
          ],
        );
      },
    );
  }

  List<Widget> _buildIntentFields(ThemeData theme) {
    return <Widget>[
      TextField(
        key: const Key(NativeActionConstants.recipientFieldKey),
        controller: _recipientController,
        onChanged: (_) => setState(() {}),
        minLines: NativeActionConstants.singleLineMinLines,
        maxLines: NativeActionConstants.compactFieldMaxLines,
        decoration: _borderlessFieldDecoration(
          theme,
          StringConstants.fieldLabelRecipient,
        ),
      ),
      const SizedBox(height: LayoutConstants.spacingSmall),
      TextField(
        key: const Key(NativeActionConstants.subjectFieldKey),
        controller: _subjectController,
        minLines: NativeActionConstants.singleLineMinLines,
        maxLines: NativeActionConstants.compactFieldMaxLines,
        decoration: _borderlessFieldDecoration(
          theme,
          StringConstants.fieldLabelSubject,
        ),
      ),
      const SizedBox(height: LayoutConstants.spacingSmall),
      TextField(
        key: const Key(NativeActionConstants.bodyFieldKey),
        controller: _bodyController,
        maxLines: NativeActionConstants.bodyMaxLines,
        decoration: _borderlessFieldDecoration(
          theme,
          StringConstants.fieldLabelBody,
        ),
      ),
    ];
  }

  Widget _buildActionsRow(NativeActionType actionType) {
    return SizedBox(
      width: double.infinity,
      child: Wrap(
        alignment: WrapAlignment.end,
        crossAxisAlignment: WrapCrossAlignment.center,
        spacing: LayoutConstants.spacingSmall,
        runSpacing: LayoutConstants.spacingTiny,
        children: <Widget>[
          TextButton(
            key: const Key(NativeActionConstants.cancelButtonKey),
            onPressed: widget.onCancel,
            child: const Text(StringConstants.cancelButtonText),
          ),
          FilledButton.icon(
            key: const Key(NativeActionConstants.confirmButtonKey),
            onPressed: () => widget.onConfirm(_buildEditedPayload()),
            icon: Icon(
              actionType.confirmIcon,
              size: LayoutConstants.iconSizeSmall,
            ),
            label: Text(actionType.confirmLabel),
          ),
        ],
      ),
    );
  }
}

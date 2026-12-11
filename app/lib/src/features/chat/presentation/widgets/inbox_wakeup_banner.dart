import 'dart:convert';

import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';

/// Semantic category of an asynchronous `<inbox_batch>` wakeup event.
enum InboxWakeupKind {
  timer(
    prefixLabel: 'Timer',
    icon: Icons.schedule_rounded,
  ),
  terminal(
    prefixLabel: 'Background Task',
    icon: Icons.terminal_rounded,
  ),
  broadcast(
    prefixLabel: 'Device Event',
    icon: Icons.sensors_rounded,
  ),
  subagent(
    prefixLabel: 'Subagent',
    icon: Icons.hub_outlined,
  ),
  system(
    prefixLabel: 'Event',
    icon: Icons.notifications_none_rounded,
  );

  const InboxWakeupKind({
    required this.prefixLabel,
    required this.icon,
  });

  final String prefixLabel;
  final IconData icon;
}

/// Strongly-typed item decoded from one `<event ...>{...}</event>` inside `<inbox_batch>`.
@immutable
class InboxWakeupEventItem {
  const InboxWakeupEventItem({
    required this.kind,
    required this.summary,
    this.detail,
    this.isError = false,
  });

  final InboxWakeupKind kind;
  final String summary;
  final String? detail;
  final bool isError;
}

/// Parsed representation of a synthetic `<inbox_batch>...</inbox_batch>` wakeup message.
@immutable
class InboxWakeupBatch {
  const InboxWakeupBatch({required this.items});

  final List<InboxWakeupEventItem> items;

  static const String _openBatchTag = '<inbox_batch>';
  static const String _closeBatchTag = '</inbox_batch>';
  static const String _openEventPrefix = '<event';
  static const String _closeEventTag = '</event>';
  static const String _priorityAttrPrefix = 'priority="';

  /// Parses [rawContent] when the entire message is a synthetic `<inbox_batch>` envelope.
  static InboxWakeupBatch? tryParse(String rawContent) {
    final String trimmed = rawContent.trim();
    if (!trimmed.startsWith(_openBatchTag) ||
        !trimmed.contains(_closeBatchTag)) {
      return null;
    }
    final List<InboxWakeupEventItem> parsed = <InboxWakeupEventItem>[];
    String cursor = trimmed;
    while (true) {
      final int evStart = cursor.indexOf(_openEventPrefix);
      if (evStart < 0) {
        break;
      }
      final int attrEnd = cursor.indexOf('>', evStart);
      if (attrEnd < 0) {
        break;
      }
      final String header = cursor.substring(evStart, attrEnd);
      final int evClose = cursor.indexOf(_closeEventTag, attrEnd + 1);
      final String payload = evClose >= 0
          ? cursor.substring(attrEnd + 1, evClose).trim()
          : cursor.substring(attrEnd + 1).trim();
      parsed.add(_decodeSingleEvent(header, payload));
      if (evClose < 0) {
        break;
      }
      cursor = cursor.substring(evClose + _closeEventTag.length);
    }
    if (parsed.isEmpty) {
      return const InboxWakeupBatch(
        items: <InboxWakeupEventItem>[
          InboxWakeupEventItem(
            kind: InboxWakeupKind.system,
            summary: 'Background wakeup received',
          ),
        ],
      );
    }
    return InboxWakeupBatch(
        items: List<InboxWakeupEventItem>.unmodifiable(parsed));
  }

  static String _extractPriority(String header) {
    final int idx = header.indexOf(_priorityAttrPrefix);
    if (idx < 0) {
      return '';
    }
    final int start = idx + _priorityAttrPrefix.length;
    final int end = header.indexOf('"', start);
    return end > start ? header.substring(start, end) : '';
  }

  static InboxWakeupEventItem _decodeSingleEvent(
    String header,
    String payload,
  ) {
    final String priority = _extractPriority(header);
    try {
      final Object? decoded = jsonDecode(payload);
      if (decoded is Map<String, Object?>) {
        final String label = _readString(decoded['label']);
        final String handle = _readString(decoded['handle']);
        final String topic = _readString(decoded['topic']);
        final String agentId = _readString(decoded['subagent_id']);
        final bool isError = decoded['is_error'] == true;
        String body = '';
        final Object? outWin = decoded['output_window'];
        if (outWin is Map<String, Object?>) {
          body = _readString(outWin['body']);
        }
        if (body.isEmpty) {
          body = _readString(decoded['message']);
        }
        final InboxWakeupKind kind = _classifyKind(
          priority: priority,
          label: label,
          handle: handle,
          topic: topic,
          agentId: agentId,
        );
        final String summary = _chooseSummary(
          kind: kind,
          label: label,
          topic: topic,
          body: body,
          handle: handle,
        );
        final String? detail = body.isNotEmpty && body != summary ? body : null;
        return InboxWakeupEventItem(
          kind: kind,
          summary: summary,
          detail: detail,
          isError: isError,
        );
      }
    } on FormatException {
      // Non-JSON payload falls back to trimmed text summary below.
    }
    return InboxWakeupEventItem(
      kind: InboxWakeupKind.system,
      summary: payload.isEmpty ? 'Background event' : payload,
    );
  }

  static String _readString(Object? value) =>
      value is String ? value.trim() : '';

  static InboxWakeupKind _classifyKind({
    required String priority,
    required String label,
    required String handle,
    required String topic,
    required String agentId,
  }) {
    final String lowerLabel = label.toLowerCase();
    if (lowerLabel == 'timer' ||
        handle.startsWith('tmr_') ||
        priority.contains('ScheduledTimer')) {
      return InboxWakeupKind.timer;
    }
    if (topic.isNotEmpty || priority.contains('PeriodicAndMilestone')) {
      return InboxWakeupKind.broadcast;
    }
    if (agentId.isNotEmpty || lowerLabel.contains('subagent')) {
      return InboxWakeupKind.subagent;
    }
    if (priority.contains('BackgroundTerminal') || handle.isNotEmpty) {
      return InboxWakeupKind.terminal;
    }
    return InboxWakeupKind.system;
  }

  static String _chooseSummary({
    required InboxWakeupKind kind,
    required String label,
    required String topic,
    required String body,
    required String handle,
  }) {
    if (kind == InboxWakeupKind.timer && body.isNotEmpty) {
      return body;
    }
    if (topic.isNotEmpty) {
      return topic;
    }
    if (body.isNotEmpty) {
      return body;
    }
    if (label.isNotEmpty &&
        label.toLowerCase() != kind.prefixLabel.toLowerCase()) {
      return label;
    }
    if (handle.isNotEmpty) {
      return handle;
    }
    return '${kind.prefixLabel} completed';
  }
}

/// Compact, borderless inline row replacing raw `<inbox_batch>` user bubbles.
class InboxWakeupBanner extends StatefulWidget {
  const InboxWakeupBanner({required this.batch, super.key});

  static const Key bannerKey = Key('inbox_wakeup_banner');

  final InboxWakeupBatch batch;

  @override
  State<InboxWakeupBanner> createState() => _InboxWakeupBannerState();
}

class _InboxWakeupBannerState extends State<InboxWakeupBanner> {
  bool _expanded = false;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final InboxWakeupEventItem primary = widget.batch.items.first;
    final int extraCount = widget.batch.items.length - 1;
    final bool hasDetails = widget.batch.items.length > 1 ||
        widget.batch.items.any((InboxWakeupEventItem e) => e.detail != null);
    final Color fg = primary.isError
        ? theme.colorScheme.error
        : theme.colorScheme.onSurfaceVariant;
    final String headline = extraCount > 0
        ? '${primary.kind.prefixLabel} · ${primary.summary} (+$extraCount)'
        : '${primary.kind.prefixLabel} · ${primary.summary}';

    return Padding(
      key: InboxWakeupBanner.bannerKey,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingTiny,
      ),
      child: InkWell(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        onTap: hasDetails ? () => setState(() => _expanded = !_expanded) : null,
        child: Container(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingSmall,
          ),
          decoration: BoxDecoration(
            color: theme.colorScheme.surfaceContainerLow,
            borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Row(
                children: <Widget>[
                  Icon(
                    primary.kind.icon,
                    size: LayoutConstants.iconSizeSmall,
                    color: fg,
                  ),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  Expanded(
                    child: Text(
                      headline,
                      maxLines: _expanded ? null : 1,
                      overflow: _expanded
                          ? TextOverflow.visible
                          : TextOverflow.ellipsis,
                      style: theme.textTheme.labelMedium?.copyWith(
                        color: fg,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ),
                  if (hasDetails)
                    Icon(
                      _expanded
                          ? Icons.expand_less_rounded
                          : Icons.expand_more_rounded,
                      size: LayoutConstants.iconSizeSmall,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                ],
              ),
              if (_expanded) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingTiny),
                for (final InboxWakeupEventItem item in widget.batch.items)
                  if (item.detail != null || widget.batch.items.length > 1)
                    Padding(
                      padding: const EdgeInsets.only(
                        top: LayoutConstants.spacingMicro,
                      ),
                      child: Text(
                        item.detail ??
                            '${item.kind.prefixLabel}: ${item.summary}',
                        style: theme.textTheme.bodySmall?.copyWith(
                          fontFamily: ThemeConstants.monospaceFontFamily,
                          fontFamilyFallback:
                              ThemeConstants.monospaceFontFallback,
                          color: theme.colorScheme.onSurfaceVariant,
                        ),
                      ),
                    ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

import 'dart:async';
import 'dart:convert';

import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/services/url_launcher_service.dart';
import '../models/tool_payload_preview.dart';
import 'tool_payload_field_table.dart';
import 'widgets/tool_card_resolvers.dart';

/// Structured search hit entry extracted from `web_search` or `wikipedia` output.
final class _RenderedSearchHit {
  const _RenderedSearchHit({
    required this.title,
    required this.url,
    required this.snippet,
  });

  final String title;
  final String url;
  final String snippet;
}

/// Renders tool execution output with typed presentation (search results list,
/// structured JSON key-value table, or plain text), strips outer quarantine tags
/// for readability while labelling external untrusted payloads, parses JSON
/// before applying collapse truncation, and offers a "Show full output" toggle.
class ToolResultView extends StatefulWidget {
  final String result;
  final bool initiallyExpanded;

  const ToolResultView({
    super.key,
    required this.result,
    this.initiallyExpanded = false,
  });

  @override
  State<ToolResultView> createState() => _ToolResultViewState();
}

class _ToolResultViewState extends State<ToolResultView> {
  static const int _collapsedSearchHitCount = 3;

  late bool _isExpanded;

  @override
  void initState() {
    super.initState();
    _isExpanded = widget.initiallyExpanded;
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ({String body, bool isExternalUntrusted}) unwrapped =
        ToolCardResolvers.unwrapQuarantinedOutput(widget.result);
    final String body = unwrapped.body;
    final Object? decodedJson = _tryDecodeJson(body);
    final ({String? query, List<_RenderedSearchHit> hits})? searchHits =
        decodedJson is Map<String, Object?>
            ? _tryExtractSearchHits(decodedJson)
            : null;

    final List<String> lines = body.split('\n');
    final bool exceedsThreshold = searchHits != null
        ? searchHits.hits.length > _collapsedSearchHitCount
        : (lines.length > LayoutConstants.toolResultMaxLinesThreshold ||
            body.length > LayoutConstants.toolResultMaxCharsThreshold);

    String displayedPlainText = body;
    if (exceedsThreshold && !_isExpanded && decodedJson == null) {
      if (lines.length > LayoutConstants.toolResultMaxLinesThreshold) {
        displayedPlainText =
            lines.take(LayoutConstants.toolResultMaxLinesThreshold).join('\n');
      }
      if (displayedPlainText.length >
          LayoutConstants.toolResultMaxCharsThreshold) {
        displayedPlainText = displayedPlainText.substring(
          0,
          LayoutConstants.toolResultMaxCharsThreshold,
        );
      }
    }

    final Widget renderedBody = searchHits != null
        ? _buildSearchResultsList(
            context,
            theme,
            query: searchHits.query,
            hits: searchHits.hits,
            collapsed: !_isExpanded,
          )
        : _buildDecodedOrPlainContent(
            context,
            theme,
            decodedJson: decodedJson,
            plainText: displayedPlainText,
          );

    return Container(
      key: widget.key ??
          const Key(ComposerAndCardActionConstants.toolResultViewKey),
      width: double.infinity,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: 6.0,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: ThemeConstants.codeBlockBgOpacity * 3,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          _buildResultHeaderRow(
            context,
            theme,
            copyText: body,
            isExternalUntrusted: unwrapped.isExternalUntrusted,
          ),
          const SizedBox(height: LayoutConstants.spacingTiny),
          if (exceedsThreshold && !_isExpanded && searchHits == null)
            ConstrainedBox(
              constraints: const BoxConstraints(
                maxHeight: LayoutConstants.toolResultCollapsedMaxHeight,
              ),
              child: ClipRect(child: renderedBody),
            )
          else
            renderedBody,
          if (exceedsThreshold) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildExpandFooter(
              searchHits != null ? searchHits.hits.length : lines.length,
              isSearchList: searchHits != null,
            ),
          ],
        ],
      ),
    );
  }

  Object? _tryDecodeJson(String trimmed) {
    if ((trimmed.startsWith('{') && trimmed.endsWith('}')) ||
        (trimmed.startsWith('[') && trimmed.endsWith(']'))) {
      try {
        return jsonDecode(trimmed);
      } on FormatException catch (err) {
        assert(() {
          debugPrint(
            'Tool result rendered as plain text (non-JSON): ${err.message}',
          );
          return true;
        }());
      }
    }
    return null;
  }

  ({String? query, List<_RenderedSearchHit> hits})? _tryExtractSearchHits(
    Map<String, Object?> data,
  ) {
    final Object? rawList = data['results'] ?? data['search_hits'];
    if (rawList is! List<Object?>) {
      return null;
    }
    final String? query =
        data['query'] is String ? (data['query']! as String).trim() : null;
    if (rawList.isEmpty && query != null) {
      return (query: query, hits: const <_RenderedSearchHit>[]);
    }
    final List<_RenderedSearchHit> hits = <_RenderedSearchHit>[];
    for (final Object? entry in rawList) {
      if (entry is! Map<String, Object?>) {
        return null;
      }
      final String title = (entry['title'] ?? '').toString().trim();
      final String url =
          (entry['url'] ?? entry['link'] ?? '').toString().trim();
      final String snippet =
          (entry['snippet'] ?? entry['description'] ?? '').toString().trim();
      if (title.isEmpty && url.isEmpty) {
        return null;
      }
      hits.add(_RenderedSearchHit(title: title, url: url, snippet: snippet));
    }
    if (hits.isEmpty) {
      return null;
    }
    return (query: query, hits: hits);
  }

  Widget _buildSearchResultsList(
    BuildContext context,
    ThemeData theme, {
    required String? query,
    required List<_RenderedSearchHit> hits,
    required bool collapsed,
  }) {
    if (hits.isEmpty) {
      return Text(
        query != null && query.isNotEmpty
            ? '${StringConstants.toolNoSearchResults} for "$query".'
            : StringConstants.toolNoSearchResults,
        style: theme.textTheme.bodySmall?.copyWith(
          color: theme.colorScheme.onSurfaceVariant,
          fontStyle: FontStyle.italic,
        ),
      );
    }
    final Iterable<_RenderedSearchHit> visible =
        collapsed ? hits.take(_collapsedSearchHitCount) : hits;
    final String unit = hits.length == 1 ? 'result' : 'results';
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        if (query != null && query.isNotEmpty) ...<Widget>[
          Text(
            '"$query" · ${hits.length} $unit',
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
        ],
        for (final (int index, _RenderedSearchHit hit) in visible.indexed)
          Padding(
            padding:
                const EdgeInsets.only(bottom: LayoutConstants.spacingSmall),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text(
                  '${index + 1}. ${hit.title.isNotEmpty ? hit.title : hit.url}',
                  style: theme.textTheme.bodySmall?.copyWith(
                    fontWeight: FontWeight.w600,
                    color: theme.colorScheme.onSurface,
                  ),
                ),
                if (hit.url.isNotEmpty)
                  InkWell(
                    onTap: () => _openHttpUrl(hit.url),
                    child: Text(
                      hit.url,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.labelSmall?.copyWith(
                        fontFamily: ThemeConstants.monospaceFontFamily,
                        fontFamilyFallback:
                            ThemeConstants.monospaceFontFallback,
                        color: theme.colorScheme.primary,
                      ),
                    ),
                  ),
                if (hit.snippet.isNotEmpty)
                  Padding(
                    padding: const EdgeInsets.only(top: 2.0),
                    child: Text(
                      hit.snippet,
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                  ),
              ],
            ),
          ),
      ],
    );
  }

  Future<void> _openHttpUrl(String rawUrl) async {
    final Uri? uri = Uri.tryParse(rawUrl);
    if (uri == null || (uri.scheme != 'https' && uri.scheme != 'http')) {
      return;
    }
    try {
      await UrlLauncherService.launch(
        uri,
        mode: UrlLaunchMode.externalApplication,
      );
    } on Object catch (err) {
      debugPrint('[ToolResultView] failed to open URL $rawUrl: $err');
    }
  }

  Widget _buildResultHeaderRow(
    BuildContext context,
    ThemeData theme, {
    required String copyText,
    required bool isExternalUntrusted,
  }) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: <Widget>[
        Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Text(
              StringConstants.toolResult,
              style: theme.textTheme.labelSmall?.copyWith(
                fontSize: 10.5,
                height: 1.1,
                fontWeight: FontWeight.bold,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            if (isExternalUntrusted) ...<Widget>[
              const SizedBox(width: LayoutConstants.spacingSmall),
              Text(
                StringConstants.toolExternalSourceBadge,
                style: theme.textTheme.labelSmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant.withValues(
                    alpha: 0.72,
                  ),
                  fontSize: 10.5,
                  height: 1.1,
                ),
              ),
            ],
          ],
        ),
        Tooltip(
          message: StringConstants.copyMessage,
          child: InkWell(
            key: const Key(
              ComposerAndCardActionConstants.toolResultCopyButtonKey,
            ),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
            onTap: () {
              Clipboard.setData(ClipboardData(text: copyText));
              NotificationCoordinator.notifyFromSnackBar(
                context,
                SnackBar(
                  content: const Text(StringConstants.copiedToClipboard),
                  duration: ThemeConstants.snackBarDisplayDuration,
                ),
              );
            },
            child: Padding(
              padding: const EdgeInsets.all(2.0),
              child: Icon(
                Icons.copy_rounded,
                size: 13.0,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildExpandFooter(int itemCount, {required bool isSearchList}) {
    return Align(
      alignment: Alignment.centerLeft,
      child: TextButton.icon(
        key:
            const Key(ComposerAndCardActionConstants.toolResultExpandButtonKey),
        onPressed: () {
          setState(() {
            _isExpanded = !_isExpanded;
          });
        },
        icon: Icon(
          _isExpanded ? Icons.expand_less : Icons.expand_more,
          size: LayoutConstants.iconSizeSmall,
        ),
        label: _isExpanded
            ? const Text(StringConstants.showLessOutput)
            : Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  const Text(StringConstants.showFullOutput),
                  const SizedBox(width: LayoutConstants.spacingTiny),
                  Text(
                    isSearchList
                        ? '($itemCount results)'
                        : '($itemCount${ComposerAndCardActionConstants.linesSuffix}',
                  ),
                ],
              ),
      ),
    );
  }

  Widget _buildDecodedOrPlainContent(
    BuildContext context,
    ThemeData theme, {
    required Object? decodedJson,
    required String plainText,
  }) {
    if (decodedJson is Map<String, dynamic>) {
      return _buildJsonTable(context, decodedJson);
    }
    if (decodedJson != null) {
      final String pretty =
          const JsonEncoder.withIndent('  ').convert(decodedJson);
      return Text(
        pretty,
        style: theme.textTheme.bodySmall?.copyWith(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
        ),
      );
    }
    return Text(
      plainText,
      style: theme.textTheme.bodySmall?.copyWith(
        fontFamily: ThemeConstants.monospaceFontFamily,
        fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      ),
    );
  }

  Widget _buildJsonTable(BuildContext context, Map<String, dynamic> data) {
    final ThemeData theme = Theme.of(context);
    final List<ToolPayloadField> entries = data.entries
        .map(
          (MapEntry<String, dynamic> entry) => ToolPayloadField(
            label: ToolPayloadPreview.fieldsFromMap(
              <String, dynamic>{entry.key: entry.value},
            ).first.label,
            value: _formatPrettyFieldValue(entry.value),
          ),
        )
        .toList(growable: false);

    return Table(
      columnWidths: const <int, TableColumnWidth>{
        0: IntrinsicColumnWidth(),
        1: FlexColumnWidth(),
      },
      defaultVerticalAlignment: TableCellVerticalAlignment.top,
      children: entries.map((ToolPayloadField field) {
        final TextStyle? valueStyle = theme.textTheme.bodySmall?.copyWith(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
        );
        return TableRow(
          children: <Widget>[
            Padding(
              padding: const EdgeInsets.only(
                right: LayoutConstants.spacingMedium,
                bottom: LayoutConstants.spacingTiny,
              ),
              child: Text(
                field.label,
                style: theme.textTheme.bodySmall?.copyWith(
                  fontWeight: FontWeight.w600,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ),
            Padding(
              padding: const EdgeInsets.only(
                bottom: LayoutConstants.spacingTiny,
              ),
              child: ToolPayloadPreview.isFoldable(field.value)
                  ? FoldablePayloadValue(value: field.value, style: valueStyle)
                  : Text(field.value, style: valueStyle),
            ),
          ],
        );
      }).toList(),
    );
  }

  static String _formatPrettyFieldValue(Object? value) => switch (value) {
        null => '',
        final String text => text,
        final num number => number.toString(),
        final bool flag => flag.toString(),
        _ => const JsonEncoder.withIndent('  ').convert(value),
      };
}

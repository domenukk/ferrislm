import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/services/url_launcher_service.dart';

/// Strongly-typed categories for fenced ```` ```card ```` structured blocks.
enum SmartCardKind {
  price('price', 'Price', Icons.sell_outlined),
  quote('quote', 'Quote', Icons.format_quote_rounded),
  compare('compare', 'Compare', Icons.compare_arrows_rounded),
  recipe('recipe', 'Recipe', Icons.restaurant_menu_outlined),
  place('place', 'Place', Icons.place_outlined),
  document('document', 'Document', Icons.description_outlined),
  summary('summary', 'Summary', Icons.summarize_outlined);

  final String wireName, label;
  final IconData icon;
  const SmartCardKind(this.wireName, this.label, this.icon);

  static SmartCardKind? tryFromWireName(String raw) {
    final String norm = raw.trim().toLowerCase();
    for (final SmartCardKind kind in SmartCardKind.values) {
      if (kind.wireName == norm) return kind;
    }
    return null;
  }
}

/// Grounding status for a structurally valid [GroundedSmartCardData].
enum SmartCardGroundingStatus {
  verified('Verified'),
  unverified('Unverified');

  final String label;
  const SmartCardGroundingStatus(this.label);
}

/// Structured metric row inside a [GroundedSmartCardData].
@immutable
class SmartCardMetric {
  final String label, value;
  final String? unit, reference;
  const SmartCardMetric(
      {required this.label, required this.value, this.unit, this.reference});
}

/// Action link rendered at the bottom of a [GroundedSmartCardData].
@immutable
class SmartCardAction {
  final String label;
  final String? url;
  const SmartCardAction({required this.label, this.url});
}

/// Strongly-typed payload for a fenced ```` ```card ```` JSON block.
@immutable
class GroundedSmartCardData {
  final SmartCardKind kind;
  final String title;
  final String? subtitle, body, source;
  final List<SmartCardMetric> metrics;
  final List<SmartCardAction> actions;

  const GroundedSmartCardData({
    required this.kind,
    required this.title,
    this.subtitle,
    this.body,
    this.source,
    this.metrics = const <SmartCardMetric>[],
    this.actions = const <SmartCardAction>[],
  });
}

/// Exhaustive outcome of parsing and grounding a fenced ```` ```card ```` block.
sealed class SmartCardParseResult {
  const SmartCardParseResult();
}

/// Valid card JSON whose numbers matched source (`verified`) or had no source (`unverified`).
final class SmartCardValid extends SmartCardParseResult {
  final GroundedSmartCardData data;
  final SmartCardGroundingStatus groundingStatus;
  const SmartCardValid(this.data, {required this.groundingStatus});
}

/// Valid card JSON containing metric numbers missing from `groundingSourceText`.
final class SmartCardUnverifiedNumbers extends SmartCardParseResult {
  final GroundedSmartCardData data;
  final List<String> unverifiedTokens;
  const SmartCardUnverifiedNumbers(
      {required this.data, required this.unverifiedTokens});
}

/// Malformed JSON or schema violation inside a fenced ```` ```card ```` block.
final class SmartCardInvalidJson extends SmartCardParseResult {
  final String errorMessage;
  const SmartCardInvalidJson(this.errorMessage);
}

/// Parser and strict source-number grounding validator for ```` ```card ```` JSON.
abstract final class GroundedSmartCardValidator {
  /// Canonical Markdown fence info string for grounded smart cards (`card`).
  static const String fenceLanguage = 'card';

  /// Canonical opening fence marker for grounded smart cards (```` ```card ````).
  static const String fenceMarker = '```$fenceLanguage';

  static final RegExp _cardFenceRe = RegExp(
    '(?:`{3,}|~{3,})[ \\t]*$fenceLanguage\\b',
    caseSensitive: false,
  );

  static const String _groundingLineSeparator = '\n';
  static const String _kKind = 'kind',
      _kTitle = 'title',
      _kSubtitle = 'subtitle';
  static const String _kBody = 'body',
      _kSource = 'source',
      _kMetrics = 'metrics';
  static const String _kActions = 'actions',
      _kLabel = 'label',
      _kValue = 'value';
  static const String _kUnit = 'unit', _kReference = 'reference', _kUrl = 'url';
  static const String _percent = '%', _minus = '-';
  static final RegExp _numericRe =
      RegExp(r'-?(?:\d{1,3}(?:[,\u00A0]\d{3})+(?!\d)|\d+)(?:\.\d+)?(?:\s*%)?');
  static final RegExp _spaceGroupedRe =
      RegExp(r'-?\d{1,3}(?: \d{3})+(?!\d)(?:\.\d+)?(?:\s*%)?');
  static final RegExp _stripSepRe = RegExp(r'[,\s]+');

  static bool _isAsciiAlnum(int u) =>
      (u >= 0x30 && u <= 0x39) ||
      (u >= 0x41 && u <= 0x5A) ||
      (u >= 0x61 && u <= 0x7A);

  /// Strips commas and whitespace so `"1,240"` and `"1240"` compare identically.
  static String normalizeNumericToken(String raw) =>
      raw.replaceAll(_stripSepRe, '');

  static List<String> _extractByPattern(String text, RegExp pattern) {
    final List<String> tokens = <String>[];
    for (final RegExpMatch m in pattern.allMatches(text)) {
      String tok = m.group(0)!.trim();
      if (tok.startsWith(_minus) &&
          m.start > 0 &&
          _isAsciiAlnum(text.codeUnitAt(m.start - 1))) {
        tok = tok.substring(1);
      }
      if (tok.isNotEmpty) tokens.add(tok);
    }
    return tokens;
  }

  /// Extracts all numeric tokens (e.g. `12.99`, `1,240`, `4.5%`) in order.
  static List<String> extractNumericTokens(String text) =>
      _extractByPattern(text, _numericRe);

  static Set<String> _extractSourceNumbers(String sourceText) {
    final Set<String> out = <String>{};
    for (final String tok in <String>[
      ...extractNumericTokens(sourceText),
      ..._extractByPattern(sourceText, _spaceGroupedRe),
    ]) {
      final String norm = normalizeNumericToken(tok);
      if (norm.isEmpty) continue;
      out.add(norm);
      if (norm.endsWith(_percent) && norm.length > 1) {
        out.add(norm.substring(0, norm.length - 1));
      }
    }
    return out;
  }

  static String _reqStr(Map<String, Object?> obj, String key, String ctx) {
    final Object? raw = obj[key];
    if (raw is! String || raw.trim().isEmpty) {
      throw FormatException('$ctx requires a non-empty "$key" string.');
    }
    return raw.trim();
  }

  static String? _optStr(Map<String, Object?> obj, String key) {
    final Object? raw = obj[key];
    if (raw == null) return null;
    if (raw is! String) throw FormatException('Field "$key" must be a string.');
    final String trimmed = raw.trim();
    return trimmed.isEmpty ? null : trimmed;
  }

  static SmartCardKind _parseKind(Object? raw) {
    if (raw == null) return SmartCardKind.summary;
    if (raw is! String) {
      throw const FormatException('Field "kind" must be a string.');
    }
    return SmartCardKind.tryFromWireName(raw) ??
        (throw FormatException('Unsupported card kind "$raw".'));
  }

  static List<T> _parseArray<T>(
    Object? raw,
    String field,
    T Function(Map<String, Object?> item, int index) parseItem,
  ) {
    if (raw == null) return List<T>.empty();
    if (raw is! List<Object?>) {
      throw FormatException('Field "$field" must be a JSON array.');
    }
    final List<T> out = <T>[];
    for (int i = 0; i < raw.length; i++) {
      final Object? item = raw[i];
      if (item is! Map<String, Object?>) {
        throw FormatException('Item at $field[$i] must be a JSON object.');
      }
      out.add(parseItem(item, i));
    }
    return List<T>.unmodifiable(out);
  }

  /// Parses [rawJson] and verifies every metric number against [groundingSourceText].
  static SmartCardParseResult parseAndValidate(String rawJson,
      {String? groundingSourceText}) {
    final GroundedSmartCardData data;
    try {
      final Object? decoded = jsonDecode(rawJson);
      if (decoded is! Map<String, Object?>) {
        return const SmartCardInvalidJson('Card block must be a JSON object.');
      }
      data = GroundedSmartCardData(
        kind: _parseKind(decoded[_kKind]),
        title: _reqStr(decoded, _kTitle, 'Card'),
        subtitle: _optStr(decoded, _kSubtitle),
        body: _optStr(decoded, _kBody),
        source: _optStr(decoded, _kSource),
        metrics: _parseArray<SmartCardMetric>(decoded[_kMetrics], _kMetrics,
            (item, i) {
          final String valStr = switch (item[_kValue]) {
            String s when s.trim().isNotEmpty => s.trim(),
            num n => n.toString(),
            _ => throw FormatException(
                'Metric[$i] requires string or numeric "$_kValue".'),
          };
          return SmartCardMetric(
            label: _reqStr(item, _kLabel, 'Metric[$i]'),
            value: valStr,
            unit: _optStr(item, _kUnit),
            reference: _optStr(item, _kReference),
          );
        }),
        actions: _parseArray<SmartCardAction>(
          decoded[_kActions],
          _kActions,
          (item, i) => SmartCardAction(
              label: _reqStr(item, _kLabel, 'Action[$i]'),
              url: _optStr(item, _kUrl)),
        ),
      );
    } on FormatException catch (err) {
      return SmartCardInvalidJson(err.message);
    }
    final String sourceText = groundingSourceText?.trim() ?? '';
    if (sourceText.isEmpty) {
      return SmartCardValid(data,
          groundingStatus: SmartCardGroundingStatus.unverified);
    }
    final Set<String> sourceNums = _extractSourceNumbers(sourceText);
    final List<String> unverified = <String>[];
    final Set<String> seen = <String>{};
    for (final SmartCardMetric metric in data.metrics) {
      for (final String tok in extractNumericTokens(metric.value)) {
        if (!sourceNums.contains(normalizeNumericToken(tok)) && seen.add(tok)) {
          unverified.add(tok);
        }
      }
    }
    return unverified.isNotEmpty
        ? SmartCardUnverifiedNumbers(
            data: data, unverifiedTokens: List<String>.unmodifiable(unverified))
        : SmartCardValid(data,
            groundingStatus: SmartCardGroundingStatus.verified);
  }
}

/// Collects non-empty trimmed tool output previews for numeric grounding when
/// [content] contains a fenced ```` ```card ```` block, or returns `null`.
String? collectSmartCardToolGroundingSource(
  String content,
  Iterable<String?> resultPreviews,
) {
  if (resultPreviews.isEmpty ||
      !GroundedSmartCardValidator._cardFenceRe.hasMatch(content)) {
    return null;
  }
  final StringBuffer buffer = StringBuffer();
  for (final String? rawPreview in resultPreviews) {
    final String? preview = rawPreview?.trim();
    if (preview != null && preview.isNotEmpty) {
      if (buffer.isNotEmpty) {
        buffer.write(GroundedSmartCardValidator._groundingLineSeparator);
      }
      buffer.write(preview);
    }
  }
  return buffer.isEmpty ? null : buffer.toString();
}

/// Borderless, warm-tonal grounded smart card widget for fenced ```` ```card ````
/// JSON blocks with strict numeric source verification.
class GroundedSmartCardView extends StatelessWidget {
  static const Key cardKey = Key('grounded_smart_card');
  static const Key groundingStatusKey = Key('smart_card_grounding_status');
  static const Key unverifiedNumbersNoticeKey =
      Key('smart_card_unverified_numbers_notice');
  static const Key invalidJsonNoticeKey = Key('smart_card_invalid_json_notice');
  static const String _unverifiedTitle = 'Unverified source numbers';
  static const String _invalidTitle = 'Invalid card block';
  static const Set<String> _allowedSchemes = <String>{'http', 'https'};

  final String rawJson;
  final String? groundingSourceText;
  final Widget? rawCodeFallback;

  const GroundedSmartCardView(
      {super.key,
      required this.rawJson,
      this.groundingSourceText,
      this.rawCodeFallback});

  Future<void> _openActionUrl(String rawUrl) async {
    final Uri? uri = Uri.tryParse(rawUrl.trim());
    if (uri == null || !_allowedSchemes.contains(uri.scheme)) {
      debugPrint('[GroundedSmartCardView] Rejected non-HTTP URL: $rawUrl');
      return;
    }
    try {
      final bool ok = await UrlLauncherService.launch(
        uri,
        mode: UrlLaunchMode.externalApplication,
      );
      if (!ok) debugPrint('[GroundedSmartCardView] Failed to launch: $uri');
    } on Object catch (error, stackTrace) {
      debugPrint(
          '[GroundedSmartCardView] launchUrl error: $error\n$stackTrace');
    }
  }

  Widget _surface(ColorScheme colors, {Key? key, required Widget child}) =>
      Container(
        key: key,
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        decoration: BoxDecoration(
          color: colors.surfaceContainerLow,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        ),
        child: child,
      );

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return switch (GroundedSmartCardValidator.parseAndValidate(rawJson,
        groundingSourceText: groundingSourceText)) {
      SmartCardValid(:final data, :final groundingStatus) =>
        _buildValidCard(theme, data, groundingStatus),
      SmartCardUnverifiedNumbers(:final data, :final unverifiedTokens) =>
        _buildFallback(
          theme,
          noticeKey: unverifiedNumbersNoticeKey,
          title: _unverifiedTitle,
          detail:
              'Hidden from "${data.title}" — not found in source: ${unverifiedTokens.join(', ')}',
        ),
      SmartCardInvalidJson(:final errorMessage) => _buildFallback(
          theme,
          noticeKey: invalidJsonNoticeKey,
          title: _invalidTitle,
          detail: errorMessage,
        ),
    };
  }

  Widget _buildValidCard(ThemeData theme, GroundedSmartCardData data,
      SmartCardGroundingStatus status) {
    final ColorScheme colors = theme.colorScheme;
    final TextStyle? muted =
        theme.textTheme.labelSmall?.copyWith(color: colors.onSurfaceVariant);
    final TextStyle? bodyMuted =
        theme.textTheme.bodySmall?.copyWith(color: colors.onSurfaceVariant);
    final ButtonStyle actionStyle = TextButton.styleFrom(
      foregroundColor: colors.onSurfaceVariant,
      visualDensity: VisualDensity.compact,
      padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingSmall,
          vertical: LayoutConstants.spacingTiny),
      minimumSize: Size.zero,
      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
    );
    return _surface(
      colors,
      key: cardKey,
      child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Row(children: <Widget>[
              Icon(data.kind.icon,
                  size: LayoutConstants.iconSizeSmall,
                  color: colors.onSurfaceVariant),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                  child: Text(data.title,
                      style: theme.textTheme.titleSmall
                          ?.copyWith(fontWeight: FontWeight.w600))),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Text(status.label, key: groundingStatusKey, style: muted),
            ]),
            if (data.subtitle != null)
              Padding(
                  padding:
                      const EdgeInsets.only(top: LayoutConstants.spacingMicro),
                  child: Text(data.subtitle!, style: bodyMuted)),
            if (data.body != null)
              Padding(
                  padding:
                      const EdgeInsets.only(top: LayoutConstants.spacingSmall),
                  child: Text(data.body!, style: theme.textTheme.bodyMedium)),
            if (data.metrics.isNotEmpty)
              Padding(
                padding:
                    const EdgeInsets.only(top: LayoutConstants.spacingSmall),
                child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      for (int i = 0; i < data.metrics.length; i++) ...<Widget>[
                        if (i > 0)
                          Divider(
                            height: LayoutConstants.spacingMedium,
                            thickness: LayoutConstants.resizeDividerWidth,
                            color: colors.outlineVariant.withValues(
                                alpha: ThemeConstants.dividerOpacity),
                          ),
                        Row(
                            crossAxisAlignment: CrossAxisAlignment.baseline,
                            textBaseline: TextBaseline.alphabetic,
                            children: <Widget>[
                              Expanded(
                                child: Column(
                                    crossAxisAlignment:
                                        CrossAxisAlignment.start,
                                    mainAxisSize: MainAxisSize.min,
                                    children: <Widget>[
                                      Text(data.metrics[i].label,
                                          style: bodyMuted),
                                      if (data.metrics[i].reference != null)
                                        Text(data.metrics[i].reference!,
                                            style: muted),
                                    ]),
                              ),
                              const SizedBox(
                                  width: LayoutConstants.spacingMedium),
                              Text(
                                data.metrics[i].unit != null
                                    ? '${data.metrics[i].value} ${data.metrics[i].unit}'
                                    : data.metrics[i].value,
                                textAlign: TextAlign.right,
                                style: theme.textTheme.bodyMedium?.copyWith(
                                  fontWeight: FontWeight.w600,
                                  color: colors.onSurface,
                                  fontFeatures: const <FontFeature>[
                                    FontFeature.tabularFigures()
                                  ],
                                ),
                              ),
                            ]),
                      ],
                    ]),
              ),
            if (data.source != null)
              Padding(
                  padding:
                      const EdgeInsets.only(top: LayoutConstants.spacingSmall),
                  child: Text('Source: ${data.source!}', style: muted)),
            if (data.actions.isNotEmpty)
              Padding(
                padding:
                    const EdgeInsets.only(top: LayoutConstants.spacingSmall),
                child: Wrap(
                    spacing: LayoutConstants.spacingSmall,
                    runSpacing: LayoutConstants.spacingTiny,
                    children: <Widget>[
                      for (final SmartCardAction action in data.actions)
                        TextButton.icon(
                          style: actionStyle,
                          icon: const Icon(Icons.open_in_new_rounded,
                              size: LayoutConstants.iconSizeMiniExtra),
                          label: Text(action.label),
                          onPressed: action.url != null
                              ? () => unawaited(_openActionUrl(action.url!))
                              : null,
                        ),
                    ]),
              ),
          ]),
    );
  }

  Widget _buildFallback(ThemeData theme,
      {required Key noticeKey, required String title, required String detail}) {
    final ColorScheme colors = theme.colorScheme;
    return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          _surface(
            colors,
            key: noticeKey,
            child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  Icon(Icons.warning_amber_rounded,
                      size: LayoutConstants.iconSizeSmall,
                      color: colors.onSurfaceVariant),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  Expanded(
                    child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        mainAxisSize: MainAxisSize.min,
                        children: <Widget>[
                          Text(title,
                              style: theme.textTheme.labelMedium
                                  ?.copyWith(fontWeight: FontWeight.w600)),
                          const SizedBox(height: LayoutConstants.spacingMicro),
                          Text(detail,
                              style: theme.textTheme.bodySmall
                                  ?.copyWith(color: colors.onSurfaceVariant)),
                        ]),
                  ),
                ]),
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          rawCodeFallback ??
              _surface(
                colors,
                child: SelectableText(
                  rawJson,
                  style: theme.textTheme.bodySmall?.copyWith(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  ),
                ),
              ),
        ]);
  }
}

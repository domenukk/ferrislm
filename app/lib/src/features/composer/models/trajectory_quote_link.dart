import 'package:flutter/foundation.dart';

/// Strongly-typed model representing a Markdown trajectory quote link:
/// `[“<snippet>”](trajectory://<message_id>?text=<url_encoded_text>&turn=<turn_number>&role=<role_name>)`.
///
/// Preserves standard Markdown link syntax so copy-and-paste between messages,
/// external editors, and the composer input round-trips without losing structure.
@immutable
class TrajectoryQuoteLink {
  /// URI scheme used for inline trajectory quote links.
  static const String scheme = 'trajectory';

  /// Prefix for matching trajectory URIs.
  static const String schemePrefix = 'trajectory://';

  /// Maximum character length for the visible display snippet inside `[...]`.
  static const int maxDisplaySnippetChars = 48;

  /// Regular expression matching CommonMark Markdown links targeting `trajectory://`.
  static final RegExp markdownLinkPattern = RegExp(
    r'\[([^\]]+)\]\((trajectory://[^\s)]+)\)',
  );

  /// Target message identifier in the trajectory.
  final String messageId;

  /// Optional 1-based turn number in the conversation.
  final int? turnNumber;

  /// Role display name of the quoted turn (e.g. `Assistant`, `User`).
  final String roleName;

  /// Full unencoded quoted text extracted from the selection.
  final String fullText;

  /// Short visible label rendered inside `[...]`.
  final String displayLabel;

  /// Raw URI string (`trajectory://...`).
  final String uriString;

  const TrajectoryQuoteLink({
    required this.messageId,
    required this.turnNumber,
    required this.roleName,
    required this.fullText,
    required this.displayLabel,
    required this.uriString,
  });

  /// Canonical Markdown representation `[displayLabel](uriString)` suitable for copy & paste.
  String get rawMarkdown => '[$displayLabel]($uriString)';

  /// Short provenance badge text (e.g., `Turn #3 · Assistant` or `Assistant`).
  String get provenanceLabel =>
      turnNumber != null ? 'Turn #$turnNumber · $roleName' : roleName;

  /// Formats a selected text slice from a trajectory message into a canonical Markdown link.
  static String formatMarkdown({
    required String messageId,
    int? turnNumber,
    required String roleName,
    required String selectedText,
  }) {
    return TrajectoryQuoteLink.fromSelection(
      messageId: messageId,
      turnNumber: turnNumber,
      roleName: roleName,
      selectedText: selectedText,
    ).rawMarkdown;
  }

  /// Constructs a [TrajectoryQuoteLink] from a user text selection.
  factory TrajectoryQuoteLink.fromSelection({
    required String messageId,
    int? turnNumber,
    required String roleName,
    required String selectedText,
  }) {
    final normalized = _normalizeWhitespace(selectedText);
    final snippet = _truncateSnippet(
      normalized.isEmpty ? selectedText.trim() : normalized,
      maxChars: maxDisplaySnippetChars,
    );
    final sanitizedSnippet = snippet.replaceAll('[', '(').replaceAll(']', ')');
    final displayLabel = '“$sanitizedSnippet”';
    final safeMessageId = messageId.trim().isEmpty ? 'msg' : messageId.trim();
    final encodedId = _encodeUriTargetPart(safeMessageId);
    final queryParams = <String, String>{
      'text': selectedText.trim(),
      if (turnNumber != null) 'turn': turnNumber.toString(),
      if (roleName.trim().isNotEmpty) 'role': roleName.trim(),
    };
    final query = queryParams.entries
        .map(
          (e) =>
              '${_encodeUriQueryPart(e.key)}=${_encodeUriQueryPart(e.value)}',
        )
        .join('&');
    final uriString = '$schemePrefix$encodedId?$query';

    return TrajectoryQuoteLink(
      messageId: safeMessageId,
      turnNumber: turnNumber,
      roleName: roleName.trim().isEmpty ? 'Message' : roleName.trim(),
      fullText: selectedText.trim(),
      displayLabel: displayLabel,
      uriString: uriString,
    );
  }

  /// Attempts to parse a [TrajectoryQuoteLink] from a Markdown link's `label` and `uriString`.
  ///
  /// Splits raw `trajectory://<encoded_id>?<query>` directly instead of relying on RFC 3986
  /// `Uri.host`, which would lowercase uppercase message IDs, strip `:port` suffixes, or reject colons.
  static TrajectoryQuoteLink? tryParse(String label, String uriString) {
    final trimmedUri = uriString.trim();
    if (!trimmedUri.startsWith(schemePrefix) ||
        trimmedUri.contains(RegExp(r'\s'))) {
      return null;
    }

    final String remainder = trimmedUri.substring(schemePrefix.length);
    final int hashIdx = remainder.indexOf('#');
    final String withoutFragment =
        hashIdx >= 0 ? remainder.substring(0, hashIdx) : remainder;
    final int qIdx = withoutFragment.indexOf('?');
    final String rawIdPart =
        qIdx >= 0 ? withoutFragment.substring(0, qIdx) : withoutFragment;
    final String rawQueryPart =
        qIdx >= 0 ? withoutFragment.substring(qIdx + 1) : '';

    String decodedId = rawIdPart.trim();
    if (decodedId.startsWith('/')) {
      decodedId = decodedId.replaceFirst(RegExp(r'^/+'), '');
    }
    if (decodedId.endsWith('/')) {
      decodedId = decodedId.replaceFirst(RegExp(r'/+$'), '');
    }
    try {
      decodedId = Uri.decodeComponent(decodedId).trim();
    } on ArgumentError {
      return null;
    }

    Map<String, String> queryParams = const <String, String>{};
    if (rawQueryPart.isNotEmpty) {
      try {
        queryParams = Uri.splitQueryString(rawQueryPart);
      } on FormatException {
        return null;
      } on ArgumentError {
        return null;
      }
    }

    final String explicitId = queryParams['id']?.trim() ?? '';
    final String messageId = explicitId.isNotEmpty
        ? explicitId
        : (decodedId.isNotEmpty ? decodedId : 'msg');

    final decodedText = queryParams['text']?.trim();
    final turnStr = queryParams['turn'];
    final turnNumber = turnStr != null ? int.tryParse(turnStr) : null;
    final roleName = queryParams['role']?.trim();

    final cleanLabel = label.trim().isEmpty ? '“Quote”' : label.trim();
    final strippedLabel =
        cleanLabel.replaceAll(RegExp(r'^[“"]|[”"]$'), '').trim();

    return TrajectoryQuoteLink(
      messageId: messageId,
      turnNumber: turnNumber,
      roleName:
          (roleName != null && roleName.isNotEmpty) ? roleName : 'Trajectory',
      fullText: (decodedText != null && decodedText.isNotEmpty)
          ? decodedText
          : strippedLabel,
      displayLabel: cleanLabel,
      uriString: trimmedUri,
    );
  }

  /// Extracts all [TrajectoryQuoteLink] occurrences embedded in a Markdown string.
  static List<TrajectoryQuoteLink> extractAll(String markdown) {
    if (markdown.isEmpty || !markdown.contains(schemePrefix)) {
      return const <TrajectoryQuoteLink>[];
    }
    final results = <TrajectoryQuoteLink>[];
    for (final match in markdownLinkPattern.allMatches(markdown)) {
      final label = match.group(1);
      final uriStr = match.group(2);
      if (label != null && uriStr != null) {
        final parsed = tryParse(label, uriStr);
        if (parsed != null) {
          results.add(parsed);
        }
      }
    }
    return results;
  }

  /// Removes a specific [TrajectoryQuoteLink] from [markdown] while tidying surrounding whitespace.
  static String removeFromMarkdown(String markdown, TrajectoryQuoteLink link) {
    final updated = markdown.replaceFirst(link.rawMarkdown, '');
    return updated.replaceAll(RegExp(r' {2,}'), ' ').trimLeft();
  }

  /// Strips all valid `trajectory://` Markdown links from [markdown] so the visible
  /// text field remains clean while [TrajectoryLinkChip] pills render in the tray,
  /// leaving any unparseable links untouched.
  static String stripAllFromMarkdown(String markdown) {
    if (markdown.isEmpty || !markdown.contains(schemePrefix)) {
      return markdown;
    }
    final StringBuffer out = StringBuffer();
    int cursor = 0;
    for (final RegExpMatch match in markdownLinkPattern.allMatches(markdown)) {
      final String? label = match.group(1);
      final String? uriStr = match.group(2);
      final bool isValid =
          label != null && uriStr != null && tryParse(label, uriStr) != null;
      if (!isValid) {
        continue;
      }
      out.write(markdown.substring(cursor, match.start));
      int end = match.end;
      if (end < markdown.length &&
          (markdown.codeUnitAt(end) == 0x20 ||
              markdown.codeUnitAt(end) == 0x0A)) {
        end++;
      }
      cursor = end;
    }
    out.write(markdown.substring(cursor));
    final String cleaned = out.toString();
    if (cleaned.trim().isEmpty) {
      return '';
    }
    return cleaned;
  }

  static String _encodeUriTargetPart(String raw) {
    return Uri.encodeComponent(raw)
        .replaceAll('(', '%28')
        .replaceAll(')', '%29');
  }

  static String _encodeUriQueryPart(String raw) {
    return Uri.encodeQueryComponent(raw)
        .replaceAll('(', '%28')
        .replaceAll(')', '%29');
  }

  static String _normalizeWhitespace(String input) {
    return input
        .split('\n')
        .map((line) => line.trim())
        .where((line) => line.isNotEmpty)
        .join(' ');
  }

  static String _truncateSnippet(String input, {required int maxChars}) {
    if (input.length <= maxChars) {
      return input;
    }
    return '${input.substring(0, maxChars)}…';
  }

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) return true;
    return other is TrajectoryQuoteLink &&
        other.messageId == messageId &&
        other.turnNumber == turnNumber &&
        other.roleName == roleName &&
        other.fullText == fullText &&
        other.displayLabel == displayLabel &&
        other.uriString == uriString;
  }

  @override
  int get hashCode => Object.hash(
        messageId,
        turnNumber,
        roleName,
        fullText,
        displayLabel,
        uriString,
      );
}

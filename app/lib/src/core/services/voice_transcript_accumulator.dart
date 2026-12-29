import 'package:flutter/foundation.dart' show immutable;

@immutable
final class _LeadingRevisionAlignment {
  final int baseOffset;
  final int nextOffset;

  const _LeadingRevisionAlignment({
    required this.baseOffset,
    required this.nextOffset,
  });
}

/// Single segment entry mirrored from a browser `SpeechRecognitionResult`.
@immutable
class SpeechRecognitionSegment {
  final String transcript;
  final bool isFinal;

  const SpeechRecognitionSegment({
    required this.transcript,
    required this.isFinal,
  });
}

/// Pure-Dart Single Source of Truth for assembling and deduplicating streaming
/// speech recognition transcripts across Web, Android, iOS, and desktop engines.
///
/// Separates two distinct merge operations so multi-sentence dictation never
/// erases earlier finalized sentences:
/// - [assembleWebSpeechResults]: merges entries inside a single browser
///   `SpeechRecognitionResultList` snapshot, honoring [SpeechRecognitionSegment.isFinal]
///   so Chrome-for-Android cumulative `results[]`, consecutive duplicates,
///   stale shorter interims, and contiguous leading-word/contraction revisions
///   collapse without dropping distinct finalized sentences.
/// - [appendCommittedSegment]: joins a new post-restart recognition session or
///   finalized desktop utterance onto an already-committed transcript without
///   ever replacing earlier committed sentences due to shared interior words or
///   suppressing new post-pause phrases that begin like the first sentence.
abstract final class VoiceTranscriptAccumulator {
  static const int _minWordOverlapForStitch = 2;
  static const int _minContiguousTailWordsForRevision = 2;
  static const int _minAnchoredPrefixWordsForRevision = 1;
  static const int _minAnchoredTailWordsForRevision = 1;
  static const int _minWordsForFinalTailDedup = 2;
  static const String _closingPunctuationChars = '.,!?;:)]}';
  static const String _sentenceTerminalChars = '.!?';

  static const Map<String, List<String>> _contractionExpansions =
      <String, List<String>>{
    "i'm": <String>['i', 'am'],
    "i've": <String>['i', 'have'],
    "i'll": <String>['i', 'will'],
    "i'd": <String>['i', 'would'],
    "you're": <String>['you', 'are'],
    "you've": <String>['you', 'have'],
    "you'll": <String>['you', 'will'],
    "we're": <String>['we', 'are'],
    "we've": <String>['we', 'have'],
    "we'll": <String>['we', 'will'],
    "they're": <String>['they', 'are'],
    "they've": <String>['they', 'have'],
    "they'll": <String>['they', 'will'],
    "he's": <String>['he', 'is'],
    "she's": <String>['she', 'is'],
    "it's": <String>['it', 'is'],
    "that's": <String>['that', 'is'],
    "there's": <String>['there', 'is'],
    "what's": <String>['what', 'is'],
    "who's": <String>['who', 'is'],
    "let's": <String>['let', 'us'],
    "isn't": <String>['is', 'not'],
    "aren't": <String>['are', 'not'],
    "wasn't": <String>['was', 'not'],
    "weren't": <String>['were', 'not'],
    "don't": <String>['do', 'not'],
    "doesn't": <String>['does', 'not'],
    "didn't": <String>['did', 'not'],
    "can't": <String>['can', 'not'],
    'cannot': <String>['can', 'not'],
    "won't": <String>['will', 'not'],
    "wouldn't": <String>['would', 'not'],
    "couldn't": <String>['could', 'not'],
    "shouldn't": <String>['should', 'not'],
    "haven't": <String>['have', 'not'],
    "hasn't": <String>['has', 'not'],
    "hadn't": <String>['had', 'not'],
  };

  static final RegExp _whitespacePattern = RegExp(r'\s+');
  static final RegExp _nonWordComparisonPattern =
      RegExp(r"[^\p{L}\p{N}']+", unicode: true);

  /// Assembles a deduplicated single transcript string from a full browser
  /// `SpeechRecognitionResultList` snapshot, honoring each entry's `isFinal` flag.
  static String assembleWebSpeechResults(
    List<SpeechRecognitionSegment> segments,
  ) {
    String combined = '';
    bool combinedIsFinal = false;
    for (final SpeechRecognitionSegment segment in segments) {
      final String cleaned = _collapseWhitespace(segment.transcript);
      if (cleaned.isEmpty) {
        continue;
      }
      combined = _mergeIntraResultListSegment(
        combined: combined,
        combinedIsFinal: combinedIsFinal,
        next: cleaned,
        nextIsFinal: segment.isFinal,
      );
      combinedIsFinal = segment.isFinal;
    }
    return combined;
  }

  static String _mergeIntraResultListSegment({
    required String combined,
    required bool combinedIsFinal,
    required String next,
    required bool nextIsFinal,
  }) {
    if (combined.isEmpty) {
      return next;
    }

    final List<String> baseNormWords = _normalizedWords(combined);
    final List<String> nextNormWords = _normalizedWords(next);
    if (nextNormWords.isEmpty) {
      return combined.endsWith(next) ? combined : '$combined$next';
    }
    if (baseNormWords.isEmpty) {
      return next;
    }

    final List<String> baseCanonWords =
        _canonicalComparisonWords(baseNormWords);
    final List<String> nextCanonWords =
        _canonicalComparisonWords(nextNormWords);

    // 1. Exact normalized match (including mid-sentence contractions): prefer richer variant.
    if (_wordListsEqual(baseCanonWords, nextCanonWords)) {
      return _preferRicherVariant(
        combined,
        next,
        preferCandidate: nextIsFinal && !combinedIsFinal,
      );
    }

    // 2. Cumulative extension (`next` begins with all canonical words of `combined`).
    if (_startsWithWords(nextCanonWords, baseCanonWords)) {
      return next;
    }

    // 3. Stale shorter cumulative prefix within the same result list.
    //    Always suppress trailing interims; only suppress finalized entries when
    //    `combined` has not already closed a sentence (so distinct finalized
    //    sentences are never dropped).
    if (_startsWithWords(baseCanonWords, nextCanonWords) &&
        (!nextIsFinal || !_endsWithSentenceTerminal(combined))) {
      return combined;
    }

    // 4. Compact alphanumeric check (handles intra-word spacing changes like "to day" -> "today").
    final String baseCompact = _compactAlphaNum(baseNormWords);
    final String nextCompact = _compactAlphaNum(nextNormWords);
    if (baseCompact.isNotEmpty && nextCompact.isNotEmpty) {
      if (baseCompact == nextCompact) {
        return _preferRicherVariant(combined, next);
      }
      if (nextCompact.startsWith(baseCompact)) {
        return next;
      }
      if (baseCompact.startsWith(nextCompact) &&
          (!nextIsFinal || !_endsWithSentenceTerminal(combined))) {
        return combined;
      }
    }

    // 5. Trailing segment already matches `next` verbatim (Chrome Android repeating the last slot).
    if (_endsWithWords(baseCanonWords, nextCanonWords)) {
      return combined;
    }

    // 6. Strict revision check within the same result list (never replacing a closed
    //    finalized sentence with a new finalized one):
    //    (a) Contiguous leading-word or 2<->1 contraction revision
    //        (e.g. "hi how are you doing" -> "high how are you doing today",
    //        or "i am testing the audio" -> "I'm testing the audio input"),
    //    (b) Anchored interior local revision bounded by matching prefix AND suffix
    //        (e.g. "check the test file" -> "check that test file"), OR
    //    (c) Same-head interior word insertion retaining 100% of `combined`'s words
    //        in order (e.g. "I'm testing audio" -> "I'm testing, live audio.").
    final bool canReplaceInPlace = !(combinedIsFinal &&
        nextIsFinal &&
        _endsWithSentenceTerminal(combined));
    if (canReplaceInPlace &&
        (_isContiguousLeadingRevision(baseCanonWords, nextCanonWords) ||
            _isAnchoredInteriorRevision(baseCanonWords, nextCanonWords) ||
            _isSameHeadWordInsertionRevision(baseCanonWords, nextCanonWords))) {
      return next;
    }

    // 7. Multi-word contiguous suffix/prefix overlap stitch.
    return _stitchWithSuffixPrefixOverlap(
      base: combined,
      baseNormWords: baseNormWords,
      next: next,
      nextNormWords: nextNormWords,
    );
  }

  /// Appends a new post-restart recognition session or sequential finalized utterance
  /// ([nextSegment]) onto an already-committed transcript ([committed]).
  ///
  /// Preserves [committed] verbatim unless [nextSegment] starts with the complete
  /// normalized [committed] text (full-session re-emission). Never drops [committed]
  /// on scattered shared words and never suppresses short post-pause interims
  /// (`nextIsFinal == false`) that happen to start like the opening sentence.
  static String appendCommittedSegment(
    String committed,
    String nextSegment, {
    bool nextIsFinal = false,
  }) {
    final String base = _collapseWhitespace(committed);
    final String next = _collapseWhitespace(nextSegment);
    if (base.isEmpty) {
      return next;
    }
    if (next.isEmpty) {
      return base;
    }

    final List<String> baseNormWords = _normalizedWords(base);
    final List<String> nextNormWords = _normalizedWords(next);
    if (nextNormWords.isEmpty) {
      return base.endsWith(next) ? base : '$base$next';
    }
    if (baseNormWords.isEmpty) {
      return next;
    }

    final List<String> baseCanonWords =
        _canonicalComparisonWords(baseNormWords);
    final List<String> nextCanonWords =
        _canonicalComparisonWords(nextNormWords);

    // 1. Exact duplicate of the entire committed transcript (including contractions).
    if (_wordListsEqual(baseCanonWords, nextCanonWords)) {
      return _preferRicherVariant(base, next);
    }

    // 2. Full cumulative re-emission (`next` starts with all committed words).
    if (_startsWithWords(nextCanonWords, baseCanonWords)) {
      return next;
    }

    // 3. Duplicate finalized trailing phrase emitted right across a restart boundary.
    //    Only deduplicate finalized multi-word tails so live post-pause interims
    //    (e.g. starting a second sentence "Fix the..." after "Fix the audio.") stay visible.
    if (nextIsFinal &&
        nextNormWords.length >= _minWordsForFinalTailDedup &&
        _endsWithWords(baseCanonWords, nextCanonWords)) {
      return base;
    }

    // 3b. Unclosed utterance re-emitted across a restart with a single anchored interior revision.
    if (!_endsWithSentenceTerminal(base) &&
        _isAnchoredInteriorRevision(baseCanonWords, nextCanonWords)) {
      return next;
    }

    // 4. Multi-word contiguous suffix/prefix overlap stitch (`"live audio."` + `"live audio. Next."`).
    return _stitchWithSuffixPrefixOverlap(
      base: base,
      baseNormWords: baseNormWords,
      next: next,
      nextNormWords: nextNormWords,
    );
  }

  /// Joins an existing pre-dictation composer [baseDraft] with the authoritative
  /// [sessionTranscript] for the active recording session.
  static String composeWithBaseDraft({
    required String baseDraft,
    required String sessionTranscript,
  }) {
    final String base = baseDraft.trim();
    final String spoken = sessionTranscript.trim();
    if (base.isEmpty) {
      return spoken;
    }
    if (spoken.isEmpty) {
      return base;
    }
    return _joinWithSpacing(base, spoken);
  }

  static String _stitchWithSuffixPrefixOverlap({
    required String base,
    required List<String> baseNormWords,
    required String next,
    required List<String> nextNormWords,
  }) {
    final int overlapWords = _longestSuffixPrefixWordOverlap(
      baseNormWords,
      nextNormWords,
    );
    if (overlapWords >= _minWordOverlapForStitch) {
      final List<String> nextRawWords = next.split(' ');
      if (overlapWords >= nextRawWords.length) {
        return base;
      }
      final String suffix = nextRawWords.sublist(overlapWords).join(' ').trim();
      return suffix.isEmpty ? base : _joinWithSpacing(base, suffix);
    }
    return _joinWithSpacing(base, next);
  }

  static const List<_LeadingRevisionAlignment> _leadingRevisionAlignments =
      <_LeadingRevisionAlignment>[
    _LeadingRevisionAlignment(baseOffset: 1, nextOffset: 1),
    _LeadingRevisionAlignment(baseOffset: 2, nextOffset: 1),
    _LeadingRevisionAlignment(baseOffset: 1, nextOffset: 2),
  ];

  /// Returns `true` when [nextWords] matches the entire tail of [baseWords]
  /// (`>= 2` words) contiguously immediately after a 1-word correction `(1, 1)`
  /// or a 2<->1 contraction revision `(2, 1)` / `(1, 2)`.
  static bool _isContiguousLeadingRevision(
    List<String> baseWords,
    List<String> nextWords,
  ) {
    for (final _LeadingRevisionAlignment alignment
        in _leadingRevisionAlignments) {
      final int tailLen = baseWords.length - alignment.baseOffset;
      if (tailLen < _minContiguousTailWordsForRevision) {
        continue;
      }
      if (alignment.nextOffset + tailLen > nextWords.length) {
        continue;
      }
      bool matches = true;
      for (int i = 0; i < tailLen; i++) {
        if (baseWords[alignment.baseOffset + i] !=
            nextWords[alignment.nextOffset + i]) {
          matches = false;
          break;
        }
      }
      if (matches) {
        return true;
      }
    }
    return false;
  }

  /// Returns `true` when [nextWords] matches a non-empty leading prefix of
  /// [baseWords], differs by a single local `(1, 1)` / `(2, 1)` / `(1, 2)` edit,
  /// and matches the remaining non-empty tail of [baseWords] contiguously.
  ///
  /// Requiring a matching word on *both* sides of the edit prevents collapsing
  /// distinct unclosed phrases sharing an opening (e.g. `"Fix the audio"` vs
  /// `"Fix the video too"`).
  static bool _isAnchoredInteriorRevision(
    List<String> baseWords,
    List<String> nextWords,
  ) {
    final int minLen = baseWords.length < nextWords.length
        ? baseWords.length
        : nextWords.length;
    int prefixLen = 0;
    while (prefixLen < minLen && baseWords[prefixLen] == nextWords[prefixLen]) {
      prefixLen++;
    }
    if (prefixLen < _minAnchoredPrefixWordsForRevision) {
      return false;
    }
    for (final _LeadingRevisionAlignment alignment
        in _leadingRevisionAlignments) {
      final int baseTailStart = prefixLen + alignment.baseOffset;
      final int nextTailStart = prefixLen + alignment.nextOffset;
      final int tailLen = baseWords.length - baseTailStart;
      if (tailLen < _minAnchoredTailWordsForRevision ||
          nextTailStart + tailLen > nextWords.length) {
        continue;
      }
      bool matches = true;
      for (int i = 0; i < tailLen; i++) {
        if (baseWords[baseTailStart + i] != nextWords[nextTailStart + i]) {
          matches = false;
          break;
        }
      }
      if (matches) {
        return true;
      }
    }
    return false;
  }

  static List<String> _canonicalComparisonWords(List<String> normWords) {
    bool hasExpandable = false;
    for (final String word in normWords) {
      if (_contractionExpansions.containsKey(word)) {
        hasExpandable = true;
        break;
      }
    }
    if (!hasExpandable) {
      return normWords;
    }
    final List<String> expanded = <String>[];
    for (final String word in normWords) {
      final List<String>? parts = _contractionExpansions[word];
      if (parts != null) {
        expanded.addAll(parts);
      } else {
        expanded.add(word);
      }
    }
    return expanded;
  }

  /// Returns `true` when [nextWords] starts with the exact same word as [baseWords]
  /// (`>= 2` words) and retains 100% of [baseWords] in order with extra inserted words
  /// (e.g. `"I'm testing audio"` -> `"I'm testing, live audio."`).
  static bool _isSameHeadWordInsertionRevision(
    List<String> baseWords,
    List<String> nextWords,
  ) {
    if (baseWords.length < _minContiguousTailWordsForRevision ||
        nextWords.length <= baseWords.length ||
        baseWords.first != nextWords.first) {
      return false;
    }
    int searchFrom = 1;
    for (int i = 1; i < baseWords.length; i++) {
      final String target = baseWords[i];
      bool found = false;
      for (int j = searchFrom; j < nextWords.length; j++) {
        if (nextWords[j] == target) {
          searchFrom = j + 1;
          found = true;
          break;
        }
      }
      if (!found) {
        return false;
      }
    }
    return true;
  }

  static bool _endsWithSentenceTerminal(String text) =>
      text.isNotEmpty && _sentenceTerminalChars.contains(text[text.length - 1]);

  static String _collapseWhitespace(String input) =>
      input.trim().replaceAll(_whitespacePattern, ' ');

  static List<String> _normalizedWords(String input) {
    final List<String> words = <String>[];
    for (final String raw in input.toLowerCase().split(_whitespacePattern)) {
      final String stripped = raw.replaceAll(_nonWordComparisonPattern, '');
      if (stripped.isNotEmpty) {
        words.add(stripped);
      }
    }
    return words;
  }

  static String _compactAlphaNum(List<String> normWords) =>
      normWords.join().replaceAll("'", '');

  static bool _wordListsEqual(List<String> a, List<String> b) {
    if (a.length != b.length) {
      return false;
    }
    for (int i = 0; i < a.length; i++) {
      if (a[i] != b[i]) {
        return false;
      }
    }
    return true;
  }

  static bool _startsWithWords(List<String> haystack, List<String> prefix) {
    if (prefix.length > haystack.length) {
      return false;
    }
    for (int i = 0; i < prefix.length; i++) {
      if (haystack[i] != prefix[i]) {
        return false;
      }
    }
    return true;
  }

  static bool _endsWithWords(List<String> haystack, List<String> suffix) {
    if (suffix.length > haystack.length) {
      return false;
    }
    final int offset = haystack.length - suffix.length;
    for (int i = 0; i < suffix.length; i++) {
      if (haystack[offset + i] != suffix[i]) {
        return false;
      }
    }
    return true;
  }

  static int _longestSuffixPrefixWordOverlap(
    List<String> baseWords,
    List<String> nextWords,
  ) {
    final int maxLen = baseWords.length < nextWords.length
        ? baseWords.length
        : nextWords.length;
    for (int k = maxLen; k >= 1; k--) {
      bool allMatch = true;
      final int baseOffset = baseWords.length - k;
      for (int i = 0; i < k; i++) {
        if (baseWords[baseOffset + i] != nextWords[i]) {
          allMatch = false;
          break;
        }
      }
      if (allMatch) {
        return k;
      }
    }
    return 0;
  }

  static String _preferRicherVariant(
    String current,
    String candidate, {
    bool preferCandidate = false,
  }) {
    if (preferCandidate) {
      return candidate;
    }
    if (candidate.length > current.length) {
      return candidate;
    }
    if (current.length > candidate.length) {
      final bool candidateContracted =
          candidate.contains("'") && !current.contains("'");
      return candidateContracted ? candidate : current;
    }
    final bool candidateHasUpper = candidate != candidate.toLowerCase();
    final bool currentHasUpper = current != current.toLowerCase();
    if (candidateHasUpper && !currentHasUpper) {
      return candidate;
    }
    return candidate;
  }

  static String _joinWithSpacing(String base, String next) {
    if (next.isNotEmpty && _closingPunctuationChars.contains(next[0])) {
      return '$base$next';
    }
    return '$base $next';
  }
}

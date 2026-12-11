// Shared result checks for the real-FFI on-device integration tests (L172, L173).
//
// Every scenario collects its problems before asserting, so one failing check still leaves the
// full diagnostic trail in the results log.

import 'dart:io';
import 'dart:math';

import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:flutter_test/flutter_test.dart';

import 'device_turn_runner.dart';

/// Sliding window for degenerate-repetition detection.
const int kNgramWindow = 4;

/// Maximum times any word n-gram may repeat before output counts as degenerate.
const int kMaxNgramRepeats = 3;

/// Characters of written file content echoed into a results log.
const int kLoggedContentChars = 400;

/// Store entries kept across the fresh-state reset (installed weights and compiled-shader cache).
const Set<String> kPreservedStoreEntries = <String>{'models', '.cache'};

/// Whether two model identifiers name the same model (ignores case and a Hub `owner/` prefix).
bool sameModel(String a, String b) {
  String norm(String id) => id.split('/').last.toLowerCase();
  return a.isNotEmpty && norm(a) == norm(b);
}

/// Records one turn's metrics and answer text under [label].
void logOutcome(DeviceResultsLog log, String label, DeviceTurnOutcome o) {
  final TurnCompleted? c = o.completed;
  log.record(
      '$label elapsed=${o.elapsedMs}ms failure=${o.failure?.replaceAll('\n', r'\n')} '
      'model=${c?.modelId} prompt_tok=${c?.promptTokens} completion_tok=${c?.completionTokens} '
      'tok_s=${c?.tokensPerSecond.toStringAsFixed(2)} ttft_ms=${c?.ttftMs.toStringAsFixed(1)} '
      'tools=${o.toolCalls.map((ObservedToolCall t) => '${t.toolName}:${t.succeeded}').join(',')} '
      'queued=${o.queuePositions} rss=${c?.peakRssBytes} '
      'max_ngram=${maxNgramRepeats(o.text, kNgramWindow)}');
  log.record('$label text="${o.text.replaceAll('\n', ' ')}"');
}

/// Records every tool call of [o] (name, outcome, arguments and result preview) under [label].
void logToolCalls(DeviceResultsLog log, String label, DeviceTurnOutcome o) {
  for (final ObservedToolCall c in o.toolCalls) {
    log.record('$label tool=${c.toolName} ok=${c.succeeded} '
        'args="${head(c.argumentsJson)}" result="${head(c.resultPreview)}"');
  }
}

/// Appends a problem for every way [o] failed to produce a clean, completed answer.
void checkAnswered(List<String> problems, DeviceTurnOutcome o, String label) {
  if (o.failure != null) {
    problems.add('$label failed: ${o.failure}');
  }
  if (o.completed == null) {
    problems.add('$label did not complete');
  }
  if (o.text.isEmpty) {
    problems.add('$label produced no text');
  }
  if (maxNgramRepeats(o.text, kNgramWindow) > kMaxNgramRepeats) {
    problems.add('$label degenerate repetition');
  }
}

/// Records every problem under [category] and fails the test when there is any.
void expectNoProblems(
    DeviceResultsLog log, String category, List<String> problems) {
  for (final String p in problems) {
    log.record('PROBLEM $category: $p');
  }
  expect(problems, isEmpty, reason: problems.join('\n'));
}

/// Last non-empty path segment of [entity] (its file or directory name).
String entityName(FileSystemEntity entity) {
  final List<String> segments =
      entity.uri.pathSegments.where((String s) => s.isNotEmpty).toList();
  return segments.isEmpty ? '' : segments.last;
}

/// Files under [storeDir] whose path ends with [relativePath], skipping the preserved weights and
/// cache trees and never following links.
List<File> findStoreFiles(String storeDir, String relativePath) {
  final String suffix =
      '${Platform.pathSeparator}${relativePath.replaceAll('/', Platform.pathSeparator)}';
  final List<File> hits = <File>[];
  final Directory root = Directory(storeDir);
  if (!root.existsSync()) {
    return hits;
  }
  for (final FileSystemEntity top in root.listSync(followLinks: false)) {
    if (kPreservedStoreEntries.contains(entityName(top))) {
      continue;
    }
    final Iterable<FileSystemEntity> candidates = top is Directory
        ? top.listSync(recursive: true, followLinks: false)
        : <FileSystemEntity>[top];
    for (final FileSystemEntity e in candidates) {
      if (e is File && e.path.endsWith(suffix)) {
        hits.add(e);
      }
    }
  }
  return hits;
}

/// First [kLoggedContentChars] characters of [s] on one line.
String head(String s) =>
    s.substring(0, min(kLoggedContentChars, s.length)).replaceAll('\n', r'\n');

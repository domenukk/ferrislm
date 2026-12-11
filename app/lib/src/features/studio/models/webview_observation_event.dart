import 'dart:convert';

import 'package:flutter/material.dart';

/// Severity level for console log entries.
enum LogLevel {
  log(label: 'LOG', color: Colors.blueGrey),
  info(label: 'INFO', color: Colors.blue),
  warn(label: 'WARN', color: Colors.amber),
  error(label: 'ERROR', color: Colors.red);

  final String label;
  final Color color;

  const LogLevel({required this.label, required this.color});

  static LogLevel fromString(String raw) {
    switch (raw.trim().toLowerCase()) {
      case 'info':
        return LogLevel.info;
      case 'warn':
      case 'warning':
        return LogLevel.warn;
      case 'error':
      case 'fatal':
        return LogLevel.error;
      case 'log':
      default:
        return LogLevel.log;
    }
  }
}

/// Geometry and metadata for a rendered interactive DOM element.
class DomElementInfo {
  final String tag;
  final String? id;
  final String text;
  final double x;
  final double y;
  final double width;
  final double height;
  final bool isInteractive;
  final bool isVisible;

  const DomElementInfo({
    required this.tag,
    this.id,
    required this.text,
    this.x = 0.0,
    this.y = 0.0,
    this.width = 0.0,
    this.height = 0.0,
    this.isInteractive = true,
    this.isVisible = true,
  });

  String get selector => id != null && id!.isNotEmpty ? '#$id' : tag;

  /// Wire keys of the required visibility flags.
  ///
  /// Both producers (`webview_sandbox_bridge.dart` observation script and
  /// `crates/flm-chat/src/vfs.rs`) always emit these, so they are **required**; a snapshot
  /// element without them is malformed and rejected rather than assumed visible/interactive.
  static const String isInteractiveKey = 'is_interactive';
  static const String isVisibleKey = 'is_visible';

  factory DomElementInfo.fromJson(Map<String, dynamic> json) {
    final rect = json['bounding_box'] as Map<String, dynamic>? ??
        json['rect'] as Map<String, dynamic>? ??
        <String, dynamic>{};
    return DomElementInfo(
      tag: (json['tag'] as String?) ?? 'div',
      id: json['id'] as String?,
      text: (json['text'] as String?) ?? '',
      x: (rect['x'] as num?)?.toDouble() ?? 0.0,
      y: (rect['y'] as num?)?.toDouble() ?? 0.0,
      width: (rect['width'] as num?)?.toDouble() ?? 0.0,
      height: (rect['height'] as num?)?.toDouble() ?? 0.0,
      isInteractive: _requireBool(json, isInteractiveKey),
      isVisible: _requireBool(json, isVisibleKey),
    );
  }

  /// Throws [FormatException] naming [key] when it is absent or not a boolean.
  static bool _requireBool(Map<String, dynamic> json, String key) {
    final Object? value = json[key];
    if (value is bool) {
      return value;
    }
    throw FormatException(
      'DomElementInfo: missing or malformed required field "$key" '
      '(got ${value.runtimeType})',
      value,
    );
  }

  Map<String, dynamic> toJson() => <String, dynamic>{
        'tag': tag,
        'id': id,
        'selector': selector,
        'text': text,
        'bounding_box': <String, dynamic>{
          'x': x,
          'y': y,
          'width': width,
          'height': height,
        },
        'is_interactive': isInteractive,
        'is_visible': isVisible,
      };
}

/// Viewport dimensions of the sandboxed WebView.
class ViewportSize {
  final double width;
  final double height;

  const ViewportSize({required this.width, required this.height});

  factory ViewportSize.fromJson(Map<String, dynamic> json) {
    return ViewportSize(
      width: (json['width'] as num?)?.toDouble() ?? 390.0,
      height: (json['height'] as num?)?.toDouble() ?? 844.0,
    );
  }

  Map<String, dynamic> toJson() => <String, dynamic>{
        'width': width,
        'height': height,
      };
}

/// Base sealed class representing any telemetry event emitted from the WebView JS sandbox.
sealed class WebViewObservationEvent {
  final int timestampMs;

  const WebViewObservationEvent({required this.timestampMs});

  /// Human-readable event description.
  String get summary;

  /// Parses raw JSON string or map payload into a typed [WebViewObservationEvent].
  static WebViewObservationEvent? fromPayload(dynamic raw) {
    if (raw == null) return null;
    try {
      final Map<String, dynamic> map;
      if (raw is String) {
        map = jsonDecode(raw) as Map<String, dynamic>;
      } else if (raw is Map<String, dynamic>) {
        map = raw;
      } else if (raw is Map) {
        map = Map<String, dynamic>.from(raw);
      } else {
        return null;
      }

      final type =
          (map['event_type'] as String?) ?? (map['type'] as String?) ?? '';
      final timestamp = (map['timestamp_ms'] as num?)?.toInt() ??
          DateTime.now().millisecondsSinceEpoch;

      switch (type) {
        case 'console_log':
          return ConsoleLogObservationEvent(
            level: LogLevel.fromString((map['level'] as String?) ?? 'log'),
            message: (map['message'] as String?) ?? '',
            timestampMs: timestamp,
          );
        case 'runtime_error':
          return RuntimeErrorObservationEvent(
            message: (map['message'] as String?) ?? 'Unknown Runtime Error',
            sourceLine: (map['source_line'] as num?)?.toInt() ?? 0,
            sourceColumn: (map['source_column'] as num?)?.toInt() ?? 0,
            sourceUrl: (map['source_url'] as String?) ?? '',
            stackTrace: (map['stack_trace'] as String?) ?? '',
            timestampMs: timestamp,
          );
        case 'unhandled_rejection':
          return UnhandledRejectionObservationEvent(
            message:
                (map['message'] as String?) ?? 'Unhandled Promise Rejection',
            stackTrace: (map['stack_trace'] as String?) ?? '',
            timestampMs: timestamp,
          );
        case 'dom_snapshot':
          final vpMap = map['computed_viewport'] as Map<String, dynamic>? ??
              <String, dynamic>{};
          final rawElems =
              (map['interactive_elements'] as List<dynamic>?) ?? <dynamic>[];
          final elems = rawElems
              .whereType<Map<dynamic, dynamic>>()
              .map((e) => DomElementInfo.fromJson(Map<String, dynamic>.from(e)))
              .toList();
          return DomSnapshotObservationEvent(
            title: (map['title'] as String?) ?? '',
            visibleTextSummary: (map['visible_text_summary'] as String?) ?? '',
            viewportWidth: (vpMap['width'] as num?)?.toDouble() ?? 390.0,
            viewportHeight: (vpMap['height'] as num?)?.toDouble() ?? 844.0,
            overflowDetected: (map['overflow_detected'] as bool?) ?? false,
            interactiveElements: elems,
            timestampMs: timestamp,
          );
        case 'layout_overflow':
          return LayoutOverflowObservationEvent(
            viewportWidth: (map['viewport_width'] as num?)?.toDouble() ?? 390.0,
            scrollWidth: (map['scroll_width'] as num?)?.toDouble() ?? 390.0,
            viewportHeight:
                (map['viewport_height'] as num?)?.toDouble() ?? 844.0,
            scrollHeight: (map['scroll_height'] as num?)?.toDouble() ?? 844.0,
            timestampMs: timestamp,
          );
        case 'navigate':
          return NavigationRequestObservationEvent(
            href: (map['href'] as String?) ?? '',
            timestampMs: timestamp,
          );
        case 'screenshot_captured':
          return ScreenshotCapturedObservationEvent(
            dataUrl: (map['data_url'] as String?) ?? '',
            width: (map['width'] as num?)?.toDouble() ?? 390.0,
            height: (map['height'] as num?)?.toDouble() ?? 844.0,
            timestampMs: timestamp,
          );
        default:
          return null;
      }
    } catch (err, stackTrace) {
      debugPrint(
        'WebViewObservationEvent JSON parse failed: $err\n$stackTrace',
      );
      return null;
    }
  }

  Map<String, dynamic> toJson();
}

/// Standard console log event.
final class ConsoleLogObservationEvent extends WebViewObservationEvent {
  final LogLevel level;
  final String message;

  const ConsoleLogObservationEvent({
    required this.level,
    required this.message,
    required super.timestampMs,
  });

  @override
  String get summary => '[${level.label}] $message';

  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        'event_type': 'console_log',
        'level': level.name,
        'message': message,
        'timestamp_ms': timestampMs,
      };
}

/// Uncaught JavaScript runtime exception (`window.onerror`).
final class RuntimeErrorObservationEvent extends WebViewObservationEvent {
  final String message;
  final int sourceLine;
  final int sourceColumn;
  final String sourceUrl;
  final String stackTrace;

  const RuntimeErrorObservationEvent({
    required this.message,
    this.sourceLine = 0,
    this.sourceColumn = 0,
    this.sourceUrl = '',
    required this.stackTrace,
    required super.timestampMs,
  });

  @override
  String get summary => 'Runtime Error: $message (line $sourceLine)';

  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        'event_type': 'runtime_error',
        'message': message,
        'source_line': sourceLine,
        'source_column': sourceColumn,
        'source_url': sourceUrl,
        'stack_trace': stackTrace,
        'timestamp_ms': timestampMs,
      };
}

/// Unhandled promise rejection event (`window.onunhandledrejection`).
final class UnhandledRejectionObservationEvent extends WebViewObservationEvent {
  final String message;
  final String stackTrace;

  const UnhandledRejectionObservationEvent({
    required this.message,
    required this.stackTrace,
    required super.timestampMs,
  });

  @override
  String get summary => 'Unhandled Rejection: $message';

  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        'event_type': 'unhandled_rejection',
        'message': message,
        'stack_trace': stackTrace,
        'timestamp_ms': timestampMs,
      };
}

/// Complete DOM state snapshot event.
final class DomSnapshotObservationEvent extends WebViewObservationEvent {
  final String title;
  final String visibleTextSummary;
  final double viewportWidth;
  final double viewportHeight;
  final bool overflowDetected;
  final List<DomElementInfo> interactiveElements;

  const DomSnapshotObservationEvent({
    required this.title,
    required this.visibleTextSummary,
    required this.viewportWidth,
    required this.viewportHeight,
    required this.overflowDetected,
    required this.interactiveElements,
    required super.timestampMs,
  });

  @override
  String get summary =>
      'DOM Snapshot "$title" (${interactiveElements.length} elements)';

  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        'event_type': 'dom_snapshot',
        'title': title,
        'visible_text_summary': visibleTextSummary,
        'computed_viewport': <String, dynamic>{
          'width': viewportWidth,
          'height': viewportHeight,
        },
        'overflow_detected': overflowDetected,
        'interactive_elements':
            interactiveElements.map((e) => e.toJson()).toList(),
        'timestamp_ms': timestampMs,
      };
}

/// Layout overflow detection event.
final class LayoutOverflowObservationEvent extends WebViewObservationEvent {
  final double viewportWidth;
  final double scrollWidth;
  final double viewportHeight;
  final double scrollHeight;

  const LayoutOverflowObservationEvent({
    required this.viewportWidth,
    required this.scrollWidth,
    required this.viewportHeight,
    required this.scrollHeight,
    required super.timestampMs,
  });

  @override
  String get summary =>
      'Layout Overflow: scroll(${scrollWidth.toInt()}x${scrollHeight.toInt()}) > vp(${viewportWidth.toInt()}x${viewportHeight.toInt()})';

  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        'event_type': 'layout_overflow',
        'viewport_width': viewportWidth,
        'scroll_width': scrollWidth,
        'viewport_height': viewportHeight,
        'scroll_height': scrollHeight,
        'timestamp_ms': timestampMs,
      };
}

/// Internal or relative link navigation event emitted when the user or agent clicks `<a href="...">`.
final class NavigationRequestObservationEvent extends WebViewObservationEvent {
  final String href;

  const NavigationRequestObservationEvent({
    required this.href,
    required super.timestampMs,
  });

  @override
  String get summary => 'Navigate → $href';

  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        'event_type': 'navigate',
        'href': href,
        'timestamp_ms': timestampMs,
      };
}

/// Screenshot capture telemetry event emitted by `captureScreenshot()`.
final class ScreenshotCapturedObservationEvent extends WebViewObservationEvent {
  final String dataUrl;
  final double width;
  final double height;

  const ScreenshotCapturedObservationEvent({
    required this.dataUrl,
    this.width = 390.0,
    this.height = 844.0,
    required super.timestampMs,
  });

  @override
  String get summary =>
      'Screenshot Captured (${width.toInt()}x${height.toInt()})';

  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        'event_type': 'screenshot_captured',
        'data_url': dataUrl,
        'width': width,
        'height': height,
        'timestamp_ms': timestampMs,
      };
}

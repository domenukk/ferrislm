// Host device on-device hardware vision & OCR data models.

import 'host_wire_map.dart';

/// Normalized bounding box (`0.0..=1.0` or pixel coordinates) for an OCR text block (`L65.3`, `L71.D.1`).
class HostOcrBoundingBox {
  /// Left X coordinate.
  final double x;

  /// Top Y coordinate.
  final double y;

  /// Bounding box width.
  final double width;

  /// Bounding box height.
  final double height;

  /// Wire keys.
  static const String xKey = 'x';
  static const String yKey = 'y';
  static const String widthKey = 'width';
  static const String heightKey = 'height';

  /// Creates a [HostOcrBoundingBox].
  const HostOcrBoundingBox({
    required this.x,
    required this.y,
    required this.width,
    required this.height,
  });

  /// Serializes to a map.
  Map<String, Object?> toMap() => <String, Object?>{
        xKey: x,
        yKey: y,
        widthKey: width,
        heightKey: height,
      };

  /// Deserializes from a map.
  factory HostOcrBoundingBox.fromMap(Map<Object?, Object?> map) {
    final HostWireMap wire = HostWireMap('HostOcrBoundingBox', map);
    return HostOcrBoundingBox(
      x: wire.requireDouble(xKey),
      y: wire.requireDouble(yKey),
      width: wire.requireDouble(widthKey),
      height: wire.requireDouble(heightKey),
    );
  }
}

/// Individual text region recognized by on-device OCR (`L65.3`, `L71.D.1`).
class HostOcrTextBlock {
  /// Recognized text string.
  final String text;

  /// Recognition confidence score (`0.0..=1.0`).
  final double confidence;

  /// Spatial bounding box of the recognized block.
  final HostOcrBoundingBox boundingBox;

  /// Wire keys.
  static const String textKey = 'text';
  static const String confidenceKey = 'confidence';
  static const String boundingBoxKey = 'bounding_box';

  /// Creates a [HostOcrTextBlock].
  const HostOcrTextBlock({
    required this.text,
    required this.confidence,
    required this.boundingBox,
  });

  /// Serializes to a map.
  Map<String, Object?> toMap() => <String, Object?>{
        textKey: text,
        confidenceKey: confidence,
        boundingBoxKey: boundingBox.toMap(),
      };

  /// Deserializes from a map.
  factory HostOcrTextBlock.fromMap(Map<Object?, Object?> map) {
    final HostWireMap wire = HostWireMap('HostOcrTextBlock', map);
    final Object? boxObj = map[boundingBoxKey];
    if (boxObj is! Map<Object?, Object?>) {
      throw FormatException(
        'HostOcrTextBlock: missing or malformed $boundingBoxKey',
      );
    }
    return HostOcrTextBlock(
      text: wire.requireString(textKey),
      confidence: wire.requireDouble(confidenceKey),
      boundingBox: HostOcrBoundingBox.fromMap(boxObj),
    );
  }
}

/// Structured output from hardware NPU/ANE OCR (`L65.3`, `L71.D.1`).
class HostOcrResult {
  /// Full concatenated text recognized across all blocks in reading order.
  final String text;

  /// Identifier of the hardware OCR engine (`VNRecognizeTextRequest` or `google_mlkit_text_recognition`).
  final String engineName;

  /// Measured hardware OCR execution latency in milliseconds.
  final int latencyMs;

  /// Structured text blocks with confidence scores and bounding boxes.
  final List<HostOcrTextBlock> blocks;

  /// Wire keys.
  static const String textKey = 'text';
  static const String engineNameKey = 'engine_name';
  static const String latencyMsKey = 'latency_ms';
  static const String blocksKey = 'blocks';

  /// Creates a [HostOcrResult].
  const HostOcrResult({
    required this.text,
    required this.engineName,
    required this.latencyMs,
    this.blocks = const <HostOcrTextBlock>[],
  });

  /// Serializes to a map.
  Map<String, Object?> toMap() => <String, Object?>{
        textKey: text,
        engineNameKey: engineName,
        latencyMsKey: latencyMs,
        blocksKey: blocks.map((b) => b.toMap()).toList(),
      };

  /// Deserializes from a map.
  factory HostOcrResult.fromMap(Map<Object?, Object?> map) {
    final HostWireMap wire = HostWireMap('HostOcrResult', map);
    final Object? rawBlocks = map[blocksKey];
    final List<HostOcrTextBlock> parsedBlocks = <HostOcrTextBlock>[];
    if (rawBlocks is List<Object?>) {
      for (final Object? elem in rawBlocks) {
        if (elem is Map<Object?, Object?>) {
          parsedBlocks.add(HostOcrTextBlock.fromMap(elem));
        }
      }
    }
    return HostOcrResult(
      text: (map[textKey] as String?) ?? '',
      engineName: wire.requireString(engineNameKey),
      latencyMs: wire.requireInt(latencyMsKey),
      blocks: List<HostOcrTextBlock>.unmodifiable(parsedBlocks),
    );
  }
}

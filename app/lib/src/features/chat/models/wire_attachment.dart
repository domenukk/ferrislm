import 'package:flutter/material.dart';

import '../../../core/utils/formatting_utils.dart';
import '../../composer/models/attachment_item.dart';

/// Modality category of a multimodal attachment in the Flutter Composer (`L93.C.1`).
enum WireAttachmentKind {
  image,
  audio,
  video,
  document,
}

/// Mirror of Rust `flm_ffi::api::chat::WireAttachment` (`L93.C.1`, `L114.A.3`).
///
/// Token counts are strictly populated by Rust `measure_attachment_tokens` (`PromptPlan` placeholder spans).
/// While a staged attachment's token measurement is in flight (`measuredTokens == null`), the tray renders
/// [pendingTokenBadge] (`docs/design/context_and_sampling.md` §25.7) and never substitutes a placeholder integer.
class WireAttachment {
  /// Badge text shown while Rust `measure_attachment_tokens` is in flight.
  static const String pendingTokenBadge = 'measuring…';

  final String hash;
  final String name;
  final String mimeType;
  final int sizeBytes;
  final WireAttachmentKind kind;
  final int? measuredTokens;

  const WireAttachment({
    required this.hash,
    required this.name,
    required this.mimeType,
    required this.sizeBytes,
    required this.kind,
    int? measuredTokens,
    int? estimatedTokens,
  }) : measuredTokens = measuredTokens ?? estimatedTokens;

  /// Measured token count from Rust `PromptPlan`, or `0` while measurement is pending.
  int get estimatedTokens => measuredTokens ?? 0;

  /// Constructs a [WireAttachment] from a composer [AttachmentItem].
  factory WireAttachment.fromAttachmentItem(AttachmentItem item) {
    return WireAttachment.fromMetadata(
      name: item.name,
      mimeType: item.mimeType,
      sizeBytes: item.sizeBytes,
      hash: item.contentHash.isNotEmpty ? item.contentHash : item.id,
      measuredTokens: item.measuredTokens,
    );
  }

  /// Deterministic modality classification; token counts are supplied by `measure_attachment_tokens` (`L114.A.3`).
  factory WireAttachment.fromMetadata({
    required String name,
    required String mimeType,
    required int sizeBytes,
    required String hash,
    int? measuredTokens,
  }) {
    final String lowerMime = mimeType.toLowerCase();
    final String lowerName = name.toLowerCase();
    final WireAttachmentKind kind;
    if (lowerMime.startsWith('image/') ||
        lowerName.endsWith('.png') ||
        lowerName.endsWith('.jpg') ||
        lowerName.endsWith('.jpeg') ||
        lowerName.endsWith('.webp')) {
      kind = WireAttachmentKind.image;
    } else if (lowerMime.startsWith('audio/') || lowerName.endsWith('.wav')) {
      kind = WireAttachmentKind.audio;
    } else if (lowerMime.startsWith('video/') ||
        lowerName.endsWith('.mp4') ||
        lowerName.endsWith('.webm')) {
      kind = WireAttachmentKind.video;
    } else {
      kind = WireAttachmentKind.document;
    }

    return WireAttachment(
      hash: hash,
      name: name,
      mimeType: mimeType,
      sizeBytes: sizeBytes,
      kind: kind,
      measuredTokens: measuredTokens,
    );
  }

  /// Formats the measured token cost badge (`102 tok`) or honest pending state (`measuring…`).
  String get tokenCostBadge {
    if (measuredTokens == null) return pendingTokenBadge;
    final int count = measuredTokens!;
    if (count >= 1000) {
      return '${FormattingUtils.formatCompactNumber(count)} tok';
    }
    return '$count tok';
  }

  /// Icon representing the modality thumbnail preview.
  IconData get thumbnailIcon {
    switch (kind) {
      case WireAttachmentKind.image:
        return Icons.image_outlined;
      case WireAttachmentKind.audio:
        return Icons.graphic_eq_rounded;
      case WireAttachmentKind.video:
        return Icons.videocam_outlined;
      case WireAttachmentKind.document:
        return Icons.picture_as_pdf_outlined;
    }
  }
}

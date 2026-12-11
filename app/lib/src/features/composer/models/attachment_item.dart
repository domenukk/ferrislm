import '../../../rust/api/mirror/models.dart';
import '../../chat/widgets/attachment_tray.dart';

/// Represents a local file selected to be attached to a message turn.
class AttachmentItem {
  final String id;
  final String name;
  final String mimeType;
  final int sizeBytes;
  final String contentHash;
  final String? textPreview;
  final int? measuredTokens;

  const AttachmentItem({
    required this.id,
    required this.name,
    required this.mimeType,
    required this.sizeBytes,
    required this.contentHash,
    this.textPreview,
    this.measuredTokens,
  });

  /// Converts this UI attachment item to the FFI DTO [AttachmentRef].
  bool get isImage => mimeType.startsWith("image/");
  bool get isAudio => mimeType.startsWith("audio/");
  bool get isVideo =>
      !isAudio &&
      (mimeType.startsWith("video/") ||
          name.toLowerCase().endsWith(".mp4") ||
          name.toLowerCase().endsWith(".webm") ||
          name.toLowerCase().endsWith(".mov") ||
          name.toLowerCase().endsWith(".mkv"));
  bool get isTextOrCode =>
      mimeType.startsWith("text/") || mimeType.startsWith("application/json");

  AttachmentRef toRef() {
    return AttachmentRef(
      hash: contentHash,
      name: name,
      mimeType: mimeType,
      sizeBytes: BigInt.from(sizeBytes),
    );
  }

  /// Converts this attachment item to a [WireAttachment] for rendering inside [AttachmentTray].
  WireAttachment toWireAttachment() {
    return WireAttachment.fromMetadata(
      name: name,
      mimeType: mimeType,
      sizeBytes: sizeBytes,
      hash: contentHash,
      measuredTokens: measuredTokens,
    );
  }
}

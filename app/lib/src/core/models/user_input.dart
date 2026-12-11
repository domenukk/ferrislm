import '../../rust/api/mirror/models.dart';

export '../../rust/api/mirror/models.dart'
    show AttachmentRef, InputProvenance, LineCommentAnchor, UserInput;

/// Client-side trajectory correlation metadata attached to [UserInput] instances
/// without mutating generated FRB mirror structs in `app/lib/src/rust/`.
extension UserInputClientMetadataExtension on UserInput {
  static final Expando<String> _clientMessageIds =
      Expando<String>('UserInput.clientMessageId');

  /// Deterministic UI message node identifier (`promptMsg.id`) for `rewindFromMessage` correlation.
  String? get clientMessageId => _clientMessageIds[this];

  /// Returns a heap-allocated [UserInput] carrying [id] as [clientMessageId].
  UserInput withClientMessageId(String? id) {
    final String? trimmed = id?.trim();
    if (trimmed == null || trimmed.isEmpty) {
      return this;
    }
    final UserInput copy = UserInput(
      text: text,
      attachments: attachments,
      lineComments: lineComments,
      enableThinking: enableThinking,
      modelOverride: modelOverride,
      inputProvenance: inputProvenance,
    );
    _clientMessageIds[copy] = trimmed;
    return copy;
  }
}

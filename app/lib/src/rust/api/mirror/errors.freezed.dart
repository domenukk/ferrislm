// coverage:ignore-file
// GENERATED CODE - DO NOT MODIFY BY HAND
// ignore_for_file: type=lint
// ignore_for_file: unused_element, deprecated_member_use, deprecated_member_use_from_same_package, use_function_type_syntax_for_parameters, unnecessary_const, avoid_init_to_null, invalid_override_different_default_values_named, prefer_expression_function_bodies, annotate_overrides, invalid_annotation_target, unnecessary_question_mark

part of 'errors.dart';

// **************************************************************************
// FreezedGenerator
// **************************************************************************

T _$identity<T>(T value) => value;

final _privateConstructorUsedError = UnsupportedError(
    'It seems like you constructed your class using `MyClass._()`. This constructor is only meant to be used by freezed and you are not supposed to need it nor use it.\nPlease check the documentation here for more information: https://github.com/rrousselGit/freezed#adding-getters-and-methods-to-our-models');

/// @nodoc
mixin _$ChatError {
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class $ChatErrorCopyWith<$Res> {
  factory $ChatErrorCopyWith(ChatError value, $Res Function(ChatError) then) =
      _$ChatErrorCopyWithImpl<$Res, ChatError>;
}

/// @nodoc
class _$ChatErrorCopyWithImpl<$Res, $Val extends ChatError>
    implements $ChatErrorCopyWith<$Res> {
  _$ChatErrorCopyWithImpl(this._value, this._then);

  // ignore: unused_field
  final $Val _value;
  // ignore: unused_field
  final $Res Function($Val) _then;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc
abstract class _$$ChatError_ModelNotReadyImplCopyWith<$Res> {
  factory _$$ChatError_ModelNotReadyImplCopyWith(
          _$ChatError_ModelNotReadyImpl value,
          $Res Function(_$ChatError_ModelNotReadyImpl) then) =
      __$$ChatError_ModelNotReadyImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String model, ModelStatus status});
}

/// @nodoc
class __$$ChatError_ModelNotReadyImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_ModelNotReadyImpl>
    implements _$$ChatError_ModelNotReadyImplCopyWith<$Res> {
  __$$ChatError_ModelNotReadyImplCopyWithImpl(
      _$ChatError_ModelNotReadyImpl _value,
      $Res Function(_$ChatError_ModelNotReadyImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? model = null,
    Object? status = null,
  }) {
    return _then(_$ChatError_ModelNotReadyImpl(
      model: null == model
          ? _value.model
          : model // ignore: cast_nullable_to_non_nullable
              as String,
      status: null == status
          ? _value.status
          : status // ignore: cast_nullable_to_non_nullable
              as ModelStatus,
    ));
  }
}

/// @nodoc

class _$ChatError_ModelNotReadyImpl extends ChatError_ModelNotReady {
  const _$ChatError_ModelNotReadyImpl(
      {required this.model, required this.status})
      : super._();

  /// Target model identifier.
  @override
  final String model;

  /// Current model status.
  @override
  final ModelStatus status;

  @override
  String toString() {
    return 'ChatError.modelNotReady(model: $model, status: $status)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_ModelNotReadyImpl &&
            (identical(other.model, model) || other.model == model) &&
            (identical(other.status, status) || other.status == status));
  }

  @override
  int get hashCode => Object.hash(runtimeType, model, status);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_ModelNotReadyImplCopyWith<_$ChatError_ModelNotReadyImpl>
      get copyWith => __$$ChatError_ModelNotReadyImplCopyWithImpl<
          _$ChatError_ModelNotReadyImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return modelNotReady(model, status);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return modelNotReady?.call(model, status);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (modelNotReady != null) {
      return modelNotReady(model, status);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return modelNotReady(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return modelNotReady?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (modelNotReady != null) {
      return modelNotReady(this);
    }
    return orElse();
  }
}

abstract class ChatError_ModelNotReady extends ChatError {
  const factory ChatError_ModelNotReady(
      {required final String model,
      required final ModelStatus status}) = _$ChatError_ModelNotReadyImpl;
  const ChatError_ModelNotReady._() : super._();

  /// Target model identifier.
  String get model;

  /// Current model status.
  ModelStatus get status;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_ModelNotReadyImplCopyWith<_$ChatError_ModelNotReadyImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_AttachmentTooLargeImplCopyWith<$Res> {
  factory _$$ChatError_AttachmentTooLargeImplCopyWith(
          _$ChatError_AttachmentTooLargeImpl value,
          $Res Function(_$ChatError_AttachmentTooLargeImpl) then) =
      __$$ChatError_AttachmentTooLargeImplCopyWithImpl<$Res>;
  @useResult
  $Res call({BigInt size, BigInt max});
}

/// @nodoc
class __$$ChatError_AttachmentTooLargeImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_AttachmentTooLargeImpl>
    implements _$$ChatError_AttachmentTooLargeImplCopyWith<$Res> {
  __$$ChatError_AttachmentTooLargeImplCopyWithImpl(
      _$ChatError_AttachmentTooLargeImpl _value,
      $Res Function(_$ChatError_AttachmentTooLargeImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? size = null,
    Object? max = null,
  }) {
    return _then(_$ChatError_AttachmentTooLargeImpl(
      size: null == size
          ? _value.size
          : size // ignore: cast_nullable_to_non_nullable
              as BigInt,
      max: null == max
          ? _value.max
          : max // ignore: cast_nullable_to_non_nullable
              as BigInt,
    ));
  }
}

/// @nodoc

class _$ChatError_AttachmentTooLargeImpl extends ChatError_AttachmentTooLarge {
  const _$ChatError_AttachmentTooLargeImpl(
      {required this.size, required this.max})
      : super._();

  /// Actual attachment byte size.
  @override
  final BigInt size;

  /// Maximum allowed byte size.
  @override
  final BigInt max;

  @override
  String toString() {
    return 'ChatError.attachmentTooLarge(size: $size, max: $max)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_AttachmentTooLargeImpl &&
            (identical(other.size, size) || other.size == size) &&
            (identical(other.max, max) || other.max == max));
  }

  @override
  int get hashCode => Object.hash(runtimeType, size, max);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_AttachmentTooLargeImplCopyWith<
          _$ChatError_AttachmentTooLargeImpl>
      get copyWith => __$$ChatError_AttachmentTooLargeImplCopyWithImpl<
          _$ChatError_AttachmentTooLargeImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return attachmentTooLarge(size, max);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return attachmentTooLarge?.call(size, max);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (attachmentTooLarge != null) {
      return attachmentTooLarge(size, max);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return attachmentTooLarge(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return attachmentTooLarge?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (attachmentTooLarge != null) {
      return attachmentTooLarge(this);
    }
    return orElse();
  }
}

abstract class ChatError_AttachmentTooLarge extends ChatError {
  const factory ChatError_AttachmentTooLarge(
      {required final BigInt size,
      required final BigInt max}) = _$ChatError_AttachmentTooLargeImpl;
  const ChatError_AttachmentTooLarge._() : super._();

  /// Actual attachment byte size.
  BigInt get size;

  /// Maximum allowed byte size.
  BigInt get max;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_AttachmentTooLargeImplCopyWith<
          _$ChatError_AttachmentTooLargeImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_AttachmentNotFoundImplCopyWith<$Res> {
  factory _$$ChatError_AttachmentNotFoundImplCopyWith(
          _$ChatError_AttachmentNotFoundImpl value,
          $Res Function(_$ChatError_AttachmentNotFoundImpl) then) =
      __$$ChatError_AttachmentNotFoundImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String hash});
}

/// @nodoc
class __$$ChatError_AttachmentNotFoundImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_AttachmentNotFoundImpl>
    implements _$$ChatError_AttachmentNotFoundImplCopyWith<$Res> {
  __$$ChatError_AttachmentNotFoundImplCopyWithImpl(
      _$ChatError_AttachmentNotFoundImpl _value,
      $Res Function(_$ChatError_AttachmentNotFoundImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? hash = null,
  }) {
    return _then(_$ChatError_AttachmentNotFoundImpl(
      hash: null == hash
          ? _value.hash
          : hash // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ChatError_AttachmentNotFoundImpl extends ChatError_AttachmentNotFound {
  const _$ChatError_AttachmentNotFoundImpl({required this.hash}) : super._();

  /// Missing attachment hash.
  @override
  final String hash;

  @override
  String toString() {
    return 'ChatError.attachmentNotFound(hash: $hash)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_AttachmentNotFoundImpl &&
            (identical(other.hash, hash) || other.hash == hash));
  }

  @override
  int get hashCode => Object.hash(runtimeType, hash);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_AttachmentNotFoundImplCopyWith<
          _$ChatError_AttachmentNotFoundImpl>
      get copyWith => __$$ChatError_AttachmentNotFoundImplCopyWithImpl<
          _$ChatError_AttachmentNotFoundImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return attachmentNotFound(hash);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return attachmentNotFound?.call(hash);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (attachmentNotFound != null) {
      return attachmentNotFound(hash);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return attachmentNotFound(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return attachmentNotFound?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (attachmentNotFound != null) {
      return attachmentNotFound(this);
    }
    return orElse();
  }
}

abstract class ChatError_AttachmentNotFound extends ChatError {
  const factory ChatError_AttachmentNotFound({required final String hash}) =
      _$ChatError_AttachmentNotFoundImpl;
  const ChatError_AttachmentNotFound._() : super._();

  /// Missing attachment hash.
  String get hash;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_AttachmentNotFoundImplCopyWith<
          _$ChatError_AttachmentNotFoundImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_UnsupportedModalityImplCopyWith<$Res> {
  factory _$$ChatError_UnsupportedModalityImplCopyWith(
          _$ChatError_UnsupportedModalityImpl value,
          $Res Function(_$ChatError_UnsupportedModalityImpl) then) =
      __$$ChatError_UnsupportedModalityImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String model, String modality, String reason});
}

/// @nodoc
class __$$ChatError_UnsupportedModalityImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_UnsupportedModalityImpl>
    implements _$$ChatError_UnsupportedModalityImplCopyWith<$Res> {
  __$$ChatError_UnsupportedModalityImplCopyWithImpl(
      _$ChatError_UnsupportedModalityImpl _value,
      $Res Function(_$ChatError_UnsupportedModalityImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? model = null,
    Object? modality = null,
    Object? reason = null,
  }) {
    return _then(_$ChatError_UnsupportedModalityImpl(
      model: null == model
          ? _value.model
          : model // ignore: cast_nullable_to_non_nullable
              as String,
      modality: null == modality
          ? _value.modality
          : modality // ignore: cast_nullable_to_non_nullable
              as String,
      reason: null == reason
          ? _value.reason
          : reason // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ChatError_UnsupportedModalityImpl
    extends ChatError_UnsupportedModality {
  const _$ChatError_UnsupportedModalityImpl(
      {required this.model, required this.modality, required this.reason})
      : super._();

  /// Target model identifier.
  @override
  final String model;

  /// Modality name.
  @override
  final String modality;

  /// Explanation and remediation guidance.
  @override
  final String reason;

  @override
  String toString() {
    return 'ChatError.unsupportedModality(model: $model, modality: $modality, reason: $reason)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_UnsupportedModalityImpl &&
            (identical(other.model, model) || other.model == model) &&
            (identical(other.modality, modality) ||
                other.modality == modality) &&
            (identical(other.reason, reason) || other.reason == reason));
  }

  @override
  int get hashCode => Object.hash(runtimeType, model, modality, reason);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_UnsupportedModalityImplCopyWith<
          _$ChatError_UnsupportedModalityImpl>
      get copyWith => __$$ChatError_UnsupportedModalityImplCopyWithImpl<
          _$ChatError_UnsupportedModalityImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return unsupportedModality(model, modality, reason);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return unsupportedModality?.call(model, modality, reason);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (unsupportedModality != null) {
      return unsupportedModality(model, modality, reason);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return unsupportedModality(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return unsupportedModality?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (unsupportedModality != null) {
      return unsupportedModality(this);
    }
    return orElse();
  }
}

abstract class ChatError_UnsupportedModality extends ChatError {
  const factory ChatError_UnsupportedModality(
      {required final String model,
      required final String modality,
      required final String reason}) = _$ChatError_UnsupportedModalityImpl;
  const ChatError_UnsupportedModality._() : super._();

  /// Target model identifier.
  String get model;

  /// Modality name.
  String get modality;

  /// Explanation and remediation guidance.
  String get reason;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_UnsupportedModalityImplCopyWith<
          _$ChatError_UnsupportedModalityImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_ContextFullImplCopyWith<$Res> {
  factory _$$ChatError_ContextFullImplCopyWith(
          _$ChatError_ContextFullImpl value,
          $Res Function(_$ChatError_ContextFullImpl) then) =
      __$$ChatError_ContextFullImplCopyWithImpl<$Res>;
  @useResult
  $Res call({int used, int budget});
}

/// @nodoc
class __$$ChatError_ContextFullImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_ContextFullImpl>
    implements _$$ChatError_ContextFullImplCopyWith<$Res> {
  __$$ChatError_ContextFullImplCopyWithImpl(_$ChatError_ContextFullImpl _value,
      $Res Function(_$ChatError_ContextFullImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? used = null,
    Object? budget = null,
  }) {
    return _then(_$ChatError_ContextFullImpl(
      used: null == used
          ? _value.used
          : used // ignore: cast_nullable_to_non_nullable
              as int,
      budget: null == budget
          ? _value.budget
          : budget // ignore: cast_nullable_to_non_nullable
              as int,
    ));
  }
}

/// @nodoc

class _$ChatError_ContextFullImpl extends ChatError_ContextFull {
  const _$ChatError_ContextFullImpl({required this.used, required this.budget})
      : super._();

  /// Tokens used.
  @override
  final int used;

  /// Total token budget.
  @override
  final int budget;

  @override
  String toString() {
    return 'ChatError.contextFull(used: $used, budget: $budget)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_ContextFullImpl &&
            (identical(other.used, used) || other.used == used) &&
            (identical(other.budget, budget) || other.budget == budget));
  }

  @override
  int get hashCode => Object.hash(runtimeType, used, budget);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_ContextFullImplCopyWith<_$ChatError_ContextFullImpl>
      get copyWith => __$$ChatError_ContextFullImplCopyWithImpl<
          _$ChatError_ContextFullImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return contextFull(used, budget);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return contextFull?.call(used, budget);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (contextFull != null) {
      return contextFull(used, budget);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return contextFull(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return contextFull?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (contextFull != null) {
      return contextFull(this);
    }
    return orElse();
  }
}

abstract class ChatError_ContextFull extends ChatError {
  const factory ChatError_ContextFull(
      {required final int used,
      required final int budget}) = _$ChatError_ContextFullImpl;
  const ChatError_ContextFull._() : super._();

  /// Tokens used.
  int get used;

  /// Total token budget.
  int get budget;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_ContextFullImplCopyWith<_$ChatError_ContextFullImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_ToolDeniedImplCopyWith<$Res> {
  factory _$$ChatError_ToolDeniedImplCopyWith(_$ChatError_ToolDeniedImpl value,
          $Res Function(_$ChatError_ToolDeniedImpl) then) =
      __$$ChatError_ToolDeniedImplCopyWithImpl<$Res>;
  @useResult
  $Res call({ToolName tool});
}

/// @nodoc
class __$$ChatError_ToolDeniedImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_ToolDeniedImpl>
    implements _$$ChatError_ToolDeniedImplCopyWith<$Res> {
  __$$ChatError_ToolDeniedImplCopyWithImpl(_$ChatError_ToolDeniedImpl _value,
      $Res Function(_$ChatError_ToolDeniedImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? tool = null,
  }) {
    return _then(_$ChatError_ToolDeniedImpl(
      tool: null == tool
          ? _value.tool
          : tool // ignore: cast_nullable_to_non_nullable
              as ToolName,
    ));
  }
}

/// @nodoc

class _$ChatError_ToolDeniedImpl extends ChatError_ToolDenied {
  const _$ChatError_ToolDeniedImpl({required this.tool}) : super._();

  /// Denied tool name.
  @override
  final ToolName tool;

  @override
  String toString() {
    return 'ChatError.toolDenied(tool: $tool)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_ToolDeniedImpl &&
            (identical(other.tool, tool) || other.tool == tool));
  }

  @override
  int get hashCode => Object.hash(runtimeType, tool);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_ToolDeniedImplCopyWith<_$ChatError_ToolDeniedImpl>
      get copyWith =>
          __$$ChatError_ToolDeniedImplCopyWithImpl<_$ChatError_ToolDeniedImpl>(
              this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return toolDenied(tool);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return toolDenied?.call(tool);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (toolDenied != null) {
      return toolDenied(tool);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return toolDenied(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return toolDenied?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (toolDenied != null) {
      return toolDenied(this);
    }
    return orElse();
  }
}

abstract class ChatError_ToolDenied extends ChatError {
  const factory ChatError_ToolDenied({required final ToolName tool}) =
      _$ChatError_ToolDeniedImpl;
  const ChatError_ToolDenied._() : super._();

  /// Denied tool name.
  ToolName get tool;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_ToolDeniedImplCopyWith<_$ChatError_ToolDeniedImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_BackendUnreachableImplCopyWith<$Res> {
  factory _$$ChatError_BackendUnreachableImplCopyWith(
          _$ChatError_BackendUnreachableImpl value,
          $Res Function(_$ChatError_BackendUnreachableImpl) then) =
      __$$ChatError_BackendUnreachableImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String endpoint, String reason});
}

/// @nodoc
class __$$ChatError_BackendUnreachableImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_BackendUnreachableImpl>
    implements _$$ChatError_BackendUnreachableImplCopyWith<$Res> {
  __$$ChatError_BackendUnreachableImplCopyWithImpl(
      _$ChatError_BackendUnreachableImpl _value,
      $Res Function(_$ChatError_BackendUnreachableImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? endpoint = null,
    Object? reason = null,
  }) {
    return _then(_$ChatError_BackendUnreachableImpl(
      endpoint: null == endpoint
          ? _value.endpoint
          : endpoint // ignore: cast_nullable_to_non_nullable
              as String,
      reason: null == reason
          ? _value.reason
          : reason // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ChatError_BackendUnreachableImpl extends ChatError_BackendUnreachable {
  const _$ChatError_BackendUnreachableImpl(
      {required this.endpoint, required this.reason})
      : super._();

  /// Target endpoint.
  @override
  final String endpoint;

  /// Failure details.
  @override
  final String reason;

  @override
  String toString() {
    return 'ChatError.backendUnreachable(endpoint: $endpoint, reason: $reason)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_BackendUnreachableImpl &&
            (identical(other.endpoint, endpoint) ||
                other.endpoint == endpoint) &&
            (identical(other.reason, reason) || other.reason == reason));
  }

  @override
  int get hashCode => Object.hash(runtimeType, endpoint, reason);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_BackendUnreachableImplCopyWith<
          _$ChatError_BackendUnreachableImpl>
      get copyWith => __$$ChatError_BackendUnreachableImplCopyWithImpl<
          _$ChatError_BackendUnreachableImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return backendUnreachable(endpoint, reason);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return backendUnreachable?.call(endpoint, reason);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (backendUnreachable != null) {
      return backendUnreachable(endpoint, reason);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return backendUnreachable(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return backendUnreachable?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (backendUnreachable != null) {
      return backendUnreachable(this);
    }
    return orElse();
  }
}

abstract class ChatError_BackendUnreachable extends ChatError {
  const factory ChatError_BackendUnreachable(
      {required final String endpoint,
      required final String reason}) = _$ChatError_BackendUnreachableImpl;
  const ChatError_BackendUnreachable._() : super._();

  /// Target endpoint.
  String get endpoint;

  /// Failure details.
  String get reason;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_BackendUnreachableImplCopyWith<
          _$ChatError_BackendUnreachableImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_ConversationNotFoundImplCopyWith<$Res> {
  factory _$$ChatError_ConversationNotFoundImplCopyWith(
          _$ChatError_ConversationNotFoundImpl value,
          $Res Function(_$ChatError_ConversationNotFoundImpl) then) =
      __$$ChatError_ConversationNotFoundImplCopyWithImpl<$Res>;
  @useResult
  $Res call({ConversationId id});
}

/// @nodoc
class __$$ChatError_ConversationNotFoundImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_ConversationNotFoundImpl>
    implements _$$ChatError_ConversationNotFoundImplCopyWith<$Res> {
  __$$ChatError_ConversationNotFoundImplCopyWithImpl(
      _$ChatError_ConversationNotFoundImpl _value,
      $Res Function(_$ChatError_ConversationNotFoundImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? id = null,
  }) {
    return _then(_$ChatError_ConversationNotFoundImpl(
      id: null == id
          ? _value.id
          : id // ignore: cast_nullable_to_non_nullable
              as ConversationId,
    ));
  }
}

/// @nodoc

class _$ChatError_ConversationNotFoundImpl
    extends ChatError_ConversationNotFound {
  const _$ChatError_ConversationNotFoundImpl({required this.id}) : super._();

  /// Conversation identifier.
  @override
  final ConversationId id;

  @override
  String toString() {
    return 'ChatError.conversationNotFound(id: $id)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_ConversationNotFoundImpl &&
            (identical(other.id, id) || other.id == id));
  }

  @override
  int get hashCode => Object.hash(runtimeType, id);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_ConversationNotFoundImplCopyWith<
          _$ChatError_ConversationNotFoundImpl>
      get copyWith => __$$ChatError_ConversationNotFoundImplCopyWithImpl<
          _$ChatError_ConversationNotFoundImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return conversationNotFound(id);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return conversationNotFound?.call(id);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (conversationNotFound != null) {
      return conversationNotFound(id);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return conversationNotFound(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return conversationNotFound?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (conversationNotFound != null) {
      return conversationNotFound(this);
    }
    return orElse();
  }
}

abstract class ChatError_ConversationNotFound extends ChatError {
  const factory ChatError_ConversationNotFound(
          {required final ConversationId id}) =
      _$ChatError_ConversationNotFoundImpl;
  const ChatError_ConversationNotFound._() : super._();

  /// Conversation identifier.
  ConversationId get id;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_ConversationNotFoundImplCopyWith<
          _$ChatError_ConversationNotFoundImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_MessageNotFoundImplCopyWith<$Res> {
  factory _$$ChatError_MessageNotFoundImplCopyWith(
          _$ChatError_MessageNotFoundImpl value,
          $Res Function(_$ChatError_MessageNotFoundImpl) then) =
      __$$ChatError_MessageNotFoundImplCopyWithImpl<$Res>;
  @useResult
  $Res call({MessageId id});
}

/// @nodoc
class __$$ChatError_MessageNotFoundImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_MessageNotFoundImpl>
    implements _$$ChatError_MessageNotFoundImplCopyWith<$Res> {
  __$$ChatError_MessageNotFoundImplCopyWithImpl(
      _$ChatError_MessageNotFoundImpl _value,
      $Res Function(_$ChatError_MessageNotFoundImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? id = null,
  }) {
    return _then(_$ChatError_MessageNotFoundImpl(
      id: null == id
          ? _value.id
          : id // ignore: cast_nullable_to_non_nullable
              as MessageId,
    ));
  }
}

/// @nodoc

class _$ChatError_MessageNotFoundImpl extends ChatError_MessageNotFound {
  const _$ChatError_MessageNotFoundImpl({required this.id}) : super._();

  /// Message identifier.
  @override
  final MessageId id;

  @override
  String toString() {
    return 'ChatError.messageNotFound(id: $id)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_MessageNotFoundImpl &&
            (identical(other.id, id) || other.id == id));
  }

  @override
  int get hashCode => Object.hash(runtimeType, id);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_MessageNotFoundImplCopyWith<_$ChatError_MessageNotFoundImpl>
      get copyWith => __$$ChatError_MessageNotFoundImplCopyWithImpl<
          _$ChatError_MessageNotFoundImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return messageNotFound(id);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return messageNotFound?.call(id);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (messageNotFound != null) {
      return messageNotFound(id);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return messageNotFound(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return messageNotFound?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (messageNotFound != null) {
      return messageNotFound(this);
    }
    return orElse();
  }
}

abstract class ChatError_MessageNotFound extends ChatError {
  const factory ChatError_MessageNotFound({required final MessageId id}) =
      _$ChatError_MessageNotFoundImpl;
  const ChatError_MessageNotFound._() : super._();

  /// Message identifier.
  MessageId get id;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_MessageNotFoundImplCopyWith<_$ChatError_MessageNotFoundImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_NodeNotFoundImplCopyWith<$Res> {
  factory _$$ChatError_NodeNotFoundImplCopyWith(
          _$ChatError_NodeNotFoundImpl value,
          $Res Function(_$ChatError_NodeNotFoundImpl) then) =
      __$$ChatError_NodeNotFoundImplCopyWithImpl<$Res>;
  @useResult
  $Res call({MessageId id});
}

/// @nodoc
class __$$ChatError_NodeNotFoundImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_NodeNotFoundImpl>
    implements _$$ChatError_NodeNotFoundImplCopyWith<$Res> {
  __$$ChatError_NodeNotFoundImplCopyWithImpl(
      _$ChatError_NodeNotFoundImpl _value,
      $Res Function(_$ChatError_NodeNotFoundImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? id = null,
  }) {
    return _then(_$ChatError_NodeNotFoundImpl(
      id: null == id
          ? _value.id
          : id // ignore: cast_nullable_to_non_nullable
              as MessageId,
    ));
  }
}

/// @nodoc

class _$ChatError_NodeNotFoundImpl extends ChatError_NodeNotFound {
  const _$ChatError_NodeNotFoundImpl({required this.id}) : super._();

  /// Node identifier.
  @override
  final MessageId id;

  @override
  String toString() {
    return 'ChatError.nodeNotFound(id: $id)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_NodeNotFoundImpl &&
            (identical(other.id, id) || other.id == id));
  }

  @override
  int get hashCode => Object.hash(runtimeType, id);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_NodeNotFoundImplCopyWith<_$ChatError_NodeNotFoundImpl>
      get copyWith => __$$ChatError_NodeNotFoundImplCopyWithImpl<
          _$ChatError_NodeNotFoundImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return nodeNotFound(id);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return nodeNotFound?.call(id);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (nodeNotFound != null) {
      return nodeNotFound(id);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return nodeNotFound(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return nodeNotFound?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (nodeNotFound != null) {
      return nodeNotFound(this);
    }
    return orElse();
  }
}

abstract class ChatError_NodeNotFound extends ChatError {
  const factory ChatError_NodeNotFound({required final MessageId id}) =
      _$ChatError_NodeNotFoundImpl;
  const ChatError_NodeNotFound._() : super._();

  /// Node identifier.
  MessageId get id;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_NodeNotFoundImplCopyWith<_$ChatError_NodeNotFoundImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_BranchNotFoundImplCopyWith<$Res> {
  factory _$$ChatError_BranchNotFoundImplCopyWith(
          _$ChatError_BranchNotFoundImpl value,
          $Res Function(_$ChatError_BranchNotFoundImpl) then) =
      __$$ChatError_BranchNotFoundImplCopyWithImpl<$Res>;
  @useResult
  $Res call({BranchId id});
}

/// @nodoc
class __$$ChatError_BranchNotFoundImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_BranchNotFoundImpl>
    implements _$$ChatError_BranchNotFoundImplCopyWith<$Res> {
  __$$ChatError_BranchNotFoundImplCopyWithImpl(
      _$ChatError_BranchNotFoundImpl _value,
      $Res Function(_$ChatError_BranchNotFoundImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? id = null,
  }) {
    return _then(_$ChatError_BranchNotFoundImpl(
      id: null == id
          ? _value.id
          : id // ignore: cast_nullable_to_non_nullable
              as BranchId,
    ));
  }
}

/// @nodoc

class _$ChatError_BranchNotFoundImpl extends ChatError_BranchNotFound {
  const _$ChatError_BranchNotFoundImpl({required this.id}) : super._();

  /// Branch identifier.
  @override
  final BranchId id;

  @override
  String toString() {
    return 'ChatError.branchNotFound(id: $id)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_BranchNotFoundImpl &&
            (identical(other.id, id) || other.id == id));
  }

  @override
  int get hashCode => Object.hash(runtimeType, id);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_BranchNotFoundImplCopyWith<_$ChatError_BranchNotFoundImpl>
      get copyWith => __$$ChatError_BranchNotFoundImplCopyWithImpl<
          _$ChatError_BranchNotFoundImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return branchNotFound(id);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return branchNotFound?.call(id);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (branchNotFound != null) {
      return branchNotFound(id);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return branchNotFound(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return branchNotFound?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (branchNotFound != null) {
      return branchNotFound(this);
    }
    return orElse();
  }
}

abstract class ChatError_BranchNotFound extends ChatError {
  const factory ChatError_BranchNotFound({required final BranchId id}) =
      _$ChatError_BranchNotFoundImpl;
  const ChatError_BranchNotFound._() : super._();

  /// Branch identifier.
  BranchId get id;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_BranchNotFoundImplCopyWith<_$ChatError_BranchNotFoundImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_CancelledImplCopyWith<$Res> {
  factory _$$ChatError_CancelledImplCopyWith(_$ChatError_CancelledImpl value,
          $Res Function(_$ChatError_CancelledImpl) then) =
      __$$ChatError_CancelledImplCopyWithImpl<$Res>;
  @useResult
  $Res call({TurnId turn});
}

/// @nodoc
class __$$ChatError_CancelledImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_CancelledImpl>
    implements _$$ChatError_CancelledImplCopyWith<$Res> {
  __$$ChatError_CancelledImplCopyWithImpl(_$ChatError_CancelledImpl _value,
      $Res Function(_$ChatError_CancelledImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? turn = null,
  }) {
    return _then(_$ChatError_CancelledImpl(
      turn: null == turn
          ? _value.turn
          : turn // ignore: cast_nullable_to_non_nullable
              as TurnId,
    ));
  }
}

/// @nodoc

class _$ChatError_CancelledImpl extends ChatError_Cancelled {
  const _$ChatError_CancelledImpl({required this.turn}) : super._();

  /// Cancelled turn identifier.
  @override
  final TurnId turn;

  @override
  String toString() {
    return 'ChatError.cancelled(turn: $turn)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_CancelledImpl &&
            (identical(other.turn, turn) || other.turn == turn));
  }

  @override
  int get hashCode => Object.hash(runtimeType, turn);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_CancelledImplCopyWith<_$ChatError_CancelledImpl> get copyWith =>
      __$$ChatError_CancelledImplCopyWithImpl<_$ChatError_CancelledImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return cancelled(turn);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return cancelled?.call(turn);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (cancelled != null) {
      return cancelled(turn);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return cancelled(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return cancelled?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (cancelled != null) {
      return cancelled(this);
    }
    return orElse();
  }
}

abstract class ChatError_Cancelled extends ChatError {
  const factory ChatError_Cancelled({required final TurnId turn}) =
      _$ChatError_CancelledImpl;
  const ChatError_Cancelled._() : super._();

  /// Cancelled turn identifier.
  TurnId get turn;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_CancelledImplCopyWith<_$ChatError_CancelledImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_MalformedIdImplCopyWith<$Res> {
  factory _$$ChatError_MalformedIdImplCopyWith(
          _$ChatError_MalformedIdImpl value,
          $Res Function(_$ChatError_MalformedIdImpl) then) =
      __$$ChatError_MalformedIdImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String details});
}

/// @nodoc
class __$$ChatError_MalformedIdImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_MalformedIdImpl>
    implements _$$ChatError_MalformedIdImplCopyWith<$Res> {
  __$$ChatError_MalformedIdImplCopyWithImpl(_$ChatError_MalformedIdImpl _value,
      $Res Function(_$ChatError_MalformedIdImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? details = null,
  }) {
    return _then(_$ChatError_MalformedIdImpl(
      details: null == details
          ? _value.details
          : details // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ChatError_MalformedIdImpl extends ChatError_MalformedId {
  const _$ChatError_MalformedIdImpl({required this.details}) : super._();

  /// Error description.
  @override
  final String details;

  @override
  String toString() {
    return 'ChatError.malformedId(details: $details)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_MalformedIdImpl &&
            (identical(other.details, details) || other.details == details));
  }

  @override
  int get hashCode => Object.hash(runtimeType, details);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_MalformedIdImplCopyWith<_$ChatError_MalformedIdImpl>
      get copyWith => __$$ChatError_MalformedIdImplCopyWithImpl<
          _$ChatError_MalformedIdImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return malformedId(details);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return malformedId?.call(details);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (malformedId != null) {
      return malformedId(details);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return malformedId(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return malformedId?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (malformedId != null) {
      return malformedId(this);
    }
    return orElse();
  }
}

abstract class ChatError_MalformedId extends ChatError {
  const factory ChatError_MalformedId({required final String details}) =
      _$ChatError_MalformedIdImpl;
  const ChatError_MalformedId._() : super._();

  /// Error description.
  String get details;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_MalformedIdImplCopyWith<_$ChatError_MalformedIdImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_StoreImplCopyWith<$Res> {
  factory _$$ChatError_StoreImplCopyWith(_$ChatError_StoreImpl value,
          $Res Function(_$ChatError_StoreImpl) then) =
      __$$ChatError_StoreImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String details});
}

/// @nodoc
class __$$ChatError_StoreImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_StoreImpl>
    implements _$$ChatError_StoreImplCopyWith<$Res> {
  __$$ChatError_StoreImplCopyWithImpl(
      _$ChatError_StoreImpl _value, $Res Function(_$ChatError_StoreImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? details = null,
  }) {
    return _then(_$ChatError_StoreImpl(
      details: null == details
          ? _value.details
          : details // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ChatError_StoreImpl extends ChatError_Store {
  const _$ChatError_StoreImpl({required this.details}) : super._();

  /// Error description.
  @override
  final String details;

  @override
  String toString() {
    return 'ChatError.store(details: $details)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_StoreImpl &&
            (identical(other.details, details) || other.details == details));
  }

  @override
  int get hashCode => Object.hash(runtimeType, details);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_StoreImplCopyWith<_$ChatError_StoreImpl> get copyWith =>
      __$$ChatError_StoreImplCopyWithImpl<_$ChatError_StoreImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return store(details);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return store?.call(details);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (store != null) {
      return store(details);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return store(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return store?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (store != null) {
      return store(this);
    }
    return orElse();
  }
}

abstract class ChatError_Store extends ChatError {
  const factory ChatError_Store({required final String details}) =
      _$ChatError_StoreImpl;
  const ChatError_Store._() : super._();

  /// Error description.
  String get details;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_StoreImplCopyWith<_$ChatError_StoreImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_IoImplCopyWith<$Res> {
  factory _$$ChatError_IoImplCopyWith(
          _$ChatError_IoImpl value, $Res Function(_$ChatError_IoImpl) then) =
      __$$ChatError_IoImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String details});
}

/// @nodoc
class __$$ChatError_IoImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_IoImpl>
    implements _$$ChatError_IoImplCopyWith<$Res> {
  __$$ChatError_IoImplCopyWithImpl(
      _$ChatError_IoImpl _value, $Res Function(_$ChatError_IoImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? details = null,
  }) {
    return _then(_$ChatError_IoImpl(
      details: null == details
          ? _value.details
          : details // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ChatError_IoImpl extends ChatError_Io {
  const _$ChatError_IoImpl({required this.details}) : super._();

  /// Error description.
  @override
  final String details;

  @override
  String toString() {
    return 'ChatError.io(details: $details)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_IoImpl &&
            (identical(other.details, details) || other.details == details));
  }

  @override
  int get hashCode => Object.hash(runtimeType, details);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_IoImplCopyWith<_$ChatError_IoImpl> get copyWith =>
      __$$ChatError_IoImplCopyWithImpl<_$ChatError_IoImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return io(details);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return io?.call(details);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (io != null) {
      return io(details);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return io(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return io?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (io != null) {
      return io(this);
    }
    return orElse();
  }
}

abstract class ChatError_Io extends ChatError {
  const factory ChatError_Io({required final String details}) =
      _$ChatError_IoImpl;
  const ChatError_Io._() : super._();

  /// Error description.
  String get details;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_IoImplCopyWith<_$ChatError_IoImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_SerializationImplCopyWith<$Res> {
  factory _$$ChatError_SerializationImplCopyWith(
          _$ChatError_SerializationImpl value,
          $Res Function(_$ChatError_SerializationImpl) then) =
      __$$ChatError_SerializationImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String details});
}

/// @nodoc
class __$$ChatError_SerializationImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_SerializationImpl>
    implements _$$ChatError_SerializationImplCopyWith<$Res> {
  __$$ChatError_SerializationImplCopyWithImpl(
      _$ChatError_SerializationImpl _value,
      $Res Function(_$ChatError_SerializationImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? details = null,
  }) {
    return _then(_$ChatError_SerializationImpl(
      details: null == details
          ? _value.details
          : details // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ChatError_SerializationImpl extends ChatError_Serialization {
  const _$ChatError_SerializationImpl({required this.details}) : super._();

  /// Error description.
  @override
  final String details;

  @override
  String toString() {
    return 'ChatError.serialization(details: $details)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_SerializationImpl &&
            (identical(other.details, details) || other.details == details));
  }

  @override
  int get hashCode => Object.hash(runtimeType, details);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_SerializationImplCopyWith<_$ChatError_SerializationImpl>
      get copyWith => __$$ChatError_SerializationImplCopyWithImpl<
          _$ChatError_SerializationImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return serialization(details);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return serialization?.call(details);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (serialization != null) {
      return serialization(details);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return serialization(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return serialization?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (serialization != null) {
      return serialization(this);
    }
    return orElse();
  }
}

abstract class ChatError_Serialization extends ChatError {
  const factory ChatError_Serialization({required final String details}) =
      _$ChatError_SerializationImpl;
  const ChatError_Serialization._() : super._();

  /// Error description.
  String get details;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_SerializationImplCopyWith<_$ChatError_SerializationImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_PresetNotFoundImplCopyWith<$Res> {
  factory _$$ChatError_PresetNotFoundImplCopyWith(
          _$ChatError_PresetNotFoundImpl value,
          $Res Function(_$ChatError_PresetNotFoundImpl) then) =
      __$$ChatError_PresetNotFoundImplCopyWithImpl<$Res>;
  @useResult
  $Res call({PresetId preset});
}

/// @nodoc
class __$$ChatError_PresetNotFoundImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_PresetNotFoundImpl>
    implements _$$ChatError_PresetNotFoundImplCopyWith<$Res> {
  __$$ChatError_PresetNotFoundImplCopyWithImpl(
      _$ChatError_PresetNotFoundImpl _value,
      $Res Function(_$ChatError_PresetNotFoundImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? preset = null,
  }) {
    return _then(_$ChatError_PresetNotFoundImpl(
      preset: null == preset
          ? _value.preset
          : preset // ignore: cast_nullable_to_non_nullable
              as PresetId,
    ));
  }
}

/// @nodoc

class _$ChatError_PresetNotFoundImpl extends ChatError_PresetNotFound {
  const _$ChatError_PresetNotFoundImpl({required this.preset}) : super._();

  /// Missing preset identifier.
  @override
  final PresetId preset;

  @override
  String toString() {
    return 'ChatError.presetNotFound(preset: $preset)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_PresetNotFoundImpl &&
            (identical(other.preset, preset) || other.preset == preset));
  }

  @override
  int get hashCode => Object.hash(runtimeType, preset);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_PresetNotFoundImplCopyWith<_$ChatError_PresetNotFoundImpl>
      get copyWith => __$$ChatError_PresetNotFoundImplCopyWithImpl<
          _$ChatError_PresetNotFoundImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return presetNotFound(preset);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return presetNotFound?.call(preset);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (presetNotFound != null) {
      return presetNotFound(preset);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return presetNotFound(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return presetNotFound?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (presetNotFound != null) {
      return presetNotFound(this);
    }
    return orElse();
  }
}

abstract class ChatError_PresetNotFound extends ChatError {
  const factory ChatError_PresetNotFound({required final PresetId preset}) =
      _$ChatError_PresetNotFoundImpl;
  const ChatError_PresetNotFound._() : super._();

  /// Missing preset identifier.
  PresetId get preset;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_PresetNotFoundImplCopyWith<_$ChatError_PresetNotFoundImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_BackendErrorImplCopyWith<$Res> {
  factory _$$ChatError_BackendErrorImplCopyWith(
          _$ChatError_BackendErrorImpl value,
          $Res Function(_$ChatError_BackendErrorImpl) then) =
      __$$ChatError_BackendErrorImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String details});
}

/// @nodoc
class __$$ChatError_BackendErrorImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_BackendErrorImpl>
    implements _$$ChatError_BackendErrorImplCopyWith<$Res> {
  __$$ChatError_BackendErrorImplCopyWithImpl(
      _$ChatError_BackendErrorImpl _value,
      $Res Function(_$ChatError_BackendErrorImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? details = null,
  }) {
    return _then(_$ChatError_BackendErrorImpl(
      details: null == details
          ? _value.details
          : details // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ChatError_BackendErrorImpl extends ChatError_BackendError {
  const _$ChatError_BackendErrorImpl({required this.details}) : super._();

  /// Error description.
  @override
  final String details;

  @override
  String toString() {
    return 'ChatError.backendError(details: $details)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_BackendErrorImpl &&
            (identical(other.details, details) || other.details == details));
  }

  @override
  int get hashCode => Object.hash(runtimeType, details);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_BackendErrorImplCopyWith<_$ChatError_BackendErrorImpl>
      get copyWith => __$$ChatError_BackendErrorImplCopyWithImpl<
          _$ChatError_BackendErrorImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return backendError(details);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return backendError?.call(details);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (backendError != null) {
      return backendError(details);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return backendError(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return backendError?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (backendError != null) {
      return backendError(this);
    }
    return orElse();
  }
}

abstract class ChatError_BackendError extends ChatError {
  const factory ChatError_BackendError({required final String details}) =
      _$ChatError_BackendErrorImpl;
  const ChatError_BackendError._() : super._();

  /// Error description.
  String get details;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_BackendErrorImplCopyWith<_$ChatError_BackendErrorImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_DecryptionFailedImplCopyWith<$Res> {
  factory _$$ChatError_DecryptionFailedImplCopyWith(
          _$ChatError_DecryptionFailedImpl value,
          $Res Function(_$ChatError_DecryptionFailedImpl) then) =
      __$$ChatError_DecryptionFailedImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String details});
}

/// @nodoc
class __$$ChatError_DecryptionFailedImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_DecryptionFailedImpl>
    implements _$$ChatError_DecryptionFailedImplCopyWith<$Res> {
  __$$ChatError_DecryptionFailedImplCopyWithImpl(
      _$ChatError_DecryptionFailedImpl _value,
      $Res Function(_$ChatError_DecryptionFailedImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? details = null,
  }) {
    return _then(_$ChatError_DecryptionFailedImpl(
      details: null == details
          ? _value.details
          : details // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ChatError_DecryptionFailedImpl extends ChatError_DecryptionFailed {
  const _$ChatError_DecryptionFailedImpl({required this.details}) : super._();

  /// Error description.
  @override
  final String details;

  @override
  String toString() {
    return 'ChatError.decryptionFailed(details: $details)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_DecryptionFailedImpl &&
            (identical(other.details, details) || other.details == details));
  }

  @override
  int get hashCode => Object.hash(runtimeType, details);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_DecryptionFailedImplCopyWith<_$ChatError_DecryptionFailedImpl>
      get copyWith => __$$ChatError_DecryptionFailedImplCopyWithImpl<
          _$ChatError_DecryptionFailedImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return decryptionFailed(details);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return decryptionFailed?.call(details);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (decryptionFailed != null) {
      return decryptionFailed(details);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return decryptionFailed(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return decryptionFailed?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (decryptionFailed != null) {
      return decryptionFailed(this);
    }
    return orElse();
  }
}

abstract class ChatError_DecryptionFailed extends ChatError {
  const factory ChatError_DecryptionFailed({required final String details}) =
      _$ChatError_DecryptionFailedImpl;
  const ChatError_DecryptionFailed._() : super._();

  /// Error description.
  String get details;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_DecryptionFailedImplCopyWith<_$ChatError_DecryptionFailedImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_InvalidKeyImplCopyWith<$Res> {
  factory _$$ChatError_InvalidKeyImplCopyWith(_$ChatError_InvalidKeyImpl value,
          $Res Function(_$ChatError_InvalidKeyImpl) then) =
      __$$ChatError_InvalidKeyImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String details});
}

/// @nodoc
class __$$ChatError_InvalidKeyImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_InvalidKeyImpl>
    implements _$$ChatError_InvalidKeyImplCopyWith<$Res> {
  __$$ChatError_InvalidKeyImplCopyWithImpl(_$ChatError_InvalidKeyImpl _value,
      $Res Function(_$ChatError_InvalidKeyImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? details = null,
  }) {
    return _then(_$ChatError_InvalidKeyImpl(
      details: null == details
          ? _value.details
          : details // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ChatError_InvalidKeyImpl extends ChatError_InvalidKey {
  const _$ChatError_InvalidKeyImpl({required this.details}) : super._();

  /// Error description.
  @override
  final String details;

  @override
  String toString() {
    return 'ChatError.invalidKey(details: $details)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_InvalidKeyImpl &&
            (identical(other.details, details) || other.details == details));
  }

  @override
  int get hashCode => Object.hash(runtimeType, details);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_InvalidKeyImplCopyWith<_$ChatError_InvalidKeyImpl>
      get copyWith =>
          __$$ChatError_InvalidKeyImplCopyWithImpl<_$ChatError_InvalidKeyImpl>(
              this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return invalidKey(details);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return invalidKey?.call(details);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (invalidKey != null) {
      return invalidKey(details);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return invalidKey(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return invalidKey?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (invalidKey != null) {
      return invalidKey(this);
    }
    return orElse();
  }
}

abstract class ChatError_InvalidKey extends ChatError {
  const factory ChatError_InvalidKey({required final String details}) =
      _$ChatError_InvalidKeyImpl;
  const ChatError_InvalidKey._() : super._();

  /// Error description.
  String get details;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_InvalidKeyImplCopyWith<_$ChatError_InvalidKeyImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_InvalidArgumentImplCopyWith<$Res> {
  factory _$$ChatError_InvalidArgumentImplCopyWith(
          _$ChatError_InvalidArgumentImpl value,
          $Res Function(_$ChatError_InvalidArgumentImpl) then) =
      __$$ChatError_InvalidArgumentImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String reason});
}

/// @nodoc
class __$$ChatError_InvalidArgumentImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_InvalidArgumentImpl>
    implements _$$ChatError_InvalidArgumentImplCopyWith<$Res> {
  __$$ChatError_InvalidArgumentImplCopyWithImpl(
      _$ChatError_InvalidArgumentImpl _value,
      $Res Function(_$ChatError_InvalidArgumentImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? reason = null,
  }) {
    return _then(_$ChatError_InvalidArgumentImpl(
      reason: null == reason
          ? _value.reason
          : reason // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ChatError_InvalidArgumentImpl extends ChatError_InvalidArgument {
  const _$ChatError_InvalidArgumentImpl({required this.reason}) : super._();

  /// Explanation of why the argument is invalid.
  @override
  final String reason;

  @override
  String toString() {
    return 'ChatError.invalidArgument(reason: $reason)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_InvalidArgumentImpl &&
            (identical(other.reason, reason) || other.reason == reason));
  }

  @override
  int get hashCode => Object.hash(runtimeType, reason);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_InvalidArgumentImplCopyWith<_$ChatError_InvalidArgumentImpl>
      get copyWith => __$$ChatError_InvalidArgumentImplCopyWithImpl<
          _$ChatError_InvalidArgumentImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return invalidArgument(reason);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return invalidArgument?.call(reason);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (invalidArgument != null) {
      return invalidArgument(reason);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return invalidArgument(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return invalidArgument?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (invalidArgument != null) {
      return invalidArgument(this);
    }
    return orElse();
  }
}

abstract class ChatError_InvalidArgument extends ChatError {
  const factory ChatError_InvalidArgument({required final String reason}) =
      _$ChatError_InvalidArgumentImpl;
  const ChatError_InvalidArgument._() : super._();

  /// Explanation of why the argument is invalid.
  String get reason;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_InvalidArgumentImplCopyWith<_$ChatError_InvalidArgumentImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_InternalImplCopyWith<$Res> {
  factory _$$ChatError_InternalImplCopyWith(_$ChatError_InternalImpl value,
          $Res Function(_$ChatError_InternalImpl) then) =
      __$$ChatError_InternalImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String details});
}

/// @nodoc
class __$$ChatError_InternalImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_InternalImpl>
    implements _$$ChatError_InternalImplCopyWith<$Res> {
  __$$ChatError_InternalImplCopyWithImpl(_$ChatError_InternalImpl _value,
      $Res Function(_$ChatError_InternalImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? details = null,
  }) {
    return _then(_$ChatError_InternalImpl(
      details: null == details
          ? _value.details
          : details // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ChatError_InternalImpl extends ChatError_Internal {
  const _$ChatError_InternalImpl({required this.details}) : super._();

  /// Error description.
  @override
  final String details;

  @override
  String toString() {
    return 'ChatError.internal(details: $details)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_InternalImpl &&
            (identical(other.details, details) || other.details == details));
  }

  @override
  int get hashCode => Object.hash(runtimeType, details);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_InternalImplCopyWith<_$ChatError_InternalImpl> get copyWith =>
      __$$ChatError_InternalImplCopyWithImpl<_$ChatError_InternalImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return internal(details);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return internal?.call(details);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (internal != null) {
      return internal(details);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return internal(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return internal?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (internal != null) {
      return internal(this);
    }
    return orElse();
  }
}

abstract class ChatError_Internal extends ChatError {
  const factory ChatError_Internal({required final String details}) =
      _$ChatError_InternalImpl;
  const ChatError_Internal._() : super._();

  /// Error description.
  String get details;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_InternalImplCopyWith<_$ChatError_InternalImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_ConfigImplCopyWith<$Res> {
  factory _$$ChatError_ConfigImplCopyWith(_$ChatError_ConfigImpl value,
          $Res Function(_$ChatError_ConfigImpl) then) =
      __$$ChatError_ConfigImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String details});
}

/// @nodoc
class __$$ChatError_ConfigImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_ConfigImpl>
    implements _$$ChatError_ConfigImplCopyWith<$Res> {
  __$$ChatError_ConfigImplCopyWithImpl(_$ChatError_ConfigImpl _value,
      $Res Function(_$ChatError_ConfigImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? details = null,
  }) {
    return _then(_$ChatError_ConfigImpl(
      details: null == details
          ? _value.details
          : details // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ChatError_ConfigImpl extends ChatError_Config {
  const _$ChatError_ConfigImpl({required this.details}) : super._();

  /// Diagnostic details.
  @override
  final String details;

  @override
  String toString() {
    return 'ChatError.config(details: $details)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_ConfigImpl &&
            (identical(other.details, details) || other.details == details));
  }

  @override
  int get hashCode => Object.hash(runtimeType, details);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_ConfigImplCopyWith<_$ChatError_ConfigImpl> get copyWith =>
      __$$ChatError_ConfigImplCopyWithImpl<_$ChatError_ConfigImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return config(details);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return config?.call(details);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (config != null) {
      return config(details);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return config(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return config?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (config != null) {
      return config(this);
    }
    return orElse();
  }
}

abstract class ChatError_Config extends ChatError {
  const factory ChatError_Config({required final String details}) =
      _$ChatError_ConfigImpl;
  const ChatError_Config._() : super._();

  /// Diagnostic details.
  String get details;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_ConfigImplCopyWith<_$ChatError_ConfigImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ChatError_VcsImplCopyWith<$Res> {
  factory _$$ChatError_VcsImplCopyWith(
          _$ChatError_VcsImpl value, $Res Function(_$ChatError_VcsImpl) then) =
      __$$ChatError_VcsImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String details});
}

/// @nodoc
class __$$ChatError_VcsImplCopyWithImpl<$Res>
    extends _$ChatErrorCopyWithImpl<$Res, _$ChatError_VcsImpl>
    implements _$$ChatError_VcsImplCopyWith<$Res> {
  __$$ChatError_VcsImplCopyWithImpl(
      _$ChatError_VcsImpl _value, $Res Function(_$ChatError_VcsImpl) _then)
      : super(_value, _then);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? details = null,
  }) {
    return _then(_$ChatError_VcsImpl(
      details: null == details
          ? _value.details
          : details // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ChatError_VcsImpl extends ChatError_Vcs {
  const _$ChatError_VcsImpl({required this.details}) : super._();

  /// Diagnostic details.
  @override
  final String details;

  @override
  String toString() {
    return 'ChatError.vcs(details: $details)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ChatError_VcsImpl &&
            (identical(other.details, details) || other.details == details));
  }

  @override
  int get hashCode => Object.hash(runtimeType, details);

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ChatError_VcsImplCopyWith<_$ChatError_VcsImpl> get copyWith =>
      __$$ChatError_VcsImplCopyWithImpl<_$ChatError_VcsImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String model, ModelStatus status) modelNotReady,
    required TResult Function(BigInt size, BigInt max) attachmentTooLarge,
    required TResult Function(String hash) attachmentNotFound,
    required TResult Function(String model, String modality, String reason)
        unsupportedModality,
    required TResult Function(int used, int budget) contextFull,
    required TResult Function(ToolName tool) toolDenied,
    required TResult Function(String endpoint, String reason)
        backendUnreachable,
    required TResult Function(ConversationId id) conversationNotFound,
    required TResult Function(MessageId id) messageNotFound,
    required TResult Function(MessageId id) nodeNotFound,
    required TResult Function(BranchId id) branchNotFound,
    required TResult Function(TurnId turn) cancelled,
    required TResult Function(String details) malformedId,
    required TResult Function(String details) store,
    required TResult Function(String details) io,
    required TResult Function(String details) serialization,
    required TResult Function(PresetId preset) presetNotFound,
    required TResult Function(String details) backendError,
    required TResult Function(String details) decryptionFailed,
    required TResult Function(String details) invalidKey,
    required TResult Function(String reason) invalidArgument,
    required TResult Function(String details) internal,
    required TResult Function(String details) config,
    required TResult Function(String details) vcs,
  }) {
    return vcs(details);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String model, ModelStatus status)? modelNotReady,
    TResult? Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult? Function(String hash)? attachmentNotFound,
    TResult? Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult? Function(int used, int budget)? contextFull,
    TResult? Function(ToolName tool)? toolDenied,
    TResult? Function(String endpoint, String reason)? backendUnreachable,
    TResult? Function(ConversationId id)? conversationNotFound,
    TResult? Function(MessageId id)? messageNotFound,
    TResult? Function(MessageId id)? nodeNotFound,
    TResult? Function(BranchId id)? branchNotFound,
    TResult? Function(TurnId turn)? cancelled,
    TResult? Function(String details)? malformedId,
    TResult? Function(String details)? store,
    TResult? Function(String details)? io,
    TResult? Function(String details)? serialization,
    TResult? Function(PresetId preset)? presetNotFound,
    TResult? Function(String details)? backendError,
    TResult? Function(String details)? decryptionFailed,
    TResult? Function(String details)? invalidKey,
    TResult? Function(String reason)? invalidArgument,
    TResult? Function(String details)? internal,
    TResult? Function(String details)? config,
    TResult? Function(String details)? vcs,
  }) {
    return vcs?.call(details);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String model, ModelStatus status)? modelNotReady,
    TResult Function(BigInt size, BigInt max)? attachmentTooLarge,
    TResult Function(String hash)? attachmentNotFound,
    TResult Function(String model, String modality, String reason)?
        unsupportedModality,
    TResult Function(int used, int budget)? contextFull,
    TResult Function(ToolName tool)? toolDenied,
    TResult Function(String endpoint, String reason)? backendUnreachable,
    TResult Function(ConversationId id)? conversationNotFound,
    TResult Function(MessageId id)? messageNotFound,
    TResult Function(MessageId id)? nodeNotFound,
    TResult Function(BranchId id)? branchNotFound,
    TResult Function(TurnId turn)? cancelled,
    TResult Function(String details)? malformedId,
    TResult Function(String details)? store,
    TResult Function(String details)? io,
    TResult Function(String details)? serialization,
    TResult Function(PresetId preset)? presetNotFound,
    TResult Function(String details)? backendError,
    TResult Function(String details)? decryptionFailed,
    TResult Function(String details)? invalidKey,
    TResult Function(String reason)? invalidArgument,
    TResult Function(String details)? internal,
    TResult Function(String details)? config,
    TResult Function(String details)? vcs,
    required TResult orElse(),
  }) {
    if (vcs != null) {
      return vcs(details);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ChatError_ModelNotReady value) modelNotReady,
    required TResult Function(ChatError_AttachmentTooLarge value)
        attachmentTooLarge,
    required TResult Function(ChatError_AttachmentNotFound value)
        attachmentNotFound,
    required TResult Function(ChatError_UnsupportedModality value)
        unsupportedModality,
    required TResult Function(ChatError_ContextFull value) contextFull,
    required TResult Function(ChatError_ToolDenied value) toolDenied,
    required TResult Function(ChatError_BackendUnreachable value)
        backendUnreachable,
    required TResult Function(ChatError_ConversationNotFound value)
        conversationNotFound,
    required TResult Function(ChatError_MessageNotFound value) messageNotFound,
    required TResult Function(ChatError_NodeNotFound value) nodeNotFound,
    required TResult Function(ChatError_BranchNotFound value) branchNotFound,
    required TResult Function(ChatError_Cancelled value) cancelled,
    required TResult Function(ChatError_MalformedId value) malformedId,
    required TResult Function(ChatError_Store value) store,
    required TResult Function(ChatError_Io value) io,
    required TResult Function(ChatError_Serialization value) serialization,
    required TResult Function(ChatError_PresetNotFound value) presetNotFound,
    required TResult Function(ChatError_BackendError value) backendError,
    required TResult Function(ChatError_DecryptionFailed value)
        decryptionFailed,
    required TResult Function(ChatError_InvalidKey value) invalidKey,
    required TResult Function(ChatError_InvalidArgument value) invalidArgument,
    required TResult Function(ChatError_Internal value) internal,
    required TResult Function(ChatError_Config value) config,
    required TResult Function(ChatError_Vcs value) vcs,
  }) {
    return vcs(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult? Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult? Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult? Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult? Function(ChatError_ContextFull value)? contextFull,
    TResult? Function(ChatError_ToolDenied value)? toolDenied,
    TResult? Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult? Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult? Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult? Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult? Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult? Function(ChatError_Cancelled value)? cancelled,
    TResult? Function(ChatError_MalformedId value)? malformedId,
    TResult? Function(ChatError_Store value)? store,
    TResult? Function(ChatError_Io value)? io,
    TResult? Function(ChatError_Serialization value)? serialization,
    TResult? Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult? Function(ChatError_BackendError value)? backendError,
    TResult? Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult? Function(ChatError_InvalidKey value)? invalidKey,
    TResult? Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult? Function(ChatError_Internal value)? internal,
    TResult? Function(ChatError_Config value)? config,
    TResult? Function(ChatError_Vcs value)? vcs,
  }) {
    return vcs?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ChatError_ModelNotReady value)? modelNotReady,
    TResult Function(ChatError_AttachmentTooLarge value)? attachmentTooLarge,
    TResult Function(ChatError_AttachmentNotFound value)? attachmentNotFound,
    TResult Function(ChatError_UnsupportedModality value)? unsupportedModality,
    TResult Function(ChatError_ContextFull value)? contextFull,
    TResult Function(ChatError_ToolDenied value)? toolDenied,
    TResult Function(ChatError_BackendUnreachable value)? backendUnreachable,
    TResult Function(ChatError_ConversationNotFound value)?
        conversationNotFound,
    TResult Function(ChatError_MessageNotFound value)? messageNotFound,
    TResult Function(ChatError_NodeNotFound value)? nodeNotFound,
    TResult Function(ChatError_BranchNotFound value)? branchNotFound,
    TResult Function(ChatError_Cancelled value)? cancelled,
    TResult Function(ChatError_MalformedId value)? malformedId,
    TResult Function(ChatError_Store value)? store,
    TResult Function(ChatError_Io value)? io,
    TResult Function(ChatError_Serialization value)? serialization,
    TResult Function(ChatError_PresetNotFound value)? presetNotFound,
    TResult Function(ChatError_BackendError value)? backendError,
    TResult Function(ChatError_DecryptionFailed value)? decryptionFailed,
    TResult Function(ChatError_InvalidKey value)? invalidKey,
    TResult Function(ChatError_InvalidArgument value)? invalidArgument,
    TResult Function(ChatError_Internal value)? internal,
    TResult Function(ChatError_Config value)? config,
    TResult Function(ChatError_Vcs value)? vcs,
    required TResult orElse(),
  }) {
    if (vcs != null) {
      return vcs(this);
    }
    return orElse();
  }
}

abstract class ChatError_Vcs extends ChatError {
  const factory ChatError_Vcs({required final String details}) =
      _$ChatError_VcsImpl;
  const ChatError_Vcs._() : super._();

  /// Diagnostic details.
  String get details;

  /// Create a copy of ChatError
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ChatError_VcsImplCopyWith<_$ChatError_VcsImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

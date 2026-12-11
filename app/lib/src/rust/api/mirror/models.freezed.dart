// coverage:ignore-file
// GENERATED CODE - DO NOT MODIFY BY HAND
// ignore_for_file: type=lint
// ignore_for_file: unused_element, deprecated_member_use, deprecated_member_use_from_same_package, use_function_type_syntax_for_parameters, unnecessary_const, avoid_init_to_null, invalid_override_different_default_values_named, prefer_expression_function_bodies, annotate_overrides, invalid_annotation_target, unnecessary_question_mark

part of 'models.dart';

// **************************************************************************
// FreezedGenerator
// **************************************************************************

T _$identity<T>(T value) => value;

final _privateConstructorUsedError = UnsupportedError(
    'It seems like you constructed your class using `MyClass._()`. This constructor is only meant to be used by freezed and you are not supposed to need it nor use it.\nPlease check the documentation here for more information: https://github.com/rrousselGit/freezed#adding-getters-and-methods-to-our-models');

/// @nodoc
mixin _$ContentPart {
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String field0) text,
    required TResult Function(String field0) reasoning,
    required TResult Function(ToolCallId id, String name, String arguments)
        toolCall,
    required TResult Function(ToolCallId id, String output, bool isError)
        toolResult,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String field0)? text,
    TResult? Function(String field0)? reasoning,
    TResult? Function(ToolCallId id, String name, String arguments)? toolCall,
    TResult? Function(ToolCallId id, String output, bool isError)? toolResult,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String field0)? text,
    TResult Function(String field0)? reasoning,
    TResult Function(ToolCallId id, String name, String arguments)? toolCall,
    TResult Function(ToolCallId id, String output, bool isError)? toolResult,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ContentPart_Text value) text,
    required TResult Function(ContentPart_Reasoning value) reasoning,
    required TResult Function(ContentPart_ToolCall value) toolCall,
    required TResult Function(ContentPart_ToolResult value) toolResult,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ContentPart_Text value)? text,
    TResult? Function(ContentPart_Reasoning value)? reasoning,
    TResult? Function(ContentPart_ToolCall value)? toolCall,
    TResult? Function(ContentPart_ToolResult value)? toolResult,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ContentPart_Text value)? text,
    TResult Function(ContentPart_Reasoning value)? reasoning,
    TResult Function(ContentPart_ToolCall value)? toolCall,
    TResult Function(ContentPart_ToolResult value)? toolResult,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class $ContentPartCopyWith<$Res> {
  factory $ContentPartCopyWith(
          ContentPart value, $Res Function(ContentPart) then) =
      _$ContentPartCopyWithImpl<$Res, ContentPart>;
}

/// @nodoc
class _$ContentPartCopyWithImpl<$Res, $Val extends ContentPart>
    implements $ContentPartCopyWith<$Res> {
  _$ContentPartCopyWithImpl(this._value, this._then);

  // ignore: unused_field
  final $Val _value;
  // ignore: unused_field
  final $Res Function($Val) _then;

  /// Create a copy of ContentPart
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc
abstract class _$$ContentPart_TextImplCopyWith<$Res> {
  factory _$$ContentPart_TextImplCopyWith(_$ContentPart_TextImpl value,
          $Res Function(_$ContentPart_TextImpl) then) =
      __$$ContentPart_TextImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String field0});
}

/// @nodoc
class __$$ContentPart_TextImplCopyWithImpl<$Res>
    extends _$ContentPartCopyWithImpl<$Res, _$ContentPart_TextImpl>
    implements _$$ContentPart_TextImplCopyWith<$Res> {
  __$$ContentPart_TextImplCopyWithImpl(_$ContentPart_TextImpl _value,
      $Res Function(_$ContentPart_TextImpl) _then)
      : super(_value, _then);

  /// Create a copy of ContentPart
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? field0 = null,
  }) {
    return _then(_$ContentPart_TextImpl(
      null == field0
          ? _value.field0
          : field0 // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ContentPart_TextImpl extends ContentPart_Text {
  const _$ContentPart_TextImpl(this.field0) : super._();

  @override
  final String field0;

  @override
  String toString() {
    return 'ContentPart.text(field0: $field0)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ContentPart_TextImpl &&
            (identical(other.field0, field0) || other.field0 == field0));
  }

  @override
  int get hashCode => Object.hash(runtimeType, field0);

  /// Create a copy of ContentPart
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ContentPart_TextImplCopyWith<_$ContentPart_TextImpl> get copyWith =>
      __$$ContentPart_TextImplCopyWithImpl<_$ContentPart_TextImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String field0) text,
    required TResult Function(String field0) reasoning,
    required TResult Function(ToolCallId id, String name, String arguments)
        toolCall,
    required TResult Function(ToolCallId id, String output, bool isError)
        toolResult,
  }) {
    return text(field0);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String field0)? text,
    TResult? Function(String field0)? reasoning,
    TResult? Function(ToolCallId id, String name, String arguments)? toolCall,
    TResult? Function(ToolCallId id, String output, bool isError)? toolResult,
  }) {
    return text?.call(field0);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String field0)? text,
    TResult Function(String field0)? reasoning,
    TResult Function(ToolCallId id, String name, String arguments)? toolCall,
    TResult Function(ToolCallId id, String output, bool isError)? toolResult,
    required TResult orElse(),
  }) {
    if (text != null) {
      return text(field0);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ContentPart_Text value) text,
    required TResult Function(ContentPart_Reasoning value) reasoning,
    required TResult Function(ContentPart_ToolCall value) toolCall,
    required TResult Function(ContentPart_ToolResult value) toolResult,
  }) {
    return text(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ContentPart_Text value)? text,
    TResult? Function(ContentPart_Reasoning value)? reasoning,
    TResult? Function(ContentPart_ToolCall value)? toolCall,
    TResult? Function(ContentPart_ToolResult value)? toolResult,
  }) {
    return text?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ContentPart_Text value)? text,
    TResult Function(ContentPart_Reasoning value)? reasoning,
    TResult Function(ContentPart_ToolCall value)? toolCall,
    TResult Function(ContentPart_ToolResult value)? toolResult,
    required TResult orElse(),
  }) {
    if (text != null) {
      return text(this);
    }
    return orElse();
  }
}

abstract class ContentPart_Text extends ContentPart {
  const factory ContentPart_Text(final String field0) = _$ContentPart_TextImpl;
  const ContentPart_Text._() : super._();

  String get field0;

  /// Create a copy of ContentPart
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ContentPart_TextImplCopyWith<_$ContentPart_TextImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ContentPart_ReasoningImplCopyWith<$Res> {
  factory _$$ContentPart_ReasoningImplCopyWith(
          _$ContentPart_ReasoningImpl value,
          $Res Function(_$ContentPart_ReasoningImpl) then) =
      __$$ContentPart_ReasoningImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String field0});
}

/// @nodoc
class __$$ContentPart_ReasoningImplCopyWithImpl<$Res>
    extends _$ContentPartCopyWithImpl<$Res, _$ContentPart_ReasoningImpl>
    implements _$$ContentPart_ReasoningImplCopyWith<$Res> {
  __$$ContentPart_ReasoningImplCopyWithImpl(_$ContentPart_ReasoningImpl _value,
      $Res Function(_$ContentPart_ReasoningImpl) _then)
      : super(_value, _then);

  /// Create a copy of ContentPart
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? field0 = null,
  }) {
    return _then(_$ContentPart_ReasoningImpl(
      null == field0
          ? _value.field0
          : field0 // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ContentPart_ReasoningImpl extends ContentPart_Reasoning {
  const _$ContentPart_ReasoningImpl(this.field0) : super._();

  @override
  final String field0;

  @override
  String toString() {
    return 'ContentPart.reasoning(field0: $field0)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ContentPart_ReasoningImpl &&
            (identical(other.field0, field0) || other.field0 == field0));
  }

  @override
  int get hashCode => Object.hash(runtimeType, field0);

  /// Create a copy of ContentPart
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ContentPart_ReasoningImplCopyWith<_$ContentPart_ReasoningImpl>
      get copyWith => __$$ContentPart_ReasoningImplCopyWithImpl<
          _$ContentPart_ReasoningImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String field0) text,
    required TResult Function(String field0) reasoning,
    required TResult Function(ToolCallId id, String name, String arguments)
        toolCall,
    required TResult Function(ToolCallId id, String output, bool isError)
        toolResult,
  }) {
    return reasoning(field0);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String field0)? text,
    TResult? Function(String field0)? reasoning,
    TResult? Function(ToolCallId id, String name, String arguments)? toolCall,
    TResult? Function(ToolCallId id, String output, bool isError)? toolResult,
  }) {
    return reasoning?.call(field0);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String field0)? text,
    TResult Function(String field0)? reasoning,
    TResult Function(ToolCallId id, String name, String arguments)? toolCall,
    TResult Function(ToolCallId id, String output, bool isError)? toolResult,
    required TResult orElse(),
  }) {
    if (reasoning != null) {
      return reasoning(field0);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ContentPart_Text value) text,
    required TResult Function(ContentPart_Reasoning value) reasoning,
    required TResult Function(ContentPart_ToolCall value) toolCall,
    required TResult Function(ContentPart_ToolResult value) toolResult,
  }) {
    return reasoning(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ContentPart_Text value)? text,
    TResult? Function(ContentPart_Reasoning value)? reasoning,
    TResult? Function(ContentPart_ToolCall value)? toolCall,
    TResult? Function(ContentPart_ToolResult value)? toolResult,
  }) {
    return reasoning?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ContentPart_Text value)? text,
    TResult Function(ContentPart_Reasoning value)? reasoning,
    TResult Function(ContentPart_ToolCall value)? toolCall,
    TResult Function(ContentPart_ToolResult value)? toolResult,
    required TResult orElse(),
  }) {
    if (reasoning != null) {
      return reasoning(this);
    }
    return orElse();
  }
}

abstract class ContentPart_Reasoning extends ContentPart {
  const factory ContentPart_Reasoning(final String field0) =
      _$ContentPart_ReasoningImpl;
  const ContentPart_Reasoning._() : super._();

  String get field0;

  /// Create a copy of ContentPart
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ContentPart_ReasoningImplCopyWith<_$ContentPart_ReasoningImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ContentPart_ToolCallImplCopyWith<$Res> {
  factory _$$ContentPart_ToolCallImplCopyWith(_$ContentPart_ToolCallImpl value,
          $Res Function(_$ContentPart_ToolCallImpl) then) =
      __$$ContentPart_ToolCallImplCopyWithImpl<$Res>;
  @useResult
  $Res call({ToolCallId id, String name, String arguments});
}

/// @nodoc
class __$$ContentPart_ToolCallImplCopyWithImpl<$Res>
    extends _$ContentPartCopyWithImpl<$Res, _$ContentPart_ToolCallImpl>
    implements _$$ContentPart_ToolCallImplCopyWith<$Res> {
  __$$ContentPart_ToolCallImplCopyWithImpl(_$ContentPart_ToolCallImpl _value,
      $Res Function(_$ContentPart_ToolCallImpl) _then)
      : super(_value, _then);

  /// Create a copy of ContentPart
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? id = null,
    Object? name = null,
    Object? arguments = null,
  }) {
    return _then(_$ContentPart_ToolCallImpl(
      id: null == id
          ? _value.id
          : id // ignore: cast_nullable_to_non_nullable
              as ToolCallId,
      name: null == name
          ? _value.name
          : name // ignore: cast_nullable_to_non_nullable
              as String,
      arguments: null == arguments
          ? _value.arguments
          : arguments // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$ContentPart_ToolCallImpl extends ContentPart_ToolCall {
  const _$ContentPart_ToolCallImpl(
      {required this.id, required this.name, required this.arguments})
      : super._();

  /// Type-safe tool call ID.
  @override
  final ToolCallId id;

  /// Name of the tool.
  @override
  final String name;

  /// JSON-encoded arguments for the tool.
  @override
  final String arguments;

  @override
  String toString() {
    return 'ContentPart.toolCall(id: $id, name: $name, arguments: $arguments)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ContentPart_ToolCallImpl &&
            (identical(other.id, id) || other.id == id) &&
            (identical(other.name, name) || other.name == name) &&
            (identical(other.arguments, arguments) ||
                other.arguments == arguments));
  }

  @override
  int get hashCode => Object.hash(runtimeType, id, name, arguments);

  /// Create a copy of ContentPart
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ContentPart_ToolCallImplCopyWith<_$ContentPart_ToolCallImpl>
      get copyWith =>
          __$$ContentPart_ToolCallImplCopyWithImpl<_$ContentPart_ToolCallImpl>(
              this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String field0) text,
    required TResult Function(String field0) reasoning,
    required TResult Function(ToolCallId id, String name, String arguments)
        toolCall,
    required TResult Function(ToolCallId id, String output, bool isError)
        toolResult,
  }) {
    return toolCall(id, name, arguments);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String field0)? text,
    TResult? Function(String field0)? reasoning,
    TResult? Function(ToolCallId id, String name, String arguments)? toolCall,
    TResult? Function(ToolCallId id, String output, bool isError)? toolResult,
  }) {
    return toolCall?.call(id, name, arguments);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String field0)? text,
    TResult Function(String field0)? reasoning,
    TResult Function(ToolCallId id, String name, String arguments)? toolCall,
    TResult Function(ToolCallId id, String output, bool isError)? toolResult,
    required TResult orElse(),
  }) {
    if (toolCall != null) {
      return toolCall(id, name, arguments);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ContentPart_Text value) text,
    required TResult Function(ContentPart_Reasoning value) reasoning,
    required TResult Function(ContentPart_ToolCall value) toolCall,
    required TResult Function(ContentPart_ToolResult value) toolResult,
  }) {
    return toolCall(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ContentPart_Text value)? text,
    TResult? Function(ContentPart_Reasoning value)? reasoning,
    TResult? Function(ContentPart_ToolCall value)? toolCall,
    TResult? Function(ContentPart_ToolResult value)? toolResult,
  }) {
    return toolCall?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ContentPart_Text value)? text,
    TResult Function(ContentPart_Reasoning value)? reasoning,
    TResult Function(ContentPart_ToolCall value)? toolCall,
    TResult Function(ContentPart_ToolResult value)? toolResult,
    required TResult orElse(),
  }) {
    if (toolCall != null) {
      return toolCall(this);
    }
    return orElse();
  }
}

abstract class ContentPart_ToolCall extends ContentPart {
  const factory ContentPart_ToolCall(
      {required final ToolCallId id,
      required final String name,
      required final String arguments}) = _$ContentPart_ToolCallImpl;
  const ContentPart_ToolCall._() : super._();

  /// Type-safe tool call ID.
  ToolCallId get id;

  /// Name of the tool.
  String get name;

  /// JSON-encoded arguments for the tool.
  String get arguments;

  /// Create a copy of ContentPart
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ContentPart_ToolCallImplCopyWith<_$ContentPart_ToolCallImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$ContentPart_ToolResultImplCopyWith<$Res> {
  factory _$$ContentPart_ToolResultImplCopyWith(
          _$ContentPart_ToolResultImpl value,
          $Res Function(_$ContentPart_ToolResultImpl) then) =
      __$$ContentPart_ToolResultImplCopyWithImpl<$Res>;
  @useResult
  $Res call({ToolCallId id, String output, bool isError});
}

/// @nodoc
class __$$ContentPart_ToolResultImplCopyWithImpl<$Res>
    extends _$ContentPartCopyWithImpl<$Res, _$ContentPart_ToolResultImpl>
    implements _$$ContentPart_ToolResultImplCopyWith<$Res> {
  __$$ContentPart_ToolResultImplCopyWithImpl(
      _$ContentPart_ToolResultImpl _value,
      $Res Function(_$ContentPart_ToolResultImpl) _then)
      : super(_value, _then);

  /// Create a copy of ContentPart
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? id = null,
    Object? output = null,
    Object? isError = null,
  }) {
    return _then(_$ContentPart_ToolResultImpl(
      id: null == id
          ? _value.id
          : id // ignore: cast_nullable_to_non_nullable
              as ToolCallId,
      output: null == output
          ? _value.output
          : output // ignore: cast_nullable_to_non_nullable
              as String,
      isError: null == isError
          ? _value.isError
          : isError // ignore: cast_nullable_to_non_nullable
              as bool,
    ));
  }
}

/// @nodoc

class _$ContentPart_ToolResultImpl extends ContentPart_ToolResult {
  const _$ContentPart_ToolResultImpl(
      {required this.id, required this.output, required this.isError})
      : super._();

  /// ID corresponding to the `ToolCall`.
  @override
  final ToolCallId id;

  /// String output of the tool.
  @override
  final String output;

  /// Whether the tool execution resulted in an error.
  @override
  final bool isError;

  @override
  String toString() {
    return 'ContentPart.toolResult(id: $id, output: $output, isError: $isError)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$ContentPart_ToolResultImpl &&
            (identical(other.id, id) || other.id == id) &&
            (identical(other.output, output) || other.output == output) &&
            (identical(other.isError, isError) || other.isError == isError));
  }

  @override
  int get hashCode => Object.hash(runtimeType, id, output, isError);

  /// Create a copy of ContentPart
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$ContentPart_ToolResultImplCopyWith<_$ContentPart_ToolResultImpl>
      get copyWith => __$$ContentPart_ToolResultImplCopyWithImpl<
          _$ContentPart_ToolResultImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(String field0) text,
    required TResult Function(String field0) reasoning,
    required TResult Function(ToolCallId id, String name, String arguments)
        toolCall,
    required TResult Function(ToolCallId id, String output, bool isError)
        toolResult,
  }) {
    return toolResult(id, output, isError);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(String field0)? text,
    TResult? Function(String field0)? reasoning,
    TResult? Function(ToolCallId id, String name, String arguments)? toolCall,
    TResult? Function(ToolCallId id, String output, bool isError)? toolResult,
  }) {
    return toolResult?.call(id, output, isError);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(String field0)? text,
    TResult Function(String field0)? reasoning,
    TResult Function(ToolCallId id, String name, String arguments)? toolCall,
    TResult Function(ToolCallId id, String output, bool isError)? toolResult,
    required TResult orElse(),
  }) {
    if (toolResult != null) {
      return toolResult(id, output, isError);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(ContentPart_Text value) text,
    required TResult Function(ContentPart_Reasoning value) reasoning,
    required TResult Function(ContentPart_ToolCall value) toolCall,
    required TResult Function(ContentPart_ToolResult value) toolResult,
  }) {
    return toolResult(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(ContentPart_Text value)? text,
    TResult? Function(ContentPart_Reasoning value)? reasoning,
    TResult? Function(ContentPart_ToolCall value)? toolCall,
    TResult? Function(ContentPart_ToolResult value)? toolResult,
  }) {
    return toolResult?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(ContentPart_Text value)? text,
    TResult Function(ContentPart_Reasoning value)? reasoning,
    TResult Function(ContentPart_ToolCall value)? toolCall,
    TResult Function(ContentPart_ToolResult value)? toolResult,
    required TResult orElse(),
  }) {
    if (toolResult != null) {
      return toolResult(this);
    }
    return orElse();
  }
}

abstract class ContentPart_ToolResult extends ContentPart {
  const factory ContentPart_ToolResult(
      {required final ToolCallId id,
      required final String output,
      required final bool isError}) = _$ContentPart_ToolResultImpl;
  const ContentPart_ToolResult._() : super._();

  /// ID corresponding to the `ToolCall`.
  ToolCallId get id;

  /// String output of the tool.
  String get output;

  /// Whether the tool execution resulted in an error.
  bool get isError;

  /// Create a copy of ContentPart
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$ContentPart_ToolResultImplCopyWith<_$ContentPart_ToolResultImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
mixin _$QueueItemKind {
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function() nextTurn,
    required TResult Function(int stepIndex, int totalSteps) taskStep,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function()? nextTurn,
    TResult? Function(int stepIndex, int totalSteps)? taskStep,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function()? nextTurn,
    TResult Function(int stepIndex, int totalSteps)? taskStep,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(QueueItemKind_NextTurn value) nextTurn,
    required TResult Function(QueueItemKind_TaskStep value) taskStep,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(QueueItemKind_NextTurn value)? nextTurn,
    TResult? Function(QueueItemKind_TaskStep value)? taskStep,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(QueueItemKind_NextTurn value)? nextTurn,
    TResult Function(QueueItemKind_TaskStep value)? taskStep,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class $QueueItemKindCopyWith<$Res> {
  factory $QueueItemKindCopyWith(
          QueueItemKind value, $Res Function(QueueItemKind) then) =
      _$QueueItemKindCopyWithImpl<$Res, QueueItemKind>;
}

/// @nodoc
class _$QueueItemKindCopyWithImpl<$Res, $Val extends QueueItemKind>
    implements $QueueItemKindCopyWith<$Res> {
  _$QueueItemKindCopyWithImpl(this._value, this._then);

  // ignore: unused_field
  final $Val _value;
  // ignore: unused_field
  final $Res Function($Val) _then;

  /// Create a copy of QueueItemKind
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc
abstract class _$$QueueItemKind_NextTurnImplCopyWith<$Res> {
  factory _$$QueueItemKind_NextTurnImplCopyWith(
          _$QueueItemKind_NextTurnImpl value,
          $Res Function(_$QueueItemKind_NextTurnImpl) then) =
      __$$QueueItemKind_NextTurnImplCopyWithImpl<$Res>;
}

/// @nodoc
class __$$QueueItemKind_NextTurnImplCopyWithImpl<$Res>
    extends _$QueueItemKindCopyWithImpl<$Res, _$QueueItemKind_NextTurnImpl>
    implements _$$QueueItemKind_NextTurnImplCopyWith<$Res> {
  __$$QueueItemKind_NextTurnImplCopyWithImpl(
      _$QueueItemKind_NextTurnImpl _value,
      $Res Function(_$QueueItemKind_NextTurnImpl) _then)
      : super(_value, _then);

  /// Create a copy of QueueItemKind
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc

class _$QueueItemKind_NextTurnImpl extends QueueItemKind_NextTurn {
  const _$QueueItemKind_NextTurnImpl() : super._();

  @override
  String toString() {
    return 'QueueItemKind.nextTurn()';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$QueueItemKind_NextTurnImpl);
  }

  @override
  int get hashCode => runtimeType.hashCode;

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function() nextTurn,
    required TResult Function(int stepIndex, int totalSteps) taskStep,
  }) {
    return nextTurn();
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function()? nextTurn,
    TResult? Function(int stepIndex, int totalSteps)? taskStep,
  }) {
    return nextTurn?.call();
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function()? nextTurn,
    TResult Function(int stepIndex, int totalSteps)? taskStep,
    required TResult orElse(),
  }) {
    if (nextTurn != null) {
      return nextTurn();
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(QueueItemKind_NextTurn value) nextTurn,
    required TResult Function(QueueItemKind_TaskStep value) taskStep,
  }) {
    return nextTurn(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(QueueItemKind_NextTurn value)? nextTurn,
    TResult? Function(QueueItemKind_TaskStep value)? taskStep,
  }) {
    return nextTurn?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(QueueItemKind_NextTurn value)? nextTurn,
    TResult Function(QueueItemKind_TaskStep value)? taskStep,
    required TResult orElse(),
  }) {
    if (nextTurn != null) {
      return nextTurn(this);
    }
    return orElse();
  }
}

abstract class QueueItemKind_NextTurn extends QueueItemKind {
  const factory QueueItemKind_NextTurn() = _$QueueItemKind_NextTurnImpl;
  const QueueItemKind_NextTurn._() : super._();
}

/// @nodoc
abstract class _$$QueueItemKind_TaskStepImplCopyWith<$Res> {
  factory _$$QueueItemKind_TaskStepImplCopyWith(
          _$QueueItemKind_TaskStepImpl value,
          $Res Function(_$QueueItemKind_TaskStepImpl) then) =
      __$$QueueItemKind_TaskStepImplCopyWithImpl<$Res>;
  @useResult
  $Res call({int stepIndex, int totalSteps});
}

/// @nodoc
class __$$QueueItemKind_TaskStepImplCopyWithImpl<$Res>
    extends _$QueueItemKindCopyWithImpl<$Res, _$QueueItemKind_TaskStepImpl>
    implements _$$QueueItemKind_TaskStepImplCopyWith<$Res> {
  __$$QueueItemKind_TaskStepImplCopyWithImpl(
      _$QueueItemKind_TaskStepImpl _value,
      $Res Function(_$QueueItemKind_TaskStepImpl) _then)
      : super(_value, _then);

  /// Create a copy of QueueItemKind
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? stepIndex = null,
    Object? totalSteps = null,
  }) {
    return _then(_$QueueItemKind_TaskStepImpl(
      stepIndex: null == stepIndex
          ? _value.stepIndex
          : stepIndex // ignore: cast_nullable_to_non_nullable
              as int,
      totalSteps: null == totalSteps
          ? _value.totalSteps
          : totalSteps // ignore: cast_nullable_to_non_nullable
              as int,
    ));
  }
}

/// @nodoc

class _$QueueItemKind_TaskStepImpl extends QueueItemKind_TaskStep {
  const _$QueueItemKind_TaskStepImpl(
      {required this.stepIndex, required this.totalSteps})
      : super._();

  /// Step index.
  @override
  final int stepIndex;

  /// Total steps.
  @override
  final int totalSteps;

  @override
  String toString() {
    return 'QueueItemKind.taskStep(stepIndex: $stepIndex, totalSteps: $totalSteps)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$QueueItemKind_TaskStepImpl &&
            (identical(other.stepIndex, stepIndex) ||
                other.stepIndex == stepIndex) &&
            (identical(other.totalSteps, totalSteps) ||
                other.totalSteps == totalSteps));
  }

  @override
  int get hashCode => Object.hash(runtimeType, stepIndex, totalSteps);

  /// Create a copy of QueueItemKind
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$QueueItemKind_TaskStepImplCopyWith<_$QueueItemKind_TaskStepImpl>
      get copyWith => __$$QueueItemKind_TaskStepImplCopyWithImpl<
          _$QueueItemKind_TaskStepImpl>(this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function() nextTurn,
    required TResult Function(int stepIndex, int totalSteps) taskStep,
  }) {
    return taskStep(stepIndex, totalSteps);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function()? nextTurn,
    TResult? Function(int stepIndex, int totalSteps)? taskStep,
  }) {
    return taskStep?.call(stepIndex, totalSteps);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function()? nextTurn,
    TResult Function(int stepIndex, int totalSteps)? taskStep,
    required TResult orElse(),
  }) {
    if (taskStep != null) {
      return taskStep(stepIndex, totalSteps);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(QueueItemKind_NextTurn value) nextTurn,
    required TResult Function(QueueItemKind_TaskStep value) taskStep,
  }) {
    return taskStep(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(QueueItemKind_NextTurn value)? nextTurn,
    TResult? Function(QueueItemKind_TaskStep value)? taskStep,
  }) {
    return taskStep?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(QueueItemKind_NextTurn value)? nextTurn,
    TResult Function(QueueItemKind_TaskStep value)? taskStep,
    required TResult orElse(),
  }) {
    if (taskStep != null) {
      return taskStep(this);
    }
    return orElse();
  }
}

abstract class QueueItemKind_TaskStep extends QueueItemKind {
  const factory QueueItemKind_TaskStep(
      {required final int stepIndex,
      required final int totalSteps}) = _$QueueItemKind_TaskStepImpl;
  const QueueItemKind_TaskStep._() : super._();

  /// Step index.
  int get stepIndex;

  /// Total steps.
  int get totalSteps;

  /// Create a copy of QueueItemKind
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$QueueItemKind_TaskStepImplCopyWith<_$QueueItemKind_TaskStepImpl>
      get copyWith => throw _privateConstructorUsedError;
}

/// @nodoc
mixin _$RunStatus {
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(int position) queued,
    required TResult Function() running,
    required TResult Function(BigInt? expectedIdleMs) yielded,
    required TResult Function() completed,
    required TResult Function() stopped,
    required TResult Function(String reason) failed,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(int position)? queued,
    TResult? Function()? running,
    TResult? Function(BigInt? expectedIdleMs)? yielded,
    TResult? Function()? completed,
    TResult? Function()? stopped,
    TResult? Function(String reason)? failed,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(int position)? queued,
    TResult Function()? running,
    TResult Function(BigInt? expectedIdleMs)? yielded,
    TResult Function()? completed,
    TResult Function()? stopped,
    TResult Function(String reason)? failed,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(RunStatus_Queued value) queued,
    required TResult Function(RunStatus_Running value) running,
    required TResult Function(RunStatus_Yielded value) yielded,
    required TResult Function(RunStatus_Completed value) completed,
    required TResult Function(RunStatus_Stopped value) stopped,
    required TResult Function(RunStatus_Failed value) failed,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(RunStatus_Queued value)? queued,
    TResult? Function(RunStatus_Running value)? running,
    TResult? Function(RunStatus_Yielded value)? yielded,
    TResult? Function(RunStatus_Completed value)? completed,
    TResult? Function(RunStatus_Stopped value)? stopped,
    TResult? Function(RunStatus_Failed value)? failed,
  }) =>
      throw _privateConstructorUsedError;
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(RunStatus_Queued value)? queued,
    TResult Function(RunStatus_Running value)? running,
    TResult Function(RunStatus_Yielded value)? yielded,
    TResult Function(RunStatus_Completed value)? completed,
    TResult Function(RunStatus_Stopped value)? stopped,
    TResult Function(RunStatus_Failed value)? failed,
    required TResult orElse(),
  }) =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class $RunStatusCopyWith<$Res> {
  factory $RunStatusCopyWith(RunStatus value, $Res Function(RunStatus) then) =
      _$RunStatusCopyWithImpl<$Res, RunStatus>;
}

/// @nodoc
class _$RunStatusCopyWithImpl<$Res, $Val extends RunStatus>
    implements $RunStatusCopyWith<$Res> {
  _$RunStatusCopyWithImpl(this._value, this._then);

  // ignore: unused_field
  final $Val _value;
  // ignore: unused_field
  final $Res Function($Val) _then;

  /// Create a copy of RunStatus
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc
abstract class _$$RunStatus_QueuedImplCopyWith<$Res> {
  factory _$$RunStatus_QueuedImplCopyWith(_$RunStatus_QueuedImpl value,
          $Res Function(_$RunStatus_QueuedImpl) then) =
      __$$RunStatus_QueuedImplCopyWithImpl<$Res>;
  @useResult
  $Res call({int position});
}

/// @nodoc
class __$$RunStatus_QueuedImplCopyWithImpl<$Res>
    extends _$RunStatusCopyWithImpl<$Res, _$RunStatus_QueuedImpl>
    implements _$$RunStatus_QueuedImplCopyWith<$Res> {
  __$$RunStatus_QueuedImplCopyWithImpl(_$RunStatus_QueuedImpl _value,
      $Res Function(_$RunStatus_QueuedImpl) _then)
      : super(_value, _then);

  /// Create a copy of RunStatus
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? position = null,
  }) {
    return _then(_$RunStatus_QueuedImpl(
      position: null == position
          ? _value.position
          : position // ignore: cast_nullable_to_non_nullable
              as int,
    ));
  }
}

/// @nodoc

class _$RunStatus_QueuedImpl extends RunStatus_Queued {
  const _$RunStatus_QueuedImpl({required this.position}) : super._();

  /// 0-based position in queue.
  @override
  final int position;

  @override
  String toString() {
    return 'RunStatus.queued(position: $position)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$RunStatus_QueuedImpl &&
            (identical(other.position, position) ||
                other.position == position));
  }

  @override
  int get hashCode => Object.hash(runtimeType, position);

  /// Create a copy of RunStatus
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$RunStatus_QueuedImplCopyWith<_$RunStatus_QueuedImpl> get copyWith =>
      __$$RunStatus_QueuedImplCopyWithImpl<_$RunStatus_QueuedImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(int position) queued,
    required TResult Function() running,
    required TResult Function(BigInt? expectedIdleMs) yielded,
    required TResult Function() completed,
    required TResult Function() stopped,
    required TResult Function(String reason) failed,
  }) {
    return queued(position);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(int position)? queued,
    TResult? Function()? running,
    TResult? Function(BigInt? expectedIdleMs)? yielded,
    TResult? Function()? completed,
    TResult? Function()? stopped,
    TResult? Function(String reason)? failed,
  }) {
    return queued?.call(position);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(int position)? queued,
    TResult Function()? running,
    TResult Function(BigInt? expectedIdleMs)? yielded,
    TResult Function()? completed,
    TResult Function()? stopped,
    TResult Function(String reason)? failed,
    required TResult orElse(),
  }) {
    if (queued != null) {
      return queued(position);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(RunStatus_Queued value) queued,
    required TResult Function(RunStatus_Running value) running,
    required TResult Function(RunStatus_Yielded value) yielded,
    required TResult Function(RunStatus_Completed value) completed,
    required TResult Function(RunStatus_Stopped value) stopped,
    required TResult Function(RunStatus_Failed value) failed,
  }) {
    return queued(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(RunStatus_Queued value)? queued,
    TResult? Function(RunStatus_Running value)? running,
    TResult? Function(RunStatus_Yielded value)? yielded,
    TResult? Function(RunStatus_Completed value)? completed,
    TResult? Function(RunStatus_Stopped value)? stopped,
    TResult? Function(RunStatus_Failed value)? failed,
  }) {
    return queued?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(RunStatus_Queued value)? queued,
    TResult Function(RunStatus_Running value)? running,
    TResult Function(RunStatus_Yielded value)? yielded,
    TResult Function(RunStatus_Completed value)? completed,
    TResult Function(RunStatus_Stopped value)? stopped,
    TResult Function(RunStatus_Failed value)? failed,
    required TResult orElse(),
  }) {
    if (queued != null) {
      return queued(this);
    }
    return orElse();
  }
}

abstract class RunStatus_Queued extends RunStatus {
  const factory RunStatus_Queued({required final int position}) =
      _$RunStatus_QueuedImpl;
  const RunStatus_Queued._() : super._();

  /// 0-based position in queue.
  int get position;

  /// Create a copy of RunStatus
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$RunStatus_QueuedImplCopyWith<_$RunStatus_QueuedImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$RunStatus_RunningImplCopyWith<$Res> {
  factory _$$RunStatus_RunningImplCopyWith(_$RunStatus_RunningImpl value,
          $Res Function(_$RunStatus_RunningImpl) then) =
      __$$RunStatus_RunningImplCopyWithImpl<$Res>;
}

/// @nodoc
class __$$RunStatus_RunningImplCopyWithImpl<$Res>
    extends _$RunStatusCopyWithImpl<$Res, _$RunStatus_RunningImpl>
    implements _$$RunStatus_RunningImplCopyWith<$Res> {
  __$$RunStatus_RunningImplCopyWithImpl(_$RunStatus_RunningImpl _value,
      $Res Function(_$RunStatus_RunningImpl) _then)
      : super(_value, _then);

  /// Create a copy of RunStatus
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc

class _$RunStatus_RunningImpl extends RunStatus_Running {
  const _$RunStatus_RunningImpl() : super._();

  @override
  String toString() {
    return 'RunStatus.running()';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType && other is _$RunStatus_RunningImpl);
  }

  @override
  int get hashCode => runtimeType.hashCode;

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(int position) queued,
    required TResult Function() running,
    required TResult Function(BigInt? expectedIdleMs) yielded,
    required TResult Function() completed,
    required TResult Function() stopped,
    required TResult Function(String reason) failed,
  }) {
    return running();
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(int position)? queued,
    TResult? Function()? running,
    TResult? Function(BigInt? expectedIdleMs)? yielded,
    TResult? Function()? completed,
    TResult? Function()? stopped,
    TResult? Function(String reason)? failed,
  }) {
    return running?.call();
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(int position)? queued,
    TResult Function()? running,
    TResult Function(BigInt? expectedIdleMs)? yielded,
    TResult Function()? completed,
    TResult Function()? stopped,
    TResult Function(String reason)? failed,
    required TResult orElse(),
  }) {
    if (running != null) {
      return running();
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(RunStatus_Queued value) queued,
    required TResult Function(RunStatus_Running value) running,
    required TResult Function(RunStatus_Yielded value) yielded,
    required TResult Function(RunStatus_Completed value) completed,
    required TResult Function(RunStatus_Stopped value) stopped,
    required TResult Function(RunStatus_Failed value) failed,
  }) {
    return running(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(RunStatus_Queued value)? queued,
    TResult? Function(RunStatus_Running value)? running,
    TResult? Function(RunStatus_Yielded value)? yielded,
    TResult? Function(RunStatus_Completed value)? completed,
    TResult? Function(RunStatus_Stopped value)? stopped,
    TResult? Function(RunStatus_Failed value)? failed,
  }) {
    return running?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(RunStatus_Queued value)? queued,
    TResult Function(RunStatus_Running value)? running,
    TResult Function(RunStatus_Yielded value)? yielded,
    TResult Function(RunStatus_Completed value)? completed,
    TResult Function(RunStatus_Stopped value)? stopped,
    TResult Function(RunStatus_Failed value)? failed,
    required TResult orElse(),
  }) {
    if (running != null) {
      return running(this);
    }
    return orElse();
  }
}

abstract class RunStatus_Running extends RunStatus {
  const factory RunStatus_Running() = _$RunStatus_RunningImpl;
  const RunStatus_Running._() : super._();
}

/// @nodoc
abstract class _$$RunStatus_YieldedImplCopyWith<$Res> {
  factory _$$RunStatus_YieldedImplCopyWith(_$RunStatus_YieldedImpl value,
          $Res Function(_$RunStatus_YieldedImpl) then) =
      __$$RunStatus_YieldedImplCopyWithImpl<$Res>;
  @useResult
  $Res call({BigInt? expectedIdleMs});
}

/// @nodoc
class __$$RunStatus_YieldedImplCopyWithImpl<$Res>
    extends _$RunStatusCopyWithImpl<$Res, _$RunStatus_YieldedImpl>
    implements _$$RunStatus_YieldedImplCopyWith<$Res> {
  __$$RunStatus_YieldedImplCopyWithImpl(_$RunStatus_YieldedImpl _value,
      $Res Function(_$RunStatus_YieldedImpl) _then)
      : super(_value, _then);

  /// Create a copy of RunStatus
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? expectedIdleMs = freezed,
  }) {
    return _then(_$RunStatus_YieldedImpl(
      expectedIdleMs: freezed == expectedIdleMs
          ? _value.expectedIdleMs
          : expectedIdleMs // ignore: cast_nullable_to_non_nullable
              as BigInt?,
    ));
  }
}

/// @nodoc

class _$RunStatus_YieldedImpl extends RunStatus_Yielded {
  const _$RunStatus_YieldedImpl({this.expectedIdleMs}) : super._();

  /// Optional estimated idle duration in milliseconds.
  @override
  final BigInt? expectedIdleMs;

  @override
  String toString() {
    return 'RunStatus.yielded(expectedIdleMs: $expectedIdleMs)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$RunStatus_YieldedImpl &&
            (identical(other.expectedIdleMs, expectedIdleMs) ||
                other.expectedIdleMs == expectedIdleMs));
  }

  @override
  int get hashCode => Object.hash(runtimeType, expectedIdleMs);

  /// Create a copy of RunStatus
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$RunStatus_YieldedImplCopyWith<_$RunStatus_YieldedImpl> get copyWith =>
      __$$RunStatus_YieldedImplCopyWithImpl<_$RunStatus_YieldedImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(int position) queued,
    required TResult Function() running,
    required TResult Function(BigInt? expectedIdleMs) yielded,
    required TResult Function() completed,
    required TResult Function() stopped,
    required TResult Function(String reason) failed,
  }) {
    return yielded(expectedIdleMs);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(int position)? queued,
    TResult? Function()? running,
    TResult? Function(BigInt? expectedIdleMs)? yielded,
    TResult? Function()? completed,
    TResult? Function()? stopped,
    TResult? Function(String reason)? failed,
  }) {
    return yielded?.call(expectedIdleMs);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(int position)? queued,
    TResult Function()? running,
    TResult Function(BigInt? expectedIdleMs)? yielded,
    TResult Function()? completed,
    TResult Function()? stopped,
    TResult Function(String reason)? failed,
    required TResult orElse(),
  }) {
    if (yielded != null) {
      return yielded(expectedIdleMs);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(RunStatus_Queued value) queued,
    required TResult Function(RunStatus_Running value) running,
    required TResult Function(RunStatus_Yielded value) yielded,
    required TResult Function(RunStatus_Completed value) completed,
    required TResult Function(RunStatus_Stopped value) stopped,
    required TResult Function(RunStatus_Failed value) failed,
  }) {
    return yielded(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(RunStatus_Queued value)? queued,
    TResult? Function(RunStatus_Running value)? running,
    TResult? Function(RunStatus_Yielded value)? yielded,
    TResult? Function(RunStatus_Completed value)? completed,
    TResult? Function(RunStatus_Stopped value)? stopped,
    TResult? Function(RunStatus_Failed value)? failed,
  }) {
    return yielded?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(RunStatus_Queued value)? queued,
    TResult Function(RunStatus_Running value)? running,
    TResult Function(RunStatus_Yielded value)? yielded,
    TResult Function(RunStatus_Completed value)? completed,
    TResult Function(RunStatus_Stopped value)? stopped,
    TResult Function(RunStatus_Failed value)? failed,
    required TResult orElse(),
  }) {
    if (yielded != null) {
      return yielded(this);
    }
    return orElse();
  }
}

abstract class RunStatus_Yielded extends RunStatus {
  const factory RunStatus_Yielded({final BigInt? expectedIdleMs}) =
      _$RunStatus_YieldedImpl;
  const RunStatus_Yielded._() : super._();

  /// Optional estimated idle duration in milliseconds.
  BigInt? get expectedIdleMs;

  /// Create a copy of RunStatus
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$RunStatus_YieldedImplCopyWith<_$RunStatus_YieldedImpl> get copyWith =>
      throw _privateConstructorUsedError;
}

/// @nodoc
abstract class _$$RunStatus_CompletedImplCopyWith<$Res> {
  factory _$$RunStatus_CompletedImplCopyWith(_$RunStatus_CompletedImpl value,
          $Res Function(_$RunStatus_CompletedImpl) then) =
      __$$RunStatus_CompletedImplCopyWithImpl<$Res>;
}

/// @nodoc
class __$$RunStatus_CompletedImplCopyWithImpl<$Res>
    extends _$RunStatusCopyWithImpl<$Res, _$RunStatus_CompletedImpl>
    implements _$$RunStatus_CompletedImplCopyWith<$Res> {
  __$$RunStatus_CompletedImplCopyWithImpl(_$RunStatus_CompletedImpl _value,
      $Res Function(_$RunStatus_CompletedImpl) _then)
      : super(_value, _then);

  /// Create a copy of RunStatus
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc

class _$RunStatus_CompletedImpl extends RunStatus_Completed {
  const _$RunStatus_CompletedImpl() : super._();

  @override
  String toString() {
    return 'RunStatus.completed()';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$RunStatus_CompletedImpl);
  }

  @override
  int get hashCode => runtimeType.hashCode;

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(int position) queued,
    required TResult Function() running,
    required TResult Function(BigInt? expectedIdleMs) yielded,
    required TResult Function() completed,
    required TResult Function() stopped,
    required TResult Function(String reason) failed,
  }) {
    return completed();
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(int position)? queued,
    TResult? Function()? running,
    TResult? Function(BigInt? expectedIdleMs)? yielded,
    TResult? Function()? completed,
    TResult? Function()? stopped,
    TResult? Function(String reason)? failed,
  }) {
    return completed?.call();
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(int position)? queued,
    TResult Function()? running,
    TResult Function(BigInt? expectedIdleMs)? yielded,
    TResult Function()? completed,
    TResult Function()? stopped,
    TResult Function(String reason)? failed,
    required TResult orElse(),
  }) {
    if (completed != null) {
      return completed();
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(RunStatus_Queued value) queued,
    required TResult Function(RunStatus_Running value) running,
    required TResult Function(RunStatus_Yielded value) yielded,
    required TResult Function(RunStatus_Completed value) completed,
    required TResult Function(RunStatus_Stopped value) stopped,
    required TResult Function(RunStatus_Failed value) failed,
  }) {
    return completed(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(RunStatus_Queued value)? queued,
    TResult? Function(RunStatus_Running value)? running,
    TResult? Function(RunStatus_Yielded value)? yielded,
    TResult? Function(RunStatus_Completed value)? completed,
    TResult? Function(RunStatus_Stopped value)? stopped,
    TResult? Function(RunStatus_Failed value)? failed,
  }) {
    return completed?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(RunStatus_Queued value)? queued,
    TResult Function(RunStatus_Running value)? running,
    TResult Function(RunStatus_Yielded value)? yielded,
    TResult Function(RunStatus_Completed value)? completed,
    TResult Function(RunStatus_Stopped value)? stopped,
    TResult Function(RunStatus_Failed value)? failed,
    required TResult orElse(),
  }) {
    if (completed != null) {
      return completed(this);
    }
    return orElse();
  }
}

abstract class RunStatus_Completed extends RunStatus {
  const factory RunStatus_Completed() = _$RunStatus_CompletedImpl;
  const RunStatus_Completed._() : super._();
}

/// @nodoc
abstract class _$$RunStatus_StoppedImplCopyWith<$Res> {
  factory _$$RunStatus_StoppedImplCopyWith(_$RunStatus_StoppedImpl value,
          $Res Function(_$RunStatus_StoppedImpl) then) =
      __$$RunStatus_StoppedImplCopyWithImpl<$Res>;
}

/// @nodoc
class __$$RunStatus_StoppedImplCopyWithImpl<$Res>
    extends _$RunStatusCopyWithImpl<$Res, _$RunStatus_StoppedImpl>
    implements _$$RunStatus_StoppedImplCopyWith<$Res> {
  __$$RunStatus_StoppedImplCopyWithImpl(_$RunStatus_StoppedImpl _value,
      $Res Function(_$RunStatus_StoppedImpl) _then)
      : super(_value, _then);

  /// Create a copy of RunStatus
  /// with the given fields replaced by the non-null parameter values.
}

/// @nodoc

class _$RunStatus_StoppedImpl extends RunStatus_Stopped {
  const _$RunStatus_StoppedImpl() : super._();

  @override
  String toString() {
    return 'RunStatus.stopped()';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType && other is _$RunStatus_StoppedImpl);
  }

  @override
  int get hashCode => runtimeType.hashCode;

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(int position) queued,
    required TResult Function() running,
    required TResult Function(BigInt? expectedIdleMs) yielded,
    required TResult Function() completed,
    required TResult Function() stopped,
    required TResult Function(String reason) failed,
  }) {
    return stopped();
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(int position)? queued,
    TResult? Function()? running,
    TResult? Function(BigInt? expectedIdleMs)? yielded,
    TResult? Function()? completed,
    TResult? Function()? stopped,
    TResult? Function(String reason)? failed,
  }) {
    return stopped?.call();
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(int position)? queued,
    TResult Function()? running,
    TResult Function(BigInt? expectedIdleMs)? yielded,
    TResult Function()? completed,
    TResult Function()? stopped,
    TResult Function(String reason)? failed,
    required TResult orElse(),
  }) {
    if (stopped != null) {
      return stopped();
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(RunStatus_Queued value) queued,
    required TResult Function(RunStatus_Running value) running,
    required TResult Function(RunStatus_Yielded value) yielded,
    required TResult Function(RunStatus_Completed value) completed,
    required TResult Function(RunStatus_Stopped value) stopped,
    required TResult Function(RunStatus_Failed value) failed,
  }) {
    return stopped(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(RunStatus_Queued value)? queued,
    TResult? Function(RunStatus_Running value)? running,
    TResult? Function(RunStatus_Yielded value)? yielded,
    TResult? Function(RunStatus_Completed value)? completed,
    TResult? Function(RunStatus_Stopped value)? stopped,
    TResult? Function(RunStatus_Failed value)? failed,
  }) {
    return stopped?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(RunStatus_Queued value)? queued,
    TResult Function(RunStatus_Running value)? running,
    TResult Function(RunStatus_Yielded value)? yielded,
    TResult Function(RunStatus_Completed value)? completed,
    TResult Function(RunStatus_Stopped value)? stopped,
    TResult Function(RunStatus_Failed value)? failed,
    required TResult orElse(),
  }) {
    if (stopped != null) {
      return stopped(this);
    }
    return orElse();
  }
}

abstract class RunStatus_Stopped extends RunStatus {
  const factory RunStatus_Stopped() = _$RunStatus_StoppedImpl;
  const RunStatus_Stopped._() : super._();
}

/// @nodoc
abstract class _$$RunStatus_FailedImplCopyWith<$Res> {
  factory _$$RunStatus_FailedImplCopyWith(_$RunStatus_FailedImpl value,
          $Res Function(_$RunStatus_FailedImpl) then) =
      __$$RunStatus_FailedImplCopyWithImpl<$Res>;
  @useResult
  $Res call({String reason});
}

/// @nodoc
class __$$RunStatus_FailedImplCopyWithImpl<$Res>
    extends _$RunStatusCopyWithImpl<$Res, _$RunStatus_FailedImpl>
    implements _$$RunStatus_FailedImplCopyWith<$Res> {
  __$$RunStatus_FailedImplCopyWithImpl(_$RunStatus_FailedImpl _value,
      $Res Function(_$RunStatus_FailedImpl) _then)
      : super(_value, _then);

  /// Create a copy of RunStatus
  /// with the given fields replaced by the non-null parameter values.
  @pragma('vm:prefer-inline')
  @override
  $Res call({
    Object? reason = null,
  }) {
    return _then(_$RunStatus_FailedImpl(
      reason: null == reason
          ? _value.reason
          : reason // ignore: cast_nullable_to_non_nullable
              as String,
    ));
  }
}

/// @nodoc

class _$RunStatus_FailedImpl extends RunStatus_Failed {
  const _$RunStatus_FailedImpl({required this.reason}) : super._();

  /// Error description.
  @override
  final String reason;

  @override
  String toString() {
    return 'RunStatus.failed(reason: $reason)';
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        (other.runtimeType == runtimeType &&
            other is _$RunStatus_FailedImpl &&
            (identical(other.reason, reason) || other.reason == reason));
  }

  @override
  int get hashCode => Object.hash(runtimeType, reason);

  /// Create a copy of RunStatus
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  @override
  @pragma('vm:prefer-inline')
  _$$RunStatus_FailedImplCopyWith<_$RunStatus_FailedImpl> get copyWith =>
      __$$RunStatus_FailedImplCopyWithImpl<_$RunStatus_FailedImpl>(
          this, _$identity);

  @override
  @optionalTypeArgs
  TResult when<TResult extends Object?>({
    required TResult Function(int position) queued,
    required TResult Function() running,
    required TResult Function(BigInt? expectedIdleMs) yielded,
    required TResult Function() completed,
    required TResult Function() stopped,
    required TResult Function(String reason) failed,
  }) {
    return failed(reason);
  }

  @override
  @optionalTypeArgs
  TResult? whenOrNull<TResult extends Object?>({
    TResult? Function(int position)? queued,
    TResult? Function()? running,
    TResult? Function(BigInt? expectedIdleMs)? yielded,
    TResult? Function()? completed,
    TResult? Function()? stopped,
    TResult? Function(String reason)? failed,
  }) {
    return failed?.call(reason);
  }

  @override
  @optionalTypeArgs
  TResult maybeWhen<TResult extends Object?>({
    TResult Function(int position)? queued,
    TResult Function()? running,
    TResult Function(BigInt? expectedIdleMs)? yielded,
    TResult Function()? completed,
    TResult Function()? stopped,
    TResult Function(String reason)? failed,
    required TResult orElse(),
  }) {
    if (failed != null) {
      return failed(reason);
    }
    return orElse();
  }

  @override
  @optionalTypeArgs
  TResult map<TResult extends Object?>({
    required TResult Function(RunStatus_Queued value) queued,
    required TResult Function(RunStatus_Running value) running,
    required TResult Function(RunStatus_Yielded value) yielded,
    required TResult Function(RunStatus_Completed value) completed,
    required TResult Function(RunStatus_Stopped value) stopped,
    required TResult Function(RunStatus_Failed value) failed,
  }) {
    return failed(this);
  }

  @override
  @optionalTypeArgs
  TResult? mapOrNull<TResult extends Object?>({
    TResult? Function(RunStatus_Queued value)? queued,
    TResult? Function(RunStatus_Running value)? running,
    TResult? Function(RunStatus_Yielded value)? yielded,
    TResult? Function(RunStatus_Completed value)? completed,
    TResult? Function(RunStatus_Stopped value)? stopped,
    TResult? Function(RunStatus_Failed value)? failed,
  }) {
    return failed?.call(this);
  }

  @override
  @optionalTypeArgs
  TResult maybeMap<TResult extends Object?>({
    TResult Function(RunStatus_Queued value)? queued,
    TResult Function(RunStatus_Running value)? running,
    TResult Function(RunStatus_Yielded value)? yielded,
    TResult Function(RunStatus_Completed value)? completed,
    TResult Function(RunStatus_Stopped value)? stopped,
    TResult Function(RunStatus_Failed value)? failed,
    required TResult orElse(),
  }) {
    if (failed != null) {
      return failed(this);
    }
    return orElse();
  }
}

abstract class RunStatus_Failed extends RunStatus {
  const factory RunStatus_Failed({required final String reason}) =
      _$RunStatus_FailedImpl;
  const RunStatus_Failed._() : super._();

  /// Error description.
  String get reason;

  /// Create a copy of RunStatus
  /// with the given fields replaced by the non-null parameter values.
  @JsonKey(includeFromJson: false, includeToJson: false)
  _$$RunStatus_FailedImplCopyWith<_$RunStatus_FailedImpl> get copyWith =>
      throw _privateConstructorUsedError;
}
